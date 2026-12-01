//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, topology, targets) is set on the host list as the
//! title sets it.

use std::sync::atomic::{AtomicU64, Ordering};

use victory_shader::resource::RootIndexedView;
use victory_shader::{ResourceType, RootType, UsedResource};

use crate::descriptor::View;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

/// A root argument as the title set it.
#[derive(Debug, Clone, Default)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Constants(Vec<u32>),
    /// A root view's GPU address.
    View(u64),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

/// Host states of a depth target, and of a texture shaders read.
const DEPTH_WRITE: u32 = 0x10;
const DEPTH_READ: u32 = 0x20;
const SHADER_RESOURCE: u32 = 0x40 | 0x80;

thread_local! {
    /// While a draw is prepared (`State::bind`, then its targets' states):
    /// the depth target the draw only tests (0: none, or one it writes),
    /// and whether a view its shaders read is of that same texture.
    static TESTED_DEPTH: std::cell::Cell<(usize, bool)> =
        const { std::cell::Cell::new((0, false)) };
    /// While a draw or dispatch is prepared (`VICTORY_ALIAS_CAST`'s count):
    /// the sources its cast views read, the textures it writes (unordered
    /// access, targets), and whether it was counted as doing both.
    static CAST_DRAW: std::cell::RefCell<(Vec<usize>, Vec<usize>, bool)> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new(), false)) };
    /// While a stage's tables are walked (`State::tables`): whether that
    /// stage's shader can store to buffers (`Translated::stores`).
    static STORES: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// While an indirect execution's draw is prepared (`crate::draw_log`
    /// counts them).
    static INDIRECT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// While `State::early_textures` runs the texture pass: the
    /// milliseconds and the bytes that run may take, in place of the
    /// pass's own per frame.
    static PASS_BUDGET: std::cell::Cell<Option<(u64, u64)>> = const { std::cell::Cell::new(None) };
}

/// The milliseconds of every frame the pass that uploads textures picked
/// by index takes before a shader that picks by index has asked for it
/// (`VICTORY_EARLY_TEXTURES_MS`, 12; 0: never, as before), and the
/// milliseconds it may take just before a draw of the title's decoration
/// bake (`VICTORY_BAKE_TEXTURES_MS`, 1500; 0: nothing special).
///
/// The pass ran only from the first world frame on, where it met some
/// 24,000 slots at once and needed 60-80 frames for them. The title bakes
/// its characters' skin and decorations into textures of its own while it
/// loads, 159-1,165 frames before that (runs 156-174), with a pixel shader
/// that picks its sources by index: whatever was not on the card then was
/// baked as nothing, once, for the run. On the console a texture is there
/// when its bytes are.
fn early_budgets() -> (u64, u64) {
    static MS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        let ms = |name: &str, default: u64| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(default)
        };
        (
            ms("VICTORY_EARLY_TEXTURES_MS", 12),
            ms("VICTORY_BAKE_TEXTURES_MS", 1500),
        )
    })
}

/// The pixel shaders of the title's decoration bake (the title:
/// `PS_BakeDecorations_*`), by the first 16 hex digits of their hash as the
/// frame listings print it. They draw into a 256x256 corner of 2048x2048
/// targets and name no texture in a table.
const BAKE_PIXEL_SHADERS: [&str; 4] = [
    "c0a7fe77b1862e10",
    "0d1575a396dfe513",
    "b7cfd8dda91ebb6b",
    "280967ad158cee0b",
];

/// Since the start: early runs of the texture pass, and those of them
/// made for a bake draw.
pub(crate) static EARLY_TEXTURE_PASSES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Whether a buffer range a shader names through an unordered access view
/// is given to shaders as written (snapshot before the submission, compare
/// and write back after) only if that shader's code can store to buffers.
/// The title binds buffers its shaders only read through such views, and
/// every range declared costs a snapshot and a compare of its bytes: 3.97
/// GB a frame in 31 submissions, 0.49 s of snapshots and 0.28 s of
/// comparing (run 28). On by default; `VICTORY_WRITE_SKIP=0` declares
/// every such range, as before.
fn write_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WRITE_SKIP").is_none_or(|v| v != "0"))
}

/// A run of indirect records clamped in one pass ([`windows`]): the host
/// copy they came from (its number), their kind and stride, the offset of
/// the first in that copy, how many, and the list's scratch buffer that
/// holds them clamped, record `i` at `i * step`.
#[derive(Clone)]
struct Window {
    copy: u64,
    kind: u32,
    stride: u32,
    /// How far apart the records are in the copy, and in the scratch
    /// buffer: what the title walks them by ([`windows`]).
    step: u32,
    base: u64,
    records: u32,
    scratch: ID3D12Resource,
    /// Where its records start in `scratch` (`crate::clamp_ring`; else 0).
    scratch_at: u64,
}

/// The most records clamped in one pass ([`windows`]).
const WINDOW_MOST: u64 = 64;

/// Whether indirect draws that read record after record of one argument
/// buffer are clamped a window at a time (`VICTORY_INDIRECT_WINDOW`; on
/// by default since base30, `0` off).
///
/// The title issues its mesh draws one record per call, each from the next
/// slot of the same argument buffer: 3,460 a frame in gameplay, and before
/// each our clamp ran as a compute dispatch of its own between two waits,
/// so the card went from drawing to compute and back for every record. In
/// the timing run of the lit scene (run 79) a shadow draw of next to
/// nothing cost 14-16 microseconds, 4,126 records a frame.
///
/// With the switch, when a draw asks for a record a short step after the
/// one drawn before, the clamp takes that record and the ones that step
/// apart after it (16, then twice as many each time, [`WINDOW_MOST`] at
/// most, never past the buffer) into
/// the list's scratch buffer in one pass, and the draws that follow read
/// their record there with no pass of ours and no barrier (the scratch
/// buffer stays readable as arguments until the next clamp), until one of
/// these: a compute
/// dispatch, a direct draw, an indirect call with a count buffer or more
/// than one record, a draw whose shaders can store to buffers, a record
/// outside the window, another host list.
///
/// The step is the one the title is seen to take, not the stride its
/// command signature names: it draws one record a call, for which the
/// stride means nothing, and the title names 12 bytes (the three
/// words of a mesh dispatch) for records it keeps 32 bytes apart (2,173 of
/// a frame's 3,349 mesh records in run 87's listed frame; 283 are 16
/// apart, which ends a window). Walked by the named stride the window
/// never opened: run 87, with the switch, still clamped 5,068 records a
/// frame one at a time.
///
/// What it costs the guard against garbage records: nothing against a
/// hang (every record is bounded as before and charged to the list's
/// budget as before), but the budget is charged when a window is clamped,
/// so also for records of the window's tail that are never drawn. Those
/// hold garbage in this title (slots of all ones: run 93 spent lists'
/// budgets on them and emptied the draws after), so in a window a record
/// that asks for more than can run is left empty and charges nothing
/// (`crate::indirect::bound_ahead`); a tail record that looks real is
/// charged what it asks, a few thousand of 2^27. And arguments the title's CPU side changes are seen as
/// before, at the next submission.
///
/// Off for the rest of the run from the first error the card's driver
/// reports to the system (`crate::drvwatch`): every loss of the card in a
/// run with windows was announced that way seconds ahead.
fn windows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default since base30 (`0` off).
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDIRECT_WINDOW").is_none_or(|v| v != "0"))
        && !crate::drvwatch::tripped()
}

/// Whether the timing run notes each indirect clamp as a command of its
/// own, so its time is not counted in the indirect command after it
/// (`VICTORY_GPU_TIMING_CLAMP=1`, diagnostics builds).
#[cfg(feature = "diagnostics")]
fn timing_clamp() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GPU_TIMING_CLAMP").is_some_and(|v| v == "1"))
}

/// Whether a record that is not on the window's walk opens a window of its
/// own at once, with the step the title was last seen to walk that
/// argument buffer by (`VICTORY_WINDOW_JUMP=1`; `alt`: twenty seconds
/// with, twenty without, in turn, each change said in the log). Off by
/// default. Needs [`windows`].
///
/// Run 243 counted, per frame, 2,370 indirect commands read from a window
/// and 2,370 clamped by a pass of ours; 960 of those passes were for
/// records "off the window's walk": the title draws a few records one
/// after the other and then jumps to another place in the same argument
/// buffer, some 480 times a frame. The record after a jump was clamped
/// alone (its step is not known from one record), and the one after it
/// opened a window of sixteen: two passes a jump, each one a trip of the
/// card from drawing to compute and back (9 microseconds in the game).
///
/// With the switch the step of the last window that draws did read from
/// is remembered with its argument buffer, kind and stride, and a record
/// that would be clamped alone on that buffer opens sixteen records at
/// that step instead: what the next record would have opened anyway, one
/// record earlier, so no more of the list's budget is spent than before.
/// If no draw reads from a window opened that way before the next pass,
/// the step is forgotten until a walk shows it again: a title that draws
/// lone records all over a buffer gets what it had.
fn jump_windows() -> bool {
    /// 0 off, 1 on, 2 in turn.
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    match *MODE.get_or_init(|| match std::env::var("VICTORY_WINDOW_JUMP").as_deref() {
        Ok("1") => 1,
        Ok("alt") => 2,
        _ => 0,
    }) {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH
                .get_or_init(std::time::Instant::now)
                .elapsed()
                .as_secs()
                / 20)
                % 2
                == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), std::sync::atomic::Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "a record off the window's walk opens a window at the remembered step from now (VICTORY_WINDOW_JUMP=alt): {}",
                    if on { "ON" } else { "off, as usual" }
                );
            }
            on
        }
    }
}

/// Whether a single record that misses its window is gathered: given a
/// slot that the list's prelude fills in one pass with the list's other
/// such records, in place of a pass of ours in front of its draw
/// (`crate::indirect::gather`; `VICTORY_INDIRECT_GATHER=1`; `alt`: twenty
/// seconds with, twenty without, in turn, each change said in the log).
/// On by default since base30 (`0` off). Needs [`windows`].
fn gathers() -> bool {
    /// 0 off, 1 on, 2 in turn.
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    match *MODE.get_or_init(
        // On by default since base30 (`0` off).
        || match std::env::var("VICTORY_INDIRECT_GATHER").as_deref() {
            Ok("0") => 0,
            Ok("alt") => 2,
            _ => 1,
        },
    ) {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH
                .get_or_init(std::time::Instant::now)
                .elapsed()
                .as_secs()
                / 20)
                % 2
                == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), std::sync::atomic::Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "single indirect records are gathered for their list's prelude from now (VICTORY_INDIRECT_GATHER=alt): {}",
                    if on { "ON" } else { "off, as usual" }
                );
            }
            on
        }
    }
}

/// The records of a window opened at a remembered step ([`jump_windows`]):
/// what the record after a lone one opens.
const WINDOW_JUMP: u32 = 16;

/// What a record that would be clamped alone opens instead, if the step
/// its argument buffer is walked by is remembered: that step and how many
/// records (never past the buffer, of which `left` bytes are left from
/// the record on). None if nothing is remembered for this buffer, kind
/// and stride, or no second record fits.
fn jump_window(
    remembered: Option<(u64, u32, u32, u32)>,
    (copy, kind, stride): (u64, u32, u32),
    left: u64,
) -> Option<(u32, u32)> {
    let (c, k, s, step) = remembered?;
    if (c, k, s) != (copy, kind, stride) || step == 0 {
        return None;
    }
    let fit = (left / u64::from(step)).min(u64::from(WINDOW_JUMP)) as u32;
    (fit > 1).then_some((step, fit))
}

/// Diagnostics of [`windows`]: indirect commands since the last line, by
/// what became of their clamp. In order: read from a window (no pass of
/// ours); then clamped by a pass of ours because: it is a dispatch; it
/// asks for more than one record; it has a count buffer; its shaders can
/// store to buffers; it is the list's first; there was no window on its
/// argument buffer (another buffer, kind or stride, or the window was
/// ended); its record does not continue the window's walk; it is past the
/// window's end (the next window: as meant). And the records those passes
/// clamped in all; the passes that opened a window at a remembered step
/// ([`jump_windows`]), and those of them no draw read from; the commands
/// that read a gathered record ([`gathers`]: no pass of ours either), and
/// those that asked for one and got none (the list no longer gathers, or
/// its set is full).
#[cfg(feature = "diagnostics")]
pub(crate) static WINDOW_WHY: [std::sync::atomic::AtomicU64; 14] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 14];

/// The line of [`WINDOW_WHY`], per frame over `frames` frames.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_line(frames: f64) {
    let n: Vec<f64> = WINDOW_WHY
        .iter()
        .map(|n| n.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames.max(1.0))
        .collect();
    let g: Vec<f64> = crate::indirect::GATHER_NONE
        .iter()
        .map(|n| n.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames.max(1.0))
        .collect();
    tracing::info!(
        "indirect commands per frame by their clamp: {:.0} read from a window (no pass of ours); a pass of ours for {:.0}: {:.0} dispatches, {:.0} of more than one record, {:.0} with a count \
         buffer, {:.0} whose shaders can store to buffers, {:.0} first on their list, {:.0} with no window on their argument buffer, {:.0} off the window's walk, {:.0} past the window's end; \
         {:.0} records clamped by those passes; {:.0} of the passes opened a window at a remembered step (VICTORY_WINDOW_JUMP=1), {:.0} of those windows were read by no draw; \
         {:.0} read a record gathered for their list's prelude (VICTORY_INDIRECT_GATHER=1), {:.0} asked for one and got none          (no fit for the clamp {:.0}, the list had stopped gathering {:.0}, too many buffers {:.0}, the set full {:.0}, no buffer {:.0})",
        n[0],
        n[1..9].iter().sum::<f64>(),
        n[1],
        n[2],
        n[3],
        n[4],
        n[5],
        n[6],
        n[7],
        n[8],
        n[9],
        n[10],
        n[11],
        n[12],
        n[13],
        g[0],
        g[1],
        g[2],
        g[3],
        g[4],
    );
}

/// What one title list has set, and what its host list was last given.
#[derive(Default)]
pub(crate) struct State {
    /// `VICTORY_HOMES`: the ring segments this list's binds hold, let go
    /// with its dynamic slots.
    homes_held: crate::descriptor::host::homes::Held,
    pipeline: usize,
    /// View heap, sampler heap.
    heaps: [usize; 2],
    graphics: Vec<Root>,
    compute: Vec<Root>,
    vertex: [VertexView; 32],
    index: IndexView,
    /// Bound render target and depth resources, for their host states.
    targets: Vec<usize>,
    depth: usize,
    /// The host state the bound depth view needs ([`depth_state`]).
    depth_state: u32,
    /// The title's primitive topology (the host's may differ).
    topology: u32,
    /// What the title set that goes straight onto the host list, kept for
    /// the host list that continues this one after a cut ([`State::replay`]):
    /// whether a topology was set, the render target and depth handles, the
    /// viewports, the scissors, the blend factor and the stencil reference.
    topology_set: bool,
    target_handles: Vec<u64>,
    depth_handle: u64,
    targets_set: bool,
    /// The formats of the views [`State::set_targets`] bound on the host
    /// list: a draw's pipeline is one for them
    /// (`crate::pipeline::host_pipeline_for`).
    target_formats: crate::pipeline::host::TargetFormats,
    viewports: Vec<D3D12_VIEWPORT>,
    scissors: Vec<RECT>,
    blend: Option<[f32; 4]>,
    stencil: Option<u32>,
    depth_bounds: Option<[f32; 2]>,
    /// The indirect records clamped last, if later draws may still read
    /// them ([`windows`]).
    window: Option<Window>,
    /// With [`jump_windows`]: the argument buffer (its copy's number), kind
    /// and stride of the last window of several records that a draw read
    /// from, and that window's step.
    walk_step: Option<(u64, u32, u32, u32)>,
    /// Whether [`State::window`] was opened at the remembered step, and
    /// whether a draw has read from it since.
    window_jumped: bool,
    window_read: bool,
    /// Diagnostics: the argument buffer and the offset of the indirect
    /// command before this one on the list.
    #[cfg(feature = "diagnostics")]
    last_indirect: (u64, u64),
    /// What the host list has: pipeline, root signature, heaps.
    host_pipeline: usize,
    /// Graphics, compute.
    host_roots: [usize; 2],
    host_heaps: [usize; 2],
    /// Tables made afresh in this list: (table, slot count, hash of the
    /// contents) → first dynamic slot, and with
    /// `crate::once_per_list::table_hash` the records, compared on a hit;
    /// and the table's [`Settled`] tag (`VICTORY_AGAIN_SETTLED`).
    fresh_tables:
        std::collections::HashMap<(u64, u32, u128), (u32, Vec<[u32; 3]>, Option<Settled>)>,
    /// `fresh_tables` with `VICTORY_TABLES_TIGHT` ([`tables_tight`]): the
    /// same, hashed by a mix of the key's words (its third is a content
    /// hash already) rather than SipHash.
    fresh_tight: std::collections::HashMap<
        (u64, u32, u128),
        (u32, Vec<[u32; 3]>, Option<Settled>),
        std::hash::BuildHasherDefault<TightHash>,
    >,
    /// Of them, large ones by table (`VICTORY_LARGE_TABLES=1`): the records
    /// each was made from and its first dynamic slot. A shader that reads
    /// fewer of the same records takes the same slots.
    large_tables: std::collections::HashMap<u64, Vec<(Vec<[u32; 3]>, u32)>>,
    /// R2.4 (`VICTORY_RECORD_TABLES`): tables bound at their title slots in
    /// this list, (table, slot count, hash of the records) → the records,
    /// compared on a hit. A hit does what the list's cache of tables made
    /// afresh does on one: constants refreshed, named views made readable;
    /// the entries are as the first bind left them while the records are.
    title_tables: std::collections::HashMap<
        (u64, u32, u128),
        Vec<[u32; 3]>,
        std::hash::BuildHasherDefault<TightHash>,
    >,
    /// `VICTORY_REPLAY_CACHE` (#1): the views each bound table's slots were
    /// found to hold, by the same keys as the caches above
    /// (`crate::replay_cache::Resolved`).
    resolved: std::collections::HashMap<
        (u64, u32, u128),
        crate::replay_cache::Resolved,
        std::hash::BuildHasherDefault<TightHash>,
    >,
    /// The dynamic slots the list holds: title heap, first, count; given
    /// back when the list has run, is reset or released.
    dynamic: Vec<(usize, u64, u32, u32)>,
    /// Root SRVs bound as one-view tables in this list: (title heap, title
    /// address; 0 for none) → dynamic slot, and the host copy the slot
    /// shows: later draws of the list bring that one up to date, whatever
    /// copy the address would find by then (`shadow.rs` `tails`).
    root_srv_slots: std::collections::HashMap<(usize, u64), RootSlot>,
    /// Root UAVs bound as one-view tables in this list, likewise.
    root_uav_slots: std::collections::HashMap<(usize, u64), RootSlot>,
    /// The list ran and its dynamic slots were given back.
    tables_gone: bool,
}

impl Drop for State {
    fn drop(&mut self) {
        for &(heap, id, first, n) in &self.dynamic {
            crate::descriptor::release_dynamic(heap, id, first, n);
        }
    }
}

impl State {
    /// The list's submission has run (submissions are waited for): the
    /// dynamic slots its tables were made in are given back, not kept
    /// until the title resets the list. A frame of the opening cutscene
    /// asks for 12,500 tables; held until the resets they ran the 131,072
    /// slots out, and up to 4,900 draws a frame went without their tables.
    /// shortcut: a list the title runs a second time without a reset then
    /// reads slots others may have taken (logged once).
    pub(crate) fn tables_done(&mut self) {
        if self.tables_gone && self.dynamic.is_empty() {
            return;
        }
        if self.tables_gone {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!("a list ran again after its descriptor tables were given back")
            });
        }
        for (heap, id, first, n) in self.dynamic.drain(..) {
            crate::descriptor::release_dynamic(heap, id, first, n);
        }
        self.homes_held.release();
        self.fresh_tables.clear();
        self.fresh_tight.clear();
        self.large_tables.clear();
        self.title_tables.clear();
        self.resolved.clear();
        self.root_srv_slots.clear();
        self.root_uav_slots.clear();
        self.tables_gone = true;
    }
}

/// An experiment on the title's scissor rectangles (`VICTORY_SCISSOR_TEST=full`):
/// they are all widened to the whole target. The title's room at
/// the start of the prologue lost its walls in five runs of seven, and in
/// those runs the player's body and the world outside were cut by one
/// rectangle around the window (run 85, frame 2046): one run with this on
/// says whether the walls are drawn and cut away by such a rectangle, or
/// not drawn at all. Off by default: a rectangle the title sets is part of
/// its picture.
fn scissor_test() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SCISSOR_TEST").as_deref() == Ok("full"))
}

/// An experiment on mesh draws (`VICTORY_MESH_TEST`): 1 for `skip` (none
/// is issued), 2 for `scissor` (each runs its shaders but rasterises one
/// pixel), 0 otherwise. It tells a card hung by a mesh shader from one hung
/// by what the shader's triangles cover.
fn mesh_test() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_MESH_TEST").as_deref() {
        Ok("skip") => 1,
        Ok("scissor") => 2,
        _ => 0,
    })
}

/// `VICTORY_MESH_TEST=keep:<hex digits>[:<hex digits>]`: only the mesh
/// draws whose mesh shader's hash ends in one of the first digits (and
/// whose digit before it is one of the second, if given) are issued: a
/// search for the shaders that stop the card.
fn mesh_kept(pipeline: usize) -> bool {
    static KEEP: std::sync::OnceLock<Option<(String, String)>> = std::sync::OnceLock::new();
    let Some((last, before)) = KEEP.get_or_init(|| {
        let value = std::env::var("VICTORY_MESH_TEST").ok()?;
        let mut parts = value.strip_prefix("keep:")?.split(':');
        Some((
            parts.next()?.to_owned(),
            parts.next().unwrap_or("").to_owned(),
        ))
    }) else {
        return true;
    };
    let Some(p) = crate::pipeline::host_pipeline(pipeline as This) else {
        return true;
    };
    let Some(at) = p.name.find("mesh ") else {
        return true;
    };
    let hash = p.name[at + 5..].as_bytes();
    if hash.len() < 16 {
        return true;
    }
    last.as_bytes().contains(&hash[15])
        && (before.is_empty() || before.as_bytes().contains(&hash[14]))
}

/// Draws recorded on the host GPU since the last frame line.
static DRAWN: AtomicU64 = AtomicU64::new(0);

/// Draws run on the host so far.
pub(crate) fn drawn() -> u64 {
    DRAWN.load(Ordering::Relaxed)
}

/// The draws traced since the last present (diagnostics builds, with
/// debug logging for this module): logged when the frame comes out black.
#[cfg(feature = "diagnostics")]
static FRAME: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The draws traced since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn take_frame() -> Vec<String> {
    std::mem::take(&mut *FRAME.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Draws, mesh dispatches and dispatches recorded but not run on the host
/// (no host pipeline) since the last call.
pub(crate) fn take_dropped() -> u64 {
    DROPPED.swap(0, Ordering::Relaxed)
}

/// Dispatches of the ray-tracing structure builder left out on purpose
/// since the last call (the builder is off: `pipeline.rs` `Builder`).
static BUILDER_DROPPED: AtomicU64 = AtomicU64::new(0);

/// See [`BUILDER_DROPPED`].
pub(crate) fn take_builder_dropped() -> u64 {
    BUILDER_DROPPED.swap(0, Ordering::Relaxed)
}
/// A root SRV's dynamic slot in a list, and the host copy it shows.
type RootSlot = (u32, Option<std::sync::Arc<crate::shadow::Shadow>>);

/// Buffer views of the heap whose slot showed another host buffer than
/// the copy the pass brought up to date for them, since the start
/// (diagnostics; for the memory line). It stays 0 while the pass and the
/// slots agree; with `VICTORY_VIEW_EXTENT=0` it counts the views that were
/// read stale.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_VIEWS_ELSEWHERE: AtomicU64 = AtomicU64::new(0);
/// The pass over the view heap's buffer views for shaders that pick them
/// by index ([`State::heap_buffers`]), once a frame: makes the slots it
/// looks at and gives `refresh` the host copies' spans to bring up to date
/// (what [`crate::shadow::Shadow::refresh`] does for a list).
fn heap_pass(
    heap: &crate::descriptor::Heap,
    host: &crate::descriptor::host::HostHeap,
    frame: u64,
    refresh: &mut dyn FnMut(&std::sync::Arc<crate::shadow::Shadow>, u64, u64),
) {
    let started = std::time::Instant::now();
    // Slots held until their texture's submissions ran (`VICTORY_SHOW_NEW_LATER`).
    host.show_ready();
    // Per host heap: the host copy and range each slot's buffer view
    // reads, kept from pass to pass. Only the slots written since the
    // last pass are looked at again (83,000 slots a pass otherwise, 0.1 s
    // at best); all of them every 16 passes, because a view of a
    // released resource goes stale without a write, and a slot written
    // before its memory had a host copy is only made then.
    // (`VICTORY_HEAP_SPANS`: with each host copy's span kept up to date.)
    type Ranges = crate::heap_spans::Ranges<std::sync::Arc<crate::shadow::Shadow>>;
    // With `same_records`, per slot the record it held at its last look.
    // (The quick hasher: with SipHash its inserts were 5.4 % of the
    // recording threads' `bind`, profile s4d-prof, run 283.)
    // (`VICTORY_HEAP_DENSE`: both indexed by slot number.)
    type Seen = crate::heap_spans::Records;
    type Kept = (u64, Ranges, Seen);
    static RANGES: std::sync::Mutex<Option<std::collections::HashMap<usize, Kept>>> =
        std::sync::Mutex::new(None);
    let mut kept = RANGES.lock().unwrap_or_else(|e| e.into_inner());
    let (passes, ranges, seen) = kept
        .get_or_insert_with(Default::default)
        .entry(std::ptr::from_ref(host) as usize)
        .or_insert_with(|| (0, Ranges::new(crate::heap_spans::on()), Seen::default()));
    {
        let dense = crate::heap_spans::dense();
        ranges.set_dense(dense);
        seen.set_dense(dense);
    }
    let changed = host.buffer_changes();
    let phase = *passes % 16;
    let slots = if spread_sweep() {
        // Each pass, the sixteenth of the slots whose number is `phase`
        // mod 16, with those written: every slot is still looked at
        // every 16 passes, and no pass looks at all of them.
        let mut slots = changed;
        slots.extend(host.buffer_slots_in(phase));
        slots.sort_unstable();
        slots.dedup();
        // The sixteenth's ranges go, for the loop below to find again.
        // With `same_records` the loop drops or keeps each slot's range
        // itself: a slot no longer a buffer view is among those written
        // (`note_buffer` notes it changed), and the loop drops its range.
        // There a walk over every kept range (3 % of the recording
        // threads' `bind`, run 265) would find none to drop: diagnostics
        // builds check that every 64 passes.
        if !same_records() {
            ranges.retain_phase(phase, |_| false);
        } else {
            #[cfg(feature = "diagnostics")]
            if phase == 0 && (*passes / 16) % 4 == 0 {
                let gone = ranges.retain_phase(phase, |i| slots.binary_search(&i).is_ok());
                HEAP_PASS_TIMES[13].fetch_add(gone as u64, Ordering::Relaxed);
            }
        }
        slots
    } else if phase == 0 {
        ranges.clear();
        host.buffer_slots()
    } else {
        changed
    };
    // The slots of this pass's sweep, looked at in full whatever they hold.
    let swept = |i: u32| {
        if spread_sweep() {
            u64::from(i) % 16 == phase
        } else {
            phase == 0
        }
    };
    *passes += 1;
    // `same_records`: the slots' records, and whether each host slot is
    // made as its record says (under one lock of the host heap).
    let same = same_records();
    #[cfg(feature = "diagnostics")]
    let records_began = std::time::Instant::now();
    let (records, made_as) = if same {
        let records: Vec<Option<[u32; 3]>> = slots
            .iter()
            .map(|&i| {
                heap.record(i)
                    // SAFETY: the handle is a descriptor slot in title memory.
                    .map(|h| unsafe { (h as *const [u32; 3]).read_unaligned() })
            })
            .collect();
        let made_as = host.made_as(&slots, &records);
        (records, made_as)
    } else {
        (Vec::new(), Vec::new())
    };
    let mut passed_over = 0u64;
    // Whether the device was there before the pass: a view that removes
    // it is named below.
    static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let mut alive =
        !GONE.load(Ordering::Relaxed) && crate::descriptor::host::device_removed().is_none();
    HEAP_PASS_PARTS[1].fetch_add(slots.len() as u64, Ordering::Relaxed);
    // Diagnostics: the parts' times, and the records seen unchanged.
    #[cfg(feature = "diagnostics")]
    let loop_began = std::time::Instant::now();
    #[cfg(feature = "diagnostics")]
    let (mut mirror_ns, mut copy_ns, mut unchanged) = (0u64, 0u64, 0u64);
    #[cfg(feature = "diagnostics")]
    let mut why = [0u64; 3];
    #[cfg(feature = "diagnostics")]
    // (The quick hasher: with SipHash its inserts were 6 % of the
    // recording threads' `bind` in diagnostics builds, run 283.)
    static LAST_KEYS: std::sync::Mutex<Option<crate::heap_spans::Map<u64, u64>>> =
        std::sync::Mutex::new(None);
    #[cfg(feature = "diagnostics")]
    let mut last_keys = LAST_KEYS.lock().unwrap_or_else(|e| e.into_inner());
    #[cfg(feature = "diagnostics")]
    let last_keys = last_keys.get_or_insert_with(Default::default);
    // Diagnostics per slot only with `VICTORY_HEAP_DIAG=1`.
    let diag = heap_diag();
    // `VICTORY_HEAP_WIDE`: the slots to make, made after this loop on
    // the kept threads and this one ([`make_heap_slots`]).
    let wide = heap_wide();
    let quick = heap_find_quick();
    let mut todo: Vec<(usize, u32, u64)> = Vec::new();
    // Every 64 views while the device lives (a graphics-kernel call:
    // `device_removed` asks at most once a millisecond with
    // `VICTORY_QUIET_SYSCALLS`).
    let mut check_device = |n: usize, index: u32| {
        if alive
            && n % 64 == 63
            && let Some(why) = crate::descriptor::host::device_removed()
        {
            alive = false;
            GONE.store(true, Ordering::Relaxed);
            let last: Vec<String> = slots[n.saturating_sub(63)..=n]
                .iter()
                .filter_map(|&i| {
                    crate::descriptor::view(heap.record(i)?).map(|v| format!("{i}: {v:?}"))
                })
                .map(|s| s.chars().take(200).collect())
                .collect();
            tracing::error!(
                why,
                slot = index,
                "the host device went while buffer views of the heap were made; one of: {last:#?}"
            );
            crate::host::log_removal_context();
        }
    };
    for (n, &index) in slots.iter().enumerate() {
        #[cfg(feature = "diagnostics")]
        if diag && let Some(handle) = heap.record(index) {
            // SAFETY: the handle is a descriptor slot in title memory.
            let [_, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
            let key = u64::from(generation) << 32 | u64::from(i);
            if last_keys.insert(handle, key) == Some(key) {
                unchanged += 1;
                if same && !(made_as[n] && (!swept(index) || ranges.contains(index))) {
                    let made = host.made_key(index);
                    let k = if made_as[n] {
                        0
                    } else if made == 0 || made == key {
                        1
                    } else {
                        2
                    };
                    why[k] += 1;
                }
            }
        }
        if same {
            match records[n] {
                Some(record)
                    if made_as[n]
                        && (!swept(index) || ranges.contains(index))
                        && seen.insert(index, record) == Some(record) =>
                {
                    passed_over += 1;
                    continue;
                }
                Some(record) => {
                    seen.insert(index, record);
                }
                None => {
                    seen.remove(index);
                }
            }
        }
        // `VICTORY_HEAP_FIND_QUICK`: the range is dropped or replaced once
        // the slot is made, and left alone if it is the same.
        if !quick {
            ranges.remove(index);
        }
        let Some(handle) = heap.record(index) else {
            if quick {
                ranges.remove(index);
            }
            continue;
        };
        if wide {
            todo.push((n, index, handle));
            continue;
        }
        let made = make_heap_slot(host, index, handle, diag);
        #[cfg(feature = "diagnostics")]
        {
            mirror_ns += made.mirror_ns;
            copy_ns += made.copy_ns;
        }
        if !made.viewed {
            if quick {
                ranges.remove(index);
            }
            continue;
        }
        check_device(n, index);
        // The copy the slot shows (`buffer_copy`), not the one the
        // view's range alone would find.
        let Some((shadow, address, len)) = made.copy else {
            if quick {
                ranges.remove(index);
            }
            continue;
        };
        #[cfg(feature = "diagnostics")]
        if diag && host.shows(index, &shadow.buffer) == Some(false) {
            HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
        }
        let key = std::sync::Arc::as_ptr(&shadow) as usize;
        if quick {
            ranges.set(index, key, shadow, address, address + len);
        } else {
            ranges.insert(index, key, shadow, address, address + len);
        }
    }
    #[cfg(feature = "diagnostics")]
    let made_began = std::time::Instant::now();
    #[cfg(feature = "diagnostics")]
    let mut kept_began = made_began;
    if !todo.is_empty() {
        let made = make_heap_slots(host, &todo, diag);
        #[cfg(feature = "diagnostics")]
        {
            kept_began = std::time::Instant::now();
            HEAP_PASS_STEPS[4].fetch_add(todo.len() as u64, Ordering::Relaxed);
        }
        // The ranges kept in the slots' order, as without the switch.
        for (&(n, index, _), made) in todo.iter().zip(made) {
            #[cfg(feature = "diagnostics")]
            {
                mirror_ns += made.mirror_ns;
                copy_ns += made.copy_ns;
            }
            if !made.viewed {
                if quick {
                    ranges.remove(index);
                }
                continue;
            }
            check_device(n, index);
            let Some((shadow, address, len)) = made.copy else {
                if quick {
                    ranges.remove(index);
                }
                continue;
            };
            #[cfg(feature = "diagnostics")]
            if diag && host.shows(index, &shadow.buffer) == Some(false) {
                HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
            }
            let key = std::sync::Arc::as_ptr(&shadow) as usize;
            if quick {
                ranges.set(index, key, shadow, address, address + len);
            } else {
                ranges.insert(index, key, shadow, address, address + len);
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        let us = |d: std::time::Duration| d.as_micros() as u64;
        let s = &HEAP_PASS_STEPS;
        s[0].fetch_add(us(loop_began - records_began), Ordering::Relaxed);
        s[1].fetch_add(us(made_began - loop_began), Ordering::Relaxed);
        s[2].fetch_add(us(kept_began - made_began), Ordering::Relaxed);
        s[3].fetch_add(us(kept_began.elapsed()), Ordering::Relaxed);
    }
    let views = ranges.len() as u32;
    #[cfg(feature = "diagnostics")]
    let spans_began = std::time::Instant::now();
    // Per host copy, the span its picked views cover.
    let spans = ranges.spans();
    drop(kept);
    #[cfg(feature = "diagnostics")]
    let refresh_began = std::time::Instant::now();
    let bytes: u64 = spans.values().map(|s| s.2 - s.1).sum();
    // Memory that is not write-watched is copied whole by every refresh.
    // It was once refreshed only every 120 frames (unmapped pages read
    // one by one cost 14 GB a frame in run 11, before they were
    // remembered): streamed geometry then drew from stale buffers, and
    // the garbage ended runs (the card stopped answering 14-90 frames
    // into the opening cutscene; with every frame it ran on). The pass
    // costs some 30 ms a frame this way.
    static WHOLE: std::sync::Mutex<Option<std::collections::HashMap<usize, u64>>> =
        std::sync::Mutex::new(None);
    let mut whole = WHOLE.lock().unwrap_or_else(|e| e.into_inner());
    let whole = whole.get_or_insert_with(Default::default);
    for (shadow, from, to) in spans.values() {
        if shadow.unwatched() {
            // By the copy's number: a copy made where one let go was
            // (`shadow::let_go_idle`) has never been refreshed.
            let key = shadow.id() as usize;
            // `VICTORY_UNWATCHED_FRAMES` sets the interval (1: every frame).
            static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
            let every = *EVERY.get_or_init(|| {
                std::env::var("VICTORY_UNWATCHED_FRAMES")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(1)
            });
            match whole.get(&key) {
                Some(&last) if frame < last + every => continue,
                _ => {
                    whole.insert(key, frame);
                }
            }
        }
        refresh(shadow, *from, to - from);
    }
    #[cfg(feature = "diagnostics")]
    {
        let us = |d: std::time::Duration| d.as_micros() as u64;
        let t = &HEAP_PASS_TIMES;
        t[0].fetch_add(us(spans_began - loop_began), Ordering::Relaxed);
        t[1].fetch_add(mirror_ns / 1000, Ordering::Relaxed);
        t[2].fetch_add(copy_ns / 1000, Ordering::Relaxed);
        t[3].fetch_add(us(refresh_began - spans_began), Ordering::Relaxed);
        t[4].fetch_add(us(refresh_began.elapsed()), Ordering::Relaxed);
        t[5].fetch_add(slots.len() as u64, Ordering::Relaxed);
        t[6].fetch_add(unchanged, Ordering::Relaxed);
        t[7].store(spans.len() as u64, Ordering::Relaxed);
        t[8].store(u64::from(views), Ordering::Relaxed);
        t[9].fetch_add(passed_over, Ordering::Relaxed);
        for (k, w) in why.into_iter().enumerate() {
            t[10 + k].fetch_add(w, Ordering::Relaxed);
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = passed_over;
    HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
    HEAP_BUFFER_MICROS.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    {
        let k = if phase == 0 { 0 } else { 2 };
        HEAP_SWEEPS[k].fetch_add(1, Ordering::Relaxed);
        HEAP_SWEEPS[k + 1].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        if phase == 0 {
            HEAP_SWEEPS[4].store(frame % 16, Ordering::Relaxed);
        }
    }
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    // The first pass and every growth of the set by half.
    let seen = LOGGED.load(Ordering::Relaxed);
    if u64::from(views) > seen + seen / 2 {
        LOGGED.store(u64::from(views), Ordering::Relaxed);
        tracing::info!(
            slots = slots.len(),
            views,
            copies = spans.len(),
            mb = bytes >> 20,
            ms = started.elapsed().as_millis(),
            "buffer views of the heap made ready for shaders that pick them by index"
        );
    }
}

/// Whether the pass over the heap's buffer views makes the slots it finds
/// to make on the kept threads too (`VICTORY_HEAP_WIDE`, on by default
/// since base30l after runs 300/306/317; `=0`: one by one, as before). The pass runs once a frame
/// inside the first `bind` that needs it, on that recording thread: in
/// run 289 its loop was 34.5 ms of one thread's frame (13.4 in `mirror`),
/// the heaviest of the recording jobs. Which slots to make, and the ranges
/// kept for them, stay on the binding thread, in the slots' order; only
/// the making (`mirror` under each slot's lock, and the host copy the
/// slot shows) is spread ([`make_heap_slots`]).
fn heap_wide() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_WIDE").is_none_or(|v| v != "0"))
}

/// Whether the pass over the heap's buffer views leaves a slot's kept
/// range alone while it makes the slot, and then drops it, replaces it, or
/// leaves it if it is the same copy and range (`VICTORY_HEAP_FIND_QUICK`,
/// toggled!, live, off: dropped while the slots to make are found, put
/// back once made; read once a pass, and either way leaves the same ranges
/// kept, so a flip between passes changes nothing kept). The pass-shape
/// bench (heap_spans): the drop and the put 2.1 + 1.2 ms a pass with warm
/// maps for ~7,400 slots made again, `set` 0.1 where the range is the same.
/// The same ranges are kept either way; with span tallies
/// (`VICTORY_HEAP_SPANS`) each drop and put is four ordered-map steps, and
/// most slots made again show what they showed (run 317: finding the slots
/// 10.4 ms, keeping their ranges 2.2 ms of the pass).
pub(crate) fn heap_find_quick() -> bool {
    crate::toggled!("VICTORY_HEAP_FIND_QUICK")
}

/// Whether the pass over the heap's buffer views does its per-slot
/// diagnostics (`VICTORY_HEAP_DIAG=1`; off by default, so that the
/// diagnostics builds the runs measure do on this path what a release
/// build does): the records seen unchanged and why, the time in `mirror`
/// and `buffer_copy` and by view kind, and the views whose slot shows
/// another copy. The map of records seen alone was about 6 ms a frame of
/// the pass's thread in run 283's profile. The pass's own times (the
/// loop, the spans, the refreshes) are measured either way.
fn heap_diag() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_DIAG").is_some_and(|v| v == "1"))
    }
    #[cfg(not(feature = "diagnostics"))]
    false
}

/// A slot the pass over buffer views made ([`make_heap_slot`]): whether
/// it holds a view of ours, the host copy and range it shows, and the
/// nanoseconds in `mirror` and `buffer_copy` (with [`heap_diag`]).
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) struct HeapSlot {
    pub(crate) viewed: bool,
    copy: Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)>,
    mirror_ns: u64,
    copy_ns: u64,
}

/// Makes slot `index` (title handle `handle`) of `host` as a draw would,
/// and finds the host copy its view shows.
#[cfg_attr(not(feature = "diagnostics"), allow(unused_variables, unused_mut))]
fn make_heap_slot(
    host: &crate::descriptor::host::HostHeap,
    index: u32,
    handle: u64,
    diag: bool,
) -> HeapSlot {
    #[cfg(feature = "diagnostics")]
    let key_before = if diag { host.made_key(index) } else { 0 };
    #[cfg(feature = "diagnostics")]
    let began = diag.then(std::time::Instant::now);
    let mirrored = host.mirror(index, handle, true);
    let mut made = HeapSlot {
        viewed: mirrored.is_some(),
        copy: None,
        mirror_ns: 0,
        copy_ns: 0,
    };
    #[cfg(feature = "diagnostics")]
    if let Some(began) = began {
        use crate::descriptor::View;
        let ns = began.elapsed().as_nanos() as u64;
        made.mirror_ns = ns;
        let kind = match &mirrored {
            Some(View::Constant(..)) => 0,
            Some(View::Shader(r, _)) => {
                if crate::resource::buffer_bytes(*r as crate::object::This).is_some() {
                    1
                } else {
                    2
                }
            }
            Some(View::Unordered(..)) => 3,
            Some(View::Placed(..)) => 4,
            _ => 5,
        };
        let k = &HEAP_MIRROR_KINDS[kind];
        k[0].fetch_add(1, Ordering::Relaxed);
        if host.made_key(index) != key_before {
            k[1].fetch_add(1, Ordering::Relaxed);
        }
        k[2].fetch_add(ns, Ordering::Relaxed);
    }
    let Some(view) = mirrored else {
        return made;
    };
    #[cfg(feature = "diagnostics")]
    let began = diag.then(std::time::Instant::now);
    made.copy = crate::descriptor::host::buffer_copy(&view);
    #[cfg(feature = "diagnostics")]
    if let Some(began) = began {
        made.copy_ns = began.elapsed().as_nanos() as u64;
    }
    made
}

/// Slots made per piece of work by [`make_heap_slots`].
const HEAP_SLOTS_A_JOB: usize = 256;

/// [`make_heap_slot`] for each of `todo` (position in the pass, slot,
/// handle), on the kept threads and this one; the results in `todo`'s
/// order. Each slot is made under its own lock, as draws on other threads
/// make slots at the same moment.
pub(crate) fn make_heap_slots(
    host: &crate::descriptor::host::HostHeap,
    todo: &[(usize, u32, u64)],
    diag: bool,
) -> Vec<HeapSlot> {
    if todo.len() <= HEAP_SLOTS_A_JOB {
        return todo
            .iter()
            .map(|&(_, index, handle)| make_heap_slot(host, index, handle, diag))
            .collect();
    }
    type Out = std::sync::Mutex<Vec<HeapSlot>>;
    let pieces: Vec<Vec<(u32, u64)>> = todo
        .chunks(HEAP_SLOTS_A_JOB)
        .map(|c| c.iter().map(|&(_, i, h)| (i, h)).collect())
        .collect();
    let out: std::sync::Arc<Vec<Out>> =
        std::sync::Arc::new((0..pieces.len()).map(|_| Out::default()).collect());
    let at = std::ptr::from_ref(host) as usize;
    let jobs: Vec<Box<dyn FnOnce() + Send>> = pieces
        .into_iter()
        .enumerate()
        .map(|(k, piece)| {
            let out = out.clone();
            Box::new(move || {
                // SAFETY: the heap outlives the jobs: `wide_run_own`
                // returns only when every one of them is done, and the
                // caller holds the heap until then.
                let host = unsafe { &*(at as *const crate::descriptor::host::HostHeap) };
                let made: Vec<HeapSlot> = piece
                    .into_iter()
                    .map(|(index, handle)| make_heap_slot(host, index, handle, diag))
                    .collect();
                *out[k].lock().unwrap_or_else(|e| e.into_inner()) = made;
            }) as Box<dyn FnOnce() + Send>
        })
        .collect();
    // The caller runs only these jobs while it waits: it holds the pass's
    // lock, which no job takes, and takes no other caller's work.
    crate::shadow::wide_run_own(jobs);
    out.iter()
        .flat_map(|o| std::mem::take(&mut *o.lock().unwrap_or_else(|e| e.into_inner())))
        .collect()
}

/// Passes over the view heap's buffer views for shaders that pick them by
/// index ([`State::heap_buffers`]), and the microseconds they took.
pub(crate) static HEAP_BUFFER_PASSES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_BUFFER_MICROS: AtomicU64 = AtomicU64::new(0);
/// Where the pass over textures picked by index records its uploads: into
/// a list of the title's, or into lists of the thread that runs it ahead.
pub(crate) enum Into<'a> {
    List(&'a HostList),
    Ahead(&'a mut crate::heap_worker::Batch),
}

/// Of [`HEAP_BUFFER_MICROS`], the microseconds of the pass over textures
/// picked by index that runs inside it (`heap_textures`), and the buffer
/// slots the pass over buffer views looked at; since the last frame line.
pub(crate) static HEAP_PASS_PARTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Of the passes over the heap's buffer views: those of the first phase in
/// 16 (without [`spread_sweep`], the ones that look at every slot) and
/// their microseconds, the others and theirs, and the frame mod 16 of the
/// last of the first (diagnostics: a frame 90-150 ms longer every 16th,
/// at frame % 16 == 8, in runs 207 and 215).
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_SWEEPS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// The parts of the passes over the heap's buffer views (diagnostics),
/// since the last frame line: microseconds in the loop over the slots, of
/// it in `mirror` and in `buffer_copy`; in building the spans; in the
/// refreshes; then slots looked at, of them those whose record (resource
/// and generation) was the one the slot had at its last look, and the
/// spans and kept ranges of the last pass; then slots passed over as
/// unchanged ([`same_records`]), and of the slots holding the record of
/// their last look that were not: those of the sweep without a range,
/// those whose host slot is not made (or whose view's resource went),
/// those whose host slot is made from another record.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_PASS_TIMES: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];

/// The parts of the passes over the heap's buffer views on the binding
/// thread (diagnostics), since the last frame line, in microseconds:
/// reading the slots' records and `made_as`; the loop that finds the slots
/// to make; with [`heap_wide`] the making on the kept threads, then
/// keeping the ranges; and the slots made that way.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_PASS_STEPS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Of the slots the pass over buffer views looked at in full, by the kind
/// of their view (constant buffer, shader view of a buffer, of a texture,
/// unordered, placed, none): looked at, made (their key changed), and
/// nanoseconds in `mirror` (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_MIRROR_KINDS: [[AtomicU64; 3]; 6] =
    [const { [const { AtomicU64::new(0) }; 3] }; 6];

/// Whether the pass over the heap's buffer views passes over a written
/// slot whose record (tag, view and generation) is the one it found there
/// at its last look, and whose host slot is still made as that record says
/// (on by default since base30, after runs 243-248: the loop over the
/// slots 37-51 ms a frame against 53-80, end frame alike;
/// `VICTORY_HEAP_SAME=0` as before). `mirror` would do nothing for
/// it and `buffer_copy` find the copy it found then, so the slot keeps its
/// range. In run 238 the loop over the slots was 53-80 ms of the pass's
/// 60-90 (`mirror` 24-38, `buffer_copy` 14-23), and some 55% of the
/// 17,000-25,000 slots it looked at a frame held the record they held at
/// their last look (the title writes its records again unchanged). The
/// slots of the sweep (every 16 passes each) are looked at in full as
/// before: a view of a released resource, or one whose memory has a host
/// copy only now, is found there, as for slots not written at all.
///
/// Of the sweep's slots too (run 245: 4,700-7,500 a frame of the slots
/// holding their record were the sweep's, about a third of the loop), each
/// one that holds the record of its last look, is made from it, whose
/// view's resource is alive (`made_as`) and that has a range: what the
/// sweep looks for is a view whose resource went (`made_as` says no) or a
/// slot that had no copy (it has no range). Its copy stays: a slot's copy
/// is never let go while the slot holds it, and the host slot shows the
/// copy it was made on, which the kept range is; `buffer_copy` asked again
/// might name another one.
fn same_records() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SAME").is_none_or(|v| v != "0"))
}

/// Whether the pass over the heap's buffer views looks at every slot a
/// sixteenth at a time, one sixteenth a pass (on by default since base30,
/// after run 231: clean, long frames smoother; `VICTORY_HEAP_SPREAD=0` as
/// before), and not at all of them every 16th pass: some 120,000 to
/// 150,000 slots, each mirrored and its host copy found, in one frame.
pub(crate) fn spread_sweep() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SPREAD").is_none_or(|v| v != "0"))
}
/// Textures brought up to date for shaders that pick them by index
/// ([`State::heap_textures`]), the bytes of their memory, and the slots
/// still waiting.
pub(crate) static HEAP_TEXTURES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURE_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_WAITING: AtomicU64 = AtomicU64::new(0);
/// Passes that made no texture because the card had no room
/// (`crate::resource::room`), for the memory line.
pub(crate) static HEAP_TEXTURES_FULL: AtomicU64 = AtomicU64::new(0);

/// Frames after a whole upload of a texture picked by index at which its
/// memory is looked at again, each counted from the look before.
const RECHECK_FRAMES: [u64; 5] = [4, 12, 40, 120, 400];

/// Looks at uploaded textures picked by index that found the memory as it
/// was, and that found it changed (uploaded again), since the start.
pub(crate) static HEAP_TEXTURES_RECHECKED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Uploads of textures already on the card made while it had no room for
/// new ones, since the start.
pub(crate) static HEAP_TEXTURES_REUPLOADED_FULL: AtomicU64 = AtomicU64::new(0);

/// Whether a pass over the textures picked by index on a full card holds
/// back the slots that need a new host copy (`VICTORY_FULL_CARD_PASS=0`:
/// no, as before: they stay due, each pass looks at the same ones again
/// and stops at the 257th). Held back, such a slot is looked at again
/// after about four seconds or as soon as the card has room, and the pass
/// goes on to the slots behind it: the ones whose host copy exists and
/// only wants bringing up to date, and the ones whose memory went (letting
/// their host copies go is what makes room). What is uploaded while the
/// card has room is the same either way.
fn full_card_pass() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FULL_CARD_PASS").is_none_or(|v| v != "0"))
}

/// Whether a texture that has its host copy is still brought up to date
/// while the card has no room for new ones (`VICTORY_REUPLOAD_WHEN_FULL=0`:
/// no).
fn reupload_when_full() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REUPLOAD_WHEN_FULL").is_none_or(|v| v != "0"))
}

/// Whether textures picked by index are looked at again after their upload
/// (`VICTORY_HEAP_RECHECK=0`: no).
fn heap_recheck() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_RECHECK").is_none_or(|v| v != "0"))
}

/// `VICTORY_HEAP_RECHECK_KEEP=1` (off by default; see [`keep_looking`]): textures picked by index
/// are looked at for changes for as long as their slot holds them, by a
/// wider fingerprint ([`crate::texture::fingerprint_wide`]).
///
/// The state-B picture (the cell's poster black with white patches, black
/// speckle on the shirt; `picture-stateB.md`): run 308's end frame had 125
/// textures that its prop and character draws sample whose title memory
/// had changed since it was last detiled, 400-800 frames before. The
/// title fills a placed texture's memory, or streams another into its
/// place, long after it wrote the view, with nothing to tell of it; the
/// pass looked again only 4, 12, 40, 120 and 400 frames after an upload,
/// by 16 KiB at the memory's start, middle and end (63 of the 125 changed
/// elsewhere), and a texture uploaded without all its memory there only
/// for more of it being mapped (its content never).
/// - A texture uploaded whole: after those looks, looked at again every
///   [`KEEP_FRAMES`] frames.
/// - One uploaded in part: when no more of it is mapped than at its
///   upload, its mapped part is compared with what it was then (at most
///   [`KEEP_PER_PASS`] such compares a pass; the rest as before).
/// - Both by the wide fingerprint.
/// Off by default again (`VICTORY_HEAP_RECHECK_KEEP=1` on): run 312
/// (stale sampled textures 125 -> 55, no device loss) and ref7 331 also
/// showed 330-775 copies a frame meeting unmapped pages, from the compares
/// of partly uploaded textures, and ~200 ms hitches: 100.0 ms a frame by
/// wall against 89.0 without it (317). On again once those compares read
/// only the mapped pages.
pub(crate) fn keep_looking() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_RECHECK_KEEP").is_some_and(|v| v == "1"))
}

/// [`keep_looking`]: frames between looks once the first ones are done.
const KEEP_FRAMES: u64 = 240;
/// [`keep_looking`]: compares of a partly uploaded texture's memory a pass.
const KEEP_PER_PASS: u32 = 24;

/// [`keep_looking`]'s counts since the last line: looks after the first
/// ones, of them finding a change; compares of partly uploaded textures,
/// of them finding a change.
static KEEP: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`keep_looking`]'s line, per frame.
pub(crate) fn keep_line(frames: f64) {
    if !keep_looking() {
        return;
    }
    let [late, late_changed, partly, partly_changed] = KEEP
        .each_ref()
        .map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    tracing::info!(
        "textures picked by index looked at for as long as their slot holds them (VICTORY_HEAP_RECHECK_KEEP), per frame: {late:.1} late looks ({late_changed:.2} \
         found changed and uploaded again); {partly:.1} compares of partly uploaded ones ({partly_changed:.2} changed)"
    );
}

/// The fingerprint the pass keeps of a texture's memory.
fn heap_print(at: u64, len: u64) -> u64 {
    if keep_looking() {
        crate::texture::fingerprint_wide(at, len)
    } else {
        crate::texture::fingerprint(at, len)
    }
}
/// Times a placed texture's slot was passed over because its memory is not
/// mapped.
pub(crate) static HEAP_TEXTURES_AWAY: AtomicU64 = AtomicU64::new(0);
/// Slots the pass found up to date already: their texture is uploaded by
/// the draws that read it through a table (it has a staging buffer).
pub(crate) static HEAP_TEXTURES_TABLED: AtomicU64 = AtomicU64::new(0);
/// The queue of textures picked by index at the last pass
/// (`TextureQueue::census`): slots in it, due, waiting for their memory,
/// uploaded in part, and the frames the oldest due one has waited.
pub(crate) static HEAP_TEXTURES_QUEUE: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Since the start: looks at a slot uploaded in part that found no more of
/// its memory mapped; uploads of textures not all mapped; and of those,
/// the ones whose first page was not there (asked by the first page alone,
/// as before, they counted as not there at all).
pub(crate) static HEAP_TEXTURES_PARTLY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// Marks the last traced draw as not run on the host.
#[cfg(feature = "diagnostics")]
fn dropped(pipeline: usize) {
    crate::pipeline::note_drop(pipeline as This);
    if let Some(last) = FRAME.lock().unwrap_or_else(|e| e.into_inner()).last_mut() {
        last.push_str(" DROPPED");
    }
}

/// Dispatches run on the host so far.
static DISPATCHED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn dispatched() -> u64 {
    DISPATCHED.load(Ordering::Relaxed)
}

/// The host address of a root view: its buffer's host copy, or for a
/// constant buffer not 256-byte aligned there (the console needs 16) a
/// copy in upload memory.
/// shortcut: a root view has no size; constant buffers are taken as 64 KiB
/// (cut at their buffer's end), other views as all that is left of their
/// buffer. (They were taken as 1 MiB: 1,452 of the 2,021 mesh vertex
/// streams of a cutscene frame reach further, and what lay past the first
/// megabyte was never brought up to date - meshes without bodies, exploded
/// triangles. `VICTORY_ROOT_VIEW_MB` sets a limit again.)
fn root_view(list: &HostList, address: u64, srv: bool) -> Option<u64> {
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let limit = *LIMIT.get_or_init(|| {
        std::env::var("VICTORY_ROOT_VIEW_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(u64::MAX, |mb| mb << 20)
    });
    let shadow = crate::shadow::find(address, 1)?;
    let len = shadow.left(address).min(if srv { limit } else { 1 << 16 });
    let gpu = shadow.gpu(address);
    if srv || gpu % 256 == 0 {
        shadow.refresh(list, address, len);
        return Some(gpu);
    }
    crate::port_cbv::root_filled();
    list.fill_scratch(address as *const u8, len)
}

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

fn set(roots: &mut Vec<Root>, slot: u32, root: Root) {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    roots[slot] = root;
}

impl State {
    pub(crate) fn reset(&mut self, pipeline: This) {
        *self = State::default();
        self.pipeline = pipeline as usize;
    }

    /// The title's topology; console-only ones become host lists (see
    /// [`crate::primitive`]).
    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) {
        self.topology = topology;
        self.topology_set = true;
        let host = match topology {
            RECTANGLES => 4,
            TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => {
                once!(topology, "console topology drawn as a triangle list");
                4
            }
            t => t,
        };
        // SAFETY: an open list.
        unsafe {
            list.list
                .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(host as i32))
        };
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        self.pipeline = pipeline as usize;
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        self.heaps = [0; 2];
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                // C2 (cpath/C2-RECORD-INDEX.md §1a): every distinct heap the
                // title binds, said once.
                {
                    static BOUND: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
                    let mut bound = BOUND.lock().unwrap_or_else(|e| e.into_inner());
                    if !bound.contains(&(h as usize)) {
                        bound.push(h as usize);
                        tracing::info!(
                            samplers,
                            distinct = bound.len(),
                            heap = format_args!("{:#x}", h as usize),
                            "the title binds a descriptor heap for the first time"
                        );
                    }
                }
                self.heaps[usize::from(samplers)] = h as usize;
            }
        }
    }

    fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        set(self.roots(compute), slot, Root::Table(handle));
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64) {
        set(self.roots(compute), slot, Root::View(address));
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let roots = self.roots(compute);
        let s = slot as usize;
        if !matches!(roots.get(s), Some(Root::Constants(_))) {
            set(roots, slot, Root::Constants(Vec::new()));
        }
        if let Root::Constants(c) = &mut roots[s] {
            let end = offset as usize + values.len();
            if c.len() < end {
                c.resize(end, 0);
            }
            c[offset as usize..end].copy_from_slice(values);
        }
    }

    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        for (i, v) in views.iter().enumerate() {
            if let Some(slot) = self.vertex.get_mut(start as usize + i) {
                *slot = *v;
            }
        }
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        for slot in self
            .vertex
            .iter_mut()
            .skip(start as usize)
            .take(count as usize)
        {
            *slot = VertexView::default();
        }
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        self.index = view.copied().unwrap_or_default();
    }

    /// Render targets and depth, set on the host list at once.
    pub(crate) fn set_targets(&mut self, list: &HostList, handles: &[u64], depth: u64) {
        let Some(host) = crate::host::host() else {
            return;
        };
        self.target_handles.clear();
        self.target_handles.extend_from_slice(handles);
        self.depth_handle = depth;
        self.targets_set = true;
        self.targets.clear();
        // The formats of the host views, for the draws' pipelines.
        let mut formats = [0; 9];
        let mut rtvs = Vec::new();
        for &h in handles {
            let Some(record) = crate::descriptor::rtv_record(h) else {
                once!(
                    handle = format_args!("{h:#x}"),
                    "render target without a recorded view"
                );
                continue;
            };
            let Some(texture) = crate::resource::host_resource(record.resource) else {
                // A typed null view (or a target without a host copy) still
                // takes its slot: left out, the next live target would move
                // into it and the pixel shader's outputs reach the wrong
                // targets.
                // shortcut: a view without a description or a format has no
                // null view to stand for it and is left out, as before.
                let null = record
                    .desc()
                    .filter(|d| d.Format.0 != 0 && d.ViewDimension.0 != 0);
                if let Some(desc) = null {
                    if rtvs.len() < 8 {
                        formats[rtvs.len()] = desc.Format.0 as u32;
                    }
                    rtvs.push(host.rtv(None, Some(&desc)));
                }
                continue;
            };
            self.targets.push(record.resource as usize);
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            let desc = record.desc();
            if rtvs.len() < 8 {
                formats[rtvs.len()] = bound_format(texture, desc.as_ref().map(|d| d.Format));
            }
            rtvs.push(host.rtv(Some(texture), desc.as_ref()));
        }
        self.depth = 0;
        self.depth_state = DEPTH_WRITE;
        let dsv = crate::descriptor::dsv_record(depth).and_then(|record| {
            let texture = crate::resource::host_resource(record.resource)?;
            self.depth = record.resource as usize;
            let desc = record.depth_desc();
            self.depth_state = depth_state(texture, desc.as_ref());
            formats[8] = bound_format(texture, desc.as_ref().map(|d| d.Format));
            if crate::resource::depth_and_unordered(record.resource) {
                crate::resource::DEPTH_UNORDERED[1].fetch_add(1, Ordering::Relaxed);
            }
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            Some(host.dsv(texture, desc.as_ref()))
        });
        self.target_formats = formats;
        // SAFETY: an open list; the views were just made.
        unsafe {
            list.list.OMSetRenderTargets(
                rtvs.len() as u32,
                (!rtvs.is_empty()).then_some(rtvs.as_ptr()),
                false,
                dsv.as_ref().map(std::ptr::from_ref),
            )
        };
    }

    /// Viewports, scissors, the blend factor and the stencil reference: set
    /// on the host list at once, and kept for [`State::replay`].
    pub(crate) fn set_viewports(&mut self, list: &HostList, viewports: &[D3D12_VIEWPORT]) {
        self.viewports.clear();
        self.viewports.extend_from_slice(viewports);
        crate::draw::viewports(list, viewports);
    }

    pub(crate) fn set_scissors(&mut self, list: &HostList, rects: &[RECT]) {
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
        if scissor_test() {
            // The experiment: every rectangle the title sets is widened to
            // the largest target there is, so nothing is cut by one. What
            // the listing shows (`op_text`) stays the title's own.
            let full = RECT {
                left: 0,
                top: 0,
                right: 16384,
                bottom: 16384,
            };
            crate::draw::scissors(list, &vec![full; rects.len()]);
            return;
        }
        crate::draw::scissors(list, rects);
    }

    pub(crate) fn set_blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) {
        self.blend = factor.copied();
        crate::draw::blend_factor(list, factor);
    }

    pub(crate) fn set_stencil_ref(&mut self, list: &HostList, reference: u32) {
        self.stencil = Some(reference);
        crate::draw::stencil_ref(list, reference);
    }

    pub(crate) fn set_depth_bounds(&mut self, list: &HostList, min: f32, max: f32) {
        self.depth_bounds = Some([min, max]);
        crate::draw::depth_bounds(list, min, max);
    }

    /// `list` is a new host list that continues the title's list (it was
    /// cut at a wait for a memory value, `crate::list::cut`): a new host
    /// list has nothing set, so what the title set so far is set again.
    /// The pipeline, the root signatures and the heaps are set by the next
    /// draw or dispatch (`bind`, which is told here that the host list has
    /// none); root arguments, vertex and index buffers are set by every
    /// draw anyway. The dynamic descriptor slots and the tables made in
    /// them stay: the parts before the cut have not run yet, and they are
    /// given back when the title's list is reset.
    /// shortcut: the render target views are made again from the handles'
    /// descriptors as they are now, not as they were when the title set
    /// the targets (a descriptor rewritten in between names another view).
    pub(crate) fn replay(&mut self, list: &HostList) {
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        if self.topology_set {
            self.set_topology(list, self.topology);
        }
        if self.targets_set {
            let handles = std::mem::take(&mut self.target_handles);
            self.set_targets(list, &handles, self.depth_handle);
        }
        if !self.viewports.is_empty() {
            crate::draw::viewports(list, &self.viewports);
        }
        if !self.scissors.is_empty() {
            let rects = std::mem::take(&mut self.scissors);
            self.set_scissors(list, &rects);
        }
        if let Some(factor) = self.blend {
            crate::draw::blend_factor(list, Some(&factor));
        }
        if let Some(reference) = self.stencil {
            crate::draw::stencil_ref(list, reference);
        }
        if let Some([min, max]) = self.depth_bounds {
            crate::draw::depth_bounds(list, min, max);
        }
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value.
    fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some(heap) => (handle - heap.start) as u32,
                None => {
                    once!(
                        handle = format_args!("{handle:#x}"),
                        "descriptor table outside the bound heaps"
                    );
                    0
                }
            },
            (Some(Root::Constants(c)), RootType::Constants) => {
                c.get(dword as usize).copied().unwrap_or(0)
            }
            // The host's own ([`Self::host_word`]): no root argument.
            (_, RootType::Other(_)) => 0,
            _ => {
                once!(
                    slot,
                    ?root,
                    "a shader reads a root argument the title did not set"
                );
                0
            }
        }
    }

    /// A user-data dword the host computes for a translated shader
    /// (`victory_shader::emit::USER_MEMORY_BASE`, `USER_VIEW_ADDRESS`).
    fn host_word(
        &self,
        compute: bool,
        kind: u32,
        slot: u8,
        dword: u32,
        memory: Option<&crate::memory::Ready>,
    ) -> u32 {
        use victory_shader::emit::{USER_MEMORY_BASE, USER_VIEW_ADDRESS, USER_VIEW_BIAS};
        if kind == USER_MEMORY_BASE {
            return memory.map_or(0, |m| m.base);
        }
        if kind == USER_VIEW_BIAS {
            // The view begins on 16 bytes of the copy the address finds
            // (`root_uav`, `root_srv_table`).
            // shortcut: found again here, not taken from the list's slot.
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) => crate::shadow::find(address, 1).map_or(0, |s| {
                    // SAFETY: a live buffer.
                    let base = s.buffer_va();
                    ((s.gpu(address) - base) & 15) as u32
                }),
                _ => 0,
            };
        }
        if kind != USER_VIEW_ADDRESS && kind != USER_VIEW_ADDRESS + 1 {
            once!(kind, "a shader reads a host value this build does not know");
            return 0;
        }
        // The title address of the buffer view at that dword of the table.
        let address = match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4)
                .and_then(|view| crate::descriptor::host::buffer_range(&view))
                .map_or(0, |range| range.0),
            _ => 0,
        };
        if address == 0 {
            once!(
                slot,
                dword,
                "a shader takes the address of a buffer view that is not there: it reads 0"
            );
        }
        if kind == USER_VIEW_ADDRESS {
            address as u32
        } else {
            (address >> 32) as u32
        }
    }

    /// For a shader that reads title memory by address
    /// ([`crate::memory`]): its directory, fault notes and view slots,
    /// with the pages of the root views the list has set made ready.
    fn memory_ready(
        &self,
        list: &HostList,
        compute: bool,
        writes: bool,
    ) -> Option<crate::memory::Ready> {
        budget!(MemoryReady);
        let heap = match self.heaps[0] {
            0 => None,
            h => crate::descriptor::heap(h as This).host(),
        }?;
        let (mut addresses, mut constants) = (Vec::new(), Vec::new());
        for root in self.roots_ref(compute) {
            match root {
                Root::View(address) => addresses.push(*address),
                Root::Constants(values) => constants.extend_from_slice(values),
                _ => {}
            }
        }
        crate::memory::ready(list, heap, &addresses, &constants, writes)
    }

    /// The bound heap holding `handle`.
    fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.index(handle).is_some())
    }

    /// Brings the host list up to date for a draw; false if the draw cannot
    /// run on the host.
    fn prepare(&mut self, list: &HostList, indexed: bool) -> bool {
        self.prepare_for(list, indexed, false)
    }

    /// As [`State::prepare`], for draws (`mesh` false) or mesh dispatches.
    fn prepare_for(&mut self, list: &HostList, indexed: bool, mesh: bool) -> bool {
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            return false;
        }
        let Some(p) =
            crate::pipeline::host_pipeline_for(self.pipeline as This, &self.target_formats)
        else {
            return false;
        };
        if p.compute || p.mesh != mesh {
            once!(
                mesh,
                "a draw or mesh dispatch with another kind of pipeline"
            );
            return false;
        }
        if p.rects && self.topology != RECTANGLES {
            // Its geometry stage would turn each triangle into a rectangle.
            once!("a rectangle pipeline drawn with another topology");
        }
        if !self.bind(list, p, false) {
            return false;
        }
        let l = &list.list;
        // Vertex buffers the input layout reads.
        let mut views = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
        let mut count = 0;
        for (slot, (view, &v)) in views.iter_mut().zip(&self.vertex).enumerate() {
            if p.slots & 1 << slot == 0 {
                continue;
            }
            count = slot + 1;
            if v.address == 0 || v.size == 0 {
                continue;
            }
            let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                continue;
            };
            shadow.refresh(list, v.address, u64::from(v.size));
            *view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size,
                StrideInBytes: v.stride,
            };
            crate::arg_repeats::note(
                std::ptr::from_ref(list) as usize,
                crate::arg_repeats::Class::Vertex,
                false,
                slot as u32,
                crate::arg_repeats::mix(&[
                    view.BufferLocation,
                    u64::from(v.size) << 32 | u64::from(v.stride),
                ]),
            );
        }
        // SAFETY: an open list; the views name live host buffers.
        unsafe {
            if count > 0 {
                l.IASetVertexBuffers(0, Some(&views[..count]));
            }
        }
        if indexed {
            let v = self.index;
            let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                return false;
            };
            shadow.refresh(list, v.address, u64::from(v.size));
            let view = D3D12_INDEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size,
                Format: DXGI_FORMAT(v.format as i32),
            };
            crate::arg_repeats::note(
                std::ptr::from_ref(list) as usize,
                crate::arg_repeats::Class::Index,
                false,
                0,
                crate::arg_repeats::mix(&[
                    view.BufferLocation,
                    u64::from(v.size) << 32 | u64::from(v.format),
                ]),
            );
            // SAFETY: an open list; the view names a live host buffer.
            unsafe { l.IASetIndexBuffer(Some(&view)) };
        }
        const RENDER_TARGET: u32 = 0x4;
        for &t in &self.targets {
            crate::list::ensure_state(list, t as This, RENDER_TARGET);
            if t != 0 && crate::resource::cast_on() {
                cast_draw_use(t as usize, true);
            }
        }
        if self.depth != 0 {
            // A depth texture shaders also write: what they wrote, first.
            list.twin_use(self.depth as This, false, true);
            // A view that writes neither plane keeps the texture readable:
            // the depth read state, together with the shader read states
            // if this draw's shaders read the same texture (the write state
            // put it out of the state those views need, and a move to it
            // and back for every such draw).
            let state = if self.depth_state == DEPTH_READ {
                let (tested, read) = TESTED_DEPTH.get();
                if read && tested == self.depth {
                    DEPTH_READ | SHADER_RESOURCE
                } else {
                    DEPTH_READ
                }
            } else {
                DEPTH_WRITE
            };
            crate::list::ensure_state(list, self.depth as This, state);
        }
        true
    }

    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    /// False if the draw or dispatch must not run: a root SRV it reads
    /// could not be given a view.
    pub(crate) fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        // What the dynamic slots made from here on view is this list's to
        // keep (`descriptor::host::keep_by_list`).
        let _keeping = crate::descriptor::host::keep_by_list::keeping(list);
        budget!(Bind);
        let l = &list.list;
        // Textures picked by index, before anything asks for them.
        self.early_textures(list, p, compute);
        if crate::host::walls_trace() {
            self.walls_census(p, compute);
        }
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them.
        if self.host_heaps != self.heaps {
            let heaps: Vec<Option<ID3D12DescriptorHeap>> = self
                .heaps
                .iter()
                .filter(|&&h| h != 0)
                .filter_map(|&h| crate::descriptor::heap(h as This).host())
                .map(|h| Some(h.heap.clone()))
                .collect();
            heaps.iter().flatten().for_each(|h| list.keep(h));
            // `VICTORY_RECORD_TEXTURES`: a view heap's run of texture
            // entries, made once, with or without 2a's record shaders
            // (run 834: without them `heap_records` never ran, and no heap
            // had its run).
            if crate::record_textures::on() {
                for &h in self.heaps.iter().filter(|&&h| h != 0) {
                    let heap = crate::descriptor::heap(h as This);
                    if !heap.samplers()
                        && let Some(host) = heap.host()
                    {
                        crate::record_textures::ready(host);
                    }
                }
            }
            // SAFETY: an open list and shader-visible heaps.
            unsafe { l.SetDescriptorHeaps(&heaps) };
            self.host_heaps = self.heaps;
            self.host_roots = [0; 2];
        }
        // The depth target a draw only tests, for the views of it that the
        // draw's shaders read (`readable`).
        let tested = if !compute && self.depth_state == DEPTH_READ {
            self.depth
        } else {
            0
        };
        TESTED_DEPTH.set((tested, false));
        if crate::resource::cast_on() {
            CAST_DRAW.with_borrow_mut(|(read, written, counted)| {
                read.clear();
                written.clear();
                *counted = false;
            });
        }
        let root = p.root.as_raw() as usize;
        if self.host_roots[usize::from(compute)] != root {
            // SAFETY: an open list and a live root signature.
            unsafe {
                if compute {
                    l.SetComputeRootSignature(&p.root);
                } else {
                    l.SetGraphicsRootSignature(&p.root);
                }
            }
            crate::arg_repeats::roots_changed(std::ptr::from_ref(list) as usize, compute);
            self.host_roots[usize::from(compute)] = root;
        }
        // By host object: a title pipeline released and another made at its
        // address is another host pipeline (the list keeps the old one).
        if self.host_pipeline != p.pso.as_raw() as usize {
            // SAFETY: an open list and a live pipeline.
            unsafe { l.SetPipelineState(&p.pso) };
            self.host_pipeline = p.pso.as_raw() as usize;
            // The title may release the pipeline before it submits the list:
            // the list keeps it and its root signature.
            list.bind_pipeline(&p.name, &p.pso, &p.root);
        }
        // `VICTORY_DRAW_LOG`: the records the draw's tables give its shaders.
        if crate::draw_log::on() {
            self.log_draw(list, p, compute);
        }
        if victory_shader::emit::record_buffers_verify_on() {
            crate::record_windows::verify::at_pipeline(&p.name);
        }
        for stage in &p.stages {
            let t = stage.translated();
            // T2 step 1's question: what reads the host's 1:1 heap outside
            // the draw's tables (`VICTORY_T2_CENSUS`).
            #[cfg(feature = "diagnostics")]
            if crate::t2census::readers_on() {
                crate::t2census::stage(
                    t.host
                        .user_data
                        .iter()
                        .any(|u| u.root == RootType::ResourceHeap),
                    t.host
                        .root_srvs
                        .contains(&victory_shader::emit::SLOT_STRIDES),
                    std::ptr::from_ref(p) as usize,
                    &stage.shader.hash,
                    t.stores,
                );
            }
            // `VICTORY_TEX_BUDGET` (run 930: all 5.3 GB of idle slot-held
            // copies were never in a table): what may read title slots by
            // an index, outside tables.
            if crate::resource::tex_budget_count() {
                crate::resource::index_readers_stage(
                    t.host
                        .user_data
                        .iter()
                        .any(|u| u.root == RootType::ResourceHeap),
                    t.host
                        .root_srvs
                        .contains(&victory_shader::emit::SLOT_RECORDS),
                    t.host
                        .root_srvs
                        .contains(&victory_shader::emit::SLOT_RECORD_MAP),
                    t.host
                        .root_srvs
                        .contains(&victory_shader::emit::SLOT_STRIDES),
                    &stage.shader.hash,
                );
            }
            STORES.set(t.stores);
            crate::t2bind::shader(t.computed);
            let made = self.tables(
                list,
                &t.used,
                &t.host.root_indexed_views,
                &t.host.half_views,
                compute,
                (&t.host.root_cbvs, &t.host.root_srvs, &t.host.record_srvs),
            );
            STORES.set(true);
            if made.iter().any(|m| m.1 == u32::MAX) {
                once!("a draw whose descriptor table found no free slots is dropped");
                return false;
            }
            // What the shader stores through root views and raw addresses is
            // copied back into title memory afterwards.
            let writes = (t.stores || !write_skip())
                && !crate::pipeline::builder_quarantined(self.pipeline as This);
            // Title memory by address: what the shader finds it by.
            let memory = if t
                .host
                .root_srvs
                .contains(&victory_shader::emit::SLOT_MEMORY)
            {
                let Some(ready) = self.memory_ready(list, compute, writes) else {
                    once!(
                        "a shader that reads title memory by address without a view heap to hold its views: the draw is dropped"
                    );
                    return false;
                };
                Some(ready)
            } else {
                None
            };
            if let Some((param, dwords)) = stage.user_data {
                // `VICTORY_ALLOC_FREE` (A1): on the stack (a root signature
                // holds at most 64 DWORDs).
                let mut on_stack = [0u32; 64];
                let mut on_heap = Vec::new();
                let values: &mut [u32] =
                    if dwords as usize <= on_stack.len() && crate::alloc_free::on() {
                        &mut on_stack[..dwords as usize]
                    } else {
                        on_heap.resize(dwords as usize, 0);
                        &mut on_heap
                    };
                for u in &t.host.user_data {
                    if let RootType::Other(kind) = u.root {
                        values[u.index as usize] =
                            self.host_word(compute, kind, u.slot, u.dword, memory.as_ref());
                        continue;
                    }
                    let fresh = made
                        .iter()
                        .find(|m| m.0 == u.slot && u.root == RootType::Table);
                    values[u.index as usize] = match fresh {
                        Some(&(_, offset)) => offset,
                        None => self.user_value(compute, u.slot, u.root, u.dword),
                    };
                }
                if crate::arg_repeats::on() {
                    let words: Vec<u64> = values[..dwords as usize]
                        .iter()
                        .map(|&v| u64::from(v))
                        .collect();
                    crate::arg_repeats::note(
                        std::ptr::from_ref(list) as usize,
                        crate::arg_repeats::Class::Constants,
                        compute,
                        param,
                        crate::arg_repeats::mix(&words),
                    );
                }
                // SAFETY: an open list; `values` covers the parameter.
                unsafe {
                    if compute {
                        l.SetComputeRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                    } else {
                        l.SetGraphicsRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                    }
                }
            }
            // `VICTORY_RECORD_ROOTS`: the root views a table's constant buffers
            // and untyped buffers are read through.
            let rooted = crate::record_roots::bind(list, t, |u| {
                match self.roots_ref(compute).get(usize::from(u.slot)) {
                    Some(&Root::Table(table)) => Some(table + u64::from(u.table_offset_dwords) * 4),
                    _ => None,
                }
            });
            for (views, srv) in [(&stage.root_cbvs, false), (&stage.root_srvs, true)] {
                for &(slot, param) in views {
                    if crate::record_roots::ours(slot, srv) {
                        let Some(b) = &rooted else {
                            once!(
                                slot,
                                "a shader reads a root view of a table with none bound"
                            );
                            continue;
                        };
                        let gpu = if srv && slot == victory_shader::emit::SLOT_ROOT_PARAMS {
                            b.params
                        } else if srv {
                            b.srv[usize::from(slot - victory_shader::emit::ROOT_SRV0)]
                        } else {
                            b.cbv[usize::from(slot - victory_shader::emit::ROOT_CBV0)]
                        };
                        crate::arg_repeats::note(
                            std::ptr::from_ref(list) as usize,
                            crate::arg_repeats::Class::RootView,
                            compute,
                            param,
                            gpu,
                        );
                        // SAFETY: an open list; the bytes are a host copy's (the
                        // list holds it through its refresh), scratch of the
                        // list's, or the zeros kept for the run.
                        unsafe {
                            match (compute, srv) {
                                (true, true) => l.SetComputeRootShaderResourceView(param, gpu),
                                (true, false) => l.SetComputeRootConstantBufferView(param, gpu),
                                (false, true) => l.SetGraphicsRootShaderResourceView(param, gpu),
                                (false, false) => l.SetGraphicsRootConstantBufferView(param, gpu),
                            }
                        }
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_MEMORY {
                        // Ours: the directory of title memory by address.
                        if let Some(m) = &memory {
                            crate::arg_repeats::note(
                                std::ptr::from_ref(list) as usize,
                                crate::arg_repeats::Class::HostView,
                                compute,
                                param,
                                m.directory,
                            );
                            // SAFETY: an open list; the directory lives as
                            // long as the process and the list holds it.
                            unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, m.directory);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, m.directory);
                                }
                            }
                        }
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_CBV_ROWS {
                        // Ours (`VICTORY_PORT_CBV=aligned`): the rows each
                        // slot's constant buffer view starts early by.
                        match self.cbv_rows(list) {
                            // SAFETY: an open list; the list holds the table.
                            Some(gpu) => unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, gpu);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, gpu);
                                }
                            },
                            None => {
                                once!("a shader reads constant buffer rows without a table of them")
                            }
                        }
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_RECORDS {
                        // Ours (`VICTORY_RECORD_INDEX=1`): the bound view
                        // heap's records on the card.
                        match self.heap_records(list) {
                            // SAFETY: an open list; the table (or the
                            // stand-in) lives as long as the process.
                            Some(gpu) => unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, gpu);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, gpu);
                                }
                            },
                            None => once!("a shader reads view records with no view heap set"),
                        }
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_RECORD_MAP {
                        // Ours (`VICTORY_RECORD_VIEWS=1`): the bound view
                        // heap's record map.
                        match self.heap_record_map(list) {
                            // SAFETY: an open list; the list holds the map's
                            // buffer.
                            Some(gpu) => unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, gpu);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, gpu);
                                }
                            },
                            None => once!("a shader reads a record map with no view heap set"),
                        }
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_STRIDES {
                        // Ours, not the title's: the shader picks buffers
                        // from the view heap by an index it computes.
                        match self.heap_buffers(list) {
                            // SAFETY: an open list; the table lives as long
                            // as the heap the list holds.
                            Some(gpu) => unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, gpu);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, gpu);
                                }
                            },
                            None => {
                                once!("a shader picks buffers from a view heap that is not set")
                            }
                        }
                        continue;
                    }
                    let tabled = srv && crate::pipeline::host::bounded_root_srvs();
                    let Some(&Root::View(address)) = self.roots_ref(compute).get(usize::from(slot))
                    else {
                        once!(slot, "a shader reads a root view the title did not set");
                        // A table left unset is undefined: a null view.
                        if tabled && !self.root_srv_table(list, None, param, compute, false) {
                            return false;
                        }
                        continue;
                    };
                    // The shader adds the bytes a raw view begins early by.
                    let biased = srv
                        && t.host.user_data.iter().any(|u| {
                            u.slot == slot
                                && u.root == RootType::Other(victory_shader::emit::USER_VIEW_BIAS)
                        });
                    if tabled {
                        if !self.root_srv_table(list, Some(address), param, compute, biased) {
                            return false;
                        }
                        continue;
                    }
                    let Some(mut gpu) = root_view(list, address, srv) else {
                        continue;
                    };
                    if biased {
                        gpu -= u64::from(self.host_word(
                            compute,
                            victory_shader::emit::USER_VIEW_BIAS,
                            slot,
                            0,
                            None,
                        ));
                    }
                    crate::arg_repeats::note(
                        std::ptr::from_ref(list) as usize,
                        crate::arg_repeats::Class::RootView,
                        compute,
                        param,
                        gpu,
                    );
                    // SAFETY: an open list; the address is in live memory.
                    unsafe {
                        match (compute, srv) {
                            (false, false) => l.SetGraphicsRootConstantBufferView(param, gpu),
                            (false, true) => l.SetGraphicsRootShaderResourceView(param, gpu),
                            (true, false) => l.SetComputeRootConstantBufferView(param, gpu),
                            (true, true) => l.SetComputeRootShaderResourceView(param, gpu),
                        }
                    }
                }
            }
            for &(slot, param) in &stage.root_uavs {
                if slot == victory_shader::emit::SLOT_RECORD_VERIFY {
                    // Ours (`VICTORY_RECORD_VIEWS_VERIFY=1`): the counters.
                    if let Some(gpu) = crate::descriptor::host::record_views::verify_gpu() {
                        // SAFETY: an open list; the buffer lives as long as
                        // the process.
                        unsafe {
                            if compute {
                                l.SetComputeRootUnorderedAccessView(param, gpu);
                            } else {
                                l.SetGraphicsRootUnorderedAccessView(param, gpu);
                            }
                        }
                    }
                    continue;
                }
                if slot == victory_shader::emit::SLOT_RECORD_MARKS {
                    // Ours (`VICTORY_RECORD_BUFFERS_VERIFY=1`): the marks.
                    if let Some(gpu) = crate::descriptor::host::record_views::marks_gpu() {
                        // SAFETY: an open list; the buffer lives as long as
                        // the process.
                        unsafe {
                            if compute {
                                l.SetComputeRootUnorderedAccessView(param, gpu);
                            } else {
                                l.SetGraphicsRootUnorderedAccessView(param, gpu);
                            }
                        }
                    }
                    continue;
                }
                if slot == victory_shader::emit::SLOT_FAULTS {
                    // Ours: where shaders note the pages they found empty.
                    if let Some(m) = &memory {
                        // SAFETY: an open list; the buffer lives as long as
                        // the process and the list holds it.
                        unsafe {
                            if compute {
                                l.SetComputeRootUnorderedAccessView(param, m.faults);
                            } else {
                                l.SetGraphicsRootUnorderedAccessView(param, m.faults);
                            }
                        }
                    }
                    continue;
                }
                let address = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::View(address)) => Some(address),
                    _ => {
                        once!(
                            slot,
                            "a shader writes through a root view the title did not set"
                        );
                        None
                    }
                };
                if !self.root_uav(list, address, param, compute, writes) {
                    return false;
                }
            }
        }
        // Depth textures it writes through unordered access: their colour
        // twins hold what they lack from here on.
        list.twins_written();
        true
    }

    /// Binds a root UAV: a raw unordered access view of the title buffer's
    /// host copy from `address` on, as a one-view table (a null view
    /// without an address, without a host copy shaders can write, or at an
    /// address not on 16 bytes), or as a root descriptor with
    /// `VICTORY_ROOT_SRV_DIRECT=1` (the dispatch is dropped then if there
    /// is nothing to bind). With `writes`, what the shader stored is copied
    /// back into title memory when the list has run. False if the draw
    /// must be dropped.
    /// shortcut: a root view has no size: the view, the refresh and the
    /// copy back cover all that is left of the title's buffer
    /// (`VICTORY_ROOT_UAV_MB` sets a limit for all three).
    fn root_uav(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        writes: bool,
    ) -> bool {
        const UNORDERED: i32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
        static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let limit = *LIMIT.get_or_init(|| {
            std::env::var("VICTORY_ROOT_UAV_MB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map_or(u64::MAX, |mb| mb << 20)
        });
        let find = |a: u64| {
            let s = crate::shadow::find(a, 1)?;
            let flags = crate::desc_cache::resource_desc!(&s.buffer, Some(&s.desc)).Flags;
            if flags.0 & UNORDERED == 0 {
                once!("a root UAV of a buffer whose host copy shaders cannot write");
                return None;
            }
            Some(s)
        };
        let ready = |a: u64, s: &std::sync::Arc<crate::shadow::Shadow>| {
            let len = s.left(a).min(limit);
            s.refresh(list, a, len);
            if writes {
                s.gpu_writes(list, a, len);
            }
        };
        if !crate::pipeline::host::bounded_root_srvs() {
            let Some((a, s)) = address.and_then(|a| Some((a, find(a)?))) else {
                once!("a root UAV with nothing to bind: the draw is dropped");
                return false;
            };
            ready(a, &s);
            // From the 16 bytes below: the shader adds the rest.
            // SAFETY: a live buffer.
            let base = s.buffer_va();
            let gpu = base + ((s.gpu(a) - base) & !15);
            // SAFETY: an open list; the address is in a live buffer.
            unsafe {
                if compute {
                    list.list.SetComputeRootUnorderedAccessView(param, gpu);
                } else {
                    list.list.SetGraphicsRootUnorderedAccessView(param, gpu);
                }
            }
            return true;
        }
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("a root UAV without a bound view heap: the draw is dropped");
            return false;
        };
        let key = (std::ptr::from_ref(heap) as usize, address.unwrap_or(0));
        let (index, shadow) = match self.root_uav_slots.get(&key) {
            Some((index, shadow)) => (*index, address.zip(shadow.clone())),
            None => {
                let shadow = address.and_then(|a| find(a).map(|s| (a, s)));
                let Some(index) = host.dynamic(1) else {
                    return false;
                };
                self.dynamic.push((key.0, host.id, index, 1));
                if let Some((a, s)) = &shadow {
                    // SAFETY: a live buffer.
                    let base = s.buffer_va();
                    let offset = s.gpu(*a) - base;
                    // Raw views start on 16 bytes: from the 16 bytes
                    // below, and the shader adds the rest to its offsets
                    // (`victory_shader::emit::USER_VIEW_BIAS`). (An address
                    // not on 16 bytes got a null view at first: the
                    // builder's counters are at such addresses.)
                    let bias = offset & 15;
                    host.raw_uav_at(
                        index,
                        &s.buffer,
                        offset - bias,
                        s.left(*a).min(limit) + bias,
                    );
                }
                if shadow.is_none() {
                    host.null_raw_uav_at(index);
                }
                self.root_uav_slots
                    .insert(key, (index, shadow.as_ref().map(|(_, s)| s.clone())));
                (index, shadow)
            }
        };
        if let Some((a, s)) = &shadow {
            ready(*a, s);
        }
        let handle = host.gpu_handle(index);
        crate::arg_repeats::note(
            std::ptr::from_ref(list) as usize,
            crate::arg_repeats::Class::RootTable,
            compute,
            param,
            handle.ptr,
        );
        // SAFETY: an open list; the slot is in the bound view heap.
        unsafe {
            if compute {
                list.list.SetComputeRootDescriptorTable(param, handle);
            } else {
                list.list.SetGraphicsRootDescriptorTable(param, handle);
            }
        }
        true
    }

    /// Binds a root SRV as a one-view table
    /// ([`crate::pipeline::host::bounded_root_srvs`]): a raw view of the
    /// title buffer's host copy from `address` to the copy's end, or a null
    /// view (no address, no host copy, or an address not on 16 bytes). One
    /// dynamic slot per address per list, given back with the list's
    /// others. False if no slot could be had or no view heap is bound.
    fn root_srv_table(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        biased: bool,
    ) -> bool {
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("a root SRV without a bound view heap: the draw is dropped");
            return false;
        };
        // A view that begins early is another view than one that does not
        // (title addresses stay below bit 63).
        let key = (
            std::ptr::from_ref(heap) as usize,
            address.unwrap_or(0) | u64::from(biased) << 63,
        );
        let (index, shadow) = match self.root_srv_slots.get(&key) {
            Some((index, shadow)) => (*index, address.zip(shadow.clone())),
            None => {
                let shadow = address.and_then(|a| crate::shadow::find(a, 1).map(|s| (a, s)));
                let Some(index) = host.dynamic(1) else {
                    return false;
                };
                self.dynamic.push((key.0, host.id, index, 1));
                self.root_srv_slots
                    .insert(key, (index, shadow.as_ref().map(|(_, s)| s.clone())));
                match &shadow {
                    Some((a, s)) => {
                        // SAFETY: a live buffer.
                        let base = s.buffer_va();
                        let offset = s.gpu(*a) - base;
                        if biased {
                            // From the 16 bytes below; the shader adds the
                            // rest (`victory_shader::emit::USER_VIEW_BIAS`).
                            let bias = offset & 15;
                            host.raw_at(index, &s.buffer, offset - bias, s.left(*a) + bias);
                        } else if offset.is_multiple_of(16) {
                            host.raw_at(index, &s.buffer, offset, s.left(*a));
                        } else {
                            // Raw views start on 16 bytes; one from the
                            // aligned start would shift every read.
                            once!(
                                address = format_args!("{a:#x}"),
                                "a root SRV not on 16 bytes reads zeros"
                            );
                            host.null_raw_at(index);
                        }
                    }
                    None => host.null_raw_at(index),
                }
                (index, shadow)
            }
        };
        // As for root descriptors (`root_view`): all that is left of the
        // buffer is brought up to date. The first 1 MiB only left what lay
        // past it stale (most mesh vertex streams reach further).
        if let Some((a, s)) = &shadow {
            s.refresh(list, *a, s.left(*a));
        }
        let handle = host.gpu_handle(index);
        crate::arg_repeats::note(
            std::ptr::from_ref(list) as usize,
            crate::arg_repeats::Class::RootTable,
            compute,
            param,
            handle.ptr,
        );
        // SAFETY: an open list; the slot is in the bound view heap.
        unsafe {
            if compute {
                list.list.SetComputeRootDescriptorTable(param, handle);
            } else {
                list.list.SetGraphicsRootDescriptorTable(param, handle);
            }
        }
        true
    }

    /// For a shader that picks buffers from the view heap by an index it
    /// computes (SM 6.6 dynamic resources): the GPU address of the heap's
    /// table of element strides, with every buffer view of the heap given
    /// its host slot and its memory brought up to date when `list` is
    /// submitted. Tables tell us which views a draw reads; nothing tells
    /// us which of the heap's a computed index names, so all of them are
    /// made ready, once per list.
    /// shortcut: the buffers are read, not written: what such a shader
    /// writes through a picked unordered access view stays in the host
    /// copy. A list refreshes them where it first runs such a shader;
    /// title writes recorded later in the same list are not seen.
    /// `VICTORY_PORT_CBV=aligned`: the GPU address of the view heap's table
    /// of constant buffer rows by slot, held by `list`.
    fn cbv_rows(&self, list: &HostList) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let (gpu, buffer) = host.cbv_rows()?;
        // Once per list: the list may outlive the title's heap object.
        const ONCE: usize = usize::MAX - 0x5f;
        if list.first_use(ONCE) {
            list.keep(buffer);
        }
        Some(gpu)
    }

    /// `VICTORY_RECORD_INDEX=1`: the bound view heap's records on the card
    /// (the push's), or a stand-in of zeros (every view null) when the push
    /// does not hold them.
    fn heap_records(&self, _list: &HostList) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        // `VICTORY_RECORD_BUFFERS`: the heap's windows of title memory
        // (made once per heap).
        if let Some(host) = heap.host() {
            crate::record_windows::ready(host);
            // `VICTORY_RECORD_TEXTURES`: its run of texture entries.
            crate::record_textures::ready(host);
        }
        // Tests: a heap in plain process memory (no push holds it) has its
        // records copied into the list's upload memory at each bind, as
        // they are then (the title keeps them so until the list has run).
        // The copy spans every record a shader may read: slice A's view
        // read clamps a slot past the heap to the null slot, not to its
        // end (a root SRV has no bounds; the rest is zero, not ours). So
        // each copy is tens of MB: one per distinct state of the records,
        // kept for the process (a test makes few).
        #[cfg(test)]
        if heap.records_gpu().is_none()
            && crate::record_windows::on()
            && let Some(len) = heap.records_len()
        {
            static COPIES: std::sync::Mutex<Vec<(Vec<u8>, u64)>> =
                std::sync::Mutex::new(Vec::new());
            // SAFETY: `len` bytes of the heap's slots.
            let now = unsafe { std::slice::from_raw_parts(heap.start as *const u8, len as usize) };
            let mut copies = COPIES.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((_, gpu)) = copies.iter().find(|(c, _)| c[..] == now[..]) {
                return Some(*gpu);
            }
            let span = len.max((u64::from(victory_shader::emit::view_heap_limit()) + 1) * 32);
            if let Some((buffer, to)) = crate::host::host().and_then(|h| h.upload_buffer(span)) {
                // SAFETY: `len` bytes into the buffer's `span`, mapped.
                unsafe { std::ptr::copy_nonoverlapping(now.as_ptr(), to, now.len()) };
                // SAFETY: a live buffer, kept for the process (leaked).
                let gpu = unsafe { buffer.GetGPUVirtualAddress() };
                std::mem::forget(buffer);
                copies.push((now.to_vec(), gpu));
                return Some(gpu);
            }
        }
        match heap.records_gpu() {
            Some(gpu) => Some(gpu),
            None => crate::descriptor::host::entries::records_standin(),
        }
    }

    /// `VICTORY_RECORD_VIEWS=1`: the bound view heap's record map, held by
    /// the list (it may outlive the title's heap object).
    fn heap_record_map(&self, list: &HostList) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let (gpu, buffer) = heap.host()?.record_map()?;
        const ONCE: usize = usize::MAX - 0x5f;
        if list.first_use(ONCE) {
            list.keep(buffer);
        }
        Some(gpu)
    }

    fn heap_buffers(&self, list: &HostList) -> Option<u64> {
        budget!(HeapBuffers);
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        // One key per list, as textures have: no title resource is there.
        const ONCE: usize = usize::MAX - 0x5e;
        if !list.first_use(ONCE) {
            return Some(gpu);
        }
        // The list may outlive the title's heap object, which owns the table.
        if let Some(buffer) = host.strides_buffer() {
            list.keep(buffer);
        }
        // The pass itself once per frame: per list it ran up to 51 times a
        // frame over 81,000 views and 4,100 host copies, 18 s of every
        // frame (2026-11-24, run 11).
        // shortcut: what the title writes into such buffers between lists
        // of one frame is seen a frame late.
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        let frame = crate::frame::current();
        if FRAME.swap(frame, Ordering::Relaxed) == frame {
            return Some(gpu);
        }
        if crate::heap_async::on() {
            // `VICTORY_HEAP_ASYNC`: on a thread of its own while this one
            // records; the list takes its refreshes, at this place among its
            // steps, before it closes (`HostList::close`).
            let (at_heap, at_host) = (
                std::ptr::from_ref(heap) as usize,
                std::ptr::from_ref(host) as usize,
            );
            let job = crate::heap_async::start(move |refresh| {
                // SAFETY: the title keeps the heap (and so its host heap)
                // alive while a list it is set on records, and the list
                // waits for this pass before it closes.
                let (heap, host) = unsafe {
                    (
                        &*(at_heap as *const crate::descriptor::Heap),
                        &*(at_host as *const crate::descriptor::host::HostHeap),
                    )
                };
                heap_pass(heap, host, frame, refresh);
            });
            list.defer_heap_pass(job);
        } else {
            heap_pass(heap, host, frame, &mut |shadow, address, len| {
                shadow.refresh(list, address, len)
            });
        }
        let textures_began = std::time::Instant::now();
        if !crate::heap_worker::kick(heap) {
            let _pass = crate::heap_worker::own_pass();
            Self::heap_textures(Into::List(list), heap, host);
        }
        HEAP_PASS_PARTS[0].fetch_add(
            textures_began.elapsed().as_micros() as u64,
            Ordering::Relaxed,
        );
        Some(gpu)
    }

    /// Runs the pass that uploads textures picked by index
    /// ([`State::heap_textures`]) where nothing has asked for it yet
    /// ([`early_budgets`]): once a frame for a few milliseconds, at the
    /// frame's first draw with a view heap set, and with a larger budget
    /// of its own before every draw whose pixel shader is one of the
    /// title's bake programs. The uploads are recorded into `list` ahead
    /// of the draw being bound, as the world's pass records them.
    fn early_textures(&self, list: &HostList, p: &HostPipeline, compute: bool) {
        let (early_ms, bake_ms) = early_budgets();
        if compute || (early_ms == 0 && bake_ms == 0) {
            return;
        }
        let bake = bake_ms > 0
            && p.stages
                .iter()
                .any(|s| BAKE_PIXEL_SHADERS.contains(&s.shader.hash.as_str()));
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        // The milliseconds this frame's bake draws have taken so far: a
        // frame has several, and together they get `bake_ms`.
        static BAKED_MS: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        let first = FRAME.swap(frame, Ordering::Relaxed) != frame;
        if first {
            BAKED_MS.store(0, Ordering::Relaxed);
        }
        let left = bake_ms.saturating_sub(BAKED_MS.load(Ordering::Relaxed));
        let budget = if bake && left > 0 {
            // What a bake may read must be there now: up to 2 GiB.
            (left, 2 << 30)
        } else if first && early_ms > 0 {
            (early_ms, 64 << 20)
        } else {
            return;
        };
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return;
        };
        let Some(host) = heap.host() else {
            return;
        };
        let bake = bake && left > 0;
        // What can wait for a later list is the worker's.
        if !bake && crate::heap_worker::kick(heap) {
            return;
        }
        let _pass = crate::heap_worker::own_pass();
        let n = EARLY_TEXTURE_PASSES[usize::from(bake)].fetch_add(1, Ordering::Relaxed) + 1;
        if bake && n.is_power_of_two() {
            let [slots, due, ..] = HEAP_TEXTURES_QUEUE
                .each_ref()
                .map(|c| c.load(Ordering::Relaxed));
            tracing::info!(
                frame,
                bakes = n,
                queued_at_the_last_pass = slots,
                due_at_the_last_pass = due,
                uploaded_so_far = HEAP_TEXTURES.load(Ordering::Relaxed),
                "a draw of the title's decoration bake: textures picked by index are uploaded first (VICTORY_BAKE_TEXTURES_MS=0: not)"
            );
        }
        let began = std::time::Instant::now();
        PASS_BUDGET.set(Some(budget));
        Self::heap_textures(Into::List(list), heap, host);
        PASS_BUDGET.set(None);
        if bake {
            BAKED_MS.fetch_add(began.elapsed().as_millis() as u64, Ordering::Relaxed);
        }
    }

    /// The queue's side of the card accounting line
    /// (`crate::resource::card_accounting`, which says what the line
    /// holds): the slots that are due, by what their texture has on the
    /// card. Off unless `VICTORY_CARD_ACCOUNTING=1`; then at the first pass
    /// that finds the card without room, and every five seconds after it.
    /// Nothing is made, uploaded or counted as used here. For 18,000 due
    /// slots: 18,000 looks at a title slot and at the texture it views, a
    /// lock each, some milliseconds of the thread that records the frame.
    fn card_accounting(
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        frame: u64,
        room: bool,
    ) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON
            .get_or_init(|| std::env::var_os("VICTORY_CARD_ACCOUNTING").is_some_and(|v| v == "1"))
        {
            return;
        }
        // When the next line is due (0: none yet, the card has had room).
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms().max(1);
        let next = NEXT.load(Ordering::Relaxed);
        // (With levels on demand the card may never be without room: the
        // lines then start with the first texture made that way.)
        let by_level = crate::tiles::STATS[4].load(Ordering::Relaxed) > 0;
        let due_now = if next == 0 {
            !room || by_level
        } else {
            now >= next
        };
        if !due_now
            || NEXT
                .compare_exchange(next, now + 5000, Ordering::Relaxed, Ordering::Relaxed)
                .is_err()
        {
            return;
        }
        // Due slots; of them uploaded before; of them viewing nothing the
        // title fills; and the textures (each once) whose host copy is
        // alive, with their bytes on the card.
        let mut due = [0u64; 5];
        // Textures (each once) that never had a host copy, and ones whose
        // host copy was let go: where their memory is, and its bytes.
        let (mut never, mut gone) = (Vec::new(), Vec::new());
        let mut seen = std::collections::BTreeSet::new();
        for (index, uploaded) in host.texture_slots_all_due(frame) {
            due[0] += 1;
            due[1] += u64::from(uploaded);
            let state = match heap.record(index).and_then(crate::descriptor::view) {
                Some(View::Placed(false, resource, desc)) if resource[0] != 1 => {
                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    match crate::resource::placed_known(address, &resource) {
                        Some(texture) => crate::resource::copy_state(texture),
                        // No title texture was made for it: the pass never
                        // got as far as making one.
                        None => Some((
                            0,
                            crate::resource::placed_bytes(&resource).unwrap_or(0),
                            address,
                        )),
                    }
                }
                Some(View::Shader(object, _)) if crate::resource::title_fills(object as This) => {
                    crate::resource::copy_state(object as This)
                }
                _ => None,
            };
            let Some((state, bytes, memory)) = state else {
                due[2] += 1;
                continue;
            };
            if !seen.insert(memory) {
                continue;
            }
            match state {
                2 => {
                    due[3] += 1;
                    due[4] += bytes;
                }
                1 => gone.push((memory, bytes)),
                _ => never.push((memory, bytes)),
            }
        }
        crate::resource::card_accounting(room, due, never, gone);
    }

    /// The texture side of [`State::heap_buffers`]: textures the title fills
    /// itself (streamed pages, layout-library copies) whose views sit in the
    /// view heap are created (placed textures have no host texture until
    /// something reads them) and uploaded, as a table read would do, for
    /// shaders that pick them by a computed index. Within a budget of bytes
    /// per frame and in all; the rest waits for later lists and frames.
    /// The most recently written slots first (`TextureQueue::due`); slots
    /// draws read through tables are not in the queue.
    /// shortcut: uploaded once, and again only when the title rewrites the
    /// slot. A placed texture not all mapped yet is uploaded with what is
    /// there and looked at again (1, 2, 4, ... frames later, at most about
    /// a second): uploaded again when more of it is mapped. Pages mapped
    /// in place of others, and contents changed with no descriptor write,
    /// are missed (hook the page-mapping events for those).
    /// `VICTORY_HEAP_TEXTURES=0` turns it off.
    /// On a thread of its own the pass records into lists of its own, and
    /// the slots show what they upload from then on
    /// (`crate::heap_worker`).
    pub(crate) fn heap_textures(
        mut into: Into<'_>,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
    ) {
        budget!(HeapTextures);
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_TEXTURES").is_none_or(|v| v != "0")) {
            return;
        }
        /// Bytes of texture memory staged per frame.
        // `VICTORY_TEXTURE_STAGE_MB` raises it: a backlog of tens of thousands of
        // textures (a scene's first minutes) then drains in fewer frames.
        static PER_FRAME_MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let per_frame: u64 = *PER_FRAME_MB.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_STAGE_MB")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(192)
        }) << 20;
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        static SPENT: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        if FRAME.swap(frame, Ordering::Relaxed) != frame {
            SPENT.store(0, Ordering::Relaxed);
        }
        // No more of them are made while the card has no room
        // (`resource::room`): by what is alive now, not by what was ever
        // staged (4 GB in all, after which later textures stayed empty for
        // the run). The ones nothing names any more are let go, which
        // makes room again: so the slots are still looked at (the pass
        // returned here, and a slot whose texture had been streamed out
        // kept its host copy for as long as the card was full).
        let mut room = crate::resource::room();
        // Bytes uploaded by this pass since the card was last asked
        // whether it has room: asked again every 32 MiB (a pass may upload
        // 192 MB and more, and one asking a pass let the queue run some
        // 400 MB past its line while the world loaded: run 193).
        let mut since_asked = 0u64;
        if !room {
            HEAP_TEXTURES_FULL.fetch_add(1, Ordering::Relaxed);
            once!("textures picked by index: the card has no room for more; they wait");
        }
        let mut refused = 0;
        // Room again: the slots held back while the card was full are due
        // now (`full_card_pass`).
        if room {
            host.texture_slots_room(frame);
        }
        // Slots whose texture's memory the runtime mapped, unmapped or
        // wrote since the last pass are due again.
        host.texture_slots_remapped(frame);
        // Levels on demand: the slots of textures whose first level with
        // memory changed since the last pass are made again from it.
        host.texture_views_remade();
        // And with room, the textures whose upload left a held level
        // without the card's memory are uploaded again.
        if room {
            host.texture_slots_waiting(frame);
        }
        let (due, census) = host.texture_slots_due(frame, 4096);
        HEAP_TEXTURES_WAITING.store(census[0], Ordering::Relaxed);
        for (count, now) in HEAP_TEXTURES_QUEUE.iter().zip(census) {
            count.store(now, Ordering::Relaxed);
        }
        // Where the card's memory is, and what the due slots would need
        // (`VICTORY_CARD_ACCOUNTING=1`; a line when the card first has no
        // room, and every five seconds after it).
        Self::card_accounting(heap, host, frame, room);
        // The frames in about four seconds, between 16 and 256: how long a
        // slot with nothing to upload waits at most for its next look. In
        // frames alone it was 120: four minutes at the opening cutscene's
        // half a frame per second, while the title streams by the clock.
        // (About a second before the runtime told of the memory it maps:
        // the looks are now only for what that does not tell.)
        static PASSED: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms();
        let took = now
            .saturating_sub(PASSED.swap(now, Ordering::Relaxed))
            .max(1);
        // The worker may run two passes in a frame: no shorter than that.
        let took = if matches!(into, Into::Ahead(_)) {
            took.max(100)
        } else {
            took
        };
        let most = (4000 / took).clamp(16, 256);
        // What a table entry of a texture a shader samples says.
        let sampled = UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        };
        // Also within a time per pass: the pass runs on a thread that
        // records the frame, and making and staging 192 MB of textures took
        // 1.6-2.2 s of each of the world's first twenty frames (run 20).
        // The rest waits for the next frames, as it does past the bytes.
        static SPAN_MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let span = std::time::Duration::from_millis(*SPAN_MS.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_STAGE_MS")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(250)
        }));
        // A backlog (a scene's first minutes: 22,000 slots due, 2-3 minutes of black
        // surfaces at 192 MB a frame) gets three times the bytes and the time until it
        // drains; `VICTORY_TEXTURE_CATCHUP=0` keeps the plain budget.
        static CATCHUP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let catchup = *CATCHUP
            .get_or_init(|| std::env::var_os("VICTORY_TEXTURE_CATCHUP").is_none_or(|v| v != "0"));
        let (per_frame, span) = if catchup && due.len() >= 1024 {
            (per_frame * 3, span * 3)
        } else {
            (per_frame, span)
        };
        // A run made early (`State::early_textures`) has a budget of its
        // own: its bytes on top of what the frame has spent so far.
        // (Not `most`: that is the longest wait between looks, used below.)
        let (span, bytes_at_most) = match PASS_BUDGET.get() {
            Some((ms, bytes)) => (
                std::time::Duration::from_millis(ms),
                SPENT.load(Ordering::Relaxed).saturating_add(bytes),
            ),
            None => (span, per_frame),
        };
        let began = std::time::Instant::now();
        // `keep_looking`: compares of partly uploaded textures this pass.
        let mut compares = 0u32;
        for (index, write) in due {
            if SPENT.load(Ordering::Relaxed) >= bytes_at_most || began.elapsed() > span {
                break;
            }
            let ahead = matches!(into, Into::Ahead(_));
            if ahead && crate::heap_worker::make_way() {
                break;
            }
            // The record the slot has now, and the texture it names held
            // while a thread of ours works on it. (Released meanwhile, or
            // not a texture: nothing to upload.)
            let record = heap.record(index).and_then(crate::descriptor::view_and_key);
            let _held = match &record {
                Some((View::Shader(object, _), _)) if ahead => {
                    let held = crate::resource::hold(*object as This);
                    if held.is_none() {
                        host.texture_slot_done(index, write, None);
                        continue;
                    }
                    held
                }
                _ => None,
            };
            // A placed texture whose memory is not mapped (not streamed in
            // yet, or streamed out again: the heap keeps tens of thousands
            // of such views) gets no host texture; looked at again soon (a
            // title writes a texture's view before its pages are mapped,
            // and the pass runs early in a frame). One of which some is
            // mapped (a texture streaming in: its smaller mips lie at the
            // start of its memory and arrive first) is uploaded with what
            // is there, and again when more is. (It was uploaded again
            // every 120 frames, changed or not; and asked by its first
            // page alone, one whose first page is the one missing counted
            // as not there.)
            // A slot uploaded whole is looked at again a few times
            // (`RECHECK_FRAMES`): the title writes a texture's view, and
            // may fill the texture's memory itself only afterwards, with
            // no descriptor write and nothing from the runtime to tell of
            // it. The host copy then kept what the memory held at the
            // first look for the rest of the run. The look reads 48 KiB;
            // only a changed texture is uploaded again.
            // `VICTORY_HEAP_RECHECK=0`: uploaded once, as before.
            if let Some((at, len, print, looks, uploaded)) = host.texture_slot_checked(index) {
                let late = usize::from(looks) + 1 >= RECHECK_FRAMES.len();
                if late {
                    KEEP[0].fetch_add(1, Ordering::Relaxed);
                }
                if heap_print(at, len) == print {
                    HEAP_TEXTURES_RECHECKED[0].fetch_add(1, Ordering::Relaxed);
                    match RECHECK_FRAMES.get(usize::from(looks) + 1) {
                        Some(wait) => host.texture_slot_recheck(
                            index,
                            write,
                            frame + wait,
                            (at, len),
                            print,
                            looks + 1,
                            uploaded,
                        ),
                        // For as long as the slot holds it.
                        None if keep_looking() => host.texture_slot_recheck(
                            index,
                            write,
                            frame + KEEP_FRAMES,
                            (at, len),
                            print,
                            looks,
                            uploaded,
                        ),
                        None => host.texture_slot_done(index, write, None),
                    }
                    continue;
                }
                if late {
                    KEEP[1].fetch_add(1, Ordering::Relaxed);
                }
                let n = HEAP_TEXTURES_RECHECKED[1].fetch_add(1, Ordering::Relaxed);
                if n < 200 || n.is_multiple_of(1000) {
                    tracing::warn!(
                        slot = index,
                        address = format_args!("{at:#x}"),
                        bytes = len,
                        frames_after_upload = frame.saturating_sub(uploaded),
                        looks,
                        changed = n + 1,
                        "a texture picked by index changed after its upload with nothing to tell of it: uploaded again"
                    );
                }
            }
            let mut partly = None;
            let mut placed_at = None;
            if let Some((View::Placed(false, resource, desc), _)) = &record {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let len = crate::resource::placed_bytes(resource).unwrap_or(1);
                placed_at = Some((address, len));
                let mapped = crate::texture::mapped_bytes(address as *const u8, len as usize);
                if mapped == 0 {
                    HEAP_TEXTURES_AWAY.fetch_add(1, Ordering::Relaxed);
                    // Streamed out: what the slot showed is let go.
                    host.texture_slot_gone(index);
                    host.texture_slot_later(index, write, frame, most);
                    continue;
                }
                if mapped < len {
                    // `keep_looking`: no more of it mapped, but what is may
                    // be another texture's by now.
                    let changed = keep_looking() && compares < KEEP_PER_PASS && {
                        let print = host.texture_slot_partial(index);
                        print != 0 && {
                            compares += 1;
                            KEEP[2].fetch_add(1, Ordering::Relaxed);
                            heap_print(address, len) != print
                        }
                    };
                    if changed {
                        KEEP[3].fetch_add(1, Ordering::Relaxed);
                    }
                    if !changed && mapped <= host.texture_slot_mapped(index) {
                        HEAP_TEXTURES_PARTLY[0].fetch_add(1, Ordering::Relaxed);
                        host.texture_slot_later(index, write, frame, most);
                        continue;
                    }
                    if !crate::texture::committed(address as *const u8, 1) {
                        HEAP_TEXTURES_PARTLY[2].fetch_add(1, Ordering::Relaxed);
                    }
                    partly = Some(mapped);
                }
            }
            // A texture object the host renders to or writes holds the
            // host's own contents: nothing to bring up to date, and this
            // pass is no use of it (its host copy is made when something
            // uses it, and its slots then: `descriptor::make_waiting`).
            if let Some((View::Shader(object, _), _)) = &record
                && crate::resource::buffer_bytes(*object as This).is_none()
                && !crate::resource::title_fills(*object as This)
            {
                host.texture_slot_done(index, write, None);
                continue;
            }
            // From here on a host texture is made: not without room. The
            // slot stays due.
            // Not so a slot already made from this very view: its host
            // texture exists, and uploading it again takes none of the
            // card's memory. It was refused all the same, so a texture the
            // title filled after its first upload kept its empty host copy
            // from the moment the card reached the line, which is the first
            // world frame in eight launches of nine: the same slots were
            // found changed again at every pass and never uploaded (run
            // 179: 33,000 such findings), and the main character's face
            // had its colour only in the launches that entered the world
            // under the line. `VICTORY_REUPLOAD_WHEN_FULL=0`: refused, as
            // before.
            if !room {
                let has_its_texture = reupload_when_full()
                    && heap
                        .record(index)
                        .is_some_and(|handle| host.texture_slot_made_from(index, handle));
                if !has_its_texture {
                    refused += 1;
                    if full_card_pass() {
                        // Held back for the frames of about four seconds
                        // (`most`), or until the card has room; the pass
                        // goes on, within a count that bounds one pass.
                        host.texture_slot_held(index, write, frame + most);
                        if refused > 1024 {
                            break;
                        }
                    } else if refused > 256 {
                        break;
                    }
                    continue;
                }
                let n = HEAP_TEXTURES_REUPLOADED_FULL.fetch_add(1, Ordering::Relaxed) + 1;
                if n == 1 || n.is_multiple_of(500) {
                    tracing::info!(
                        so_far = n,
                        slot = index,
                        "a texture already on the card is brought up to date although the card has no room for new ones"
                    );
                }
            }
            // On the worker the slot shows the view when the upload is in
            // the queue ([`crate::heap_worker::Batch::publish`]).
            let view = match &into {
                Into::List(_) => heap
                    .record(index)
                    .and_then(|handle| host.mirror(index, handle, true)),
                Into::Ahead(_) => record.as_ref().map(|(view, _)| view.clone()),
            };
            let placed = view
                .as_ref()
                .and_then(crate::descriptor::host::placed_texture);
            let resource = match placed.as_ref().or(view.as_ref()) {
                Some(&View::Shader(resource, _)) => resource as This,
                _ => {
                    host.texture_slot_done(index, write, None);
                    continue;
                }
            };
            let title_fills = crate::resource::host_described(resource)
                .is_some_and(|(t, stored)| crate::texture::title_written(t, Some(stored)));
            if !title_fills {
                // a render target, a depth or unordered access texture: the host's own
                host.texture_slot_done(index, write, None);
                continue;
            }
            // A texture that has a staging buffer now is one draws read
            // through a table: they upload it, and check it at every
            // submission that samples it.
            let tabled = crate::texture::is_staged(resource);
            if let Some(view) = &view {
                #[cfg(feature = "diagnostics")]
                let _site = crate::readable_once::at_site(1);
                match &mut into {
                    Into::List(list) => {
                        readable(list, sampled.kind, view, Some(index), None);
                    }
                    Into::Ahead(batch) => {
                        let Some(list) = batch.list() else {
                            return;
                        };
                        readable(list, sampled.kind, view, Some(index), None);
                        if let (Some(handle), Some((_, key))) = (heap.record(index), &record) {
                            batch.publish(index, handle, *key);
                        }
                    }
                }
            }
            // A texture view the host refuses removes the device: name it.
            static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            // `VICTORY_DRAW_QUICK`: asked every 64th slot, as the pass over
            // the heap's buffer views asks (the query is a kernel call:
            // run 961, 1.0 thread-ms a frame of the pool here).
            static TURN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let ask = !crate::draw_quick::on() || TURN.fetch_add(1, Ordering::Relaxed) % 64 == 63;
            if ask
                && !GONE.load(Ordering::Relaxed)
                && let Some(why) = crate::descriptor::host::device_removed()
            {
                GONE.store(true, Ordering::Relaxed);
                let text: String = format!("{view:?}").chars().take(300).collect();
                tracing::error!(
                    why,
                    slot = index,
                    "the host device went while textures picked by index were made ready; last: {text}"
                );
                crate::host::log_removal_context();
                return;
            }
            let (bytes, whole) = crate::texture::staged(resource).unwrap_or((0, true));
            // Not all of it there: looked at again next frame, and from
            // then on as a slot with nothing new (a placed texture: until
            // more of it is mapped; a texture object at an address the
            // title mapped: again in 120 frames, as before).
            let again = match partly {
                Some(mapped) => Some((frame + 1, mapped)),
                None => (!whole).then_some((frame + 120, 0)),
            };
            if again.is_some() {
                HEAP_TEXTURES_PARTLY[1].fetch_add(1, Ordering::Relaxed);
            }
            if tabled {
                // Nothing was staged here, so nothing is counted or spent,
                // and the staging buffer stays: taking it away made the
                // next draw that reads the texture through a table stage,
                // detile and upload all of it once more.
                HEAP_TEXTURES_TABLED.fetch_add(1, Ordering::Relaxed);
                host.texture_slot_done(index, write, again);
                continue;
            }
            // Uploaded: the list holds the staging buffer until it has run;
            // a table read, or the next look at a texture not all mapped
            // yet, makes it anew. (Kept for those until now: every partly
            // streamed texture of the heap held a staging buffer of its full
            // size for good.)
            let memory = if again.is_none() && heap_recheck() {
                crate::texture::staged_memory(resource)
            } else {
                None
            };
            crate::texture::unstage(resource);
            SPENT.fetch_add(bytes, Ordering::Relaxed);
            if let Into::Ahead(batch) = &mut into {
                batch.uploaded(bytes);
            }
            since_asked += bytes;
            if room && since_asked >= 32 << 20 {
                since_asked = 0;
                room = crate::resource::room();
            }
            HEAP_TEXTURE_BYTES.fetch_add(bytes, Ordering::Relaxed);
            HEAP_TEXTURES.fetch_add(1, Ordering::Relaxed);
            match memory {
                // Whole and uploaded: looked at again (see above).
                Some((at, len)) => {
                    let print = heap_print(at, len);
                    host.texture_slot_recheck(
                        index,
                        write,
                        frame + RECHECK_FRAMES[0],
                        (at, len),
                        print,
                        0,
                        frame,
                    );
                }
                None => {
                    host.texture_slot_done(index, write, again);
                    // `keep_looking`: what the part uploaded was.
                    if keep_looking()
                        && partly.is_some()
                        && let Some((address, len)) = placed_at
                    {
                        host.texture_slot_partial_print(index, write, heap_print(address, len));
                    }
                }
            }
        }
    }

    /// For the frame listing, after a dropped dispatch's line: its group
    /// counts and the compute root arguments it was recorded with (root
    /// constants as hex dwords, root views with the title buffer they
    /// point into). A program that does not translate has no bindings to
    /// list; these say which memory it would have read and written (the
    /// ray-tracing structure builder passes its buffers this way).
    #[cfg(feature = "diagnostics")]
    fn list_dropped_roots(&self, groups: [u32; 3]) {
        crate::capture::op(0, || {
            use std::fmt::Write;
            let [x, y, z] = groups;
            let mut text = format!("  its roots ({x}x{y}x{z}):");
            for (slot, root) in self.compute.iter().enumerate() {
                match root {
                    Root::None => {}
                    Root::Table(a) => {
                        let _ = write!(text, " {slot}=table {a:#x}");
                    }
                    Root::Constants(v) => {
                        let _ = write!(text, " {slot}=constants {:x?}", &v[..v.len().min(48)]);
                    }
                    Root::View(a) => {
                        let _ = write!(text, " {slot}=view {a:#x}");
                        match crate::shadow::extent(*a) {
                            Some((start, len)) => {
                                let _ = write!(text, " in buffer {start:#x}+{len:#x}");
                            }
                            None => text.push_str(" in no buffer"),
                        }
                    }
                }
            }
            text
        });
    }

    /// Whether the shaders of the pipeline bound now can store to buffers
    /// (or the pipeline is not known): a draw with them may write the
    /// arguments of draws after it, which ends a list's gathering
    /// (`crate::indirect::gather`). The same test keeps such a draw out of
    /// a window ([`windows`]).
    fn may_store(&self) -> bool {
        crate::pipeline::host_pipeline(self.pipeline as This)
            .is_none_or(|p| p.stages.iter().any(|stage| stage.translated().stores))
    }

    /// The title pipeline bound now, as a key (a hoist cut site).
    pub(crate) fn pipeline_key(&self) -> usize {
        self.pipeline
    }

    /// `VICTORY_EI_RUNS`' key (`crate::ei_runs`): the pipeline, and for
    /// draws the render targets, depth and topology; the tables bound.
    pub(crate) fn run_key(&self, compute: bool) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (self.pipeline, compute).hash(&mut h);
        if !compute {
            (&self.target_handles, self.depth_handle, self.topology).hash(&mut h);
        }
        for (i, root) in self.roots_ref(compute).iter().enumerate() {
            if let Root::Table(table) = root {
                (i, *table).hash(&mut h);
            }
        }
        h.finish()
    }

    /// Runs a dispatch on the host.
    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32) {
        // It may write the arguments a window holds clamped.
        self.window = None;
        list.gather_close();
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::pipeline::note_drop(self.pipeline as This);
            return;
        }
        // A program that walks ray-tracing structures nothing has built.
        if crate::pipeline::walk_held(self.pipeline as This) {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_why(
                "a walk of ray-tracing structures that are not built (VICTORY_BVH_HOLD=1)"
                    .to_owned(),
            );
            return;
        }
        // The ray-tracing structure builder's stages run all or none.
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            // Not a missing pipeline: counted apart, so the frame line's
            // "dropped without a host pipeline" is 0 in steady play.
            BUILDER_DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_why(
                    "a stage of the ray-tracing structure builder, which is off".to_owned(),
                );
                self.list_dropped_roots([x, y, z]);
            }
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            once!(
                pipeline = format_args!("{:#x}", self.pipeline),
                "a dispatch without a host pipeline dropped"
            );
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_drop(self.pipeline as This);
                self.list_dropped_roots([x, y, z]);
            }
            return;
        };
        if !p.compute {
            once!("a dispatch with a graphics pipeline");
            return;
        }
        if !self.bind(list, p, true) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            // A stage of the structure builder that cannot be bound is a
            // dropped stage: the others stop too.
            if crate::pipeline::is_builder(self.pipeline as This) {
                crate::pipeline::builder_off("one of its dispatches could not be bound");
            }
            return;
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| self.op_text(format!("dispatch {x}x{y}x{z}"), true));
        // SAFETY: an open list with everything set.
        unsafe { list.list.Dispatch(x, y, z) };
        DISPATCHED.fetch_add(1, Ordering::Relaxed);
        self.ambient(list, p);
    }

    /// After a dispatch of `p`: the stand-in indirect light
    /// (`VICTORY_AMBIENT`), if `p` is the program that resolves it. The
    /// pass sets its own pipeline, root signature and heaps, so the next
    /// draw or dispatch sets the title's again.
    fn ambient(&mut self, list: &HostList, p: &HostPipeline) {
        if crate::ambient::mode().is_none() {
            return;
        }
        let Some(stage) = p.stages.first().filter(|s| s.shader.resolves_light()) else {
            return;
        };
        let (slot, offset) = crate::ambient::LIGHT;
        let light = stage
            .translated()
            .used
            .iter()
            .find(|u| {
                u.kind == ResourceType::Uav
                    && u.root == RootType::Table
                    && (u.slot, u.table_offset_dwords) == (slot, offset)
            })
            .and_then(|u| match self.roots_ref(true).get(usize::from(u.slot)) {
                Some(Root::Table(table)) => {
                    crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4)
                }
                _ => None,
            });
        let Some(View::Unordered(light, ..)) = light else {
            once!(
                program = %stage.shader.hash,
                "no ambient light: the resolve's tables are not as expected"
            );
            return;
        };
        #[cfg(feature = "diagnostics")]
        once!(program = %stage.shader.hash, "ambient light after this resolve");
        if crate::ambient::apply(list, light as This) {
            self.host_pipeline = 0;
            self.host_roots = [0; 2];
            self.host_heaps = [0; 2];
        }
    }

    /// What a draw or dispatch runs, for the device-removed report
    /// (diagnostics): the pipeline, then per stage the user data it gets
    /// (with the view at that heap index, if one is), the host addresses
    /// of its root views and the views its tables name.
    #[cfg(feature = "diagnostics")]
    fn op_text(&self, kind: String, compute: bool) -> String {
        use std::fmt::Write;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return kind;
        };
        let mut text = format!("{kind} {}", p.name);
        // What it draws into (a dispatch writes through its views below).
        if !compute {
            let described = |t: usize| {
                crate::resource::host_made(t as This).map(|r| {
                    let d = crate::desc_cache::resource_desc!(&r);
                    format!("{t:#x} {}x{} f{}", d.Width, d.Height, d.Format.0)
                })
            };
            let targets: Vec<String> = self.targets.iter().filter_map(|&t| described(t)).collect();
            let _ = write!(
                text,
                " targets {targets:?} depth {:?} state [{}]",
                described(self.depth),
                p.state
            );
            // The title's scissor and viewport at this draw (the first of
            // each): the title draws what it sees through a
            // portal (a window, from inside a room) under the portal's
            // rectangle, and the listing did not say which draws those are.
            if let Some(r) = self.scissors.first() {
                let _ = write!(
                    text,
                    " scissor [{} {} {} {}]",
                    r.left, r.top, r.right, r.bottom
                );
            }
            if let Some(v) = self.viewports.first() {
                let _ = write!(
                    text,
                    " viewport [{} {} {} {} depth {}..{}]",
                    v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth
                );
            }
        }
        let views = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten();
        for stage in &p.stages {
            let t = stage.translated();
            let _ = write!(text, " | {}:", stage.shader.hash);
            for u in &t.host.user_data {
                let v = match u.root {
                    RootType::Other(kind) => self.host_word(compute, kind, u.slot, u.dword, None),
                    _ => self.user_value(compute, u.slot, u.root, u.dword),
                };
                let _ = write!(text, " u{}={v:#x}", u.index);
                let index = if u.root == RootType::Table { v / 32 } else { v };
                if let Some(slot) = views.and_then(|h| h.describe_slot(index)) {
                    let _ = write!(text, " [heap {index}: {slot}]");
                }
            }
            for &(slot, _) in stage
                .root_cbvs
                .iter()
                .chain(&stage.root_srvs)
                .chain(&stage.root_uavs)
            {
                if let Some(Root::View(address)) = self.roots_ref(compute).get(usize::from(slot)) {
                    let copy = crate::shadow::find(*address, 1);
                    let host = copy.as_ref().map(|s| (s.gpu(*address), s.left(*address)));
                    let _ = write!(text, " root{slot}={address:#x} host {host:#x?}");
                    if let Some(copy) = copy {
                        let _ = write!(text, " ({})", copy.placement());
                    }
                }
            }
        }
        let _ = write!(text, " tables {:?}", self.reads(compute));
        if !compute && !list_slots().is_empty() {
            text.push_str(&self.slots_text());
        }
        text
    }

    /// For the frame listing, after a draw whose shader `VICTORY_LIST_SLOTS`
    /// names: the heap slots it will pick textures from by index, and what
    /// the title and the host hold there (one `~slot` line each), with the
    /// words they were read from (`~raw` lines, to decode offline what is
    /// not decoded here).
    ///
    /// Where the slots are, for the title's character shaders
    /// (`PS_DeferredPedTexturedNC`, from their native code): in the small
    /// buffers and constants of the draw's own table (every word of those
    /// that names a texture view gets a line); in the material record, at
    /// the byte offset the draw's constants (table 1, dword 56) hold at
    /// 0x1c, of the buffer at table 0, dword 160; and in the record at the
    /// byte offset the second root constant holds of the buffer at table 0,
    /// dword 688. A word that is a small number by chance and names a
    /// texture gets a line too.
    #[cfg(feature = "diagnostics")]
    fn slots_text(&self) -> String {
        use std::fmt::Write;
        const MATERIALS: u32 = 160;
        const GLOBAL: u32 = 688;
        const DRAW_CONSTANTS: u32 = 56;
        let wanted = list_slots();
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return String::new();
        };
        let Some(stage) = p
            .stages
            .iter()
            .find(|s| wanted.iter().any(|w| s.shader.hash.starts_with(w.as_str())))
        else {
            return String::new();
        };
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return String::new();
        };
        let t = stage.translated();
        let mut text = String::new();
        let entry = |slot: u8, dwords: u32| -> Option<View> {
            let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(slot)) else {
                return None;
            };
            crate::descriptor::view(table + u64::from(dwords) * 4)
        };
        let mut material = None;
        for u in t
            .used
            .iter()
            .filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler)
        {
            let label = format!("s{}+{}", u.slot, u.table_offset_dwords);
            let Some(view) = entry(u.slot, u.table_offset_dwords) else {
                let _ = write!(text, "\n    ~table {label} no view");
                continue;
            };
            let range = match &view {
                View::Constant(address, size) => Some((*address, u64::from(*size))),
                other => crate::descriptor::host::buffer_range(other),
            };
            match range {
                // A small buffer or constants: its words.
                Some((address, len)) if len <= 2048 => {
                    Self::slot_words(&mut text, heap, &label, address, len as usize);
                    if u.slot == 1 && u.table_offset_dwords == DRAW_CONSTANTS && len >= 0x20 {
                        let mut word = [0u8; 4];
                        if crate::host::read_into((address + 0x1c) as *const u8, &mut word) {
                            material = Some(u32::from_le_bytes(word));
                        }
                    }
                }
                Some(_) => {}
                // A texture read through the table: the title slot it sits in.
                None => {
                    let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(u.slot))
                    else {
                        continue;
                    };
                    match heap.index(table + u64::from(u.table_offset_dwords) * 4) {
                        Some(index) => text.push_str(&Self::slot_line(
                            heap,
                            &format!("table:{label}"),
                            0,
                            index,
                        )),
                        None => {
                            let _ = write!(
                                text,
                                "\n    ~table {label} title=[{}]",
                                view_state(Some(&view))
                            );
                        }
                    }
                }
            }
        }
        let uses = |slot: u8, dwords: u32| {
            t.used.iter().any(|u| {
                u.root == RootType::Table && u.slot == slot && u.table_offset_dwords == dwords
            })
        };
        if let Some(at) = material
            && uses(0, MATERIALS)
            && let Some((base, len)) = entry(0, MATERIALS)
                .as_ref()
                .and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(
                text,
                "\n    ~material record at {at:#x} of the buffer at {base:#x} bytes {len}"
            );
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "M", base + at, 64);
            }
            if at + 1936 + 512 <= len {
                Self::slot_words(&mut text, heap, "M+1936", base + at + 1936, 512);
            }
        }
        if uses(0, GLOBAL)
            && let Some(slot) = t
                .used
                .iter()
                .find(|u| u.root == RootType::Constants)
                .map(|u| u.slot)
            && let Some(Root::Constants(words)) = self.roots_ref(false).get(usize::from(slot))
            && let Some(&at) = words.get(1)
            && let Some((base, len)) = entry(0, GLOBAL)
                .as_ref()
                .and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(
                text,
                "\n    ~root constants {words:08x?}: record at {at:#x} of the buffer at {base:#x} bytes {len}"
            );
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "G", base + at, 64);
            }
        }
        text
    }

    /// Up to 512 bytes of title memory at `address` as hex words (a `~raw`
    /// line), and a `~slot` line for every word of them that names a
    /// texture view in `heap`.
    #[cfg(feature = "diagnostics")]
    fn slot_words(
        text: &mut String,
        heap: &crate::descriptor::Heap,
        label: &str,
        address: u64,
        len: usize,
    ) {
        use std::fmt::Write;
        let mut bytes = vec![0u8; len.min(512) & !3];
        if bytes.is_empty() || !crate::host::read_into(address as *const u8, &mut bytes) {
            let _ = write!(
                text,
                "\n    ~raw {label} at {address:#x} bytes {len}: unreadable"
            );
            return;
        }
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
            .collect();
        let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}:");
        for w in &words {
            let _ = write!(text, " {w:08x}");
        }
        for (i, &index) in words.iter().enumerate() {
            let names = index != 0
                && heap
                    .handle(index)
                    .and_then(crate::descriptor::view)
                    .as_ref()
                    .is_some_and(crate::descriptor::host::is_texture_view);
            if names {
                text.push_str(&Self::slot_line(heap, label, i * 4, index));
            }
        }
    }

    /// One `~slot` line: where the slot number was read (`from`, byte
    /// `at`), what the title's heap holds in slot `index` with the state
    /// of that texture ([`view_state`]), what the host slot was made from,
    /// and what the queue of textures picked by index knows of it.
    #[cfg(feature = "diagnostics")]
    fn slot_line(heap: &crate::descriptor::Heap, from: &str, at: usize, index: u32) -> String {
        let title = heap.handle(index).and_then(crate::descriptor::view);
        let host: String = heap
            .host()
            .and_then(|h| h.describe_slot(index))
            .unwrap_or_else(|| "none".into())
            .chars()
            .take(90)
            .collect();
        let queue = match heap.host() {
            Some(h) => h.texture_slot_state(index, crate::frame::current()),
            None => "no host heap".into(),
        };
        format!(
            "\n    ~slot from={from}+{at:#x} slot={index} title=[{}] host=[{host}] queue=[{queue}]",
            view_state(title.as_ref())
        )
    }

    /// A mesh draw under `VICTORY_MESH_TEST=scissor` rasterises one pixel:
    /// the scissors before it (`on`), the title's after it.
    fn mesh_scissor(&self, list: &HostList, on: bool) {
        if mesh_test() != 2 {
            return;
        }
        if on {
            let one = RECT {
                left: 0,
                top: 0,
                right: 1,
                bottom: 1,
            };
            crate::draw::scissors(list, &vec![one; self.scissors.len().max(1)]);
        } else if !self.scissors.is_empty() {
            crate::draw::scissors(list, &self.scissors);
        }
    }

    /// Runs a mesh dispatch of `x` groups on the host (the title's mesh
    /// programs are one-dimensional).
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, x: u32) {
        self.window = None;
        if self.may_store() {
            list.gather_close();
        }
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", x, 0);
        let ran = mesh_test() != 1
            && mesh_kept(self.pipeline)
            && self.prepare_for(list, false, true)
            && match list.list.cast::<ID3D12GraphicsCommandList6>() {
                Ok(l6) => {
                    #[cfg(feature = "diagnostics")]
                    list.note_op(|| self.op_text(format!("mesh {x}"), false));
                    self.mesh_scissor(list, true);
                    // SAFETY: an open list with everything set.
                    unsafe { l6.DispatchMesh(x, 1, 1) };
                    self.mesh_scissor(list, false);
                    DRAWN.fetch_add(1, Ordering::Relaxed);
                    true
                }
                Err(_) => false,
            };
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// The walls trace (`crate::host::walls_trace`): one log line per
    /// frame with the draws of its main pass (four or more colour targets)
    /// by scissor rectangle, and how often each of the title's culling
    /// programs was dispatched. The title clips what it draws
    /// through a window or door to that opening's rectangle while it holds
    /// the camera to be in a room (run 182, frame 1529: 1,386 draws under
    /// `531 0 1789 1337`); in a launch without the room's walls the same
    /// shot has no such rectangle (run 187, frame 1414). The line shows
    /// the frame in which that changes.
    fn walls_census(&self, p: &HostPipeline, compute: bool) {
        const CULL: [(&str, &str); 9] = [
            ("55679a0547649d0b", "tree"),
            ("89d08e561897d4e5", "tree_imposter"),
            ("9209777e8face9dd", "grass"),
            ("17af15c4015cb4b6", "prop"),
            ("fdd56d97a806bcca", "prop_nocull"),
            ("42f717f1b4d18e94", "simple"),
            ("1c4b3c0547e3e6fa", "slod"),
            ("9146291b38ea9ce1", "meshlet_args"),
            ("42683eebec081520", "depth_pyramid_cpu_occlusion"),
        ];
        type Census = (u64, std::collections::BTreeMap<[i32; 4], u32>, [u32; 9]);
        static CENSUS: std::sync::Mutex<Census> =
            std::sync::Mutex::new((u64::MAX, std::collections::BTreeMap::new(), [0; 9]));
        let frame = crate::frame::current();
        let mut census = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
        if census.0 != frame {
            let draws: u32 = census.1.values().sum();
            if draws > 0 {
                let mut rects: Vec<([i32; 4], u32)> =
                    census.1.iter().map(|(r, n)| (*r, *n)).collect();
                rects.sort_unstable_by(|a, b| b.1.cmp(&a.1));
                let scissors: Vec<String> = rects
                    .iter()
                    .take(5)
                    .map(|(r, n)| format!("{} {} {} {} x{n}", r[0], r[1], r[2], r[3]))
                    .collect();
                let counts = census.2;
                let culling: Vec<String> = CULL
                    .iter()
                    .zip(counts)
                    .filter(|(_, n)| *n > 0)
                    .map(|(c, n)| format!("{}={n}", c.1))
                    .collect();
                tracing::info!(
                    frame = census.0,
                    main_pass_draws = draws,
                    rectangles = rects.len(),
                    scissors = ?scissors,
                    culling = ?culling,
                    "walls trace: the frame's main pass by scissor rectangle, and its culling dispatches"
                );
            }
            census.0 = frame;
            census.1.clear();
            census.2 = [0; 9];
        }
        if compute {
            for (i, c) in CULL.iter().enumerate() {
                if p.stages.iter().any(|s| s.shader.hash.as_str() == c.0) {
                    census.2[i] += 1;
                }
            }
        } else if self.targets.iter().filter(|&&t| t != 0).count() >= 4 {
            let r = self
                .scissors
                .first()
                .map_or([0; 4], |r| [r.left, r.top, r.right, r.bottom]);
            *census.1.entry(r).or_insert(0) += 1;
        }
    }

    /// `VICTORY_DRAW_LOG` (`crate::draw_log`): appends to `list`'s log the
    /// title heap indices of the records `p`'s shaders read through
    /// tables (shader and unordered views; constants carry no entry), all
    /// of one heap, keyed by the pipeline and those records.
    fn log_draw(&self, list: &HostList, p: &HostPipeline, compute: bool) {
        let mut indices: Vec<u32> = Vec::with_capacity(16);
        let mut key = (p.pso.as_raw() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut records = 0u64;
        let mut heap_start = 0u64;
        let mut picked = false;
        for stage in &p.stages {
            let t = stage.translated();
            picked |= !t.host.root_indexed_views.is_empty();
            for u in t.used.iter().filter(|u| {
                u.root == RootType::Table && matches!(u.kind, ResourceType::Srv | ResourceType::Uav)
            }) {
                let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot))
                else {
                    continue;
                };
                let handle = table + u64::from(u.table_offset_dwords) * 4;
                let Some(heap) = self.heap_of(handle) else {
                    continue;
                };
                if heap.start != heap_start {
                    // One heap image a draw (the title binds one view heap).
                    if heap_start != 0 {
                        continue;
                    }
                    let Some(va) = heap.records_gpu() else {
                        continue;
                    };
                    (heap_start, records) = (heap.start, va);
                }
                let Some(index) = heap.index(handle) else {
                    continue;
                };
                key = (key ^ handle).wrapping_mul(0x100_0000_01B3);
                indices.push(index);
            }
        }
        let mut log = list.draw_log();
        if log.draw(key, records, &indices) {
            log.counts[2] += u32::from(INDIRECT.get());
            log.counts[3] += u32::from(picked);
        }
    }

    fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        if compute {
            &self.compute
        } else {
            &self.graphics
        }
    }

    /// `VICTORY_RECORD_BUFFERS` (stage 2a's slim walk): a table buffer the
    /// shader reads by its record. Read through a window
    /// (`record_windows::route`), its bytes are brought up to date where
    /// they are a copy and nothing is made; else the shader reads the view
    /// at its slot, which is made here as any table entry's.
    fn record_entry(&self, list: &HostList, u: &UsedResource, compute: bool) {
        budget!(TabEntry);
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return;
        };
        let handle = table + u64::from(u.table_offset_dwords) * 4;
        let Some(heap) = self.heap_of(handle) else {
            return;
        };
        let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
            return;
        };
        // SAFETY: a descriptor slot in title memory (32 bytes, in the heap).
        let words = unsafe { (handle as *const [u32; 8]).read_unaligned() };
        let route = crate::record_windows::route_on_card(heap, host, words, index);
        crate::record_windows::note_route(&words, route);
        let copy =
            crate::descriptor::view(handle).and_then(|v| crate::descriptor::host::buffer_copy(&v));
        if let victory_shader::emit::RecordRoute::Window { table } = route {
            if let Some((shadow, address, len)) = copy {
                crate::record_windows::note_copy(&words, table, shadow.gpu(address));
                shadow.refresh(list, address, len);
            }
            crate::record_windows::note_seen(handle, words);
            // Verifying, the slot the shader compares the window with, and
            // its mark: the shader reads it only where the host made it for
            // this record (else the null slot).
            if victory_shader::emit::record_buffers_verify_on() {
                let made = index < host.count() && self.table_entry(list, u, compute);
                crate::record_windows::verify::slot(index, &words, made);
            }
            return;
        }
        // At its slot: made as before (with the buffer's copy, if it has
        // none yet: C4-3 may then hold it in the table for later draws).
        let past_cap = index >= host.count();
        crate::record_windows::note_slot(copy.is_none(), !past_cap);
        // Verifying: not the record's mark (a mark left from a window route
        // would read as the routes disagreeing).
        if victory_shader::emit::record_buffers_verify_on() {
            crate::descriptor::host::record_views::mark_store(index, !words[7]);
        }
        if !past_cap {
            self.table_entry(list, u, compute);
        }
    }

    /// `VICTORY_RECORD_BUFFERS`: whether the table buffer `u` is read
    /// through a window (else at its slot).
    fn record_windowed(&self, u: &UsedResource, compute: bool) -> bool {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return false;
        };
        let handle = table + u64::from(u.table_offset_dwords) * 4;
        let Some(heap) = self.heap_of(handle) else {
            return false;
        };
        let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
            return false;
        };
        // SAFETY: a descriptor slot in title memory (32 bytes, in the heap).
        let words = unsafe { (handle as *const [u32; 8]).read_unaligned() };
        // As `record_entry` routes it (`route_on_card`), not counted again.
        matches!(
            crate::record_windows::route(host, words, index),
            victory_shader::emit::RecordRoute::Window { .. }
        ) && (heap.records_gpu().is_some() || cfg!(test))
    }

    /// Makes the table entry `u` reads at its slot; whether a view was made
    /// (or found up to date) there.
    fn table_entry(&self, list: &HostList, u: &UsedResource, compute: bool) -> bool {
        budget!(TabEntry);
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return false;
        };
        let handle = table + u64::from(u.table_offset_dwords) * 4;
        let Some(heap) = self.heap_of(handle) else {
            return false;
        };
        let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
            return false;
        };
        // `VICTORY_RECORD_VIEWS`: the card finds the view by its record; the
        // sync made its entry. Only readable here.
        if host.has_entries() && crate::descriptor::host::record_views::sync_makes() {
            budget!(TabEntryViews);
            record_view_readable(list, host, index, handle, u.kind);
            return false;
        }
        let made = if host.has_entries() && crate::descriptor::host::entries::readonly() {
            host.draw_slot(index, handle)
        } else {
            host.mirror_title(index, handle, true)
        };
        if let Some(view) = made {
            #[cfg(feature = "diagnostics")]
            let _site = crate::readable_once::at_site(4);
            readable(
                list,
                u.kind,
                &view,
                Some(index),
                Some(crate::descriptor::record_words(handle)),
            );
            // `VICTORY_DRAW_LOG_CHECK`: the walk's read, for the card's marks.
            crate::record_textures::walked(&view);
            // Up to date by this draw: not the texture pass's to make.
            if crate::descriptor::host::is_texture_view(&view) {
                host.texture_slot_tabled(index, true);
            } else {
                host.buffer_slot_tabled(index);
            }
            return true;
        }
        false
    }

    /// The descriptors a shader reads through tables. Tables holding a
    /// constant buffer are made afresh for the draw in dynamic slots, with
    /// the constant data copied to upload memory when the list is
    /// submitted: the host wants constant buffers 256-byte aligned, the
    /// console only 16. Returns those tables' new byte offsets by root
    /// parameter; the other tables' slots are made from the title's.
    ///
    /// Within a list, the same table holding the same descriptors is made
    /// once: its constant data is copied at submission either way, and the
    /// big tables the world binds would otherwise take hundreds of slots per
    /// draw, wrapping the dynamic slots onto lists not yet submitted.
    ///
    /// `half`: the table descriptors the shader moves sixteen bits a
    /// channel as unsigned integers (`HostShader::half_views`,
    /// `VICTORY_HALVES_AS_BITS`). A table with a 16-bit float or signed
    /// buffer view at one of them is made afresh, with that view in the
    /// unsigned format of the same layout (`descriptor::host::half_view`):
    /// the title's own slot keeps its format for shaders that read floats.
    pub(crate) fn tables(
        &mut self,
        list: &HostList,
        used: &[UsedResource],
        indexed: &[RootIndexedView],
        half: &[(u8, u32)],
        compute: bool,
        roots: (&[u8], &[u8], &[u8]),
    ) -> Vec<(u8, u32)> {
        budget!(Tables);
        // `VICTORY_FRONT_CACHE` (P4): scratch vectors from this thread's
        // pools, given back on every way out (`crate::front_cache::Scratch`).
        let fc = crate::front_cache::on();
        // `VICTORY_REPLAY_CACHE` (#1): a hit's views from its table's kept ones.
        let fc_replay = crate::replay_cache::on();
        let tables = |u: &&UsedResource| u.root == RootType::Table;
        // `VICTORY_T2_CENSUS` (`crate::t2census`): every descriptor read
        // through a table, by its title slot.
        #[cfg(feature = "diagnostics")]
        if crate::t2census::on() {
            for u in used.iter().filter(tables) {
                if let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot))
                {
                    let at = table + u64::from(u.table_offset_dwords) * 4;
                    crate::t2census::bound(table, at, u.kind, u.dwords);
                }
            }
        }
        // `VICTORY_RECORD_ROOTS` (`crate::record_roots`): the table resources
        // the shader reads through root views; with `VICTORY_ROOTS_K` / `_P`
        // the table work for them is left out.
        let rooted = |kind: ResourceType, slot: fn(usize) -> u8, on: bool, list: &[u8]| {
            let mut v: Vec<*const UsedResource> = Vec::new();
            if on {
                for (k, u) in used
                    .iter()
                    .filter(|u| u.root == RootType::Table && u.kind == kind)
                    .take(16)
                    .enumerate()
                {
                    if list.contains(&slot(k)) {
                        v.push(std::ptr::from_ref(u));
                    }
                }
            }
            v
        };
        let k_rooted = rooted(
            ResourceType::Cbv,
            crate::record_roots::cbv_slot,
            crate::record_roots::k_on(),
            roots.0,
        );
        let p_rooted = rooted(
            ResourceType::Srv,
            crate::record_roots::srv_slot,
            crate::record_roots::p_on(),
            roots.1,
        );
        // `VICTORY_RECORD_BUFFERS` (stage 2a): the table buffers the shader
        // reads by record (`crate::record_windows`), by place.
        let rec_rooted = rooted(
            ResourceType::Srv,
            |k| k as u8,
            crate::record_windows::on(),
            roots.2,
        );
        // A table every entry of which is a rooted constant buffer or a
        // buffer read through a window needs no host slot of its own: it is
        // read at its title slots wherever they are, past the host's cap too.
        // One with a buffer read at its slot (not held in the C4 table, its
        // check failed, ...) is made as before: afresh past the cap.
        let card_table = |slot: u8| {
            if rec_rooted.is_empty() {
                return false;
            }
            used.iter()
                .filter(tables)
                .filter(|u| u.slot == slot)
                .all(|u| {
                    let at = std::ptr::from_ref(u);
                    k_rooted.contains(&at)
                        || (rec_rooted.contains(&at) && self.record_windowed(u, compute))
                })
        };
        let mut fresh = crate::front_cache::scratch(fc, &crate::front_cache::FRESH);
        fresh.extend(
            used.iter()
                .filter(tables)
                .filter(|u| u.kind == ResourceType::Cbv)
                .filter(|u| !k_rooted.contains(&std::ptr::from_ref(*u)))
                .map(|u| u.slot),
        );
        if !k_rooted.is_empty() {
            let mut kept: Vec<u8> = k_rooted
                .iter()
                // SAFETY: pointers into `used`, alive for this call.
                .map(|&u| unsafe { (*u).slot })
                .filter(|s| !fresh.contains(s))
                .collect();
            kept.sort_unstable();
            kept.dedup();
            for _ in kept {
                crate::record_roots::note_kept();
            }
        }
        // `VICTORY_HALVES_AS_BITS`: a table with a 16-bit float or signed
        // buffer view where the shader moves halves is made afresh, with
        // that view in the unsigned format of the same layout.
        for &(slot, at) in half {
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            let view = crate::descriptor::view(table + u64::from(at) * 4);
            #[cfg(feature = "diagnostics")]
            crate::descriptor::host::half_note(slot, at, view.as_ref());
            let Some(view) = view else {
                continue;
            };
            if crate::descriptor::host::half_view(&view).is_some() {
                if !fresh.contains(&slot) {
                    fresh.push(slot);
                }
            } else if let Some(format) = crate::descriptor::host::half_inexact(&view) {
                once!(
                    format,
                    "a shader moves a buffer's 16-bit channels as integers through a view whose values the console converts: they are read and written unconverted"
                );
            }
        }
        // Tables reaching past a host heap smaller than the title's (the
        // host's limit, 1,000,000 views on NVIDIA) are made afresh too: the
        // title's slots there have no host slot of their own.
        // Each table once (the walk reads each record's words).
        let mut card = crate::front_cache::scratch(fc, &crate::front_cache::CARD);
        for u in used.iter().filter(tables) {
            if fresh.contains(&u.slot) {
                continue;
            }
            let is_card = match card.iter().find(|c| c.0 == u.slot) {
                Some(c) => c.1,
                None => {
                    let c = card_table(u.slot);
                    card.push((u.slot, c));
                    c
                }
            };
            if is_card {
                continue;
            }
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
                continue;
            };
            let end = table + u64::from(u.table_offset_dwords) * 4;
            let Some(heap) = self.heap_of(table) else {
                continue;
            };
            let (Some(host), Some(index)) = (heap.host(), heap.index(end)) else {
                continue;
            };
            // With entries and R2.4 a table past the host's cap is read at
            // its title slots as any other (`HostHeap::slots`).
            let limit = if host.has_entries() && crate::descriptor::host::entries::record_tables() {
                host.slots()
            } else {
                host.count()
            };
            if index >= limit {
                fresh.push(u.slot);
            }
        }
        fresh.sort_unstable();
        fresh.dedup();
        // `VICTORY_T2_CENSUS`: tables read at their title slots, and their
        // length (what T2 would make in dynamic slots instead).
        #[cfg(feature = "diagnostics")]
        if crate::t2census::readers_on() {
            let mut at_title: Vec<(u8, u32)> = Vec::new();
            for u in used.iter().filter(tables) {
                if fresh.contains(&u.slot) {
                    continue;
                }
                let k = u.table_offset_dwords / 8 + 1;
                match at_title.iter_mut().find(|s| s.0 == u.slot) {
                    Some(s) => s.1 = s.1.max(k),
                    None => at_title.push((u.slot, k)),
                }
            }
            for (_, n) in at_title {
                crate::t2census::table_bind(false, n);
            }
        }
        // `VICTORY_REUSE_COUNT`: each table read at its title slots, by its
        // address, length and records, against the two frames before (route
        // B: what a home made once would carry; plan note §2).
        if crate::reuse_count::on() {
            let mut at_title: Vec<(u8, u32)> = Vec::new();
            for u in used.iter().filter(tables) {
                if fresh.contains(&u.slot) {
                    continue;
                }
                let k = u.table_offset_dwords / 8 + 1;
                match at_title.iter_mut().find(|s| s.0 == u.slot) {
                    Some(s) => s.1 = s.1.max(k),
                    None => at_title.push((u.slot, k)),
                }
            }
            for (slot, n) in at_title {
                if let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) {
                    let mut words = Vec::with_capacity(n as usize * 2 + 2);
                    words.push(table);
                    words.push(u64::from(n));
                    for k in 0..n {
                        // SAFETY: descriptor slots in title memory: the
                        // table's used entries lie in the heap (checked
                        // above), and its records are consecutive.
                        let r = unsafe {
                            ((table + u64::from(k) * 32) as *const [u32; 3]).read_unaligned()
                        };
                        words.push(u64::from(r[0]) | u64::from(r[1]) << 32);
                        words.push(u64::from(r[2]));
                    }
                    crate::reuse_count::note(
                        crate::reuse_count::Kind::TitleTable,
                        crate::reuse_count::key(&words),
                    );
                }
            }
        }
        for u in used.iter().filter(tables) {
            if !fresh.contains(&u.slot) {
                let at = std::ptr::from_ref(u);
                if rec_rooted.contains(&at) {
                    self.record_entry(list, u, compute);
                    continue;
                }
                if k_rooted.contains(&at) || p_rooted.contains(&at) {
                    crate::record_roots::note_unmade();
                    continue;
                }
                self.table_entry(list, u, compute);
            }
        }
        drop(card);
        let mut made = Vec::with_capacity(fresh.len());
        for &slot in fresh.iter() {
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            // From this thread's pool (P4), not a new vector a table.
            let mut held = crate::front_cache::scratch(fc, &crate::front_cache::USED);
            held.extend(
                used.iter()
                    .filter(tables)
                    .filter(|u| u.slot == slot)
                    .map(std::ptr::from_ref),
            );
            // SAFETY: each pointer is from a reference into `used`, alive
            // for this call; `*const T` and `&T` share a layout.
            let entries: &[&UsedResource] =
                unsafe { std::slice::from_raw_parts(held.as_ptr().cast(), held.len()) };
            let Some(heap) = self.heap_of(table) else {
                continue;
            };
            if heap.samplers() || (table - heap.start) % 32 != 0 {
                continue;
            }
            let Some(host) = heap.host() else {
                continue;
            };
            let mut selected = crate::front_cache::scratch(fc, &crate::front_cache::SELECTED);
            selected.extend(
                indexed
                    .iter()
                    .filter(|index| index.table_slot == slot)
                    .map(|index| {
                        let constant = self.user_value(
                            compute,
                            index.constant_slot,
                            RootType::Constants,
                            index.constant_dword,
                        );
                        // The shader adds i32 byte offsets and shifts by 5.
                        index.byte_offset.wrapping_add(constant << index.shift) / 32
                    }),
            );
            // `VICTORY_HALVES_AS_BITS`: the descriptors the shader moves
            // halves through are made too (they may lie past the range
            // starts the entries give), and the table is another one than
            // the same records made for a shader that reads the title's
            // formats.
            let halved_slot = half.iter().any(|&(s, _)| s == slot);
            selected.extend(
                half.iter()
                    .filter(|&&(s, _)| s == slot)
                    .map(|&(_, at)| at / 8),
            );
            selected.sort_unstable();
            selected.dedup();
            let n = entries
                .iter()
                .map(|u| u.table_offset_dwords / 8)
                .chain(selected.last().copied())
                .max()
                .unwrap_or(0)
                + 1;
            #[cfg(feature = "diagnostics")]
            if crate::t2census::readers_on() {
                crate::t2census::table_bind(true, n);
            }
            if crate::t2bind::on() {
                crate::t2bind::table(slot, n, entries, &selected);
            }
            let last = table.checked_add(u64::from(n - 1) * 32);
            if n > host.dynamic_slots() || last.and_then(|handle| heap.index(handle)).is_none() {
                once!(slot, n, "fresh descriptor table exceeds the available span");
                continue;
            }
            // `VICTORY_HOMES` (`crate::descriptor::host::homes`): the table
            // the title's filler wrote was made in a run of our ring when
            // the filler returned; bound there, with its constants refreshed
            // and its entries made readable as for a table found again.
            // (Not a table a shader moves halves through: its home holds the
            // title's formats, `VICTORY_HALVES_AS_BITS`.)
            if halved_slot && crate::descriptor::host::homes::on() {
                crate::descriptor::host::homes::skipped_halved();
            }
            if crate::descriptor::host::homes::on()
                && !halved_slot
                && let Some(title) = heap.index(table)
                && let Some(first) = crate::descriptor::host::homes::bind(
                    host,
                    table,
                    title,
                    n,
                    &mut self.homes_held,
                )
            {
                let mut records = crate::front_cache::scratch(fc, &crate::front_cache::RECORDS);
                // SAFETY: descriptor slots in title memory (the last one is
                // in the heap, checked above).
                records.extend((0..n).map(|k| unsafe {
                    ((table + u64::from(k) * 32) as *const [u32; 3]).read_unaligned()
                }));
                table_again(
                    list,
                    table,
                    n,
                    entries,
                    &selected,
                    None,
                    &records,
                    Some(title),
                );
                made.push((slot, host.table_offset(first)));
                continue;
            }
            // R2.4 (`VICTORY_RECORD_TABLES`, toggled!, with entries;
            // cpath/C2-RECORD-INDEX.md §10): the table is read at its title
            // slots through the slot table, each record's entry made once
            // and its constants viewed in their host copies, instead of made
            // afresh in dynamic slots. A table with a constant that cannot
            // be read in place is made as before.
            if host.has_entries()
                && crate::descriptor::host::entries::record_tables()
                && !halved_slot
                && let Some(title) = heap.index(table).filter(|first| first + n <= host.slots())
            {
                let key_span = budget_span!(TabRecordKey);
                // SAFETY: descriptor slots in title memory (the last one is
                // in the heap, checked above).
                let mut records = crate::front_cache::scratch(fc, &crate::front_cache::RECORDS);
                records.extend((0..n).map(|k| unsafe {
                    ((table + u64::from(k) * 32) as *const [u32; 3]).read_unaligned()
                }));
                // SAFETY: `[u32; 3]` has no padding.
                let bytes = unsafe {
                    std::slice::from_raw_parts(records.as_ptr().cast::<u8>(), records.len() * 12)
                };
                let key = (table, n, crate::bytes::content_hash(bytes));
                let hit = self
                    .title_tables
                    .get(&key)
                    .is_some_and(|was| *was == *records);
                drop(key_span);
                if hit {
                    budget!(TabRecordHit);
                    let resolved = fc_replay.then(|| self.resolved.entry(key).or_default());
                    table_again(
                        list,
                        table,
                        n,
                        entries,
                        &selected,
                        resolved,
                        &records,
                        Some(title),
                    );
                    crate::descriptor::host::entries::TABLE_COUNTS[9]
                        .fetch_add(1, Ordering::Relaxed);
                    made.push((slot, title * 32));
                    continue;
                }
                let bound = {
                    budget!(TabRecord);
                    record_table(list, host, table, title, n, entries, &selected)
                };
                if bound {
                    self.title_tables.insert(key, records.keep());
                    made.push((slot, title * 32));
                    continue;
                }
            }
            // A large table is made to the longest length shaders read it to,
            // and serves shorter reads of the same records
            // (`crate::large_tables`, off by default).
            let read = n;
            let large =
                n >= crate::large_tables::LARGE && crate::large_tables::on() && !halved_slot;
            let n = if large {
                crate::large_tables::longest(table, n, |most| {
                    most <= host.dynamic_slots()
                        && heap.index(table + u64::from(most - 1) * 32).is_some()
                })
            } else {
                n
            };
            // `VICTORY_TABLES_TRIM`: the slots before the first entry
            // shaders read are not taken; the table's handle (`base`) points
            // that many slots before the run. (Not for large tables, whose
            // runs serve shorter reads of the same records.) The lead is in
            // the key: the same records bound for a shader that reads from an
            // earlier slot must not find a run whose slots before its lead
            // were never filled (they are another table's).
            let lead = if large || !crate::descriptor::host::tables_trim() {
                0
            } else {
                entries
                    .iter()
                    .map(|u| u.table_offset_dwords / 8)
                    .chain(selected.first().copied())
                    .min()
                    .unwrap_or(0)
                    .min(n - 1)
            };
            let key_span = budget_span!(TabKey);
            // SAFETY: descriptor slots in title memory (the last one is in
            // the heap, checked above or by `longest`).
            let mut records = crate::front_cache::scratch(fc, &crate::front_cache::RECORDS);
            records.extend((0..n).map(|k| unsafe {
                ((table + u64::from(k) * 32) as *const [u32; 3]).read_unaligned()
            }));
            #[cfg(feature = "diagnostics")]
            crate::ecl_async::hash::read(list, crate::ecl_async::hash::Kind::Records, table, n);
            // The table and what its entries hold (record words).
            // XXH3 and then the words compared (Belobug b41f3f3f), or as before
            // a SipHash alone.
            let quick = crate::once_per_list::table_hash();
            let key = if quick {
                // SAFETY: `[u32; 3]` has no padding.
                let bytes = unsafe {
                    std::slice::from_raw_parts(records.as_ptr().cast::<u8>(), records.len() * 12)
                };
                (table, n, crate::bytes::content_hash(bytes))
            } else {
                use std::hash::{Hash, Hasher};
                let mut h = std::collections::hash_map::DefaultHasher::new();
                for record in records.iter() {
                    record.hash(&mut h);
                }
                (table, n, u128::from(h.finish()))
            };
            let key = (key.0, key.1, key.2 ^ u128::from(lead) << 104);
            // `VICTORY_HALVES_AS_BITS`: another table than the same records
            // made for a shader that reads them in the title's formats.
            let key = if halved_slot {
                use std::hash::{Hash, Hasher};
                let mut h = std::collections::hash_map::DefaultHasher::new();
                half.iter()
                    .filter(|&&(s, _)| s == slot)
                    .for_each(|p| p.hash(&mut h));
                (key.0, key.1, key.2 ^ (u128::from(h.finish() | 1) << 64))
            } else {
                key
            };
            // How many of these repeat a frame before's, and the time the
            // rest of this table takes (`VICTORY_REUSE_COUNT`).
            let _timed = crate::reuse_count::on().then(|| {
                let seen = crate::reuse_count::note(
                    if compute {
                        crate::reuse_count::Kind::ComputeTable
                    } else {
                        crate::reuse_count::Kind::GraphicsTable
                    },
                    crate::reuse_count::key(&[
                        key.0,
                        u64::from(key.1),
                        key.2 as u64,
                        (key.2 >> 64) as u64,
                    ]),
                );
                let (mut cbv, mut texture) = (false, false);
                for k in 0..n {
                    match crate::descriptor::view(table + u64::from(k) * 32) {
                        Some(View::Constant(..)) => cbv = true,
                        Some(v) if v.is_buffer() => {}
                        Some(_) => texture = true,
                        None => {}
                    }
                }
                let class = if texture {
                    crate::reuse_count::Class::WithTexture
                } else if cbv {
                    crate::reuse_count::Class::WithCbv
                } else {
                    crate::reuse_count::Class::BufferOnly
                };
                crate::reuse_count::Timed::new(class, seen)
            });
            let tight = tables_tight();
            let found = if tight {
                self.fresh_tight.get(&key)
            } else {
                self.fresh_tables.get(&key)
            };
            let found = found.filter(|(_, was, _)| !quick || *was == *records);
            // `VICTORY_AGAIN_SETTLED`: the tag the table settled with, from
            // the value the lookup loaded (none for large tables' sharing).
            let tag = found.and_then(|&(_, _, tag)| tag);
            let cached = found.is_some();
            let hit = found.map(|&(first, _, _)| first).or_else(|| {
                let made = self.large_tables.get(&table).filter(|_| large)?;
                crate::large_tables::shared(made, &records[..read as usize])
            });
            drop(key_span);
            if let Some(first) = hit {
                budget!(TabHit);
                let resolved = fc_replay.then(|| self.resolved.entry(key).or_default());
                let title_first = heap.index(table).filter(|first| first + n <= host.slots());
                let settling =
                    (settled_on() && cached).then(|| Settled::now(list, entries, &selected));
                let skip = match (settling, tag) {
                    (Some(now), Some(was)) => settled_match(&now, &was),
                    (Some(_), None) => {
                        settled_count(SettledCount::NoTag);
                        false
                    }
                    _ => false,
                };
                if skip && !settled_verify() {
                    settled_count(SettledCount::Skipped);
                    table_again_constants(list, table, n, resolved, &records);
                } else {
                    let pure = settling.map(|_| PURE.replace(true));
                    table_again(
                        list,
                        table,
                        n,
                        entries,
                        &selected,
                        resolved,
                        &records,
                        title_first,
                    );
                    if let Some(before) = pure {
                        let pure = PURE.replace(before);
                        if skip {
                            // Verify: the skipped calls would all have
                            // passed over.
                            settled_count(if pure {
                                SettledCount::Verified
                            } else {
                                SettledCount::Mismatch
                            });
                        } else {
                            self.settle(key, tight, list, settling, pure);
                        }
                    }
                }
                made.push((slot, host.table_offset(first)));
                continue;
            }
            budget!(TabFill);
            let Some(first) = host.dynamic(n - lead) else {
                // No room: the draw must not run with the title's own
                // offsets (slots never made for it); `bind` drops it.
                made.push((slot, u32::MAX));
                continue;
            };
            if lead > 0 {
                use std::sync::atomic::Ordering::Relaxed;
                crate::descriptor::host::TRIMMED[0].fetch_add(1, Relaxed);
                crate::descriptor::host::TRIMMED[1].fetch_add(u64::from(lead), Relaxed);
            }
            // (Dynamic slots follow the title's, so `first` is past `lead`.)
            let base = first - lead;
            // `VICTORY_SLOTS_WAIT`: the slots are filled below from the
            // title's slots as they are now. If the title changed the
            // records while this table waited for slots, the table is not
            // kept under the records read before the wait: a later table
            // with those records would replay views made from the new ones
            // (gpu 12-01, run 989: the ladder by the stairs showed another
            // texture from the world's first frames, when the waits fell).
            let keep = !crate::descriptor::host::waited()
                || (0..n).all(|k| {
                    // SAFETY: descriptor slots in title memory, as above.
                    let now = unsafe {
                        ((table + u64::from(k) * 32) as *const [u32; 3]).read_unaligned()
                    };
                    now == records[k as usize]
                })
                || {
                    crate::descriptor::host::changed_in_wait();
                    false
                };
            if keep && large {
                let value = (
                    base,
                    if quick { records.to_vec() } else { Vec::new() },
                    None,
                );
                if tight {
                    self.fresh_tight.insert(key, value);
                } else {
                    self.fresh_tables.insert(key, value);
                }
                self.large_tables
                    .entry(table)
                    .or_default()
                    .push((records.keep(), first));
            } else if keep {
                let value = (base, if quick { records.keep() } else { Vec::new() }, None);
                if tight {
                    self.fresh_tight.insert(key, value);
                } else {
                    self.fresh_tables.insert(key, value);
                }
            }
            self.dynamic
                .push((std::ptr::from_ref(heap) as usize, host.id, first, n - lead));
            // The title's own slots of this table: what the draw reads of
            // them it brings up to date here, in the dynamic slots.
            let title_first = heap.index(table).filter(|first| first + n <= host.slots());
            // `VICTORY_TABLE_VIEWS`: the table's buffer views from this
            // thread's kept views, copied in one call when it is done.
            let mut batch = host.table_batch();
            #[cfg(feature = "diagnostics")]
            let mut metered =
                crate::descriptor::host::mirror_meter::TableMeter::new(title_first.is_some());
            // The whole range: a shader may index past the entries its
            // used-resource list names (descriptor arrays).
            let aligned = crate::port_cbv::aligned();
            // `VICTORY_TABLES_TIGHT`: each slot's used resource placed once
            // (the first that names it, as `find` takes), not looked for
            // among the table's entries at every slot.
            // From the pool too; a null pointer is a slot with none.
            let by_k = tight.then(|| {
                let mut v = crate::front_cache::scratch(fc, &crate::front_cache::USED);
                v.resize(n as usize, std::ptr::null());
                for &u in entries {
                    if let Some(at) = v.get_mut((u.table_offset_dwords / 8) as usize)
                        && at.is_null()
                    {
                        *at = std::ptr::from_ref(u);
                    }
                }
                v
            });
            for k in lead..n {
                let index = base + k;
                let used = match &by_k {
                    // SAFETY: null or from a reference into `used`.
                    Some(v) => unsafe { v[k as usize].as_ref() },
                    None => entries
                        .iter()
                        .find(|u| u.table_offset_dwords / 8 == k)
                        .copied(),
                };
                if aligned {
                    // Renderer port 5, aligned: no rows early unless an
                    // aligned view is made below.
                    host.set_cbv_rows(index, 0);
                }
                // `VICTORY_FILL_CURRENT` (T1 step 2): a texture view this
                // list made readable already, copied from its entry with
                // nothing asked (a table outside the title's slots, read
                // as a shader resource).
                if title_first.is_none()
                    && used.map_or_else(
                        || selected.binary_search(&k).is_ok(),
                        |u| u.kind == ResourceType::Srv,
                    )
                    && batch.as_mut().is_some_and(|b| {
                        host.index_current(
                            b,
                            list,
                            index,
                            table + u64::from(k) * 32,
                            TESTED_DEPTH.get().0,
                        )
                    })
                {
                    continue;
                }
                #[cfg(feature = "diagnostics")]
                metered.entry(crate::descriptor::view(table + u64::from(k) * 32).as_ref());
                // Whether the title slot's entry could have been copied
                // instead (an entry-copy fill's go/no-go; diagnostics).
                #[cfg(feature = "diagnostics")]
                if let Some(title) = title_first
                    && host.has_entries()
                {
                    let handle = table + u64::from(k) * 32;
                    let kind = match crate::descriptor::view(handle) {
                        Some(View::Constant(..)) => Some(0),
                        Some(v) if crate::descriptor::host::is_texture_view(&v) => Some(1),
                        Some(v) if v.is_buffer() => Some(2),
                        Some(_) => Some(3),
                        None => None,
                    };
                    if let Some(kind) = kind {
                        crate::descriptor::host::note_fill_ready(
                            kind,
                            host.entry_readiness(title + k, handle),
                        );
                    }
                }
                // (With the view's 8-byte key, of the same read of the slot:
                // `VICTORY_TABLE_KEY8`'s kept views are found by it.)
                let keyed = crate::descriptor::view_keyed(table + u64::from(k) * 32);
                let key = keyed.as_ref().map(|(key, _)| *key);
                match keyed.map(|(_, view)| view) {
                    Some(View::Constant(address, size)) => {
                        // Read where it is, in the queue's order
                        // (`crate::cbv_in_place`); else filled.
                        if let Some(title) = title_first {
                            host.buffer_slot_tabled(title + k);
                        }
                        let placed = {
                            budget!(TabFillPlace);
                            crate::cbv_in_place::place(list, address, size)
                        };
                        if let Some((gpu, buffer)) = placed {
                            if crate::port_cbv::on() {
                                // Renderer port 5: read as raw bytes (raw
                                // views are made in their buffer: never the
                                // ring's, `cbv_in_place::readable_here`).
                                match &buffer {
                                    Some(buffer) => {
                                        host.constant_raw(index, buffer, gpu, size, true)
                                    }
                                    None => host.make_null(index),
                                }
                                crate::port_cbv::in_place();
                            } else if aligned {
                                // Renderer port 5, aligned: a view on 256
                                // bytes below, the shader adding the rows.
                                host.constant_aligned(index, gpu, size, buffer);
                                crate::port_cbv::in_place();
                            } else {
                                host.constant_in(index, gpu, size, buffer);
                            }
                            continue;
                        }
                        if crate::port_cbv::on() {
                            match list.fill_scratch_raw(address as *const u8, u64::from(size)) {
                                Some((buffer, offset)) => {
                                    // SAFETY: a live buffer.
                                    let gpu = unsafe { buffer.GetGPUVirtualAddress() } + offset;
                                    host.constant_raw(index, &buffer, gpu, size, false);
                                    crate::port_cbv::filled();
                                }
                                None => host.make_null(index),
                            }
                            continue;
                        }
                        let Some(gpu) = list.fill_scratch(address as *const u8, u64::from(size))
                        else {
                            host.make_null(index);
                            continue;
                        };
                        host.constant_at(index, gpu, size);
                    }
                    Some(view) => {
                        // `VICTORY_FILL_INDEX` (T1): a texture or buffer
                        // view copied from its entry (the entry and its
                        // state word, for `VICTORY_FILL_CURRENT`'s stamp);
                        // else a buffer view from this thread's kept views.
                        // `VICTORY_HALVES_AS_BITS`: where the shader moves
                        // halves, the unsigned twin of the title's view, made
                        // here (an entry or a kept view holds the title's
                        // format).
                        let shown = (halved_slot && half.contains(&(slot, k * 8)))
                            .then(|| crate::descriptor::host::half_view(&view))
                            .flatten();
                        let entry = if shown.is_some() {
                            None
                        } else {
                            batch.as_mut().and_then(|b| {
                                host.index_copy(b, list, index, &view, table + u64::from(k) * 32)
                            })
                        };
                        let kept = shown.is_none()
                            && (entry.is_some()
                                || batch.as_mut().is_some_and(|b| {
                                    host.table_view(
                                        b,
                                        list,
                                        index,
                                        &view,
                                        table + u64::from(k) * 32,
                                        key,
                                    )
                                }));
                        if !kept {
                            host.make_at(index, shown.as_ref().unwrap_or(&view));
                        }
                        let kind = used.map(|u| u.kind).or_else(|| {
                            selected
                                .binary_search(&k)
                                .ok()
                                .and_then(|_| view_kind(&view))
                        });
                        if let Some(kind) = kind {
                            budget!(TabFillReadable);
                            #[cfg(feature = "diagnostics")]
                            let _site = crate::readable_once::at_site(2);
                            let ready = readable(
                                list,
                                kind,
                                &view,
                                title_first.map(|t| t + k),
                                Some(crate::descriptor::record_words(table + u64::from(k) * 32)),
                            );
                            // `VICTORY_FILL_CURRENT`: the entry stands for
                            // it in this list until a state moves.
                            if ready
                                && kind == ResourceType::Srv
                                && let Some((e, state)) = entry
                                && crate::descriptor::host::fill_index::current_on()
                            {
                                crate::descriptor::host::fill_index::stamp(list, e, state);
                            }
                        }
                        // The title's slot is a table's: out of the queue
                        // of textures picked by index if the draw read it
                        // (its texture is up to date now), and made in
                        // place as the texture pass would have made it,
                        // for a shader that picks it by index all the same.
                        if let Some(title) = title_first {
                            if crate::descriptor::host::is_texture_view(&view) {
                                host.texture_slot_tabled(title + k, kind.is_some());
                                if kind.is_some() {
                                    let handle = table + u64::from(k) * 32;
                                    // `VICTORY_FILL_READONLY` (re-audit
                                    // 11-29, off): with entries and the
                                    // read-only slot words, the title slot
                                    // is made for the draw as `table_entry`
                                    // makes it (one atomic load when its
                                    // entry is ready), not by `entry_write`
                                    // and the heap-wide `Entries` lock on
                                    // every fill (683/691: +4 us a table).
                                    if host.has_entries()
                                        && crate::descriptor::host::entries::readonly()
                                        && fill_readonly()
                                    {
                                        let _ = host.draw_slot(title + k, handle);
                                    } else {
                                        host.mirror_title(title + k, handle, true);
                                    }
                                }
                            } else {
                                host.buffer_slot_tabled(title + k);
                            }
                        }
                    }
                    None => {
                        host.make_null(index);
                        if used.is_some() {
                            once!(slot, "a table entry without a view");
                        }
                    }
                }
            }
            if let Some(batch) = batch {
                host.table_done(batch);
            }
            made.push((slot, host.table_offset(base)));
        }
        made
    }

    /// The first draws, at debug level: what they bind and read
    /// (diagnostics builds).
    #[cfg(feature = "diagnostics")]
    fn trace(&self, kind: &str, count: u32, first: u32) {
        static TRACED: AtomicU64 = AtomicU64::new(0);
        if !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let listed = crate::capture::listed(crate::queue::presented() + 1);
        let logged = listed || TRACED.fetch_add(1, Ordering::Relaxed) < 64;
        let targets: Vec<String> = self
            .targets
            .iter()
            .filter_map(|&t| crate::resource::host_made(t as This))
            .map(|t| {
                let d = crate::desc_cache::resource_desc!(&t);
                format!("{}x{} f{}", d.Width, d.Height, d.Format.0)
            })
            .collect();
        let v = self.vertex[0];
        let line = format!(
            "{kind} {count} from {first} topology {} pipeline {:#x} targets {targets:?} vb {:#x}+{} stride {} reads {:?}",
            self.topology,
            self.pipeline,
            v.address,
            v.size,
            v.stride,
            self.reads(false)
        );
        if logged {
            tracing::debug!("draw {line}");
        }
        let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
        if frame.len() < 256 {
            frame.push(line);
        }
    }

    /// What a draw's shaders read, one line per used resource (diagnostics
    /// builds).
    #[cfg(feature = "diagnostics")]
    fn reads(&self, compute: bool) -> Vec<String> {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return vec!["no host pipeline".into()];
        };
        let mut out = Vec::new();
        for stage in &p.stages {
            let t = stage.translated();
            for u in &t.used {
                let what = match (u.root, self.roots_ref(compute).get(usize::from(u.slot))) {
                    (RootType::Table, Some(Root::Table(table))) => {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        describe(crate::descriptor::view(handle).as_ref())
                    }
                    (root, _) => format!("{root:?}"),
                };
                out.push(format!(
                    "{} {:?} s{}+{}: {what}",
                    stage.shader.hash, u.kind, u.slot, u.table_offset_dwords
                ));
            }
        }
        out
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        self.window = None;
        if self.may_store() {
            list.gather_close();
        }
        #[cfg(feature = "diagnostics")]
        self.trace("draw", vertices, first);
        let ready = self.prepare(list, false);
        // A pipeline with the rectangle geometry stage draws the title's
        // vertices as they are; any other gets its rectangles expanded.
        let rects = self.topology == RECTANGLES && !self.completes_rects();
        let ran = ready && (!rects || self.rectangles(list, vertices, first));
        if ran {
            // Rectangles were expanded into their own vertex buffers.
            let (count, from) = if rects {
                (vertices / 3 * 6, 0)
            } else {
                (vertices, first)
            };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("draw {count}x{instances}"), false));
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawInstanced(count, instances, from, first_instance)
            };
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// Whether the bound pipeline completes rectangles itself, in the
    /// geometry stage rectangle pipelines get (`HostPipeline::rects`).
    fn completes_rects(&self) -> bool {
        crate::pipeline::host_pipeline(self.pipeline as This).is_some_and(|p| p.rects)
    }

    /// Binds vertex buffers holding the rectangles of vertices `first..first
    /// + count` as triangles, made when the list is submitted.
    fn rectangles(&self, list: &HostList, count: u32, first: u32) -> bool {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        let rects = u64::from(count / 3);
        for slot in 0..32 {
            let elements: Vec<(u32, u32)> = p
                .inputs
                .iter()
                .filter(|e| e.slot == slot && !e.per_instance)
                .map(|e| (e.offset, e.format))
                .collect();
            if elements.is_empty() {
                continue;
            }
            let v = self.vertex[slot as usize];
            let stride = u64::from(v.stride);
            let from = v.address + u64::from(first) * stride;
            if v.address == 0
                || stride == 0
                || u64::from(first + count) * stride > u64::from(v.size)
                || crate::shadow::find(from, rects * 3 * stride).is_none()
            {
                once!(slot, "rectangle vertices outside their buffer");
                return false;
            }
            let Some((gpu, to)) = list.scratch(rects * 6 * stride) else {
                return false;
            };
            let (from, to, stride) = (from as usize, to as usize, stride as usize);
            let n = rects as usize;
            list.defer_host_read(from, n * 3 * stride, move || {
                // The vertices are read in place, at submission: no change
                // of mapping under the read (see
                // `crate::watch::title_memory_reading`).
                let _mapped = crate::watch::title_memory_reading();
                // SAFETY: the vertices lie in a title buffer (checked when
                // recorded) and the scratch memory is the list's.
                let dst = unsafe { std::slice::from_raw_parts_mut(to as *mut u8, n * 6 * stride) };
                crate::vram_home::with(
                    from as *const u8,
                    n * 3 * stride,
                    crate::vram_home::Site::Draw,
                    |src| crate::primitive::expand_rects(src, dst, stride, &elements),
                );
            });
            let view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: gpu,
                SizeInBytes: (rects * 6 * stride as u64) as u32,
                StrideInBytes: v.stride,
            };
            // SAFETY: an open list; the view names live scratch memory.
            unsafe { list.list.IASetVertexBuffers(slot, Some(&[view])) };
        }
        true
    }

    pub(crate) fn draw_indexed(
        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        self.window = None;
        if self.may_store() {
            list.gather_close();
        }
        #[cfg(feature = "diagnostics")]
        self.trace("indexed", indices, first);
        // Indexed rectangles are drawn by the rectangle geometry stage
        // alone (nothing expands them on the CPU).
        let lost = self.topology == RECTANGLES && !self.completes_rects();
        if lost {
            once!("indexed rectangles not drawn");
        }
        let ran = !lost && self.prepare(list, true);
        if ran {
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("indexed {indices}x{instances}"), false));
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawIndexedInstanced(indices, instances, first, base, first_instance)
            };
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }
}

impl State {
    /// Indirect execution of a one-argument signature of `kind` (PC
    /// numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch) with
    /// records `stride` bytes apart at title address `arguments`, and the
    /// record count at `count` if the title gives one: the GPU reads them
    /// from the buffer's host copy, where earlier dispatches may have
    /// written them. False if it cannot run on the host.
    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        arguments: u64,
        count: Option<u64>,
    ) -> bool {
        // Skip before the argument clamp can mutate the indirect buffer.
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        }
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            // Counted with the indirect drops; named here so the frame
            // report says which they are.
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_why(
                "indirect: a stage of the ray-tracing structure builder, which is off".to_owned(),
            );
            return false;
        }
        // A program that walks ray-tracing structures nothing has built:
        // dropped before the argument clamp, like a skipped one.
        if crate::pipeline::walk_held(self.pipeline as This) {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_why(
                "a walk of ray-tracing structures that are not built (VICTORY_BVH_HOLD=1)"
                    .to_owned(),
            );
            return false;
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        #[cfg(feature = "diagnostics")]
        let why = |what: &str| crate::pipeline::note_why(format!("indirect kind {kind}: {what}"));
        #[cfg(not(feature = "diagnostics"))]
        let why = |_: &str| {};
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        };
        // Indirect rectangles (the title's tiled lighting, 256
        // indirect draws a frame, makes their corners from the vertex
        // number) are completed by the pipeline's geometry stage: the
        // arguments stay the title's, three vertices a rectangle. They
        // cannot be expanded on the CPU, which does not know their count.
        // shortcut: in a pipeline without that stage, a rectangle with no
        // per-vertex inputs is drawn as its first triangle (three vertices,
        // half of it), and one with vertex buffers is not drawn.
        let made_rects = !p.rects
            && kind == DRAW
            && self.topology == RECTANGLES
            && !p.inputs.iter().any(|e| !e.per_instance);
        if made_rects {
            once!("indirect rectangles without vertex inputs drawn as their first triangle");
        }
        let matches_kind = match kind {
            DRAW | INDEXED => {
                (self.topology != RECTANGLES || made_rects || p.rects) && !p.compute && !p.mesh
            }
            MESH => !p.compute && p.mesh,
            DISPATCH => p.compute,
            _ => false,
        };
        if !matches_kind {
            why(&format!(
                "pipeline mismatch (compute {}, mesh {}, topology {})",
                p.compute, p.mesh, self.topology
            ));
            return false;
        }
        let len = u64::from(stride) * u64::from(max.max(1));
        let Some(args) = crate::shadow::find_any(arguments, len) else {
            why("arguments outside title buffers");
            return false;
        };
        let counter = match count {
            Some(at) => match crate::shadow::find_any(at, 4) {
                Some(s) => Some((s, at)),
                None => {
                    why("count outside title buffers");
                    return false;
                }
            },
            None => None,
        };
        // `VICTORY_EI_DIAG`: the ranges' state at recording (run 920).
        #[cfg(feature = "diagnostics")]
        if crate::ei_diag::on() {
            crate::ei_diag::recorded(
                &args,
                arguments,
                len,
                counter.as_ref().map(|(s, at)| (s, *at)),
            );
        }
        let Some(signature) = matches!(kind, DRAW | INDEXED | DISPATCH | MESH)
            .then(|| host_signature(kind, stride))
            .flatten()
        else {
            why("no host signature");
            return false;
        };
        if kind == MESH && (mesh_test() == 1 || !mesh_kept(self.pipeline)) {
            why("mesh draws are switched off (VICTORY_MESH_TEST=skip)");
            return false;
        }
        // A dispatch whose program takes its first group from the host runs
        // in parts, so groups past 65,535 in x run too (`indirect_split`).
        let split = (kind == DISPATCH)
            .then(|| crate::indirect_split::first_group(p))
            .flatten()
            .and_then(|at| crate::indirect_split::signature(&p.root, at));
        // A window of records clamped in one pass (`windows`): for single
        // records without a count buffer, drawn by shaders that store to no
        // buffer. Anything else ends the window: it uses the scratch buffer
        // or may write the arguments.
        const WINDOW_USE: usize = usize::MAX - 0x77;
        let offset = args.offset(arguments);
        let windowed = windows()
            && kind != DISPATCH
            && max == 1
            && count.is_none()
            && !p.stages.iter().any(|stage| stage.translated().stores);
        // Another host list (a new one after a cut, or this one after its
        // reset) has another scratch buffer, or this one's with old bytes.
        let first_on_list = list.first_use(WINDOW_USE);
        if !windowed || first_on_list {
            self.window = None;
        }
        if !windowed {
            // A dispatch, or shaders that store to buffers: arguments may
            // be written from here on.
            list.gather_close();
        }
        // Diagnostics: why this command gets a pass of ours, if it does.
        #[cfg(feature = "diagnostics")]
        let why_not = if !windows() {
            usize::MAX
        } else if kind == DISPATCH {
            1
        } else if max != 1 {
            2
        } else if count.is_some() {
            3
        } else if !windowed {
            4
        } else if first_on_list {
            5
        } else {
            match &self.window {
                None => 6,
                Some(w) if !(w.copy == args.id() && w.kind == kind && w.stride == stride) => 6,
                Some(w) if offset >= w.base && (offset - w.base) % u64::from(w.step) == 0 => 8,
                Some(_) => 7,
            }
        };
        let same = |w: &Window| w.copy == args.id() && w.kind == kind && w.stride == stride;
        let hit = self
            .window
            .as_ref()
            .filter(|w| same(w) && offset >= w.base)
            .filter(|w| {
                (offset - w.base) % u64::from(w.step) == 0
                    && (offset - w.base) / u64::from(w.step) < u64::from(w.records)
            })
            .map(|w| (w.scratch.clone(), w.scratch_at + offset - w.base, w.step));
        // Clamped in the list's clamp prelude, ahead of the list
        // (`crate::indirect_hoist`): while no shader of the list has written
        // title buffers, so the clamp there reads what it would read here.
        #[cfg(feature = "diagnostics")]
        if kind == DISPATCH {
            crate::indirect_hoist::note_dispatch(list);
        }
        // The title ranges the clamp reads (`VICTORY_HOIST_RANGES`).
        let mut reads = [(arguments, arguments + len), (0, 0)];
        if let Some((_, at)) = &counter {
            reads[1] = (*at, *at + 4);
        }
        let hoist_kind = (kind != DISPATCH || crate::indirect_hoist::dispatches())
            && crate::indirect_hoist::hoists_reading(list, &reads);
        let hoisted = hoist_kind
            .then(|| {
                args.refresh(list, arguments, len);
                if let Some((s, at)) = &counter {
                    s.refresh(list, *at, 4);
                }
                let count_arg = counter.as_ref().map(|(s, at)| (&s.buffer, s.offset(*at)));
                if kind == DISPATCH {
                    // As `crate::indirect::bound_dispatch`: kind 3 when the
                    // program runs in parts.
                    let note = p
                        .stages
                        .first()
                        .and_then(|s| crate::indirect_split::note(&s.shader.hash));
                    let k = if split.is_some() { 3 } else { 2 };
                    crate::indirect_hoist::bound(
                        list,
                        (&args.buffer, offset),
                        count_arg,
                        (k, stride, max),
                        note,
                        &reads,
                    )
                } else {
                    crate::indirect_hoist::bound(
                        list,
                        (&args.buffer, offset),
                        count_arg,
                        (kind, stride, max),
                        None,
                        &reads,
                    )
                }
            })
            .flatten();
        if hoisted.is_some() {
            self.window = None;
        }
        // Batched hoisted clamps (`VICTORY_HOIST_BATCH`) store the draw's
        // count, up to its last record that runs anything, in the same
        // buffer: read instead of the title's, an empty draw is skipped.
        let own_count = hoisted.as_ref().and_then(|(_, _, word)| *word);
        // A record that misses its window and was not hoisted: a slot the
        // list's prelude fills, if the list still gathers ([`gathers`],
        // on by default since base30). The hoisted clamps go first: gather never takes
        // a draw the hoist took.
        let gathered = if hoisted.is_none() && hit.is_none() && windowed && gathers() {
            let slot =
                crate::indirect::gather(list, (&args.buffer, args.id()), offset, (kind, stride));
            #[cfg(feature = "diagnostics")]
            WINDOW_WHY[if slot.is_some() { 12 } else { 13 }]
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            slot
        } else {
            None
        };
        // Stage C0: where this record's clamp runs.
        crate::indirect_hoist::placed(
            kind == DISPATCH,
            match (&hoisted, &hit, &gathered) {
                (Some(_), _, _) => 0,
                (None, Some(_), _) => 1,
                (None, None, Some(_)) => 2,
                (None, None, None) => 3,
            },
        );
        let (bounded, at) = match (hoisted, hit, gathered) {
            (Some((hoisted, at, _)), _, _) => (hoisted, at),
            (None, Some((scratch, at, step)), _) => {
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::IndirectWindowHits, 1);
                // Diagnostics of windows: the record clamped again and
                // compared (`crate::indirect::window_check`).
                if crate::indirect::window_check()
                    && crate::indirect::check_hit(
                        list,
                        (&args.buffer, offset),
                        (kind, step),
                        &scratch,
                        at,
                    )
                {
                    self.host_pipeline = 0;
                    self.host_roots[1] = 0;
                }
                #[cfg(feature = "diagnostics")]
                WINDOW_WHY[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if !self.window_read {
                    self.window_read = true;
                    if let Some(w) = self.window.as_ref().filter(|w| w.records > 1) {
                        self.walk_step = Some((w.copy, w.kind, w.stride, w.step));
                    }
                }
                (scratch, at)
            }
            (None, None, Some((scratch, at))) => {
                // The record's bytes are up to date when the list is
                // submitted, as for a record clamped in the list.
                args.refresh(list, arguments, len);
                // Diagnostics of windows, for gathered records too: the
                // record clamped again here and compared.
                if crate::indirect::window_check()
                    && crate::indirect::check_hit(
                        list,
                        (&args.buffer, offset),
                        (kind, stride),
                        &scratch,
                        at,
                    )
                {
                    self.host_pipeline = 0;
                    self.host_roots[1] = 0;
                }
                (scratch, at)
            }
            (None, None, None) => {
                // A window opened at the remembered step that no draw read
                // from: the title does not walk here by that step.
                if self.window_jumped && !self.window_read {
                    self.walk_step = None;
                    #[cfg(feature = "diagnostics")]
                    WINDOW_WHY[11].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                self.window_jumped = false;
                // A record a short step after the last window's last one
                // (the same step as that window's, if it had one): the
                // title walks the buffer, so the ones that step apart
                // after it are clamped with it.
                let (step, records) = match &self.window {
                    Some(w) if windowed && same(w) => {
                        let last = w.base + u64::from(w.records - 1) * u64::from(w.step);
                        let step = offset.saturating_sub(last);
                        let walks = step >= u64::from(stride)
                            && step <= 256
                            && step % 4 == 0
                            && (w.records == 1 || step == u64::from(w.step));
                        if walks {
                            let fit = (args.left(arguments) / step).min(WINDOW_MOST) as u32;
                            (
                                step as u32,
                                (if w.records == 1 { 16 } else { w.records * 2 })
                                    .min(fit)
                                    .max(1),
                            )
                        } else {
                            (stride, max)
                        }
                    }
                    _ => (stride, max),
                };
                // A record that would be clamped alone, on a buffer whose
                // step is remembered: the window the next record would
                // open, opened here ([`jump_windows`]).
                let (step, records) = match (windowed && records == 1 && jump_windows())
                    .then(|| {
                        jump_window(
                            self.walk_step,
                            (args.id(), kind, stride),
                            args.left(arguments),
                        )
                    })
                    .flatten()
                {
                    Some(jumped) => {
                        self.window_jumped = true;
                        #[cfg(feature = "diagnostics")]
                        WINDOW_WHY[10].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        jumped
                    }
                    None => (step, records),
                };
                self.window_read = false;
                args.refresh(
                    list,
                    arguments,
                    len.max(u64::from(step) * u64::from(records)),
                );
                if let Some((s, at)) = &counter {
                    s.refresh(list, *at, 4);
                }
                // Diagnostics: the clamp's own time in the timing run, as a
                // command of its own (`VICTORY_GPU_TIMING_CLAMP=1`).
                #[cfg(feature = "diagnostics")]
                if timing_clamp() {
                    let what = if kind == DISPATCH {
                        "dispatch"
                    } else if windowed && records > 1 {
                        "window"
                    } else {
                        "one"
                    };
                    list.note_op(|| format!("clamp {what} records {records}"));
                }
                // Bounded first: the clamp binds a compute pipeline of its
                // own and copies clamped active records into a scratch
                // buffer at offset 0.
                let count_arg = counter.as_ref().map(|(s, at)| (&s.buffer, s.offset(*at)));
                // More than the record asked for: a window clamped ahead,
                // whose unfilled slots must not spend the list's budget.
                let bounded = if kind == DISPATCH {
                    let note = p
                        .stages
                        .first()
                        .and_then(|s| crate::indirect_split::note(&s.shader.hash));
                    crate::indirect::bound_dispatch(
                        list,
                        (&args.buffer, offset),
                        count_arg,
                        (step, records),
                        split.is_some(),
                        note,
                    )
                } else if windowed && records > 1 {
                    crate::indirect::bound_ahead(
                        list,
                        (&args.buffer, offset),
                        (kind, step, records),
                    )
                } else {
                    crate::indirect::bound(
                        list,
                        (&args.buffer, offset),
                        count_arg,
                        (kind, step, records),
                    )
                };
                let Some(bounded) = bounded else {
                    self.window = None;
                    why("not bounded (no clamp, or arguments not 4-byte aligned)");
                    return false;
                };
                #[cfg(feature = "diagnostics")]
                if why_not < WINDOW_WHY.len() {
                    WINDOW_WHY[why_not].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    WINDOW_WHY[9]
                        .fetch_add(u64::from(records), std::sync::atomic::Ordering::Relaxed);
                    // One in 256 of the draws that miss their window, said:
                    // where the record lies against the window and against
                    // the record drawn before it.
                    if (6..=8).contains(&why_not) {
                        static N: std::sync::atomic::AtomicU64 =
                            std::sync::atomic::AtomicU64::new(0);
                        if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 256 == 0 {
                            let (last_copy, last_offset) = self.last_indirect;
                            tracing::info!(
                                "a window miss (one in 256): cause {why_not}, kind {kind}, stride {stride}, buffer {} offset {offset:#x} ({} left); the command before it on the list: buffer {last_copy} offset \
                                 {last_offset:#x} (this one is {} bytes on); the window it missed: {}; clamped now: {records} records at step {step}",
                                args.id(),
                                args.left(arguments),
                                offset as i64 - last_offset as i64,
                                match &self.window {
                                    Some(w) => format!(
                                        "buffer {} kind {} stride {} base {:#x} step {} records {} (this record is {} bytes from its base)",
                                        w.copy,
                                        w.kind,
                                        w.stride,
                                        w.base,
                                        w.step,
                                        w.records,
                                        offset as i64 - w.base as i64
                                    ),
                                    None => "none".to_string(),
                                }
                            );
                        }
                    }
                }
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
                self.window = windowed.then(|| Window {
                    copy: args.id(),
                    kind,
                    stride,
                    step,
                    base: offset,
                    records,
                    scratch: bounded.0.clone(),
                    scratch_at: bounded.1,
                });
                bounded
            }
        };
        #[cfg(feature = "diagnostics")]
        {
            self.last_indirect = (args.id(), offset);
        }
        INDIRECT.set(true);
        crate::record_windows::verify::indirect(true);
        let ran = match kind {
            DRAW | INDEXED => self.prepare(list, kind == INDEXED),
            MESH => self.prepare_for(list, false, true),
            DISPATCH => self.bind(list, p, true),
            _ => false,
        };
        INDIRECT.set(false);
        crate::record_windows::verify::indirect(false);
        if !ran {
            why("prepare failed");
            return false;
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            self.op_text(
                format!("indirect kind {kind} max {max} at {arguments:#x}"),
                kind == DISPATCH,
            )
        });
        if kind == MESH {
            self.mesh_scissor(list, true);
        }
        // SAFETY: an open list with everything set; the scratch buffer and
        // host copies are kept alive by the list, and the signature is cached.
        unsafe {
            match &split {
                // The parts, without the count buffer: the clamp left the
                // records past the count empty.
                Some(parts) => list.list.ExecuteIndirect(
                    parts,
                    max.saturating_mul(crate::indirect_split::PARTS),
                    &bounded,
                    at,
                    None,
                    0,
                ),
                None => match own_count {
                    Some(word) => list
                        .list
                        .ExecuteIndirect(signature, max, &bounded, at, &bounded, word),
                    None => list.list.ExecuteIndirect(
                        signature,
                        max,
                        &bounded,
                        at,
                        counter.as_ref().map(|(s, _)| &s.buffer),
                        counter.as_ref().map_or(0, |(s, at)| s.offset(*at)),
                    ),
                },
            }
        };
        if kind == MESH {
            self.mesh_scissor(list, false);
        }
        // The scratch buffer stays readable as arguments: the next draw of
        // the window reads it with no barrier, and the next clamp moves it
        // back (`crate::indirect`).
        if kind == DISPATCH {
            DISPATCHED.fetch_add(1, Ordering::Relaxed);
            self.ambient(list, p);
        } else {
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        true
    }
}

/// Whether each thread keeps the host command signature it used last
/// (`VICTORY_SIGNATURE_QUICK=1`; off by default): an indirect call of the
/// same kind and stride then takes no lock (after upstream #3307).
fn signature_quick() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SIGNATURE_QUICK").is_some_and(|v| v == "1"))
}

/// A host command signature made, by its kind and stride: kept for the
/// whole run (as the table of them always was), so borrowed for it.
type Signature = ((u32, u32), &'static ID3D12CommandSignature);

/// The host command signature for one argument of `kind` with records
/// `stride` bytes apart (no root arguments, so no root signature), made
/// once and kept for the run.
fn host_signature(kind: u32, stride: u32) -> Option<&'static ID3D12CommandSignature> {
    std::thread_local! {
        static LAST: std::cell::Cell<Option<Signature>> = const { std::cell::Cell::new(None) };
    }
    let quick = signature_quick();
    if quick && let Some((_, s)) = LAST.get().filter(|(k, _)| *k == (kind, stride)) {
        return Some(s);
    }
    static MADE: std::sync::Mutex<Vec<Signature>> = std::sync::Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&m) = made.iter().find(|(k, _)| *k == (kind, stride)) {
        if quick {
            LAST.set(Some(m));
        }
        return Some(m.1);
    }
    let argument = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
        ..Default::default()
    };
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride,
        NumArgumentDescs: 1,
        pArgumentDescs: &argument,
        NodeMask: 0,
    };
    let mut signature: Option<ID3D12CommandSignature> = None;
    // SAFETY: a description of one argument; no root arguments.
    let result = unsafe {
        crate::host::host()?.device.CreateCommandSignature(
            &desc,
            None::<&ID3D12RootSignature>,
            &mut signature,
        )
    };
    if let Err(e) = result {
        once!(error = %e, kind, stride, "host command signature refused");
        return None;
    }
    let m: Signature = ((kind, stride), Box::leak(Box::new(signature?)));
    made.push(m);
    if quick {
        LAST.set(Some(m));
    }
    Some(m.1)
}

/// Gets what a shader reads or writes through a view ready: buffer data
/// copied, textures moved to the state they need.
/// R2.4 ([`State::tables`], `VICTORY_RECORD_TABLES`): binds table `table`
/// (`n` records, the title's slots from `title`) at its title slots, read
/// through the slot table. Every record of the range is made ready, as the
/// dynamic slots make every one (a shader may index past the entries its
/// list names: run 680 bound 200-900 constants a frame that no list named,
/// and drew characters black): each slot's entry found (made when new, by
/// the heap sync's rules), constants refreshed in their host copies with
/// the entry viewing that copy, other views made for the draw, and those
/// the draw's shaders name (`entries`, or pick by root index, `selected`)
/// made readable. False, with no constant entry made, when a constant
/// cannot be read in place or its entry views another place.
fn record_table(
    list: &HostList,
    host: &crate::descriptor::host::HostHeap,
    table: u64,
    title: u32,
    n: u32,
    entries: &[&UsedResource],
    selected: &[u32],
) -> bool {
    use crate::descriptor::host::entries::TABLE_COUNTS;
    let mut named: Vec<(u32, Option<ResourceType>)> = entries
        .iter()
        .map(|u| (u.table_offset_dwords / 8, Some(u.kind)))
        .filter(|&(k, _)| k < n)
        .collect();
    for &k in selected {
        if k < n && !named.iter().any(|&(j, _)| j == k) {
            named.push((k, None));
        }
    }
    // Every record's view; the constants placed first: each read in place,
    // or the table is made as before.
    let mut looked = Vec::with_capacity(n as usize);
    for k in 0..n {
        let handle = table + u64::from(k) * 32;
        let view = crate::descriptor::view(handle);
        let placed = match view {
            Some(View::Constant(address, size)) => {
                let placed = {
                    budget!(TabRecordPlace);
                    crate::cbv_in_place::place(list, address, size)
                };
                match placed {
                    Some(placed) => Some(placed),
                    None => {
                        TABLE_COUNTS[3].fetch_add(1, Ordering::Relaxed);
                        return false;
                    }
                }
            }
            _ => None,
        };
        let kind = named.iter().find(|&&(j, _)| j == k).map(|&(_, kind)| kind);
        looked.push((k, kind, handle, view, placed));
    }
    // The constants' entries: each must view its copy where the draw put
    // it (made now if its entry is unmade), else the table is made as
    // before.
    let readonly = crate::descriptor::host::entries::readonly();
    for (k, _, handle, view, placed) in &looked {
        if let (Some(View::Constant(_, size)), Some((gpu, buffer))) = (view, placed) {
            if !(readonly && host.constant_found(title + k, *handle, *gpu)) {
                host.mirror_title(title + k, *handle, false);
                if !host.table_constant(title + k, *handle, *gpu, *size, buffer.clone()) {
                    return false;
                }
            }
            host.buffer_slot_tabled(title + k);
        }
    }
    let mut unnamed_constants = 0u64;
    for (k, kind, handle, view, placed) in looked {
        match (view, placed) {
            (Some(View::Constant(..)), Some(_)) => {
                unnamed_constants += u64::from(kind.is_none());
            }
            (Some(view), _) => {
                // Named: made readable as its list says (or by its kind when
                // picked by root index); unnamed: made for the draw only.
                let kind = kind.map(|kind| kind.or_else(|| view_kind(&view)));
                // (The view is alive: `descriptor::view` found it above.)
                let made = if readonly {
                    host.draw_slot_seen(title + k, handle).then_some(view)
                } else {
                    host.mirror_title(title + k, handle, true)
                };
                if let Some(view) = made {
                    if let Some(Some(kind)) = kind {
                        budget!(TabRecordReadable);
                        #[cfg(feature = "diagnostics")]
                        let _site = crate::readable_once::at_site(5);
                        readable(
                            list,
                            kind,
                            &view,
                            Some(title + k),
                            Some(crate::descriptor::record_words(handle)),
                        );
                    }
                    if crate::descriptor::host::is_texture_view(&view) {
                        host.texture_slot_tabled(title + k, matches!(kind, Some(Some(_))));
                    } else {
                        host.buffer_slot_tabled(title + k);
                    }
                }
            }
            (None, _) => {
                host.mirror_title(title + k, handle, false);
            }
        }
    }
    TABLE_COUNTS[4].fetch_add(unnamed_constants, Ordering::Relaxed);
    TABLE_COUNTS[0].fetch_add(1, Ordering::Relaxed);
    true
}

/// A table this list bound already, the same records (its cache of tables
/// made afresh, or R2.4's of tables at their title slots): its constant
/// buffers read in place refreshed for this draw too (a copy step may have
/// come between), and the views this draw's shaders name (`entries`, or
/// picked by root index, `selected`) made readable. `records`: the table's
/// record words, as this bind read them.
fn table_again(
    list: &HostList,
    table: u64,
    n: u32,
    entries: &[&UsedResource],
    selected: &[u32],
    mut resolved: Option<&mut crate::replay_cache::Resolved>,
    records: &[[u32; 3]],
    // The table's first title slot (`readable`'s stamp), if it is in the
    // title's span.
    title_first: Option<u32>,
) {
    #[cfg(feature = "diagnostics")]
    let _site = crate::readable_once::at_site(3);
    // `VICTORY_REPLAY_CACHE` (#1): slot `k`'s view from the table's kept
    // ones (still named by the slot's words), else looked up as before.
    table_again_constants(list, table, n, resolved.as_deref_mut(), records);
    let mut view_of = |k: u32, then: &mut dyn FnMut(&View)| match resolved.as_deref_mut() {
        Some(r) => {
            if let Some(view) = r.view(table, k) {
                then(view);
            }
        }
        None => {
            if let Some(view) = crate::descriptor::view(table + u64::from(k) * 32) {
                then(&view);
            }
        }
    };
    for u in entries.iter().filter(|u| u.kind != ResourceType::Cbv) {
        // (A slot's handle: `table_offset_dwords` counts 4-byte words, 8 a
        // slot; entries name slot starts.)
        if u.table_offset_dwords % 8 != 0 {
            if let Some(view) =
                crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4)
            {
                readable(list, u.kind, &view, None, None);
            }
            continue;
        }
        let k = u.table_offset_dwords / 8;
        let words = records
            .get(k as usize)
            .copied()
            .filter(|_| records.len() == n as usize);
        view_of(k, &mut |view| {
            readable(list, u.kind, view, title_first.map(|t| t + k), words);
        });
    }
    for &k in selected {
        if entries.iter().any(|u| u.table_offset_dwords / 8 == k) {
            continue;
        }
        let words = records
            .get(k as usize)
            .copied()
            .filter(|_| records.len() == n as usize);
        view_of(k, &mut |view| {
            if let Some(kind) = view_kind(view) {
                readable(list, kind, view, title_first.map(|t| t + k), words);
            }
        });
    }
}

impl State {
    /// `VICTORY_AGAIN_SETTLED`: the table under `key` settles with the tag
    /// taken before its views were done (`settling`), if every call was a
    /// pure pass and no state moved meanwhile.
    fn settle(
        &mut self,
        key: (u64, u32, u128),
        tight: bool,
        list: &HostList,
        settling: Option<Settled>,
        pure: bool,
    ) {
        let Some(tag) = settling else {
            return;
        };
        if !pure {
            settled_count(SettledCount::RefusedImpure);
            return;
        }
        if list.state_moves() != tag.moves {
            settled_count(SettledCount::RefusedMoved);
            return;
        }
        let value = if tight {
            self.fresh_tight.get_mut(&key)
        } else {
            self.fresh_tables.get_mut(&key)
        };
        if let Some(value) = value {
            value.2 = Some(tag);
            settled_count(SettledCount::Settled);
        }
    }
}

/// [`table_again`]'s constants: those read in place refreshed for this
/// draw (a copy step may have come between).
fn table_again_constants(
    list: &HostList,
    table: u64,
    n: u32,
    mut resolved: Option<&mut crate::replay_cache::Resolved>,
    records: &[[u32; 3]],
) {
    // `VICTORY_AGAIN_RECORDS` ([`again_records`]): the constants from the
    // records this bind read, not a look at every slot.
    if again_records() && records.len() == n as usize {
        for words in records {
            if let Some(View::Constant(address, size)) = crate::descriptor::constant_in(*words) {
                crate::cbv_in_place::again(list, address, size);
            }
        }
        return;
    }
    for k in 0..n {
        let constant = match resolved.as_deref_mut() {
            Some(r) => match r.view(table, k) {
                Some(&View::Constant(address, size)) => Some((address, size)),
                _ => None,
            },
            None => match crate::descriptor::view(table + u64::from(k) * 32) {
                Some(View::Constant(address, size)) => Some((address, size)),
                _ => None,
            },
        };
        if let Some((address, size)) = constant {
            crate::cbv_in_place::again(list, address, size);
        }
    }
}

/// `VICTORY_AGAIN_SETTLED` (toggled!, off; cpath/step2-readable-design-2026-12-01.md
/// part A; in-run A/B): a table this list bound again with the same records
/// ([`table_again`]) skips its views (the decode and [`readable`] for each
/// entry and selected slot) when its last [`table_again`] found every one
/// of them done already (a pure pass: nothing noted, refreshed, moved or
/// hoisted) and nothing that decides those answers changed since: the
/// list's memo generation (reset, hand-over, a title copy, a step of ours),
/// the copy tables' count, the list's state moves, the draw's tested depth
/// and the shader's entries ([`Settled`]). Its constants are refreshed as
/// before. Each skipped call would pass over again: a buffer's "seen" holds
/// under the same generation and tables' count, and a texture's pass needs
/// only the list's state moves to equal those at its note, which they did
/// at the tag and have not moved since.
/// `VICTORY_AGAIN_SETTLED_VERIFY=1`: on a matching tag the views are done
/// all the same and a call that was not a pure pass is counted (must be 0).
fn settled_on() -> bool {
    crate::toggled!("VICTORY_AGAIN_SETTLED")
}

fn settled_verify() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_AGAIN_SETTLED_VERIFY").is_some_and(|v| v == "1"))
}

thread_local! {
    /// While [`table_again`]'s views are done for `VICTORY_AGAIN_SETTLED`:
    /// cleared by any [`readable`] call that was not a pure pass.
    static PURE: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// A [`readable`] call did something (noted, refreshed, moved a state,
/// hoisted a range, read the tested depth): its table does not settle.
fn impure() {
    PURE.set(false);
}

/// What a table's views were found done under ([`settled_on`]).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Settled {
    /// `HostList::readable_gen`.
    generation: u64,
    /// `crate::shadow::tables_count`.
    tables: u64,
    /// `HostList::state_moves`.
    moves: u64,
    /// The draw's tested depth (`TESTED_DEPTH`).
    tested: usize,
    /// The shader's entries and selected slots of the table, folded.
    shape: u64,
}

impl Settled {
    fn now(list: &HostList, entries: &[&UsedResource], selected: &[u32]) -> Settled {
        use std::hash::{Hash, Hasher};
        let mut h = crate::readable_once::Quick::default();
        for u in entries {
            u.table_offset_dwords.hash(&mut h);
            u.kind.hash(&mut h);
        }
        h.write_u64(u64::MAX);
        for k in selected {
            h.write_u32(*k);
        }
        Settled {
            generation: list.readable_gen(),
            tables: crate::shadow::tables_count(),
            moves: list.state_moves(),
            tested: TESTED_DEPTH.get().0,
            shape: h.finish(),
        }
    }
}

/// Whether `now` matches the tag `was`, counted by the first field that
/// differs.
fn settled_match(now: &Settled, was: &Settled) -> bool {
    let reason = if now.generation != was.generation {
        SettledCount::Generation
    } else if now.tables != was.tables {
        SettledCount::Tables
    } else if now.moves != was.moves {
        SettledCount::Moves
    } else if now.tested != was.tested {
        SettledCount::Tested
    } else if now.shape != was.shape {
        SettledCount::Shape
    } else {
        return true;
    };
    settled_count(reason);
    false
}

#[derive(Clone, Copy)]
enum SettledCount {
    Skipped,
    NoTag,
    Generation,
    Tables,
    Moves,
    Tested,
    Shape,
    Settled,
    RefusedImpure,
    RefusedMoved,
    Verified,
    Mismatch,
}

static SETTLED_COUNTS: [std::sync::atomic::AtomicU64; 12] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 12];

fn settled_count(c: SettledCount) {
    crate::hot_count::add(&SETTLED_COUNTS[c as usize], 1);
}

/// The line, per frame (with the switch on).
pub(crate) fn settled_line(frames: f64) {
    let c: [f64; 12] = std::array::from_fn(|i| {
        SETTLED_COUNTS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames
    });
    if c.iter().all(|&x| x == 0.0) {
        return;
    }
    tracing::info!(
        "tables bound again by their list, per frame (VICTORY_AGAIN_SETTLED={}): {:.0} skipped their views as settled; \
         not: {:.0} no tag, changed since the tag: generation {:.0}, tables {:.0}, state moves {:.0}, tested depth {:.0}, \
         entries {:.0}; {:.0} tables settled, {:.0} refused (a call did something), {:.0} refused (a state moved); \
         verify: {:.0} matched and passed, {:.0} MISMATCHED",
        u8::from(settled_on()),
        c[0],
        c[1],
        c[2],
        c[3],
        c[4],
        c[5],
        c[6],
        c[7],
        c[8],
        c[9],
        c[10],
        c[11],
    );
}

/// `VICTORY_AGAIN_RECORDS` (toggled!, on; `=0` off; run 983: pool -5.7
/// +-5.9 thread-ms a frame, wall -0.7 +-1.6, captures clean; main 12-01, the walk): a table
/// replayed ([`table_again`]) refreshes its constants read in place from
/// the record words the bind read already, instead of a view looked up at
/// each of its slots (run 961: `table_again` 25.5 thread-ms a frame, 14.3 of
/// it the per-slot look). The same: the loop it replaces acts only on
/// constant views, and a constant view is held whole in its record words
/// (`descriptor::record_still_names`), so it is decoded from the same words
/// the look would read, in the same order; the other slots' looks did
/// nothing.
fn again_records() -> bool {
    crate::toggled!("VICTORY_AGAIN_RECORDS", on)
}

/// `VICTORY_RECORD_VIEWS` ([`State::tables`]' table at its title slots):
/// what a draw does for the view at title slot `index` (record at
/// `handle`): the view made readable, its data brought up to date for this
/// draw as before. The card finds the view's entry by the record; the heap
/// sync made it.
pub(crate) fn record_view_readable(
    list: &HostList,
    host: &crate::descriptor::host::HostHeap,
    index: u32,
    handle: u64,
    kind: ResourceType,
) {
    crate::descriptor::host::record_views::note_read(list, handle);
    if let Some(view) = crate::descriptor::view(handle) {
        #[cfg(feature = "diagnostics")]
        let _site = crate::readable_once::at_site(4);
        readable(
            list,
            kind,
            &view,
            Some(index),
            Some(crate::descriptor::record_words(handle)),
        );
        if crate::descriptor::host::is_texture_view(&view) {
            host.texture_slot_tabled(index, true);
        } else {
            host.buffer_slot_tabled(index);
        }
    }
}

/// `VICTORY_FILL_READONLY` (off; flips in a run): tables made in dynamic
/// slots make their title slots for the draw through the read-only slot
/// words ([`crate::descriptor::host::HostHeap::draw_slot`]), as
/// `table_entry` does, instead of `mirror_title` (re-audit 11-29).
fn fill_readonly() -> bool {
    crate::toggled!("VICTORY_FILL_READONLY")
}

fn view_kind(view: &View) -> Option<ResourceType> {
    match view {
        View::Shader(..) | View::Placed(false, ..) => Some(ResourceType::Srv),
        View::Unordered(..) | View::Placed(true, ..) => Some(ResourceType::Uav),
        _ => None,
    }
}

/// The format of a host view of `texture` whose description names
/// `described` (none without a description): that one, or the texture's
/// own, which is what the host gives a view without a format.
fn bound_format(texture: &ID3D12Resource, described: Option<DXGI_FORMAT>) -> u32 {
    match described {
        Some(format) if format.0 != 0 => format.0 as u32,
        // SAFETY: a live texture.
        _ => unsafe { texture.GetDesc() }.Format.0 as u32,
    }
}

/// The host state a depth view needs of its texture: the read state if the
/// view writes no plane the format has (the title's read-only flags), else
/// the write state.
/// shortcut: whole textures have one state, so a view that writes one of
/// two planes counts as writing.
fn depth_state(texture: &ID3D12Resource, desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>) -> u32 {
    // D16_UNORM and D32_FLOAT: depth formats without a stencil plane.
    const ONE_PLANE: [i32; 2] = [55, 40];
    let Some(desc) = desc else {
        return DEPTH_WRITE;
    };
    let format = if desc.Format.0 == 0 {
        crate::desc_cache::resource_desc!(&texture).Format.0
    } else {
        desc.Format.0
    };
    let mut needed = D3D12_DSV_FLAG_READ_ONLY_DEPTH.0;
    if !ONE_PLANE.contains(&format) {
        needed |= D3D12_DSV_FLAG_READ_ONLY_STENCIL.0;
    }
    if desc.Flags.0 & needed == needed {
        DEPTH_READ
    } else {
        DEPTH_WRITE
    }
}

/// Whether the view now counts as made readable as a shader resource by
/// this list at its state count (`readable_once`'s pass-over would pass it
/// next time): `fill_index`'s stamp may stand for it.
/// `at`: the view's title slot, if known (`crate::readable_once`'s stamp:
/// only which entry to look at, never an answer by itself). `words`: the
/// record words the view was read from, if the caller has them
/// (`VICTORY_SEEN_WORDS`: the list's memo keys on them).
fn readable(
    list: &HostList,
    kind: ResourceType,
    view: &View,
    at: Option<u32>,
    words: Option<[u32; 3]>,
) -> bool {
    const UNORDERED_ACCESS: u32 = 0x8;
    let placed = crate::descriptor::host::placed_texture(view);
    let view = placed.as_ref().unwrap_or(view);
    // A buffer view this list made readable already, with nothing since
    // that would make it do anything again (`crate::readable_once`).
    let unordered = kind == ResourceType::Uav;
    let once = (crate::readable_once::on() && crate::readable_once::buffer_view(view))
        .then(crate::shadow::tables_count);
    // `VICTORY_SEEN_WORDS`: the memo by the record words.
    let key = words
        .filter(|_| crate::readable_once::seen_words())
        .map(crate::readable_once::words_key);
    // `VICTORY_READABLE_STAMP`: the thread's stamp first, then the memo
    // (and the stamp learns what the memo said).
    let seen = once.is_some_and(|tables| {
        if let Some(key) = key {
            return list.readable_seen_key(unordered, key, tables);
        }
        crate::readable_once::stamp_seen(list, at, unordered, view, tables) || {
            let seen = crate::readable_once::buffer_seen(list, unordered, view, tables);
            if seen {
                crate::readable_once::stamp_learn(list, at, unordered, view, tables);
            }
            seen
        }
    });
    #[cfg(feature = "diagnostics")]
    crate::readable_once::note_site(seen);
    // Passed over, a view stored through is written all the same: from here
    // on the list's clamp prelude takes no indirect clamps. (A hoist cut
    // hands a part's memo to the next part, whose prelude would otherwise
    // run the clamps of indirect dispatches after this writer ahead of it,
    // on the arguments an earlier writer left: run 732's hang.)
    if seen && unordered && (STORES.get() || !write_skip()) {
        impure();
        // `VICTORY_HOIST_RANGES`: with its range, so draws whose records
        // lie elsewhere still hoist.
        match crate::indirect_hoist::ranges_on()
            .then(|| crate::readable_once::stamp_copy(at, view, once))
            .flatten()
        {
            Some((_, address, len)) => {
                crate::indirect_hoist::written_range(list, address as u64, len as u64);
            }
            None => crate::indirect_hoist::written(list),
        }
    }
    let mut buffer_noted = false;
    // Buffer views read title memory: their range is copied at submission;
    // what shaders write through unordered access goes back to it after.
    if !seen && let Some((shadow, address, len)) = crate::readable_once::stamp_copy(at, view, once)
    {
        impure();
        shadow.refresh(list, address, len);
        // Whether a second time would note nothing: the refresh is noted
        // once until the list's refreshes are emptied, and so is the
        // write, with `VICTORY_GPU_WRITE_ONCE`.
        let mut done = !unordered;
        if unordered {
            // A shader that cannot store to buffers leaves the range as
            // the title has it: nothing to find afterwards.
            if STORES.get() || !write_skip() {
                shadow.gpu_writes(list, address, len);
                done = crate::once_per_list::gpu_write();
            } else {
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, len);
                }
            }
        }
        if let Some(tables) = once.filter(|_| done) {
            if let Some(key) = key {
                list.readable_note_key(unordered, key, tables);
            } else {
                crate::readable_once::buffer_note(list, unordered, view, tables);
                crate::readable_once::stamp_learn(list, at, unordered, view, tables);
            }
            buffer_noted = true;
        }
    }
    // `VICTORY_FILL_CURRENT` (buffer entries): a buffer shader view this
    // list made readable at the copies' tables' count now, passed over or
    // noted, as `crate::readable_once` would pass it over next time.
    let buffer_ready = kind == ResourceType::Srv && once.is_some() && (seen || buffer_noted);
    match (view, kind) {
        (View::Shader(resource, view_desc), ResourceType::Srv) => {
            // The depth target the draw only tests is read in both ways at
            // once: both read states, which its preparation asks for too.
            let (tested, _) = TESTED_DEPTH.get();
            let state = if tested != 0 && tested == *resource {
                TESTED_DEPTH.set((tested, true));
                impure();
                DEPTH_READ | SHADER_RESOURCE
            } else {
                SHADER_RESOURCE
            };
            // Made readable in this state already in this list, nothing
            // moved since (`crate::readable_once::texture_on`).
            let once = crate::readable_once::texture_on();
            let serial = if once {
                crate::resource::serial(*resource as This)
            } else {
                0
            };
            let passed = once && crate::readable_once::texture_seen(list, serial, state);
            #[cfg(feature = "diagnostics")]
            crate::readable_once::note_texture_pass(passed);
            if passed {
                crate::hot_count::add(&crate::readable_once::TEXTURE_COUNTS[0], 1);
                if !crate::readable_once::texture_verify() {
                    return state == SHADER_RESOURCE;
                }
            }
            let mut noted = false;
            let moves = list.state_moves();
            // A view the title placed, in another format, in the memory of
            // a texture the host writes: that texture's texels, copied on
            // the host (title memory does not have them).
            // `VICTORY_ALIAS_CAST`: such a view reads the source's host copy
            // cast (as `descriptor::host::make` made it), so the source is
            // what moves to the read state, and nothing is copied.
            let cast = view_desc
                .is_some()
                .then(|| crate::resource::cast_source(*resource as This))
                .flatten();
            let alias = if cast.is_some() {
                None
            } else {
                crate::resource::alias_of(*resource as This)
            };
            let aliased = cast.is_some()
                || alias.as_ref().is_some_and(|source| {
                    crate::texture::alias(list, *resource as This, source.get())
                });
            let read = cast.as_ref().map_or(*resource as This, |(source, _)| {
                crate::resource::CASTS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                cast_draw_use(source.get() as usize, false);
                source.get()
            });
            let described = if aliased {
                None
            } else {
                crate::resource::host_described(*resource as This)
            };
            if let Some((t, stored)) = described
                && crate::texture::title_written(t, Some(stored))
            {
                impure();
                crate::texture::upload(list, *resource as This, t);
            }
            // A depth texture shaders also write: what they wrote, first.
            // (`VICTORY_AGAIN_SETTLED`: an alias, a cast or a twin is done
            // again at every read; a state moved shows in the list's moves.)
            if list.twin_use(*resource as This, false, false) || aliased || alias.is_some() {
                impure();
            }
            crate::list::ensure_state(list, read, state);
            if passed {
                if alias.is_some() || cast.is_some() || list.state_moves() != moves {
                    crate::hot_count::add(&crate::readable_once::TEXTURE_COUNTS[2], 1);
                }
            } else if once
                && alias.is_none()
                && described.is_some()
                && crate::resource::twin(*resource as This).is_none()
            {
                crate::readable_once::texture_note(list, serial, state);
                crate::hot_count::add(&crate::readable_once::TEXTURE_COUNTS[1], 1);
                noted = true;
            }
            #[cfg(feature = "diagnostics")]
            if let Some((t, stored)) = crate::resource::host_described(*resource as This) {
                let d = crate::desc_cache::resource_desc!(&t, Some(stored));
                if d.Flags.0 & 7 == 0 {
                    tracing::debug!(
                        resource = format_args!("{resource:#x}"),
                        ?d,
                        "a shader reads a texture the title fills"
                    );
                }
            }
            buffer_ready || ((passed || noted) && state == SHADER_RESOURCE)
        }
        (View::Unordered(resource, _, _), ResourceType::Uav) => {
            impure();
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(*resource as This);
            // Some compute-written textures are also read by the title CPU.
            list.texture_written(*resource as This);
            if crate::resource::cast_on() {
                cast_draw_use(*resource, true);
            }
            // Unordered access to a depth texture is its colour twin's.
            if !list.twin_use(*resource as This, true, true) {
                crate::list::ensure_state(list, *resource as This, UNORDERED_ACCESS);
            }
            false
        }
        _ => buffer_ready,
    }
}

/// `VICTORY_ALIAS_CAST`'s count: a use of `texture` by the draw being
/// prepared, a write (unordered access, target) or a read through a cast
/// view of it as the source. A draw that does both is counted once
/// ([`crate::resource::CASTS`] 4) and each texture it does both to
/// ([`crate::resource::CASTS`] 5; the first 32 such textures are logged).
fn cast_draw_use(texture: usize, write: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    CAST_DRAW.with_borrow_mut(|(read, written, counted)| {
        let (mine, other) = if write {
            (&mut *written, &*read)
        } else {
            (&mut *read, &*written)
        };
        if mine.contains(&texture) {
            return;
        }
        mine.push(texture);
        if !other.contains(&texture) {
            return;
        }
        crate::resource::CASTS[5].fetch_add(1, Relaxed);
        if !*counted {
            *counted = true;
            crate::resource::CASTS[4].fetch_add(1, Relaxed);
        }
        static LOGGED: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
        let mut logged = LOGGED.lock().unwrap_or_else(|e| e.into_inner());
        if logged.len() < 32 && !logged.contains(&texture) {
            logged.push(texture);
            let d = crate::resource::cast_describe(texture as This);
            tracing::info!(
                texture = format_args!("{texture:#x}"),
                desc = %d,
                "a draw reads a cast view of a texture it also writes (VICTORY_ALIAS_CAST)"
            );
        }
    });
}

/// The pixel shaders whose draws get their slots listed
/// ([`State::slots_text`]): `VICTORY_LIST_SLOTS`, hash prefixes separated
/// by commas. None by default.
#[cfg(feature = "diagnostics")]
fn list_slots() -> &'static [String] {
    static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        std::env::var("VICTORY_LIST_SLOTS")
            .unwrap_or_default()
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect()
    })
}

/// A fingerprint of the 4 KiB of title memory at `at` (FNV-1a, 64 bits; of
/// 4 KiB of zeros it is always the same value, which `slots.py` knows), or
/// "unreadable".
#[cfg(feature = "diagnostics")]
fn print_4k(at: u64) -> String {
    let mut bytes = [0u8; 4096];
    if at == 0 || !crate::host::read_into(at as *const u8, &mut bytes) {
        return "unreadable".into();
    }
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for b in bytes {
        hash = (hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// The `bytes` of title memory at `at`: how many are mapped, and the
/// fingerprints of the first and the last 4 KiB (a texture's smallest
/// levels lie first, its largest last).
#[cfg(feature = "diagnostics")]
fn memory_state(at: u64, bytes: u64) -> String {
    let mapped = crate::texture::mapped_bytes(at as *const u8, bytes as usize);
    let last = at + bytes.saturating_sub(4096);
    format!(
        "memory={at:#x} mapped={mapped}/{bytes} first4k={} last4k={}",
        print_4k(at),
        print_4k(last)
    )
}

/// Title texture `this` for the frame listing: its size, whether it has a
/// host copy (not made here), its staging buffer's state, whether the host
/// copied into it, and its memory ([`memory_state`]).
#[cfg(feature = "diagnostics")]
fn texture_state(this: This) -> String {
    let Some((at, desc)) = crate::resource::texture_memory(this) else {
        return "not a texture".into();
    };
    // SAFETY: 56 bytes in the description's layout.
    let words = unsafe {
        std::ptr::from_ref(&desc)
            .cast::<[u32; 14]>()
            .read_unaligned()
    };
    let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
    let staged = match crate::texture::staged_state(this) {
        Some((uploaded, dirty)) => format!("staged=yes uploaded={uploaded} dirty={dirty}"),
        None => "staged=no".into(),
    };
    // `VICTORY_STAGED_CHECK`: what was uploaded against the memory now.
    let check = crate::texture::staged_check(this)
        .into_iter()
        .chain(crate::texture::detiled_check(at as u64))
        .map(|c| format!(" {c}"))
        .collect::<String>();
    format!(
        "{}x{} f{} levels={} host_copy={} {staged} host_written={} title_fills={} {}{check}",
        u64::from(words[4]) | u64::from(words[5]) << 32,
        words[6],
        words[8],
        words[7] >> 16,
        crate::resource::host_made(this).is_some(),
        crate::texture::host_wrote(this as usize),
        crate::resource::title_fills(this),
        memory_state(at as u64, bytes)
    )
}

/// A view of the title's heap for the frame listing: a texture with its
/// state ([`texture_state`]; a placed one that has no resource yet with
/// its memory alone), anything else in a few words.
#[cfg(feature = "diagnostics")]
fn view_state(view: Option<&View>) -> String {
    match view {
        None => "no view".into(),
        Some(View::Placed(false, r, d)) if r[0] != 1 => {
            let address = u64::from(d[10]) | u64::from(d[11]) << 32;
            let state = match crate::resource::texture_at_made(address, r) {
                Some(this) => texture_state(this),
                None => format!(
                    "{}x{} f{} levels={} resource=none {}",
                    u64::from(r[4]) | u64::from(r[5]) << 32,
                    r[6],
                    r[8],
                    r[7] >> 16,
                    memory_state(address, crate::resource::placed_bytes(r).unwrap_or(0))
                ),
            };
            // (Last, so that readers of the older lines still find
            // theirs: the level the view starts at, and how many it shows.)
            format!(
                "placed texture view_format={} {state} view_levels={}+{}",
                d[0], d[4], d[5] as i32
            )
        }
        Some(View::Shader(r, d)) if crate::resource::texture_memory(*r as This).is_some() => {
            format!(
                "texture object {r:#x} view_format={} {} view_levels={}",
                d.as_ref().map_or(0, |d| d[0]),
                texture_state(*r as This),
                d.as_ref()
                    .map_or("all".to_owned(), |d| format!("{}+{}", d[4], d[5] as i32))
            )
        }
        Some(v) => format!("{v:?}").chars().take(80).collect(),
    }
}

/// A view in a few words (diagnostics builds).
#[cfg(feature = "diagnostics")]
fn describe(view: Option<&View>) -> String {
    let texture = |r: This| {
        crate::resource::host_made(r).map(|t| {
            let d = crate::desc_cache::resource_desc!(&t);
            format!(
                "{}x{} f{} flags {:#x} of {r:?}",
                d.Width, d.Height, d.Format.0, d.Flags.0
            )
        })
    };
    match view {
        None => "no view".into(),
        Some(v @ View::Shader(r, _)) => texture(*r as This).unwrap_or_else(|| {
            let range = crate::descriptor::host::buffer_range(v);
            format!("buffer {range:?}{}", placed(range))
        }),
        Some(v @ View::Unordered(r, ..)) => match texture(*r as This) {
            Some(t) => format!("uav texture {t}"),
            None => {
                let range = crate::descriptor::host::buffer_range(v);
                format!("uav resource {r:#x} buffer {range:?}{}", placed(range))
            }
        },
        Some(View::Placed(u, r, d)) => format!(
            "placed uav={u} dim {} {}x{} f{} layout {:#x} at {:#x}",
            r[0],
            u64::from(r[4]) | u64::from(r[5]) << 32,
            r[6],
            r[8],
            r[11],
            u64::from(d[10]) | u64::from(d[11]) << 32
        ),
        // The first four values, as a colour rectangle's constants are.
        Some(View::Constant(address, size))
            if *size >= 16 && crate::texture::committed(*address as *const u8, 16) =>
        {
            // SAFETY: 16 committed bytes of title memory.
            let v = unsafe { (*address as *const [f32; 4]).read_unaligned() };
            format!("Constant({address:#x}, {size}) {v:?}")
        }
        Some(v) => format!("{v:?}").chars().take(60).collect(),
    }
}

/// Where the copy a buffer view reads lives (diagnostics: the notes of
/// the timing run), if it has one: the draw that notes it made it ready.
#[cfg(feature = "diagnostics")]
fn placed(range: Option<(u64, u64)>) -> String {
    range
        .and_then(|(address, len)| crate::shadow::find(address, len.max(1)))
        .map_or(String::new(), |copy| format!(" ({})", copy.placement()))
}

/// The console's own primitive topologies.
const TRIANGLE_FAN: u32 = 6;
const RECTANGLES: u32 = 17;
const LINE_LOOP: u32 = 18;
const QUADS: u32 = 19;
const QUAD_STRIP: u32 = 20;

/// Fixed-function state, straight onto the host list.
pub(crate) fn viewports(list: &HostList, viewports: &[D3D12_VIEWPORT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetViewports(viewports) };
}

pub(crate) fn scissors(list: &HostList, rects: &[RECT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetScissorRects(rects) };
}

pub(crate) fn blend_factor(list: &HostList, factor: Option<&[f32; 4]>) {
    // SAFETY: an open list.
    unsafe { list.list.OMSetBlendFactor(factor) };
}

pub(crate) fn stencil_ref(list: &HostList, reference: u32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        format!("STENCIL REF {reference:#x}")
    });
    // SAFETY: an open list.
    unsafe { list.list.OMSetStencilRef(reference) };
}

pub(crate) fn depth_bounds(list: &HostList, min: f32, max: f32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        format!("DEPTH BOUNDS {min}..{max}")
    });
    if crate::host::host().is_some_and(|h| h.depth_bounds())
        && let Ok(l1) = list.list.cast::<ID3D12GraphicsCommandList1>()
    {
        // SAFETY: an open list on a device that supports depth bounds.
        unsafe { l1.OMSetDepthBounds(min, max) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Run 732 (cpath 11-29): a host list cut for hoisted clamps
    /// (`VICTORY_HOIST_CLAMPS=2`) hands its readable memo to the next part
    /// (`VICTORY_CUT_MEMOS`), whose clamp prelude takes indirect clamps until
    /// a shader write to title buffers is declared in it. A writer there of
    /// an unordered buffer view the memo holds (per cascade: set the
    /// arguments, then the indirect dispatch, on one buffer) is passed over
    /// as done already: its write must still stop the hoisting, or the next
    /// indirect dispatch's clamp runs in the prelude, ahead of the writer,
    /// on the arguments an earlier writer left. GPU test (a host device).
    #[test]
    fn gpu_a_writer_passed_over_after_a_hoist_cut_still_keeps_clamps_behind_it() {
        let Some(host) = crate::host::host() else {
            return;
        };
        if !crate::indirect_hoist::on() || !crate::readable_once::on() {
            return;
        }
        let null = std::ptr::null();
        let slots = Box::new([[0u8; 32]; 2]);
        let at = slots[0].as_ptr() as u64;
        let buffer = crate::resource::test_buffer(65536);
        // A raw unordered view of the whole buffer (R32_TYPELESS, BUFFER,
        // 16,384 dwords, RAW): the indirect arguments the writers store.
        let desc: [u32; 10] = [27, 1, 0, 0, 16384, 0, 0, 0, 1, 0];
        crate::descriptor::create_uav(null, buffer, null, &desc, at);
        let view = crate::descriptor::view(at).expect("the view");
        STORES.set(true);
        // W1 in the first part: its write declared, nothing hoisted after it.
        let first = host.new_list().expect("a host list");
        readable(&first, ResourceType::Uav, &view, None, None);
        assert!(
            !crate::indirect_hoist::hoists(&first),
            "W1's write stops the first part's hoisting"
        );
        // The cut before EI1: a fresh part, the memo handed over.
        let second = host.new_list().expect("a host list");
        first.hand_memos(&second);
        assert!(
            crate::indirect_hoist::hoists(&second),
            "a fresh part hoists until a write"
        );
        // W2 in the second part, through the same view, then EI2.
        readable(&second, ResourceType::Uav, &view, None, None);
        assert!(
            !crate::indirect_hoist::hoists(&second),
            "W2's write must stop the second part's hoisting (EI2's clamp after W2)"
        );
    }

    #[test]
    fn a_lone_record_opens_a_window_at_the_remembered_step() {
        // (a mesh dispatch is kind 10, a draw kind 0)
        let remembered = Some((7u64, 10u32, 12u32, 32u32));
        // the same buffer, kind and stride: sixteen records at the title's step
        assert_eq!(
            jump_window(remembered, (7, 10, 12), 1 << 20),
            Some((32, 16))
        );
        // never past the buffer: 100 bytes left hold three records 32 apart
        assert_eq!(jump_window(remembered, (7, 10, 12), 100), Some((32, 3)));
        // one record fits: nothing to open
        assert_eq!(jump_window(remembered, (7, 10, 12), 40), None);
        // another buffer, kind or stride, or nothing remembered: alone, as before
        assert_eq!(jump_window(remembered, (8, 10, 12), 1 << 20), None);
        assert_eq!(jump_window(remembered, (7, 0, 12), 1 << 20), None);
        assert_eq!(jump_window(remembered, (7, 10, 16), 1 << 20), None);
        assert_eq!(jump_window(None, (7, 10, 12), 1 << 20), None);
    }
}

/// `VICTORY_TABLES_TIGHT` (toggled!, off; cpath 11-29, from the house WPR
/// profile 721: `State::tables`' own code 41 ms a frame on the defer
/// threads, its hottest instructions the SipHash-keyed `fresh_tables`
/// probe and a scan of the table's entries at every slot): the list's
/// table cache hashed by a mix of its key's words, and each slot's used
/// resource placed once per table.
fn tables_tight() -> bool {
    // With `VICTORY_REPLAY_CACHE` too (run 861's replay: SipHash on the
    // table cache's keys).
    crate::toggled!("VICTORY_TABLES_TIGHT") || crate::replay_cache::on()
}

/// [`State::fresh_tight`]'s hash: the key's words mixed (the table's
/// address, its slot count, and a content hash of its records).
#[derive(Default)]
struct TightHash(u64);

impl std::hash::Hasher for TightHash {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut b = [0u8; 8];
            b[..chunk.len()].copy_from_slice(chunk);
            self.write_u64(u64::from_le_bytes(b));
        }
    }

    fn write_u32(&mut self, v: u32) {
        self.write_u64(u64::from(v));
    }

    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0 ^ v)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .rotate_left(29);
    }

    fn write_u128(&mut self, v: u128) {
        self.write_u64(v as u64);
        self.write_u64((v >> 64) as u64);
    }
}
