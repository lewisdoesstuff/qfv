//! vk_list: direct recording. A title list records straight into
//! `VkCommandBuffer`s on the thread that calls the title's list methods.
//!
//! - **Command memory** comes from a [`CmdArena`] (a `VkCommandPool` plus
//!   its buffers) checked out for the recording, carried by [`Recorded`]
//!   through submission, and handed back by the retire queue. The next owner
//!   resets the pool on its own thread: no pool is ever touched by two
//!   threads (review C4a); the arena count is bounded by lists in flight (L21).
//! - **Segments.** A console memory-value wait ends a segment and starts
//!   the next ([`Recorder::wait_value`]). A new command buffer starts with no
//!   state, so the recorder **shadows every bound state** (pipeline, heaps,
//!   push block, dynamic state, vertex/index buffers, targets) and re-emits
//!   it at the start of each segment (review C4b). An open render pass
//!   resumes with `LOAD`.
//! - **Barriers** go through [`crate::sync::Tracker`] (vk-lead).
//! - The frontend translates title addresses (`addr`), descriptors (`desc`)
//!   and programs (`shader::pipeline`) before calling; this module only records.
//! - **What the list touches** (S4, re-review 2 C-new-2.5): the recorder
//!   sees Vulkan buffers and device addresses, never title ranges, and
//!   nothing of heap UAVs. So the frontend, which knows the title ranges,
//!   tells it: [`Recorder::note_named`] for every title range a call names
//!   (root, vertex, index, copy, indirect, and the declared ranges of heap
//!   views it binds) and [`Recorder::note_gpu_write`] for every range the
//!   list may write (UAVs as declared, copy and render destinations).
//!   Every written range must also be named (S3: an unbacked page written
//!   by the card would be the shared zero page); `finish` adds them.
//! - **Value writes** (`write32`/`write64`) are one aligned store by a tiny
//!   compute dispatch of the [`ValueWriter`] helper (vk-lead), so a 64-bit
//!   value is never seen torn; the recorder saves and restores the compute
//!   pipeline and push block around it and suspends/resumes an open render
//!   pass (`LOAD`).
//!
//! Packages: WP-09 (Sonnet: recorder, arenas, segments); WP-10 ([`indirect`]:
//! vk-lead contract and clamp shader, Haiku the five signatures); queries
//! call into [`crate::query`] (WP-18).

mod arena_wake;
mod barrier_only;
pub mod card_gap;
pub mod card_time;
pub mod chain_trace;
/// Wave D: the arenas' clamp rings and tables as chunks of two buffers.
pub mod clamp_pool;
mod dgc_rec;
pub mod indirect;
pub mod indirect_vis;
mod lean;
/// Volumetric fog / headlight mist bilateral denoiser (`VICTORY_SMOOTH_MIST`).
pub mod mist;
mod named;
mod programs;
pub mod rgb9e5;
mod rooms;
/// DLSS Ray Reconstruction's guides and the SR/RR bias mask (Wave C).
pub mod rr_guides;
pub mod rv_ring;
mod stage_track;
mod tally;
#[cfg(test)]
mod test_shaders;
pub mod twin_copy;
mod value_order;
pub mod w22a;
pub mod w35;

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

/// Bucket 3 GPU drain counters (10 s): `[end_pass, barriers, all_cmd_barriers,
/// full_barriers, write_values, narrowed, coalesced, dropped, all_cmd from the
/// title, from value writes, from full barriers, from other sites, alias
/// discards, value writes deferred, deferred-value flushes]` (T2.6(1): see
/// [`barrier_opt_on`]; T2.6b: [`value_defer_on`]), then (T2.6c,
/// [`barrier_narrow_on`]) the deferred-value flushes by cause (a title
/// barrier, a recorder op, the end of a segment, an indirect call, anything
/// else), the times queued values were kept past a texture-only barrier or
/// op, the barriers whose source is `ALL_COMMANDS` (real drains, alias
/// discards included) and the queued value writes dropped as overwritten.
static DRAIN_COUNTERS: tally::Tally<DC_LEN> = tally::Tally::new();

/// Why an open render pass was ended (the `end_pass` drain counter split
/// by cause, `PASS_COUNTERS[why]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PassEnd {
    /// A dispatch (compute runs outside passes).
    Compute = 0,
    /// New colour or depth targets.
    Targets = 1,
    /// A title barrier, full or own barrier, or alias discard.
    Barrier = 2,
    /// A copy, resolve, image fill, depth conversion or colour snapshot.
    Copy = 3,
    /// A clear of an image that is not one of the pass's targets.
    Clear = 4,
    /// A value write (or the flush of queued ones).
    Value = 5,
    /// An indirect call's inline clamp.
    Indirect = 6,
    /// The frontend's own commands (`external`: RT builds).
    External = 7,
    /// A timestamp write.
    Timestamp = 8,
    /// The end of the command buffer (a value wait or the list's end).
    Segment = 9,
}
const PASS_END_NAMES: [&str; 10] = [
    "compute",
    "targets",
    "barrier",
    "copy",
    "clear",
    "value",
    "indirect",
    "external",
    "timestamp",
    "segment",
];
const PC_PASSES: usize = 10;
const PC_EMPTY_PASSES: usize = 11;
const PC_SEGMENTS: usize = 12;
const PC_EMPTY_SEGMENTS: usize = 13;
/// Value waits, those met with nothing recorded since the command buffer
/// began, and those folded into its wait (`VICTORY_VK_WAIT_MERGE`).
const PC_WAITS: usize = 14;
const PC_WAIT_ON_EMPTY: usize = 15;
const PC_WAIT_MERGED: usize = 16;
const PC_LEN: usize = 17;
/// Pass ends by [`PassEnd`], then passes begun, passes ended with no draw
/// or clear in them, command buffers ended, and those with nothing
/// recorded (10 s, beside [`DRAIN_COUNTERS`]).
static PASS_COUNTERS: tally::Tally<PC_LEN> = tally::Tally::new();
const DC_NARROWED: usize = 5;
const DC_COALESCED: usize = 6;
const DC_DROPPED: usize = 7;
const DC_ALL_TITLE: usize = 8;
const DC_DISCARDS: usize = 12;
const DC_VALUE_DEFERRED: usize = 13;
const DC_VALUE_FLUSHES: usize = 14;
const DC_FLUSH_TITLE: usize = 15;
const DC_FLUSH_OP: usize = 16;
const DC_FLUSH_END: usize = 17;
const DC_FLUSH_INDIRECT: usize = 18;
const DC_FLUSH_OTHER: usize = 19;
const DC_VALUE_KEPT: usize = 20;
const DC_SRC_ALL: usize = 21;
const DC_VALUE_DEAD: usize = 22;
/// H27A: barriers whose graphics source stages were dropped (beside
/// `narrowed`, the `ALL_COMMANDS` ones; `stage_track::Narrow::Gfx`).
const DC_GFX_NARROWED: usize = 23;
/// W4 probe ([`stage_track::IdleProbe`]): barriers whose source stages had
/// no new work, those the previous barrier already covered, and barriers
/// after work the recorder could not classify.
const DC_W4_SRC_IDLE: usize = 24;
const DC_W4_DROPPABLE: usize = 25;
const DC_W4_UNEXPLAINED: usize = 26;
/// GPU Wave 4: async-RT coalesced/overlapped/no-overlap counters, broadened
/// non-attachment deferred barriers, and `LOAD_OP_DONT_CARE` after discard.
const DC_RT_COALESCED: usize = 27;
const DC_RT_OVERLAPPED: usize = 28;
const DC_RT_NO_OVERLAP: usize = 29;
const DC_NON_ATT_DEFERRED: usize = 30;
const DC_DISCARD_LOAD_DC: usize = 31;
/// GPU Wave 8: breakdown of `all_cmd_value`, non-deferred mid-pass barriers,
/// and discarded images kept/wiped across compute dispatches.
const DC_ALL_VAL_PRE: usize = 32;
const DC_ALL_VAL_HELD: usize = 33;
const DC_NON_ATT_IND_DEFERRED: usize = 34;
const DC_NAB_TRANS_UAV: usize = 35;
const DC_NAB_TRANS_SRV: usize = 36;
const DC_NAB_TRANS_ATT: usize = 37;
const DC_NAB_UAV: usize = 38;
const DC_NAB_GLOBAL_GFX: usize = 39;
const DC_NAB_VALUES: usize = 40;
const DC_NAB_OTHER: usize = 41;
const DC_DISCARD_KEPT_CMP: usize = 42;
const DC_DISCARD_WIPED_CMP: usize = 43;
/// GPU Wave 7: why an async-RT batch was joined (`bar`, `rayq`, `uav`,
/// `copy`, `ext`, `end`).
const DC_RT_JOIN_BAR: usize = 44;
const DC_RT_JOIN_RAYQ: usize = 45;
const DC_RT_JOIN_UAV: usize = 46;
const DC_RT_JOIN_COPY: usize = 47;
const DC_RT_JOIN_EXT: usize = 48;
const DC_RT_JOIN_END: usize = 49;
const DC_LEN: usize = 50;

/// Deferred value writes held at most before they are flushed anyway.
const MAX_DEFERRED_VALUES: usize = 256;

/// Where a queued barrier came from (`Recorder::pending_src` bits): the
/// ALL_COMMANDS barriers are counted per source.
const SRC_TITLE: u8 = 1;
const SRC_VALUE: u8 = 2;
const SRC_FULL: u8 = 4;

/// T2.6(1) barrier narrowing, on unless `VICTORY_VK_BARRIER_OPT=0` / `off`
/// (H27A: the switch is read again; it had been hard-wired on):
/// - a coalesced barrier whose source is `ALL_COMMANDS` is narrowed to the
///   compute and transfer stages (and their writes) when no render pass has
///   begun since the last barrier that covered every graphics stage, in the
///   same command buffer ([`StageTrack`]);
/// - H27A (`VICTORY_VK_BARRIER_OPT_GFX=0` turns this part off alone): so
///   are the graphics stages of any other barrier's source then (the title's
///   barriers in compute stretches; see `stage_track`);
/// - a title barrier recorded right after an alias discard (a full
///   `ALL_COMMANDS` -> `ALL_COMMANDS` barrier with nothing in between) is
///   dropped ([`Recorder::barrier_after_discard`]).
///
/// The alias discard barriers themselves are never narrowed. Flippable by
/// bench lap (`VICTORY_BENCH_AB=VICTORY_VK_BARRIER_OPT`,
/// [`set_barrier_opt`]); every decision reads it, so a flip takes effect at
/// the next barrier. Tests see it on.
#[inline]
pub fn barrier_opt_on() -> bool {
    if cfg!(test) {
        return true;
    }
    match BARRIER_OPT.load(Ordering::Relaxed) {
        BARRIER_OPT_UNREAD => {
            let on = env_on("VICTORY_VK_BARRIER_OPT");
            if BARRIER_OPT
                .compare_exchange(
                    BARRIER_OPT_UNREAD,
                    u8::from(on),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                )
                .is_ok()
            {
                tracing::info!(
                    on,
                    "vk VICTORY_VK_BARRIER_OPT (barrier sources narrowed after a cover, barriers dropped after a discard)"
                );
            }
            BARRIER_OPT.load(Ordering::Relaxed) == 1
        }
        v => v == 1,
    }
}

/// [`barrier_opt_on`]'s state: not read yet, off, on.
const BARRIER_OPT_UNREAD: u8 = 2;
static BARRIER_OPT: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(BARRIER_OPT_UNREAD);

/// The bench A/B's value for [`barrier_opt_on`] (victory-gpu's `ab.rs`).
pub fn set_barrier_opt(on: bool) {
    BARRIER_OPT.store(u8::from(on), Ordering::Relaxed);
}

/// A default-on switch: on unless the variable is `0` or `off`.
pub(crate) fn env_on(name: &str) -> bool {
    !matches!(std::env::var(name).as_deref(), Ok("0") | Ok("off"))
}

/// T2.6b deferred value writes (always on). A title `WriteValue32/64` stores "after the
/// work before it": a later store is always allowed, so
/// [`Recorder::write_value_buf`] queues the store instead of draining the
/// card (`ALL_COMMANDS` pre-barrier, render pass broken) at every marker.
/// The queued stores go out, in order, behind one pre-barrier merged into
/// the next title or full barrier, `external`, a non-buffer value write, a
/// value wait or the end of the segment (so the submitter's per-segment
/// `writes` and timeline waits are unchanged). The title has to put a
/// barrier between a value write and any card read of it, as in D3D12
/// (`WriteBufferImmediate` needs `COPY_DEST` and a transition after).
#[inline]
pub fn value_defer_on() -> bool {
    true
}

/// T2.6c, on unless `VICTORY_VK_BARRIER_NARROW=0` (run 1762: ~80 value
/// flushes a frame, nearly one per title barrier, each widening that barrier
/// to an `ALL_COMMANDS` drain and adding a post-barrier). Value writes queued
/// under [`value_defer_on`] land in title buffer memory, so only what can
/// touch buffer memory has to see them first:
/// - a title barrier the frontend says orders textures only
///   ([`Recorder::barrier_scoped`]: enhanced `TEXTURE` groups, transitions
///   and UAV barriers of textures) keeps them queued;
/// - so do the recorder's image-only ops: image copies, resolves, image
///   fills and clears, alias discards. The discard's barrier also takes the
///   pending memory barrier and a global memory dependency in the same call.
///
/// Buffer, global, aliasing and unknown barriers, buffer copies, indirect
/// calls, `external`, full barriers and the segment's end still flush them
/// behind the same `ALL_COMMANDS` pre-barrier, so the host and other queues
/// still see a value only after all the work before it (class A/C homes are
/// title memory the CPU reads directly). A store that a later queued store
/// overwrites whole is dropped: nothing could read it in between.
/// Opt-in (`VICTORY_VK_VALUE_BARRIER_OPT=1`, default OFF):
/// - Coalesces contiguous `cmd_update_buffer` writes to the same
///   `(vk::Buffer, offset)` inside [`Recorder::flush_values`] (up to 64 KiB,
///   preserving exact title order for overlapping addresses).
/// - Narrows [`Recorder::flush_values`]'s pre-barrier from `ALL_COMMANDS` /
///   `MEMORY_WRITE` when [`StageTrack`] knows the exact prior writers.
/// - Deduplicates back-to-back empty barriers in [`Recorder::emit_pending_barrier`]
///   when zero commands ran since the prior barrier.
///
/// Disabled by default: bisect runs 3195–3201 showed `VALUE_BARRIER_OPT`
/// caused water tile flicker, boiling house shadows, and dark road shadow
/// blotches from missing ROP depth/color write flushes.
#[inline]
pub fn value_barrier_opt_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_VK_VALUE_BARRIER_OPT").as_deref() == Ok("1");
        tracing::info!(
            on,
            "vk VICTORY_VK_VALUE_BARRIER_OPT (value barrier narrowing, update coalescing, empty barrier dedup)"
        );
        on
    })
}

/// Maximum bytes for a single `vkCmdUpdateBuffer` call (Vulkan spec limit).
const MAX_UPDATE_BUFFER_BYTES: usize = 65536;

/// One coalesced `vkCmdUpdateBuffer` chunk planned by [`plan_value_batches`].
#[derive(Clone, Debug, PartialEq, Eq)]
struct ValueChunk {
    buffer: vk::Buffer,
    offset: u64,
    first_gpu: vk::DeviceAddress,
    bytes: Vec<u8>,
}

/// Groups deferred `(buffer, offset, w)` value writes into minimal
/// `vkCmdUpdateBuffer` chunks (up to `max_chunk_bytes` each) and
/// barrier-separated batches, preserving exact title order for overlapping
/// addresses.
fn plan_value_batches(
    vals: &[(vk::Buffer, u64, ValueWrite)],
    max_chunk_bytes: usize,
) -> Vec<Vec<ValueChunk>> {
    let mut batches: Vec<Vec<ValueChunk>> = Vec::new();
    let mut current: Vec<ValueChunk> = Vec::new();
    let mut ranges: Vec<(vk::DeviceAddress, vk::DeviceAddress)> = Vec::new();
    for &(buffer, offset, w) in vals {
        let len = if w.wide { 8 } else { 4 };
        let r = (w.gpu, w.gpu + len as u64);
        if ranges.iter().any(|g| g.0 < r.1 && r.0 < g.1) {
            if !current.is_empty() {
                batches.push(std::mem::take(&mut current));
            }
            ranges.clear();
        }
        let bytes = &w.value.to_le_bytes()[..len];
        if let Some(last) = current.last_mut()
            && last.buffer == buffer
            && last.offset + last.bytes.len() as u64 == offset
            && last.first_gpu + last.bytes.len() as u64 == w.gpu
            && last.bytes.len() + len <= max_chunk_bytes
        {
            last.bytes.extend_from_slice(bytes);
        } else {
            current.push(ValueChunk {
                buffer,
                offset,
                first_gpu: w.gpu,
                bytes: bytes.to_vec(),
            });
        }
        ranges.push(r);
    }
    if !current.is_empty() {
        batches.push(current);
    }
    batches
}

/// Whether `b` only orders non-graphics / non-attachment work and may be
/// deferred into `pending_barrier` while a render pass is open, avoiding an
/// unnecessary `vkCmdEndRendering` + `vkCmdBeginRendering`.
///
/// When `colors` / `depth` are supplied (the currently open pass's bound
/// attachments), `Transition` barriers on non-attachment images or buffers
/// whose `after` state is strictly non-graphics (transfer/resolve/RT-AS) are
/// also safe to defer because every copy/resolve/RT op ends the pass first.
/// `Global` barriers whose `sync_after` is strictly non-graphics are also
/// safe to defer because `pending_barrier` is emitted after
/// `vkCmdEndRendering`, before any subsequent non-graphics command runs.
#[cfg(test)]
#[inline]
fn is_non_att_deferrable(b: &[ConsoleBarrier]) -> bool {
    is_non_att_deferrable_for_pass(b, &[], None)
}

#[inline]
fn pass_binds_image(colors: &[ColorTarget], depth: Option<&DepthTarget>, img: vk::Image) -> bool {
    colors.iter().any(|c| c.image == img) || depth.is_some_and(|d| d.image == img)
}

/// Classification of whether a title barrier can be deferred past an open
/// render pass without ending it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PassBarrierDefer {
    /// Must end the open pass immediately.
    No,
    /// Strictly non-graphics destination; safe to defer until the pass ends.
    Always,
    /// Non-graphics plus `DRAW_INDIRECT` / `INDIRECT_ARGUMENT`; safe to defer
    /// across direct draws, flushed only if an indirect call runs before the
    /// pass ends (`Recorder::reads_indirect`).
    BeforeIndirect,
}

#[inline]
fn classify_non_att_deferrable_for_pass(
    b: &[ConsoleBarrier],
    colors: &[ColorTarget],
    depth: Option<&DepthTarget>,
) -> PassBarrierDefer {
    use crate::sync::{barrier_sync as BS, state};
    const NON_GFX_SYNC: u32 = BS::COMPUTE_SHADING
        | BS::COPY
        | BS::CLEAR_UNORDERED_ACCESS_VIEW
        | BS::BUILD_RAYTRACING_ACCELERATION_STRUCTURE
        | BS::COPY_RAYTRACING_ACCELERATION_STRUCTURE
        | BS::EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO;
    const NON_GFX_OR_IND_SYNC: u32 = NON_GFX_SYNC | BS::EXECUTE_INDIRECT;
    const NON_GFX_DEST_STATE: u32 = state::COPY_DEST
        | state::COPY_SOURCE
        | state::RESOLVE_DEST
        | state::RESOLVE_SOURCE
        | state::RAYTRACING_ACCELERATION_STRUCTURE;
    const NON_GFX_OR_IND_DEST_STATE: u32 = NON_GFX_DEST_STATE | state::INDIRECT_ARGUMENT;
    if b.is_empty() {
        return PassBarrierDefer::No;
    }
    let mut needs_indirect_flush = false;
    for x in b {
        match x {
            ConsoleBarrier::Global { sync_after, .. } => {
                if *sync_after == 0 {
                    return PassBarrierDefer::No;
                }
                if (*sync_after & !NON_GFX_SYNC) == 0 {
                    continue;
                }
                if (*sync_after & !NON_GFX_OR_IND_SYNC) == 0 {
                    needs_indirect_flush = true;
                    continue;
                }
                return PassBarrierDefer::No;
            }
            ConsoleBarrier::Transition { image, after, .. } => {
                if *after == 0 || image.is_some_and(|img| pass_binds_image(colors, depth, img)) {
                    return PassBarrierDefer::No;
                }
                if (*after & !NON_GFX_DEST_STATE) == 0 {
                    continue;
                }
                if (*after & !NON_GFX_OR_IND_DEST_STATE) == 0 {
                    needs_indirect_flush = true;
                    continue;
                }
                return PassBarrierDefer::No;
            }
            _ => return PassBarrierDefer::No,
        }
    }
    if needs_indirect_flush {
        PassBarrierDefer::BeforeIndirect
    } else {
        PassBarrierDefer::Always
    }
}

#[cfg(test)]
#[inline]
fn is_non_att_deferrable_for_pass(
    b: &[ConsoleBarrier],
    colors: &[ColorTarget],
    depth: Option<&DepthTarget>,
) -> bool {
    classify_non_att_deferrable_for_pass(b, colors, depth) == PassBarrierDefer::Always
}

/// Diagnostic counter index explaining why a mid-pass barrier was not
/// deferred (`DC_NAB_*`).
#[inline]
fn non_att_reject_counter(
    b: &[ConsoleBarrier],
    colors: &[ColorTarget],
    depth: Option<&DepthTarget>,
) -> usize {
    use crate::sync::state;
    for x in b {
        match x {
            ConsoleBarrier::Transition { image, after, .. } => {
                if image.is_some_and(|img| pass_binds_image(colors, depth, img)) {
                    return DC_NAB_TRANS_ATT;
                }
                if (*after & state::UNORDERED_ACCESS) != 0 {
                    return DC_NAB_TRANS_UAV;
                }
                if (*after & (state::NON_PIXEL_SHADER_RESOURCE | state::PIXEL_SHADER_RESOURCE)) != 0
                {
                    return DC_NAB_TRANS_SRV;
                }
            }
            ConsoleBarrier::Uav { .. } => return DC_NAB_UAV,
            ConsoleBarrier::Global { .. } => return DC_NAB_GLOBAL_GFX,
            ConsoleBarrier::Aliasing { .. } => return DC_NAB_OTHER,
        }
    }
    DC_NAB_OTHER
}

/// Whether `b` explicitly names ray-tracing acceleration structures or
/// ray-tracing sync stages (so a pending async-compute RT batch must join).
#[inline]
fn barrier_mentions_rt(b: &[ConsoleBarrier]) -> bool {
    use crate::sync::{barrier_sync as BS, state};
    const RT_SYNC: u32 = BS::RAYTRACING
        | BS::BUILD_RAYTRACING_ACCELERATION_STRUCTURE
        | BS::COPY_RAYTRACING_ACCELERATION_STRUCTURE
        | BS::EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO;
    b.iter().any(|x| match x {
        ConsoleBarrier::Global {
            sync_before,
            sync_after,
            ..
        } => (*sync_before | *sync_after) & RT_SYNC != 0,
        ConsoleBarrier::Transition { before, after, .. } => {
            (*before | *after) & state::RAYTRACING_ACCELERATION_STRUCTURE != 0
        }
        ConsoleBarrier::Uav { .. } | ConsoleBarrier::Aliasing { .. } => false,
    })
}

/// GPU Wave 4 (`VICTORY_VK_VALUE_BARRIER_NARROW`, on unless `=0`): narrow
/// `flush_values_pre_src` even when `stages.unknown` is true, because
/// `vkCmdUpdateBuffer` writes small value buffers that never alias color/depth
/// attachments or RT acceleration structures.
#[inline]
pub fn value_barrier_narrow_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = env_on("VICTORY_VK_VALUE_BARRIER_NARROW");
        if !cfg!(test) {
            tracing::info!(
                on,
                "vk VICTORY_VK_VALUE_BARRIER_NARROW (narrow flush_values pre-barrier without ALL_COMMANDS)"
            );
        }
        on
    })
}

/// GPU Wave 9B (`VICTORY_VK_EXT_FOREIGN_NARROW`, on unless `=0` / `off`):
/// narrow `Recorder::external_foreign`'s exit barrier from
/// `ALL_COMMANDS -> ALL_COMMANDS` to the compute/transfer/color/depth stages
/// used by DLSS SR/RR, FG, mist, and guide prep.
#[inline]
pub fn ext_foreign_narrow_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = env_on("VICTORY_VK_EXT_FOREIGN_NARROW");
        if !cfg!(test) {
            tracing::info!(
                on,
                "vk VICTORY_VK_EXT_FOREIGN_NARROW (narrow external_foreign exit barrier)"
            );
        }
        on
    })
}

/// GPU Wave 4 (`VICTORY_VK_DISCARD_LOAD_DONT_CARE`, on unless `=0`): use
/// `VK_ATTACHMENT_LOAD_OP_DONT_CARE` instead of `LOAD` for the first render
/// pass that binds an image invalidated by `alias_discard_images`.
#[inline]
pub fn discard_load_dont_care_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = env_on("VICTORY_VK_DISCARD_LOAD_DONT_CARE");
        if !cfg!(test) {
            tracing::info!(
                on,
                "vk VICTORY_VK_DISCARD_LOAD_DONT_CARE (LOAD_OP_DONT_CARE after alias_discard)"
            );
        }
        on
    })
}

/// Stages that can read or write small CPU-signaled value buffers
/// (`vkCmdUpdateBuffer`). Excludes color/depth attachment output and RT AS
/// build stages which cannot alias value buffers.
const VALUE_BUFFER_STAGES: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::from_raw(
    NON_GFX_STAGES.as_raw()
        | vk::PipelineStageFlags2::PRE_RASTERIZATION_SHADERS.as_raw()
        | vk::PipelineStageFlags2::FRAGMENT_SHADER.as_raw(),
);

/// GPU Wave 8 (`VICTORY_VK_VALUE_POST_NARROW`, on unless `=0`):
/// - Narrow `flush_values`'s pre-barrier even when `VICTORY_VK_VALUE_BARRIER_OPT`
///   is off whenever a title barrier is held right behind the value write
///   (`value_order::on()`) OR no render pass ran since the last cover
///   (`!stages.unknown && !stages.gfx`), preserving every cross-pass ROP flush
///   that `c76da32c0` protected.
/// - Narrow the compute-fallback `write_value` post-barrier from
///   `ALL_COMMANDS | HOST` to `VALUE_READERS`.
#[inline]
pub fn value_post_narrow_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = env_on("VICTORY_VK_VALUE_POST_NARROW");
        if !cfg!(test) {
            tracing::info!(
                on,
                "vk VICTORY_VK_VALUE_POST_NARROW (narrow flush_values pre-barrier when safe & write_value post-barrier)"
            );
        }
        on
    })
}

/// Pre-barrier source scope for [`Recorder::flush_values`]: buffer value
/// writes (`vkCmdUpdateBuffer`) cannot race with color/depth attachment writes
/// (images only), so when `stages.unknown` is false we avoid `ALL_COMMANDS`
/// and `MEMORY_WRITE`, keeping `ALL_GRAPHICS` only as an execution dependency
/// for WAR when a render pass ran since the last cover. When
/// [`value_barrier_narrow_on`] is true, even `stages.unknown` narrows to
/// [`VALUE_BUFFER_STAGES`] + `SHADER_WRITE | TRANSFER_WRITE`.
#[cfg(test)]
#[inline]
fn flush_values_pre_src(
    stages: StageTrack,
    opt: bool,
) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    flush_values_pre_src_for(stages, opt, false)
}

#[inline]
fn flush_values_pre_src_for(
    stages: StageTrack,
    opt: bool,
    has_held_dep: bool,
) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    let safe_without_opt =
        value_post_narrow_on() && (has_held_dep || (!stages.unknown && !stages.gfx));
    if !opt && !safe_without_opt {
        return (S::ALL_COMMANDS, A::MEMORY_WRITE);
    }
    if stages.unknown {
        if value_barrier_narrow_on() {
            return (VALUE_BUFFER_STAGES, A::SHADER_WRITE | A::TRANSFER_WRITE);
        }
        return (S::ALL_COMMANDS, A::MEMORY_WRITE);
    }
    let mut ss = NON_GFX_STAGES;
    let mut sa = A::SHADER_WRITE | A::TRANSFER_WRITE;
    if stages.gfx {
        ss |= if value_barrier_narrow_on() {
            S::PRE_RASTERIZATION_SHADERS | S::FRAGMENT_SHADER
        } else {
            S::ALL_GRAPHICS
        };
    }
    if stages.g_writes.contains(A::SHADER_WRITE) {
        sa |= A::SHADER_WRITE;
    }
    (ss, sa)
}

#[inline]
pub fn barrier_narrow_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_VK_BARRIER_NARROW").as_deref() != Ok("0");
        tracing::info!(
            on,
            "vk VICTORY_VK_BARRIER_NARROW (values kept past texture barriers)"
        );
        on
    })
}

/// On unless `VICTORY_VK_WAIT_MERGE=0` (run 1786's card timeline: ~63% of
/// the command buffers ran nothing, each behind a value wait, and the card
/// sat idle ~8 us before each). A value wait met before anything was
/// recorded in the command buffer does not end it: the wait goes onto the
/// buffer's own (the list's first: none) when one of the two implies the
/// other ([`stronger_wait`]), so the empty buffer and its submission are
/// never made. Every schedule this allows the original allowed too: the
/// submitter may check the second wait on the same memory it saw meet the
/// first, so "the stronger one held" is one of the original's outcomes.
#[inline]
pub fn wait_merge_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_VK_WAIT_MERGE").as_deref() != Ok("0");
        tracing::info!(
            on,
            "vk VICTORY_VK_WAIT_MERGE (waits folded into an empty segment's)"
        );
        on
    })
}

/// The values a wait accepts (`submit::holds`): an inclusive interval, or
/// every value but one (`!=`); `None` for "never" and the empty intervals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WaitSet {
    Range(u64, u64),
    AllBut(u64),
}

fn wait_set(w: &ValueWait) -> Option<WaitSet> {
    let max = if w.wide {
        u64::MAX
    } else {
        u64::from(u32::MAX)
    };
    let r = w.reference & max;
    Some(match w.comparison {
        1 => return None,
        2 => WaitSet::Range(0, r.checked_sub(1)?),
        3 => WaitSet::Range(r, r),
        4 => WaitSet::Range(0, r),
        5 => WaitSet::Range(r.checked_add(1).filter(|&x| x <= max)?, max),
        6 => WaitSet::AllBut(r),
        7 => WaitSet::Range(r, max),
        _ => WaitSet::Range(0, max),
    })
}

/// Whether every value `b` accepts `a` accepts too (`max`: the width's top).
fn wait_subset(b: WaitSet, a: WaitSet, max: u64) -> bool {
    match (b, a) {
        (WaitSet::Range(lb, hb), WaitSet::Range(la, ha)) => la <= lb && hb <= ha,
        (WaitSet::Range(lb, hb), WaitSet::AllBut(x)) => x < lb || hb < x,
        // Everything but `x` inside `[la, ha]`.
        (WaitSet::AllBut(x), WaitSet::Range(la, ha)) => {
            (la == 0 || (la == 1 && x == 0)) && (ha == max || (ha == max - 1 && x == max))
        }
        (WaitSet::AllBut(x), WaitSet::AllBut(y)) => x == y,
    }
}

/// Of two value waits met back to back with nothing between them, the one
/// that implies the other (on the same address and width), if any: waiting
/// for it alone is waiting for both. `None`: they cannot be folded (other
/// addresses or widths, neither implies the other, or a "never").
fn stronger_wait(a: &ValueWait, b: &ValueWait) -> Option<ValueWait> {
    if a.address != b.address || a.wide != b.wide {
        return None;
    }
    let max = if a.wide {
        u64::MAX
    } else {
        u64::from(u32::MAX)
    };
    let (sa, sb) = (wait_set(a)?, wait_set(b)?);
    if wait_subset(sb, sa, max) {
        Some(*b)
    } else if wait_subset(sa, sb, max) {
        Some(*a)
    } else {
        None
    }
}

#[cfg(test)]
mod wait_merge_tests {
    use super::*;

    fn w(comparison: u32, reference: u64) -> ValueWait {
        ValueWait {
            address: 0x1000,
            comparison,
            reference,
            wide: false,
        }
    }

    /// Exhaustive over small values: `stronger_wait` picks a wait whose
    /// accepted values are exactly the intersection of both (so it implies
    /// both) whenever it folds, and folds whenever one implies the other.
    #[test]
    fn vk_cpu_a_folded_wait_accepts_exactly_what_both_accept() {
        let refs = [0u64, 1, 2, 5, 0xffff_fffe, 0xffff_ffff];
        let vals = [
            0u64,
            1,
            2,
            3,
            4,
            5,
            6,
            0xffff_fffd,
            0xffff_fffe,
            0xffff_ffff,
        ];
        for ca in 0..=9 {
            for cb in 0..=9 {
                for &ra in &refs {
                    for &rb in &refs {
                        let (a, b) = (w(ca, ra), w(cb, rb));
                        let hold = |x: &ValueWait, v: u64| crate::submit::holds(x, v);
                        let a_in_b = vals.iter().all(|&v| !hold(&a, v) || hold(&b, v));
                        let b_in_a = vals.iter().all(|&v| !hold(&b, v) || hold(&a, v));
                        match stronger_wait(&a, &b) {
                            Some(m) => {
                                for &v in &vals {
                                    assert_eq!(
                                        hold(&m, v),
                                        hold(&a, v) && hold(&b, v),
                                        "{a:?} {b:?} -> {m:?} at {v:#x}"
                                    );
                                }
                            }
                            None => {
                                // A wait that accepts nothing (`never`,
                                // `< 0`, `> max`) is never folded;
                                // otherwise neither implies the other.
                                let never = |x: &ValueWait| vals.iter().all(|&v| !hold(x, v));
                                if !never(&a) && !never(&b) {
                                    assert!(!a_in_b && !b_in_a, "{a:?} {b:?} not folded");
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn vk_cpu_waits_on_other_addresses_or_widths_are_never_folded() {
        let a = w(7, 3);
        let mut b = w(7, 5);
        b.address = 0x2000;
        assert_eq!(stronger_wait(&a, &b), None);
        let mut c = w(7, 5);
        c.wide = true;
        assert_eq!(stronger_wait(&a, &c), None);
        assert_eq!(stronger_wait(&a, &w(7, 5)), Some(w(7, 5)));
        assert_eq!(stronger_wait(&w(7, 5), &a), Some(w(7, 5)));
        assert_eq!(stronger_wait(&w(3, 4), &w(7, 2)), Some(w(3, 4)));
        assert_eq!(stronger_wait(&w(2, 4), &w(7, 2)), None);
        // 32-bit: the reference's high half is not compared.
        assert_eq!(stronger_wait(&w(7, 0x1_0000_0003), &w(7, 5)), Some(w(7, 5)));
    }
}

/// Where queued value writes are flushed from (a `DC_FLUSH_*` counter).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FlushWhy {
    Title = DC_FLUSH_TITLE as isize,
    Op = DC_FLUSH_OP as isize,
    End = DC_FLUSH_END as isize,
    Indirect = DC_FLUSH_INDIRECT as isize,
    Other = DC_FLUSH_OTHER as isize,
}

/// The queued value writes `vals` (title order) without the ones a later
/// one overwrites whole: the final bytes are the same, and nothing can read
/// in between (they are all recorded back to back). Returns how many went.
fn drop_overwritten(vals: &mut Vec<(vk::Buffer, u64, ValueWrite)>) -> usize {
    let span = |w: &ValueWrite| (w.gpu, w.gpu + if w.wide { 8 } else { 4 });
    let n = vals.len();
    if n < 2 {
        return 0;
    }
    let mut keep = vec![true; n];
    for i in 0..n {
        let (s, e) = span(&vals[i].2);
        keep[i] = !vals[i + 1..].iter().any(|(_, _, l)| {
            let (ls, le) = span(l);
            ls <= s && e <= le
        });
    }
    let mut it = keep.iter();
    vals.retain(|_| *it.next().unwrap_or(&true));
    n - vals.len()
}

/// What a value write is made visible to: the host watcher (`submit.rs`) and
/// later shader, indirect and transfer commands. `MEMORY_READ` stands for the
/// reads of those stages, so that the indirect one is owed like any other
/// barrier's ([`indirect_vis`]).
const VALUE_READERS: (vk::PipelineStageFlags2, vk::AccessFlags2) = {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    (
        S::from_raw(
            S::HOST.as_raw()
                | S::COMPUTE_SHADER.as_raw()
                | S::FRAGMENT_SHADER.as_raw()
                | S::DRAW_INDIRECT.as_raw()
                | S::TRANSFER.as_raw(),
        ),
        A::from_raw(
            A::MEMORY_READ.as_raw()
                | A::HOST_READ.as_raw()
                | A::SHADER_WRITE.as_raw()
                | A::TRANSFER_WRITE.as_raw(),
        ),
    )
};

/// A memory dependency: (source stages, source accesses, destination
/// stages, destination accesses).
type Dep = (
    vk::PipelineStageFlags2,
    vk::AccessFlags2,
    vk::PipelineStageFlags2,
    vk::AccessFlags2,
);

/// `pending` with `dep` merged in: back-to-back barriers coalesce into one
/// `vkCmdPipelineBarrier2` (the union of both sides).
#[inline]
fn merge_dep(pending: Option<Dep>, (ss, sa, ds, da): Dep) -> Dep {
    match pending {
        Some((pss, psa, pds, pda)) => (pss | ss, psa | sa, pds | ds, pda | da),
        None => (ss, sa, ds, da),
    }
}

/// The stages the recorder's own non-pass work runs in: compute (dispatches,
/// the value writer, indirect clamps), transfers (copies, fills, clears,
/// resolves, query copies) and indirect argument reads.
const NON_GFX_STAGES: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::from_raw(
    vk::PipelineStageFlags2::COMPUTE_SHADER.as_raw()
        | vk::PipelineStageFlags2::ALL_TRANSFER.as_raw()
        | vk::PipelineStageFlags2::DRAW_INDIRECT.as_raw(),
);

pub(crate) use stage_track::{IdleProbe, Narrow, StageTrack};

impl Recorder {
    /// Counts what [`StageTrack::emit`] did to a barrier.
    #[inline]
    fn count_narrow(&mut self, how: Narrow) {
        match how {
            Narrow::No => {}
            Narrow::All => {
                self.counts.drain[DC_NARROWED] += 1;
            }
            Narrow::Gfx => {
                self.counts.drain[DC_GFX_NARROWED] += 1;
            }
        }
    }
}

/// [`Recorder::console_sync`]'s calls: cache flags only (nothing
/// recorded), switched off, a barrier, a barrier that ended an open pass.
static SYNC_COUNTS: tally::Tally<4> = tally::Tally::new();

/// Every 10 s: [`SYNC_COUNTS`] (and zeroes them).
fn report_sync_counts() {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    static LAST_MS: AtomicU64 = AtomicU64::new(0);
    let now_ms = START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64
        + 1;
    let prev = LAST_MS.load(Ordering::Relaxed);
    if now_ms.saturating_sub(prev) >= 10_000
        && LAST_MS
            .compare_exchange(prev, now_ms, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        let c = SYNC_COUNTS.take();
        tracing::info!(
            cache_only = c[0],
            off = c[1],
            barriers = c[2],
            barriers_ending_a_pass = c[3],
            "vk console pipeline syncs (10 s)"
        );
    }
}

#[inline]
fn report_drain_counters() {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    static LAST_MS: AtomicU64 = AtomicU64::new(0);
    let now_ms = START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64
        + 1;
    let prev = LAST_MS.load(Ordering::Relaxed);
    if now_ms.saturating_sub(prev) >= 10_000
        && LAST_MS
            .compare_exchange(prev, now_ms, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        let c = DRAIN_COUNTERS.take();
        let pc = PASS_COUNTERS.take();
        let why: Vec<String> = PASS_END_NAMES
            .iter()
            .zip(&pc)
            .map(|(n, v)| format!("{n}={v}"))
            .collect();
        tracing::info!(
            end_pass = c[0],
            barriers = c[1],
            all_cmd = c[2],
            full_b = c[3],
            write_val = c[4],
            narrowed = c[DC_NARROWED],
            gfx_narrowed = c[DC_GFX_NARROWED],
            coalesced = c[DC_COALESCED],
            dropped = c[DC_DROPPED],
            all_cmd_title = c[DC_ALL_TITLE],
            all_cmd_value = c[DC_ALL_TITLE + 1],
            all_cmd_full = c[DC_ALL_TITLE + 2],
            all_cmd_other = c[DC_ALL_TITLE + 3],
            discards = c[DC_DISCARDS],
            value_deferred = c[DC_VALUE_DEFERRED],
            value_flushes = c[DC_VALUE_FLUSHES],
            flush_title = c[DC_FLUSH_TITLE],
            flush_op = c[DC_FLUSH_OP],
            flush_end = c[DC_FLUSH_END],
            flush_indirect = c[DC_FLUSH_INDIRECT],
            flush_other = c[DC_FLUSH_OTHER],
            value_kept = c[DC_VALUE_KEPT],
            value_dead = c[DC_VALUE_DEAD],
            src_all = c[DC_SRC_ALL],
            w4_src_idle = c[DC_W4_SRC_IDLE],
            w4_droppable = c[DC_W4_DROPPABLE],
            w4_unexplained = c[DC_W4_UNEXPLAINED],
            rt_async_coalesced = c[DC_RT_COALESCED],
            rt_async_overlapped = c[DC_RT_OVERLAPPED],
            rt_async_skipped_no_overlap = c[DC_RT_NO_OVERLAP],
            rt_join_why = %format_args!(
                "[bar={} rayq={} uav={} copy={} ext={} end={}]",
                c[DC_RT_JOIN_BAR],
                c[DC_RT_JOIN_RAYQ],
                c[DC_RT_JOIN_UAV],
                c[DC_RT_JOIN_COPY],
                c[DC_RT_JOIN_EXT],
                c[DC_RT_JOIN_END]
            ),
            non_att_deferred = c[DC_NON_ATT_DEFERRED],
            non_att_ind_deferred = c[DC_NON_ATT_IND_DEFERRED],
            all_val_pre = c[DC_ALL_VAL_PRE],
            all_val_held = c[DC_ALL_VAL_HELD],
            nab_trans_uav = c[DC_NAB_TRANS_UAV],
            nab_trans_srv = c[DC_NAB_TRANS_SRV],
            nab_trans_att = c[DC_NAB_TRANS_ATT],
            nab_uav = c[DC_NAB_UAV],
            nab_global_gfx = c[DC_NAB_GLOBAL_GFX],
            nab_values = c[DC_NAB_VALUES],
            nab_other = c[DC_NAB_OTHER],
            discard_load_dc = c[DC_DISCARD_LOAD_DC],
            discard_kept_cmp = c[DC_DISCARD_KEPT_CMP],
            discard_wiped_cmp = c[DC_DISCARD_WIPED_CMP],
            opt = barrier_opt_on(),
            value_defer = value_defer_on(),
            narrow = barrier_narrow_on(),
            end_why = %why.join(","),
            passes = pc[PC_PASSES],
            empty_passes = pc[PC_EMPTY_PASSES],
            segs = pc[PC_SEGMENTS],
            empty_segs = pc[PC_EMPTY_SEGMENTS],
            waits = pc[PC_WAITS],
            waits_on_empty = pc[PC_WAIT_ON_EMPTY],
            waits_merged = pc[PC_WAIT_MERGED],
            wait_merge = wait_merge_on(),
            exact_indirect = %indirect_vis::report(),
            "vk Bucket 3 drain counters (10 s)"
        );
    }
}

use ash::vk;

#[cfg(test)]
mod stage_track_tests {
    use super::*;
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;

    const FULL: (S, A, S, A) = (
        S::ALL_COMMANDS,
        A::MEMORY_WRITE,
        S::ALL_COMMANDS,
        A::from_raw(A::MEMORY_READ.as_raw() | A::MEMORY_WRITE.as_raw()),
    );

    #[test]
    fn vk_cpu_barrier_opt_narrows_only_after_a_cover_without_passes() {
        let mut t = StageTrack::START;
        // The start of a command buffer: earlier submissions, never narrowed.
        let (b, n) = t.emit(true, FULL);
        assert_eq!(n, Narrow::No);
        assert_eq!(b, FULL);
        // Covered, nothing but compute and copies since: narrowed.
        let (b, n) = t.emit(true, FULL);
        assert_eq!(n, Narrow::All);
        assert_eq!(b.0, NON_GFX_STAGES);
        assert_eq!(b.1, A::SHADER_WRITE | A::TRANSFER_WRITE);
        assert_eq!((b.2, b.3), (FULL.2, FULL.3));
        // A pass began: the next one waits for everything again.
        t.pass_began(false);
        let (b, n) = t.emit(true, FULL);
        assert_eq!(n, Narrow::No);
        assert_eq!(b, FULL);
        // Off: never narrowed.
        let (b, n) = t.emit(false, FULL);
        assert_eq!(n, Narrow::No);
        assert_eq!(b, FULL);
    }

    #[test]
    fn vk_cpu_barrier_opt_needs_a_cover_that_chains() {
        let mut t = StageTrack::START;
        // Waits for everything but only fragment shaders wait on it: later
        // compute work does not chain from it, so it does not cover.
        t.emit(
            true,
            (
                S::ALL_COMMANDS,
                A::MEMORY_WRITE,
                S::FRAGMENT_SHADER,
                A::SHADER_READ,
            ),
        );
        assert!(t.unknown);
        let (_, n) = t.emit(true, FULL);
        assert_eq!(n, Narrow::No);
        // A narrow title barrier keeps the track as it was.
        t.emit(
            true,
            (
                S::COMPUTE_SHADER,
                A::SHADER_WRITE,
                S::COMPUTE_SHADER,
                A::SHADER_READ,
            ),
        );
        let (b, n) = t.emit(true, (S::ALL_COMMANDS, A::NONE, S::TRANSFER, A::NONE));
        assert_eq!(n, Narrow::All);
        assert_eq!((b.0, b.1), (NON_GFX_STAGES, A::NONE));
    }

    const EVERY: A = A::from_raw(A::MEMORY_READ.as_raw() | A::MEMORY_WRITE.as_raw());

    /// Objective 1 (`VICTORY_VK_CLEAR_FENCE`): the barrier queued after a
    /// clear recorded outside the title's pass is emitted as queued (it
    /// waits for no `ALL_COMMANDS`, so `StageTrack` never narrows it; an
    /// image clear's is no cover; H27A: a pass of its own's, from the
    /// attachment's stages, makes its write available, and the colour one
    /// covers the pass), and merged with the title barrier that comes
    /// next it still waits for the clear and makes its write visible.
    #[test]
    fn vk_cpu_clear_fence_survives_stage_track_and_merges_with_a_title_barrier() {
        use crate::sync::{clear_src, post_clear_dep};
        for (depth, mini) in [(false, false), (true, false), (false, true), (true, true)] {
            let src = clear_src(depth, mini);
            let dep = post_clear_dep(src);
            assert_eq!(dep, (src.0, src.1, S::ALL_COMMANDS, EVERY));
            let mut in_pass = StageTrack::COVERED;
            in_pass.pass_began(false);
            for start in [StageTrack::START, StageTrack::COVERED, in_pass] {
                let mut t = start;
                let (b, n) = t.emit(true, dep);
                assert_eq!(n, Narrow::No, "{depth} {mini} {start:?}");
                assert_eq!(b, dep, "{depth} {mini} {start:?}");
                if !mini {
                    assert_eq!(t, start, "not a cover: {depth} {mini}");
                } else {
                    assert_eq!(t.unknown, start.unknown);
                    assert!(!t.g_writes.intersects(src.1), "{depth} {start:?}");
                    // Colour output is the logically latest graphics stage.
                    assert_eq!(t.gfx, start.gfx && depth, "{depth} {start:?}");
                }
            }
        }
        // Image clears: the transfer clear stage and write.
        assert_eq!(clear_src(false, false), (S::CLEAR, A::TRANSFER_WRITE));
        assert_eq!(clear_src(true, false), (S::CLEAR, A::TRANSFER_WRITE));
        // A pass of its own: the attachment's stage and write.
        assert_eq!(
            clear_src(false, true),
            (S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_WRITE)
        );
        assert_eq!(
            clear_src(true, true),
            (
                S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
                A::DEPTH_STENCIL_ATTACHMENT_WRITE
            )
        );
        // The title's RT -> SRV barrier queued right after the clear: one
        // barrier, the clear's and the colour writes' sources, everything
        // after waits and sees them.
        let clear = post_clear_dep(clear_src(false, false));
        let title = crate::sync::Tracker::dependency_dirty(
            &[crate::sync::ConsoleBarrier::Transition {
                image: None,
                buffer: None,
                subresource: 0,
                before: crate::sync::state::RENDER_TARGET,
                after: crate::sync::state::PIXEL_SHADER_RESOURCE,
            }],
            true,
            true,
            0,
        )
        .unwrap();
        let (ss, sa, ds, da) = merge_dep(Some(clear), title);
        assert!(ss.contains(S::CLEAR | S::COLOR_ATTACHMENT_OUTPUT), "{ss:?}");
        assert!(
            sa.contains(A::TRANSFER_WRITE | A::COLOR_ATTACHMENT_WRITE),
            "{sa:?}"
        );
        assert_eq!((ds, da), (S::ALL_COMMANDS, EVERY));
        assert_eq!(merge_dep(None, clear), clear);
        // Merged with a full barrier after compute/transfer work only, the
        // narrowing keeps the clear's stage (inside `ALL_TRANSFER`) and write.
        let full = (S::ALL_COMMANDS, A::MEMORY_WRITE, S::ALL_COMMANDS, EVERY);
        let mut t = StageTrack::COVERED;
        let (b, n) = t.emit(true, merge_dep(Some(clear), full));
        assert_eq!(n, Narrow::All);
        assert!(b.0.contains(S::ALL_TRANSFER) && b.1.contains(A::TRANSFER_WRITE));
        // After a pass of its own (`gfx` set by the clear), never narrowed.
        let mini = post_clear_dep(clear_src(false, true));
        let mut t = StageTrack::COVERED;
        t.pass_began(false);
        let (b, n) = t.emit(true, merge_dep(Some(mini), full));
        assert_eq!(n, Narrow::No);
        assert!(b.0.contains(S::ALL_COMMANDS) && b.1.contains(A::COLOR_ATTACHMENT_WRITE));
    }
}

use crate::error::{Error, Result};
use crate::mem::staging::Ticket;
use crate::shader::layout::Stage;
use crate::shader::pipeline::{Pipeline, WithRobustness};
use crate::sync::{ConsoleBarrier, Tracker};

pub use indirect::{ClampEntry, Indirect};

/// Graphics or compute root (the title has both per list).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bind {
    Graphics,
    Compute,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorTarget {
    pub view: vk::ImageView,
    pub image: vk::Image,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
    /// Array layers the view covers (`SV_RenderTargetArrayIndex`; 1 usually).
    pub layers: u32,
    /// The view's mip level and first array layer in `image` (clears
    /// outside a pass address the image, not the view).
    pub mip: u32,
    pub first_layer: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DepthTarget {
    pub view: vk::ImageView,
    pub image: vk::Image,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
    pub layers: u32,
    /// As [`ColorTarget::mip`] and [`ColorTarget::first_layer`].
    pub mip: u32,
    pub first_layer: u32,
    pub read_only: bool,
}

/// A console memory-value wait (`wait_value` / `wait_value64`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValueWait {
    pub address: u64,
    pub comparison: u32,
    pub reference: u64,
    /// 64-bit compare (`wait_value64`); else the low 32 bits (L25).
    pub wide: bool,
}

/// A console memory-value write (`write32` / `write64`): the producer side
/// of [`ValueWait`]. Submission matches known writes to waits (by title
/// `address`) and turns the wait into a timeline wait on the writer's queue
/// (review C1d).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValueWrite {
    /// Title address (what waits name).
    pub address: u64,
    /// Where the card stores it (the frontend's `addr` resolve).
    pub gpu: vk::DeviceAddress,
    pub value: u64,
    pub wide: bool,
}

/// The helper compute pipeline for value writes (and the title-fence
/// stores of `submit`): one invocation, one aligned 32/64-bit store
/// through a device address, made once per device. Owner: vk-lead.
pub struct ValueWriter {
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
}

/// Bytes of [`ValueWriter`]'s push block: address (u64), value (u64),
/// wide (u32), padded to 8.
const VALUE_PUSH: u32 = 24;

/// Card addresses no buffer has (see [`ValueWriter::record`]).
pub const LOW_CARD_ADDRESSES: vk::DeviceAddress = 0x1_0000;

/// Value writes refused for a card address below [`LOW_CARD_ADDRESSES`].
pub static LOW_WRITES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn refused_low_write(gpu: vk::DeviceAddress, value: u64) {
    let n = LOW_WRITES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if n < 8 {
        eprintln!(
            "victory-vk: a value write to card address {gpu:#x} (value {value:#x}) refused: \
             no buffer lives below {LOW_CARD_ADDRESSES:#x} (refused {} so far)",
            n + 1
        );
    }
}

impl ValueWriter {
    /// The pipeline (`programs::VALUE_WRITE`) and its layout: no sets, one
    /// compute push range of [`VALUE_PUSH`] bytes. Made with
    /// `DESCRIPTOR_BUFFER_EXT`, so it binds while the heaps are bound.
    pub fn new(dev: &crate::device::Device) -> Result<ValueWriter> {
        use crate::error::Error;
        let d = &dev.device;
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(VALUE_PUSH)];
        // SAFETY: valid create info; destroyed by `destroy`.
        let layout = unsafe {
            d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push),
                None,
            )
        }
        .map_err(|r| Error::vk("vkCreatePipelineLayout (value writer)", r))?;
        // SAFETY: SPIR-V checked by spirv-val (programs.rs).
        let module = unsafe {
            d.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(programs::VALUE_WRITE),
                None,
            )
        };
        let module = match module {
            Ok(m) => m,
            Err(r) => {
                // SAFETY: ours, unused.
                unsafe { d.destroy_pipeline_layout(layout, None) };
                return Err(Error::vk("vkCreateShaderModule (value writer)", r));
            }
        };
        // Not robust (D3): our own program reads raw addresses.
        let mut rob = crate::shader::pipeline::robustness(false);
        let ci = [vk::ComputePipelineCreateInfo::default()
            .flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT)
            .stage(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(c"main")
                    .with_robustness(&mut rob),
            )
            .layout(layout)];
        // SAFETY: valid create info; the module and `rob` outlive the call,
        // and the module is destroyed after.
        let made = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &ci, None) };
        // SAFETY: the pipeline (if made) holds what it needs.
        unsafe { d.destroy_shader_module(module, None) };
        match made {
            Ok(p) => Ok(ValueWriter {
                pipeline: p[0],
                layout,
            }),
            Err((_, r)) => {
                // SAFETY: ours, unused.
                unsafe { d.destroy_pipeline_layout(layout, None) };
                Err(Error::vk("vkCreateComputePipelines (value writer)", r))
            }
        }
    }

    /// Records the store on `cb` (compute bind point; the caller restores
    /// its own state, and orders the store against other commands with its
    /// barriers). `gpu` is 8-aligned when `wide`, else 4-aligned.
    pub fn record(
        &self,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        gpu: vk::DeviceAddress,
        value: u64,
        wide: bool,
    ) {
        debug_assert!(gpu % if wide { 8 } else { 4 } == 0, "unaligned value write");
        // A store below 64 KiB of the card's address space is a resolve gone
        // wrong (no buffer lives there): refused and said, never a fault (run
        // 1121: a write at 0x0..0x1000 after the last checkpointed dispatch).
        if gpu < LOW_CARD_ADDRESSES {
            refused_low_write(gpu, value);
            return;
        }
        let mut push = [0u8; VALUE_PUSH as usize];
        push[..8].copy_from_slice(&gpu.to_le_bytes());
        push[8..16].copy_from_slice(&value.to_le_bytes());
        push[16..20].copy_from_slice(&u32::from(wide).to_le_bytes());
        // SAFETY: `cb` is recording outside a render pass (the caller's
        // contract); the pipeline and layout are ours and alive.
        unsafe {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            dev.cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
            dev.cmd_dispatch(cb, 1, 1, 1);
        }
    }

    pub fn destroy(self, dev: &crate::device::Device) {
        // SAFETY: ours; no recording that uses it is pending (the caller waited).
        unsafe {
            dev.device.destroy_pipeline(self.pipeline, None);
            dev.device.destroy_pipeline_layout(self.layout, None);
        }
    }
}

/// Main 12-04: the D24 depth-plane conversion (`programs::DEPTH24`), made at
/// its first use and kept for the process (never destroyed: one per run).
struct Depth24 {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
}

/// Bytes of [`Depth24`]'s push block: two addresses, the pair count, the
/// direction.
const DEPTH24_PUSH: u32 = 24;

fn depth24(d: &ash::Device) -> Option<&'static Depth24> {
    static D24: std::sync::OnceLock<Option<Depth24>> = std::sync::OnceLock::new();
    D24.get_or_init(|| make_depth24(d, programs::DEPTH24))
        .as_ref()
}

/// AMD blocker 2: [`depth24`] of `programs::DEPTH24F` (float depths on the
/// full side; same push block).
fn depth24f(d: &ash::Device) -> Option<&'static Depth24> {
    static D24F: std::sync::OnceLock<Option<Depth24>> = std::sync::OnceLock::new();
    D24F.get_or_init(|| make_depth24(d, programs::DEPTH24F))
        .as_ref()
}

fn make_depth24(d: &ash::Device, code: &[u32]) -> Option<Depth24> {
    let push = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .size(DEPTH24_PUSH)];
    // SAFETY: valid create info; kept for the process.
    let layout = unsafe {
        d.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push),
            None,
        )
    }
    .map_err(|r| tracing::warn!(?r, "vk: no D24 conversion layout"))
    .ok()?;
    // SAFETY: SPIR-V from glslang (programs.rs).
    let module =
        unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None) }
            .map_err(|r| tracing::warn!(?r, "vk: no D24 conversion module"))
            .ok()?;
    let mut rob = crate::shader::pipeline::robustness(false);
    let ci = [vk::ComputePipelineCreateInfo::default()
        .flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT)
        .stage(
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main")
                .with_robustness(&mut rob),
        )
        .layout(layout)];
    // SAFETY: valid create info; the module outlives the call.
    let made = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &ci, None) };
    // SAFETY: the pipeline (if made) holds what it needs.
    unsafe { d.destroy_shader_module(module, None) };
    match made {
        Ok(p) => Some(Depth24 {
            pipeline: p[0],
            layout,
        }),
        Err((_, r)) => {
            tracing::warn!(?r, "vk: no D24 conversion pipeline");
            None
        }
    }
}

/// An async-compute RT handoff edge inside a [`Segment`]:
/// `pre_cb` (graphics) signals `rt_kick`, `rt_cb` (compute `(2,0)`) waits on
/// `rt_kick`, runs `vkrt::execute_op`, and signals `rt_done`; `join_before_cb`
/// (graphics, or `None` for the end of the segment) waits on `rt_done`.
/// When `cross_list` is `true` (`VICTORY_VK_RT_ASYNC_CROSS_LIST`), `submit.rs`
/// does NOT wait at the end of this segment/list — it defers the wait until
/// the first subsequent consumer with `reads_rt` or `Present`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RtAsyncEdge {
    pub pre_cb: vk::CommandBuffer,
    pub rt_cb: vk::CommandBuffer,
    pub join_before_cb: Option<vk::CommandBuffer>,
    pub cross_list: bool,
}

/// A finished segment.
#[derive(Debug)]
pub struct Segment {
    /// The segment's first part (its only command buffer when `run` is
    /// empty).
    pub cb: vk::CommandBuffer,
    /// The wait before this segment (none for the first).
    pub wait: Option<ValueWait>,
    /// Value writes recorded in this segment, in order.
    pub writes: Vec<ValueWrite>,
    /// Wave 37: every command buffer of the segment in submission order,
    /// when it has more than `cb`: its parts (`cb` and the ones the recorder
    /// began before a render pass, [`indirect::ClampAt::Part`]), each after
    /// the command buffer of its batched clamp if it has one. Empty: `cb`
    /// alone.
    pub run: Vec<vk::CommandBuffer>,
    /// GPU Wave 1B (`VICTORY_VK_RT_ASYNC`): async-compute RT batches recorded
    /// during this segment on the compute-only queue family. Empty when off
    /// or when no RT op was offloaded in this segment.
    pub rt_async: Vec<RtAsyncEdge>,
    /// True if this segment bound a pipeline with `uses_ray_query` or called
    /// a poisoned `external()` (must wait for any pending cross-list RT build
    /// on `(2,0)` before executing on `(0,0)`).
    pub reads_rt: bool,
}

impl Segment {
    /// The command buffers to submit for this segment, in order.
    pub fn cbs(&self) -> &[vk::CommandBuffer] {
        if self.run.is_empty() {
            std::slice::from_ref(&self.cb)
        } else {
            &self.run
        }
    }
}

/// Query slots per timestamp pool of an arena.
const TS_PER_POOL: u32 = 64;

/// Command memory for one recording (see the module notes).
pub struct CmdArena {
    pub pool: vk::CommandPool,
    /// The queue family `pool` was made for (Wave 17B: the compute-only
    /// family for title compute lists under `async_compute`, else the
    /// graphics family). A pool gives an arena of another family to the
    /// pool of that family ([`CmdArenaPool::give_back`]).
    pub family: u32,
    /// Every command buffer made from `pool`; the first `used` are handed out
    /// in the current recording (a pool reset returns them all).
    bufs: Vec<vk::CommandBuffer>,
    used: usize,
    /// The arena's own timestamp pools ([`Recorder::write_timestamp`]);
    /// `ts_used` slots are taken in the current recording.
    ts_pools: Vec<vk::QueryPool>,
    ts_used: u32,
    /// Card-time marks (`VICTORY_VK_CARD_TIME`), made at the first mark.
    marks: Option<card_time::Marks>,
    /// The arena's clamp rings ([`Recorder::indirect`]), made on demand;
    /// `ring_at` is the one slots come from now (checkout resets them all).
    rings: Vec<indirect::ClampRing>,
    ring_at: usize,
    /// Wave D (`VICTORY_VK_CLAMP_POOL`): the pool's clamp pool, the ring
    /// chunks this recording holds, its place in the last one, and its
    /// table chunk (all back at `give_back`).
    clamp_global: Option<Arc<clamp_pool::ClampPool>>,
    clamp_chunks: Vec<u32>,
    clamp_cur: clamp_pool::Cursor,
    table_chunk: Option<clamp_pool::TableChunk>,
    /// The host-visible table of the list's hoisted clamp rows (written at
    /// `finish`; replaced by a bigger one when it is too small), and the rows
    /// the current recording wrote into it.
    table: Option<crate::device::Buf>,
    table_rows: u32,
    /// The mesh audit's slots (`indirect` module notes): host-visible, made
    /// at the first audited call (`VICTORY_VK_MESH_YZ_AUDIT`, else never),
    /// and the tag of each slot the current recording took.
    audit: Option<crate::device::Buf>,
    audit_tags: Vec<u64>,
    /// The arena's set-2 rings (D3, main 12-02): host-visible buffers of
    /// root-view records ([`Recorder`]'s bounded root views, one
    /// `RootViewLayout::size` each), made on demand; `rv_at` is the one new
    /// records come from now (checkout resets them all). Under
    /// `VICTORY_VK_RV_RING=global` (T3.2 A1, [`rv_ring`]) they are chunks of
    /// the pool's global ring, plus host rings of the arena's own only when
    /// that ring is full.
    rv_rings: Vec<RvRing>,
    rv_at: usize,
    /// The pool's global set-2 ring (global mode only).
    rv_global: Option<Arc<rv_ring::GlobalRing>>,
    /// Draws and dispatches of the last recording (`VICTORY_VK_CMD_POOL=trim`
    /// releases a big one's memory at the next reset).
    recorded: u32,
    /// Resets of the pool so far (`trim`: every 64th releases its memory).
    reuses: u32,
    /// The calls that the pool keeps memory for (`w22a::Kept`).
    kept_calls: u32,
    /// The pool was reset and its first command buffer begun by the pool's
    /// reset thread ([`CmdArenaPool::give_back`]): the next recording starts
    /// on it with no driver call ([`Recorder::begin`]).
    begun: Option<vk::CommandBuffer>,
    /// Device-local trip buffers the recording borrowed from the pool
    /// ([`Recorder::trip_buffer`]); back to the pool at `give_back`.
    trips: Vec<crate::device::Buf>,
    /// Wave 18A: image views the recording made for its own programs
    /// (`twin_copy`); the pool destroys them once the list has run.
    views: Vec<vk::ImageView>,
    /// DGC per-arena scratch buffers (lazily allocated only when a batch fires).
    dgc: dgc_rec::DgcArenaState,
    dgc_retired_uploads: Vec<crate::device::Buf>,
    dgc_retired_preprocess: Vec<dgc_rec::PreprocessBuf>,
    /// GPU Wave 1B (`VICTORY_VK_RT_ASYNC`): lazily created compute-family
    /// command pool & buffers for offloaded `vkrt` builds on graphics lists.
    rt_pool: Option<vk::CommandPool>,
    rt_bufs: Vec<vk::CommandBuffer>,
    rt_used: usize,
    /// Wave G: true when `rt_pool` kept memory from a prior non-RELEASE reset.
    rt_has_res: bool,
}

/// One buffer of set-2 records (D3): bump-allocated, aligned to
/// `descriptorBufferOffsetAlignment`, reset when its arena is reused.
struct RvRing {
    mem: RvMem,
    used: u64,
}

/// Where an [`RvRing`]'s bytes are.
enum RvMem {
    /// A host-visible buffer of the arena's own.
    Own(crate::device::Buf),
    /// Chunk `id` of the pool's global ring (`CmdArena::rv_global`).
    Chunk(u32),
}

/// The key of the global ring's buffer in `RvRec::ring` (every chunk is in
/// the same buffer, so a record stays usable across chunks).
const RV_KEY_GLOBAL: usize = usize::MAX;

/// The smallest clamp ring, bytes (Wave 34: 16 KiB instead of 1 MiB saves
/// ~545 MB VRAM across ~550 command-list arenas while still holding ~500
/// indirect dispatch slots per arena and growing on demand).
const RING_MIN: u64 = 16 << 10;
/// The smallest clamp table, bytes.
const TABLE_MIN: u64 = 4096;
/// The smallest set-2 ring, bytes (it is made at least four records long).
const RV_RING_MIN: u64 = 64 << 10;
/// `set_root_view`'s range: the view's length is not known, so a bounded
/// descriptor over it takes the card's largest storage-buffer range.
const RANGE_UNKNOWN: u64 = u64::MAX;

impl RvRing {
    /// A ring that holds at least four records of `record` bytes (zeroed:
    /// every allocation is, before first use).
    fn new(dev: &crate::device::Device, record: u64) -> Result<RvRing> {
        let bytes = RV_RING_MIN.max((record * 4).next_power_of_two());
        let buf = dev
            .buffer(
                bytes,
                vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .map_err(Error::Other)?;
        buf.words().fill(0);
        Ok(RvRing {
            mem: RvMem::Own(buf),
            used: 0,
        })
    }
}

impl CmdArena {
    /// An arena with no pool, for tests that build a [`Recorded`] by hand
    /// and never record or submit it (vk-mem's release tests). Never give
    /// it back to a pool.
    #[cfg(test)]
    #[allow(dead_code)] // until WP-M9's tests (mem::release) land
    pub(crate) fn detached() -> CmdArena {
        CmdArena {
            pool: vk::CommandPool::null(),
            family: 0,
            bufs: Vec::new(),
            used: 0,
            ts_pools: Vec::new(),
            ts_used: 0,
            marks: None,
            rings: Vec::new(),
            ring_at: 0,
            clamp_global: None,
            clamp_chunks: Vec::new(),
            clamp_cur: clamp_pool::Cursor::default(),
            table_chunk: None,
            table: None,
            table_rows: 0,
            audit: None,
            audit_tags: Vec::new(),
            rv_rings: Vec::new(),
            rv_at: 0,
            rv_global: None,
            recorded: 0,
            reuses: 0,
            kept_calls: 0,
            begun: None,
            trips: Vec::new(),
            views: Vec::new(),
            dgc: dgc_rec::DgcArenaState::default(),
            dgc_retired_uploads: Vec::new(),
            dgc_retired_preprocess: Vec::new(),
            rt_pool: None,
            rt_bufs: Vec::new(),
            rt_used: 0,
            rt_has_res: false,
        }
    }

    /// Ring `r`'s (buffer address, base offset in that buffer, bytes,
    /// mapping of its first byte).
    fn rv_geom(&self, r: &RvRing) -> Result<(vk::DeviceAddress, u64, u64, *mut u8)> {
        match &r.mem {
            RvMem::Own(b) => Ok((b.address, 0, b.size, b.mapped)),
            RvMem::Chunk(id) => {
                let g = self
                    .rv_global
                    .as_ref()
                    .ok_or_else(|| Error::Other("set-2 chunk without its ring".into()))?;
                Ok((
                    g.address(),
                    g.alloc.offset(*id),
                    g.alloc.chunk_size(),
                    g.chunk_ptr(*id),
                ))
            }
        }
    }

    /// The key of the buffer ring `i` is in (`RvRec::ring`): its index for a
    /// ring of the arena's own (as before), [`RV_KEY_GLOBAL`] for a chunk.
    fn rv_key_of(&self, i: usize) -> usize {
        match self.rv_rings.get(i).map(|r| &r.mem) {
            Some(RvMem::Chunk(_)) => RV_KEY_GLOBAL,
            _ => i,
        }
    }

    /// A new ring at the end for records of `record` bytes: a chunk of the
    /// global ring when there is one with room (and the record fits a
    /// chunk), else a host ring of the arena's own, doubling each overflow
    /// ring up to 2 MiB so heavy arenas don't accumulate dozens of tiny
    /// 64 KiB allocations.
    fn rv_grow(&mut self, dev: &crate::device::Device, record: u64) -> Result<()> {
        if let Some(g) = &self.rv_global {
            if record <= g.alloc.chunk_size() {
                if let Some(id) = g.alloc.alloc() {
                    self.rv_rings.push(RvRing {
                        mem: RvMem::Chunk(id),
                        used: 0,
                    });
                    return Ok(());
                }
            }
            rv_ring::OVERFLOW_RINGS.fetch_add(1, Ordering::Relaxed);
        }
        let want = self
            .rv_rings
            .iter()
            .rev()
            .find_map(|r| match &r.mem {
                RvMem::Own(b) => Some((b.size / 2).max(record)),
                RvMem::Chunk(_) => None,
            })
            .unwrap_or(record)
            .min(512 << 10);
        self.rv_rings.push(RvRing::new(dev, want.max(record))?);
        Ok(())
    }

    /// Wave D: the arena's clamp ring and table chunks go back to the clamp
    /// pool (the card is done with its list, as for [`Self::rv_return_chunks`],
    /// which calls this).
    fn clamp_return_chunks(&mut self) {
        let Some(g) = &self.clamp_global else {
            return;
        };
        if !self.clamp_chunks.is_empty() {
            g.ring_alloc.free(&self.clamp_chunks);
            self.clamp_chunks.clear();
        }
        if let Some(c) = self.table_chunk.take() {
            g.free_table(c);
        }
        self.clamp_cur = clamp_pool::Cursor::default();
    }

    /// Global mode: the arena's chunks go back to the ring (the card is done
    /// with its list: the arena came back from the retire queue, or its list
    /// was never submitted). Its own overflow rings stay until the next
    /// checkout, which has the device.
    fn rv_return_chunks(&mut self) {
        self.clamp_return_chunks();
        let Some(g) = &self.rv_global else {
            return;
        };
        let ids: Vec<u32> = self
            .rv_rings
            .iter()
            .filter_map(|r| match r.mem {
                RvMem::Chunk(id) => Some(id),
                RvMem::Own(_) => None,
            })
            .collect();
        if ids.is_empty() {
            return;
        }
        g.alloc.free(&ids);
        self.rv_rings.retain(|r| matches!(r.mem, RvMem::Own(_)));
        self.rv_at = 0;
    }

    /// The device address of the set-2 ring new records come from (D3), made
    /// (`size` bytes of record, at least four) if the arena has none: what
    /// `HeapAddrs::bind_all` binds as buffer 2.
    fn rv_address(&mut self, dev: &crate::device::Device, size: u64) -> Result<vk::DeviceAddress> {
        if self.rv_rings.is_empty() {
            self.rv_grow(dev, size)?;
            self.rv_at = 0;
        }
        let r = self
            .rv_rings
            .get(self.rv_at)
            .ok_or_else(|| Error::Other("set-2 ring missing".into()))?;
        // `rv_geom(r)?.0` without the chunk's offset, size and mapping
        // (twice a draw or dispatch: `root_views_ready`, `bind_heaps`).
        match &r.mem {
            RvMem::Own(b) => Ok(b.address),
            RvMem::Chunk(_) => self
                .rv_global
                .as_ref()
                .map(|g| g.address())
                .ok_or_else(|| Error::Other("set-2 chunk without its ring".into())),
        }
    }

    /// Wave 26: allocate a new set-2 record of `shadow.len()` bytes at `align`
    /// and write-only stream `shadow` (L1-cached CPU RAM) into the WC ring,
    /// avoiding any read from write-combined GPU memory. Returns the key of
    /// the record's buffer (`rv_key_of`) and its offset in that buffer (what
    /// `set_root_views` sets).
    fn rv_record_from_shadow(
        &mut self,
        dev: &crate::device::Device,
        align: u64,
        shadow: &[u8],
    ) -> Result<(usize, u64)> {
        let r = self.rv_record_span(dev, align, shadow, 0, shadow.len())?;
        rv_ring::RECORD_BYTES.fetch_add(shadow.len() as u64, Ordering::Relaxed);
        Ok(r)
    }

    /// Wave 28A: a new set-2 record of `shadow.len()` bytes at `align` (the
    /// whole set reserved, so its offset is valid for the set layout), into
    /// which only `shadow[lo..hi]` is copied: the bindings the record holds
    /// (`RvRec::valid`); the rest of a set is never read. Returns as
    /// [`Self::rv_record_from_shadow`]; the caller counts the bytes.
    fn rv_record_span(
        &mut self,
        dev: &crate::device::Device,
        align: u64,
        shadow: &[u8],
        lo: usize,
        hi: usize,
    ) -> Result<(usize, u64)> {
        let size = shadow.len() as u64;
        let src = shadow.get(lo..hi).unwrap_or(&[]);
        let align = align.max(1);
        let (ring, at) = loop {
            let Some(r) = self.rv_rings.get(self.rv_at) else {
                self.rv_grow(dev, size)?;
                continue;
            };
            let (_, base, bytes, _) = self.rv_geom(r)?;
            // Aligned in the buffer: a chunk's base is a multiple of the
            // chunk size, so of any alignment up to it; past that, the
            // absolute offset decides.
            let at = (base + r.used).next_multiple_of(align) - base;
            if at + size <= bytes {
                self.rv_rings[self.rv_at].used = at + size;
                break (self.rv_at, at);
            }
            self.rv_at += 1;
        };
        let (_, base, _, dst) = self.rv_geom(&self.rv_rings[ring])?;
        if dst.is_null() {
            return Err(Error::Other("set-2 ring is not mapped".into()));
        }
        // SAFETY: `src` lies in `shadow` from `lo`, so `[at + lo, at + lo +
        // src.len())` is inside the record's `shadow.len()` bytes inside the
        // mapped ring or chunk (checked above), allocated once and ours alone
        // until the arena comes back; write-only streaming copy from cached
        // RAM (no read of the write-combined mapping).
        if !src.is_empty() {
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), dst.add(at as usize + lo), src.len());
            }
        }
        Ok((self.rv_key_of(ring), base + at))
    }

    /// [`Self::rv_address`] if there is a set-2 ring (nothing is made).
    #[inline]
    fn rv_bound_at(&self) -> Option<vk::DeviceAddress> {
        match &self.rv_rings.get(self.rv_at)?.mem {
            RvMem::Own(b) => Some(b.address),
            RvMem::Chunk(_) => self.rv_global.as_ref().map(|g| g.address()),
        }
    }

    /// The key of the buffer new records come from (`RvRec::ring`'s match).
    fn rv_key(&self) -> usize {
        self.rv_key_of(self.rv_at)
    }

    /// A slot of `max_count` records of `stride` bytes in the current clamp
    /// ring, moving on to the next ring (made at `max(1 MiB, the slot)` when
    /// there is none) when it is full: (the ring's buffer, the slot's offset
    /// in it, the slot's device address).
    fn ring_slot(
        &mut self,
        dev: &crate::device::Device,
        stride: u32,
        max_count: u32,
    ) -> Result<(vk::Buffer, u64, vk::DeviceAddress)> {
        let need = u64::from(stride)
            .checked_mul(u64::from(max_count))
            .and_then(|b| b.checked_add(indirect::RING_HEADER))
            .ok_or(Error::Exhausted("clamp ring"))?;
        // Wave D: a chunk of the pool's ring when the slot fits one.
        if let Some(g) = &self.clamp_global {
            if need <= clamp_pool::RING_CHUNK {
                loop {
                    if let Some((id, at)) = self.clamp_cur.fit(need) {
                        clamp_pool::SLOTS.fetch_add(1, Ordering::Relaxed);
                        return Ok(g.ring_slot(id, at));
                    }
                    let Some(id) = g.ring_alloc.alloc() else {
                        break;
                    };
                    self.clamp_chunks.push(id);
                    self.clamp_cur.start(id);
                }
            }
            clamp_pool::OVERFLOW_RINGS.fetch_add(1, Ordering::Relaxed);
        }
        loop {
            let Some(ring) = self.rings.get_mut(self.ring_at) else {
                // Every ring is used up (or there is none): a new one, which
                // holds the slot whatever its size.
                let bytes = RING_MIN.max(need.next_multiple_of(16));
                self.rings.push(indirect::ClampRing::new(dev, bytes)?);
                continue;
            };
            match ring.slot(stride, max_count) {
                Ok((offset, address)) => return Ok((ring.buffer.buffer, offset, address)),
                Err(Error::Exhausted(_)) => self.ring_at += 1,
                Err(e) => return Err(e),
            }
        }
    }

    /// Writes `rows` into the clamp table, which grows (is replaced by a
    /// bigger one) when too small; its device address. The arena's previous
    /// list has run (checkout), so the old table is free to go.
    fn write_table(
        &mut self,
        dev: &crate::device::Device,
        rows: &[indirect::ClampRow],
    ) -> Result<vk::DeviceAddress> {
        let need = rows.len() as u64 * size_of::<indirect::ClampRow>() as u64;
        // Wave D: a chunk of the pool's table buffer when the rows fit one.
        if let Some(g) = &self.clamp_global {
            if let Some(c) = self.table_chunk
                && !clamp_pool::ClampPool::holds(c, need)
            {
                g.free_table(c);
                self.table_chunk = None;
            }
            self.table_chunk = self.table_chunk.or_else(|| g.alloc_table(need));
            if let Some(chunk) = self.table_chunk {
                let (words, address) = g.table_chunk(chunk);
                for (i, row) in rows.iter().enumerate() {
                    for (j, c) in row.bytes().chunks_exact(4).enumerate() {
                        words[i * 10 + j] = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    }
                }
                self.table_rows = rows.len() as u32;
                clamp_pool::TABLES.fetch_add(1, Ordering::Relaxed);
                return Ok(address);
            }
            clamp_pool::OVERFLOW_TABLES.fetch_add(1, Ordering::Relaxed);
        }
        if !matches!(&self.table, Some(t) if t.size >= need) {
            let bytes = need.next_power_of_two().max(TABLE_MIN);
            let table = dev
                .buffer(
                    bytes,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                )
                .map_err(Error::Other)?;
            if let Some(old) = self.table.replace(table) {
                dev.free(&old);
            }
        }
        let Some(table) = self.table.as_ref() else {
            return Err(Error::Other("clamp table missing".into()));
        };
        let words = table.words();
        for (i, row) in rows.iter().enumerate() {
            for (j, c) in row.bytes().chunks_exact(4).enumerate() {
                words[i * 10 + j] = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        self.table_rows = rows.len() as u32;
        Ok(table.address)
    }

    /// A mesh audit slot for a call tagged `tag` (1-based; 0 when all
    /// [`indirect::AUDIT_SLOTS`] are taken), zeroed. The slots' buffer is
    /// made at the first call.
    fn audit_slot(&mut self, dev: &crate::device::Device, tag: u64) -> Result<u32> {
        if self.audit.is_none() {
            let bytes = u64::from(indirect::AUDIT_SLOTS) * indirect::AUDIT_SLOT;
            let buf = dev
                .buffer(
                    bytes,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                )
                .map_err(Error::Other)?;
            buf.words().fill(0);
            self.audit = Some(buf);
        }
        let Some(buf) = self.audit.as_ref() else {
            return Err(Error::Other("mesh audit slots missing".into()));
        };
        let i = self.audit_tags.len();
        if i >= indirect::AUDIT_SLOTS as usize {
            indirect::AUDIT_FULL.fetch_add(1, Ordering::Relaxed);
            return Ok(0);
        }
        buf.words()[i * 4..i * 4 + 4].fill(0);
        self.audit_tags.push(tag);
        indirect::AUDITED.fetch_add(1, Ordering::Relaxed);
        Ok(i as u32 + 1)
    }

    /// The mesh audit slots' device address (0: none made).
    fn audit_base(&self) -> vk::DeviceAddress {
        self.audit.as_ref().map_or(0, |b| b.address)
    }

    /// The list the arena served has run: its audited calls' hits go to the
    /// sink (`indirect::report_hits`), and the slots are free again.
    fn audit_drain(&mut self) {
        if self.audit_tags.is_empty() {
            return;
        }
        let tags = std::mem::take(&mut self.audit_tags);
        if let Some(buf) = self.audit.as_ref() {
            let words = buf.words();
            let hits = indirect::audit_hits(&words[..tags.len() * 4], &tags);
            if !hits.is_empty() {
                indirect::report_hits(hits);
            }
        }
    }

    /// The next command buffer of the pool (allocated on first use, reused
    /// after a pool reset).
    fn next_cb(&mut self, d: &ash::Device) -> Result<vk::CommandBuffer> {
        if let Some(&cb) = self.bufs.get(self.used) {
            self.used += 1;
            return Ok(cb);
        }
        let ci = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: our pool, used by this thread alone (module notes).
        let cb = unsafe { d.allocate_command_buffers(&ci) }
            .map_err(|r| Error::vk("vkAllocateCommandBuffers", r))?[0];
        self.bufs.push(cb);
        self.used += 1;
        Ok(cb)
    }

    /// The next command buffer of the compute-family RT pool
    /// (`VICTORY_VK_RT_ASYNC`), created lazily on first use.
    fn next_rt_cb(&mut self, d: &ash::Device, compute_family: u32) -> Result<vk::CommandBuffer> {
        let pool = match self.rt_pool {
            Some(p) => p,
            None => {
                let ci = vk::CommandPoolCreateInfo::default()
                    .queue_family_index(compute_family)
                    .flags(vk::CommandPoolCreateFlags::TRANSIENT);
                // SAFETY: valid create info; destroyed with the arena.
                let p = unsafe { d.create_command_pool(&ci, None) }
                    .map_err(|r| Error::vk("vkCreateCommandPool (rt_async)", r))?;
                self.rt_pool = Some(p);
                p
            }
        };
        if let Some(&cb) = self.rt_bufs.get(self.rt_used) {
            self.rt_used += 1;
            return Ok(cb);
        }
        let ci = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: our pool, used by this thread alone.
        let cb = unsafe { d.allocate_command_buffers(&ci) }
            .map_err(|r| Error::vk("vkAllocateCommandBuffers (rt_async)", r))?[0];
        self.rt_bufs.push(cb);
        self.rt_used += 1;
        Ok(cb)
    }

    /// A timestamp query slot not used yet in this recording.
    fn next_timestamp(&mut self, d: &ash::Device) -> Result<(vk::QueryPool, u32)> {
        let (pool, slot) = (
            (self.ts_used / TS_PER_POOL) as usize,
            self.ts_used % TS_PER_POOL,
        );
        if pool == self.ts_pools.len() {
            let ci = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(TS_PER_POOL);
            // SAFETY: a valid create info; destroyed by the arena pool's `destroy`.
            let qp = unsafe { d.create_query_pool(&ci, None) }
                .map_err(|r| Error::vk("vkCreateQueryPool (timestamps)", r))?;
            self.ts_pools.push(qp);
        }
        self.ts_used += 1;
        Ok((self.ts_pools[pool], slot))
    }
}

/// A lock that a panicked holder does not poison (the guarded list is
/// consistent between its statements).
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// `VICTORY_VK_CMD_POOL` (T1.3): how a reused arena's pool is reset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CmdPoolMode {
    /// Unset: as before (`VICTORY_VK_CMD_RELEASE=1` releases at every reset).
    Default,
    /// `release`: every reset gives the pool's memory back.
    Release,
    /// `trim`: resets keep the memory, except after a big recording and on
    /// every 64th reuse; the free list is capped (`give_back`).
    Trim,
}

impl CmdPoolMode {
    fn from_env() -> CmdPoolMode {
        match std::env::var("VICTORY_VK_CMD_POOL")
            .as_deref()
            .map(str::trim)
        {
            Ok("trim") => CmdPoolMode::Trim,
            // Unset is `release` too (the production profile, runs
            // 2072..2089); `default` (or anything else) is the old reset.
            Ok("release") | Err(_) => CmdPoolMode::Release,
            _ => CmdPoolMode::Default,
        }
    }
}

/// Wave 18A: destroys views of lists the card is done with.
fn destroy_views(dev: &crate::device::Device, views: Vec<vk::ImageView>) {
    for v in views {
        // SAFETY: made by a recording (`Recorder::own_view`) whose list has
        // run; nothing else holds it.
        unsafe { dev.device.destroy_image_view(v, None) };
        if crate::desc::grave::on() {
            crate::desc::grave::destroyed(v);
        }
        if crate::desc::tic_hold::on() {
            crate::desc::tic_hold::destroyed(v);
        }
    }
}

/// Destroys arena `a`: its pool, query pools, rings, table and marks (the
/// card is done with it and nobody else holds it).
fn destroy_arena(dev: &crate::device::Device, mut a: CmdArena) {
    a.rv_return_chunks();
    for b in a.trips.drain(..) {
        dev.free(&b);
    }
    destroy_views(dev, std::mem::take(&mut a.views));
    for r in a.rings {
        r.destroy(dev);
    }
    if let Some(t) = &a.table {
        dev.free(t);
    }
    if let Some(t) = &a.audit {
        dev.free(t);
    }
    for r in &a.rv_rings {
        if let RvMem::Own(b) = &r.mem {
            dev.free(b);
        }
    }
    if let Some(m) = a.marks {
        m.destroy(&dev.device);
    }
    for b in a.dgc_retired_uploads.drain(..) {
        dev.free(&b);
    }
    for p in a.dgc_retired_preprocess.drain(..) {
        unsafe {
            dev.device.destroy_buffer(p.buf, None);
            dev.device.free_memory(p.mem, None);
        }
    }
    a.dgc.destroy(&dev.device);
    // SAFETY: idle (it came back from the retire queue, or the caller
    // waited); the pool owns its buffers.
    unsafe {
        for qp in a.ts_pools {
            dev.device.destroy_query_pool(qp, None);
        }
        if let Some(p) = a.rt_pool {
            dev.device.destroy_command_pool(p, None);
        }
        dev.device.destroy_command_pool(a.pool, None);
    }
}

/// What a pool shares with its reset thread (WPR `1684`/uProf `1710`:
/// `vkResetCommandPool` and `vkBeginCommandBuffer` were ~90% of
/// `Recorder::begin` on the title's serial render coordinator). An arena whose
/// list has run goes to `dirty`; the thread resets its pool, begins its first
/// command buffer and puts it in `free`, so a checkout is a pop. A checkout
/// that finds `free` empty resets a `dirty` one itself.
/// `VICTORY_VK_ARENA_RESET=0`: no thread (every checkout resets inline).
struct Resets {
    /// Arenas ready for a recording: reset with their first command buffer
    /// begun ([`CmdArena::begun`]), or (a failed reset) to be reset again.
    free: Mutex<Vec<CmdArena>>,
    /// Arenas back from their lists, not reset yet.
    dirty: Mutex<Vec<CmdArena>>,
    /// Wakes the thread (with `dirty`'s lock).
    wake: std::sync::Condvar,
    /// Whether to ([`arena_wake`]).
    trim: arena_wake::Wake,
    /// Wakes a checkout waiting for the arena the thread holds (with
    /// `free`'s lock).
    ready: std::sync::Condvar,
    /// Arenas the thread holds between `dirty` and `free` (changed under
    /// `dirty`'s lock going out and `free`'s coming back).
    inflight: AtomicUsize,
    /// Wave G: set when a checkout observes `free` empty so `Resets::run` drops
    /// back to batch size 1 for instant handoff.
    free_empty: std::sync::atomic::AtomicBool,
    stop: std::sync::atomic::AtomicBool,
    /// `VICTORY_VK_CMD_POOL` (T1.3).
    mode: CmdPoolMode,
    release_resets: AtomicU64,
    /// Wave 22A: resets that kept the pool's memory where `mode` would
    /// have released it.
    kept_resets: AtomicU64,
    /// What the pools keep memory for.
    kept: w22a::Kept,
    /// The driver's time in the resets that kept the memory and in those that
    /// gave it back, ns (the 10 s line).
    reset_ns: [AtomicU64; 2],
    /// Resets by the thread and by checkouts (the 10 s line).
    by_thread: AtomicU64,
    by_checkout: AtomicU64,
    device: ash::Device,
    /// `timestampPeriod` (card-time marks are harvested at the reset).
    period: f64,
}

impl Resets {
    /// Resets `a`'s pool (the card is done with its lists and nobody else
    /// holds it) and begins its first command buffer. On an error the arena
    /// is left to be reset again ([`CmdArena::begun`] `None`).
    fn reset(&self, a: &mut CmdArena) -> Result<()> {
        let d = &self.device;
        a.begun = None;
        // Main 12-03 (run 1194's driver report: 1.1-1.4 GB of command
        // memory in system memory, 118 MB on the card):
        // the pool's memory goes back at each reset (always, now: the
        // profile's `VICTORY_VK_CMD_RELEASE=1`).
        let release = match self.mode {
            CmdPoolMode::Default | CmdPoolMode::Release => true,
            // T1.3: the memory goes back only after a big recording (its
            // buffers or calls) and on every 64th reuse; otherwise the
            // driver keeps it for the next recording.
            CmdPoolMode::Trim => {
                a.reuses = a.reuses.wrapping_add(1);
                a.used > 4 || a.recorded > 4096 || a.reuses % 64 == 0
            }
        };
        // Wave 22A (`VICTORY_VK_W22A_OPT` ARENA, run 2098): the release
        // resets were ~4.4 ms a frame of this thread and every recording
        // into a released pool allocates again. Keep the memory, within a
        // bound for all pools together (`w22a::Kept`).
        let release = if release && self.mode != CmdPoolMode::Trim && w22a::opt() & w22a::ARENA != 0
        {
            a.reuses = a.reuses.wrapping_add(1);
            let every = w22a::release_every();
            let mine = &mut a.kept_calls;
            let keep = self.kept.keep(every, a.reuses, a.used, a.recorded, mine);
            if keep {
                self.kept_resets.fetch_add(1, Ordering::Relaxed);
            }
            !keep
        } else {
            release
        };
        let flags = if release {
            self.release_resets.fetch_add(1, Ordering::Relaxed);
            vk::CommandPoolResetFlags::RELEASE_RESOURCES
        } else {
            vk::CommandPoolResetFlags::empty()
        };
        if reset_batch_opt() && a.used == 0 && a.rt_used == 0 && !release && a.marks.is_none() {
            a.ts_used = 0;
            let cb = a.next_cb(d)?;
            if let Err(e) = begin_cb(d, cb) {
                a.used = 0;
                return Err(e);
            }
            a.begun = Some(cb);
            return Ok(());
        }
        let t = std::time::Instant::now();
        // SAFETY: the arena's lists have finished on the card (or were never
        // submitted) and only this thread holds it.
        let reset = unsafe { d.reset_command_pool(a.pool, flags) };
        self.reset_ns[usize::from(release)]
            .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if let Some(m) = a.marks.as_mut() {
            m.harvest(d, self.period);
        }
        reset.map_err(|r| Error::vk("vkResetCommandPool", r))?;
        if let Some(p) = a.rt_pool {
            let skip_empty = {
                static ON: OnceLock<bool> = OnceLock::new();
                *ON.get_or_init(|| {
                    std::env::var("VICTORY_VK_SKIP_EMPTY_RT_RESET")
                        .map_or(true, |v| v.trim() != "0")
                })
            };
            if should_reset_rt_pool(skip_empty, a.rt_used, a.rt_has_res, release) {
                // SAFETY: same retirement guarantee as `a.pool`.
                let _ = unsafe { d.reset_command_pool(p, flags) };
                a.rt_has_res = !release;
            }
        }
        a.used = 0;
        a.ts_used = 0;
        a.rt_used = 0;
        let cb = a.next_cb(d)?;
        if let Err(e) = begin_cb(d, cb) {
            a.used = 0;
            return Err(e);
        }
        a.begun = Some(cb);
        Ok(())
    }

    /// The reset thread: resets `dirty` arenas into `free` until stopped.
    /// Wave G: drains up to `VICTORY_VK_ARENA_RESET_BATCH` (default 8) arenas
    /// per lock pair when `free` is not empty, dropping to 1 whenever a
    /// checkout saw `free` empty.
    fn run(&self) {
        let max_batch = arena_reset_batch();
        let mut batch = Vec::with_capacity(max_batch);
        let mut ready_batch = Vec::with_capacity(max_batch);
        loop {
            // It holds the driver's locks (and `free`'s) that recordings want.
            crate::feed_prio::apply_shared(crate::feed_prio::NORMAL);
            batch.clear();
            {
                let mut dirty = lock(&self.dirty);
                loop {
                    if self.stop.load(Ordering::Acquire) {
                        return;
                    }
                    if !dirty.is_empty() {
                        let want = if self.free_empty.load(Ordering::Relaxed) {
                            1
                        } else {
                            max_batch.min(dirty.len())
                        };
                        for _ in 0..want {
                            if let Some(a) = dirty.pop() {
                                batch.push(a);
                            }
                        }
                        self.trim.waiting(dirty.len());
                        self.inflight.fetch_add(batch.len(), Ordering::Relaxed);
                        break;
                    }
                    self.trim.sleeps(true);
                    dirty = self.wake.wait(dirty).unwrap_or_else(|p| p.into_inner());
                    self.trim.sleeps(false);
                }
            }
            ready_batch.clear();
            for mut a in batch.drain(..) {
                if let Err(e) = self.reset(&mut a) {
                    static SAID: std::sync::atomic::AtomicBool =
                        std::sync::atomic::AtomicBool::new(false);
                    if !SAID.swap(true, Ordering::Relaxed) {
                        tracing::warn!(error = %e, "vk: an arena reset failed on the reset thread (the checkout tries again)");
                    }
                }
                ready_batch.push(a);
            }
            let n = ready_batch.len();
            self.by_thread.fetch_add(n as u64, Ordering::Relaxed);
            let mut free = lock(&self.free);
            free.append(&mut ready_batch);
            self.free_empty.store(false, Ordering::Relaxed);
            self.trim.ready(free.len());
            self.inflight.fetch_sub(n, Ordering::Relaxed);
            drop(free);
            self.ready.notify_all();
        }
    }
}

/// Wave G: whether `rt_pool` needs a `vkResetCommandPool` call on reset.
#[inline]
fn should_reset_rt_pool(skip_empty: bool, rt_used: usize, rt_has_res: bool, release: bool) -> bool {
    !skip_empty || rt_used > 0 || (release && rt_has_res)
}

/// Wave L6 (`VICTORY_VK_RESET_BATCH_OPT`, default ON; `=0` off):
/// raises default `vk-arena-reset` drain/wake batch size (8 -> 16) and skips
/// redundant `vkResetCommandPool` calls on empty non-release arenas.
pub(super) fn reset_batch_opt() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_RESET_BATCH_OPT").map_or(true, |v| {
            let v = v.trim();
            !(v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false"))
        })
    })
}

/// Wave G (`VICTORY_VK_ARENA_RESET_BATCH`, default `16` with L6 opt, `8` when
/// `VICTORY_VK_RESET_BATCH_OPT=0`; `=1` off): max dirty arenas drained per lock
/// pair on `vk-arena-reset`.
fn arena_reset_batch() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        parse_arena_reset_batch(
            std::env::var("VICTORY_VK_ARENA_RESET_BATCH")
                .ok()
                .as_deref(),
            reset_batch_opt(),
        )
    })
}

fn parse_arena_reset_batch(v: Option<&str>, opt: bool) -> usize {
    let default = if opt { 16 } else { 8 };
    v.and_then(|s| s.trim().parse::<usize>().ok())
        .map_or(default, |n| n.clamp(1, 64))
}

/// A pool's reset thread, made at the first [`CmdArenaPool::give_back`];
/// stopped and joined when the pool goes (or at its `destroy`).
struct ResetThread {
    resets: Arc<Resets>,
    handle: OnceLock<Mutex<Option<std::thread::JoinHandle<()>>>>,
}

impl ResetThread {
    fn ensure(&self) {
        self.handle.get_or_init(|| {
            if std::env::var("VICTORY_VK_ARENA_RESET").as_deref() == Ok("0") {
                return Mutex::new(None);
            }
            let r = self.resets.clone();
            let made = std::thread::Builder::new()
                .name("vk-arena-reset".into())
                .spawn(move || r.run());
            if let Err(e) = &made {
                // Without it every checkout resets an arena itself.
                tracing::warn!(error = %e, "vk: no arena reset thread");
            }
            Mutex::new(made.ok())
        });
    }

    fn stop(&self) {
        self.resets.stop.store(true, Ordering::Release);
        drop(lock(&self.resets.dirty));
        self.resets.wake.notify_all();
        if let Some(h) = self.handle.get().and_then(|m| lock(m).take()) {
            let _ = h.join();
        }
    }
}

impl Drop for ResetThread {
    fn drop(&mut self) {
        self.stop();
    }
}

/// The arenas of one device (owned by the backend; re-review 2 C-new-5):
/// free arenas wait here, reset by the pool's reset thread; the retire queue
/// returns used ones.
pub struct CmdArenaPool {
    resets: ResetThread,
    made: AtomicUsize,
    /// Arenas checked out now, the most at once in this 10 s window and in
    /// the last one (`trim` caps the free list at twice that).
    live: AtomicUsize,
    peak: AtomicUsize,
    peak_last: AtomicUsize,
    /// `trim`: arenas over the free list's cap, destroyed at the next
    /// checkout (which has the device); `doomed_n` is their count.
    doomed: Mutex<Vec<CmdArena>>,
    doomed_n: AtomicUsize,
    destroyed: AtomicUsize,
    /// The 10 s `vk cmd arenas` line: the start and the last line's ms.
    started: std::time::Instant,
    report_ms: AtomicU64,
    /// `vkCmdDrawMeshTasksEXT`, when the card has mesh shaders.
    mesh: Option<ash::ext::mesh_shader::Device>,
    /// The clamp program, made at the first [`CmdArenaPool::clamp`].
    clamp: OnceLock<indirect::ClampProgram>,
    /// `VICTORY_VK_RV_RING=global` (T3.2 A1): the set-2 ring every arena
    /// takes chunks of, made at the first checkout.
    rv_global: rv_ring::GlobalSlot,
    /// Wave D (`VICTORY_VK_CLAMP_POOL`): this pool's clamp ring and table
    /// buffers, made at the first checkout (a sub-pool makes its own).
    clamp_slot: clamp_pool::Slot,
    /// Idle device-local trip buffers ([`Recorder::trip_buffer`]): arenas
    /// borrow them while recording and give them back with themselves.
    trips: Mutex<Vec<crate::device::Buf>>,
    /// Wave 18A: views of arenas given back (their lists have run),
    /// destroyed at the next checkout (which has the device) or `destroy`.
    dead_views: Mutex<Vec<vk::ImageView>>,
    dead_views_n: AtomicUsize,
    /// The queue family of this pool's command pools.
    family: u32,
    /// Wave 17B (`async_compute`): the pool of the compute-only family the
    /// title's compute lists record from ([`CmdArenaPool::for_queue`]),
    /// made at its first use; `None` inside it.
    compute: OnceLock<Arc<CmdArenaPool>>,
    /// The global set-2 ring is the parent's (not destroyed by this pool).
    rv_shared: bool,
    /// Shared DGC runtime (cached layouts + batched BDA arg-gather CS).
    dgc_rt: Option<Arc<crate::dgc::DgcRuntime>>,
    /// Shared DGC execution sets registry (`Full` mode only).
    dgc_exec_sets: Option<Arc<crate::dgc::DgcExecSets>>,
}

/// Wave 17B: `[graphics-only commands on title compute lists (refused under
/// async_compute, only counted otherwise), executions whose command
/// buffers' family is not their queue's (skipped)]`.
pub static ASYNC_COUNTERS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Bytes of idle trip buffers the pool keeps (more are freed).
const TRIP_IDLE_CAP: u64 = 192 << 20;
/// Trip buffers are made in steps of this.
const TRIP_STEP: u64 = 1 << 20;
/// `[taken, made, bytes made, freed]` trip buffers (the 10 s arenas line).
static TRIP_COUNTERS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

impl CmdArenaPool {
    pub fn new(dev: &crate::device::Device) -> CmdArenaPool {
        Self::new_for(dev, dev.family, None)
    }

    /// A pool of `family`'s command pools; `rv`: the parent's global set-2
    /// ring to share (a sub-pool, [`CmdArenaPool::for_queue`]).
    fn new_for(
        dev: &crate::device::Device,
        family: u32,
        rv: Option<Arc<rv_ring::GlobalRing>>,
    ) -> CmdArenaPool {
        let mesh = (dev.has("VK_EXT_mesh_shader") && dev.feats.mesh.mesh_shader == vk::TRUE)
            .then(|| ash::ext::mesh_shader::Device::new(&dev.instance, &dev.device));
        let dgc_rt = match dev.dgc {
            Some(d) if crate::dgc::dgc_mode() != crate::dgc::DgcMode::Off => {
                crate::dgc::DgcRuntime::new(&dev.device, d).map(Arc::new)
            }
            _ => None,
        };
        let dgc_exec_sets = dev.dgc_exec_sets.clone();
        let rv_shared = rv.is_some();
        CmdArenaPool {
            resets: ResetThread {
                resets: Arc::new(Resets {
                    free: Mutex::new(Vec::new()),
                    dirty: Mutex::new(Vec::new()),
                    wake: std::sync::Condvar::new(),
                    trim: arena_wake::Wake::from_env(),
                    ready: std::sync::Condvar::new(),
                    inflight: AtomicUsize::new(0),
                    free_empty: std::sync::atomic::AtomicBool::new(false),
                    stop: std::sync::atomic::AtomicBool::new(false),
                    mode: CmdPoolMode::from_env(),
                    release_resets: AtomicU64::new(0),
                    kept_resets: AtomicU64::new(0),
                    kept: w22a::Kept::default(),
                    reset_ns: Default::default(),
                    by_thread: AtomicU64::new(0),
                    by_checkout: AtomicU64::new(0),
                    device: dev.device.clone(),
                    period: f64::from(dev.props.limits.timestamp_period),
                }),
                handle: OnceLock::new(),
            },
            made: AtomicUsize::new(0),
            live: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
            peak_last: AtomicUsize::new(0),
            doomed: Mutex::new(Vec::new()),
            doomed_n: AtomicUsize::new(0),
            destroyed: AtomicUsize::new(0),
            started: std::time::Instant::now(),
            report_ms: AtomicU64::new(0),
            mesh,
            clamp: OnceLock::new(),
            rv_global: match rv {
                Some(r) => rv_ring::GlobalSlot::seeded(r),
                None => rv_ring::GlobalSlot::default(),
            },
            clamp_slot: clamp_pool::Slot::default(),
            trips: Mutex::new(Vec::new()),
            dead_views: Mutex::new(Vec::new()),
            dead_views_n: AtomicUsize::new(0),
            family,
            compute: OnceLock::new(),
            rv_shared,
            dgc_rt,
            dgc_exec_sets,
        }
    }

    /// Wave 17B: the pool a list of the title's `queue` records from: the
    /// compute-only family's sub-pool for `Compute` when the compute
    /// timeline is on that family (`async_compute`), else this one.
    pub fn for_queue(
        self: &Arc<Self>,
        dev: &crate::device::Device,
        queue: crate::submit::QueueKind,
    ) -> Arc<CmdArenaPool> {
        let q = &dev.queues;
        if queue != crate::submit::QueueKind::Compute
            || !q.compute_apart()
            || self.family == q.compute_family
        {
            return self.clone();
        }
        self.compute
            .get_or_init(|| {
                Arc::new(CmdArenaPool::new_for(
                    dev,
                    q.compute_family,
                    self.rv_global(dev),
                ))
            })
            .clone()
    }

    /// A device-local buffer of at least `len` bytes (`TRANSFER_SRC |
    /// TRANSFER_DST`) from the idle ones (the smallest that fits), or a new
    /// one in steps of [`TRIP_STEP`]. Idle ones over [`TRIP_IDLE_CAP`] are
    /// freed here (nothing uses an idle one).
    fn trip(&self, dev: &crate::device::Device, len: u64) -> Option<crate::device::Buf> {
        TRIP_COUNTERS[0].fetch_add(1, Ordering::Relaxed);
        let (got, extra) = {
            let mut idle = lock(&self.trips);
            let fit = idle
                .iter()
                .enumerate()
                .filter(|(_, b)| b.size >= len)
                .min_by_key(|(_, b)| b.size)
                .map(|(i, _)| i);
            let got = fit.map(|i| idle.swap_remove(i));
            let mut extra = Vec::new();
            let mut held: u64 = idle.iter().map(|b| b.size).sum();
            while held > TRIP_IDLE_CAP {
                let Some(b) = idle.pop() else { break };
                held -= b.size;
                extra.push(b);
            }
            (got, extra)
        };
        for b in extra {
            dev.free(&b);
            TRIP_COUNTERS[3].fetch_add(1, Ordering::Relaxed);
        }
        if got.is_some() {
            return got;
        }
        let size = len.max(1).next_multiple_of(TRIP_STEP);
        match dev.buffer(
            size,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        ) {
            Ok(b) => {
                TRIP_COUNTERS[1].fetch_add(1, Ordering::Relaxed);
                TRIP_COUNTERS[2].fetch_add(size, Ordering::Relaxed);
                Some(b)
            }
            Err(e) => {
                static SAID: std::sync::atomic::AtomicBool =
                    std::sync::atomic::AtomicBool::new(false);
                if !SAID.swap(true, Ordering::Relaxed) {
                    tracing::warn!(error = %e, size, "vk: no device-local trip buffer (said once)");
                }
                None
            }
        }
    }

    /// Wave D: this pool's clamp pool (made now if it is not yet), or `None`
    /// (`VICTORY_VK_CLAMP_POOL=0`, or it could not be made).
    fn clamp_pool(&self, dev: &crate::device::Device) -> Option<Arc<clamp_pool::ClampPool>> {
        let p = self.clamp_slot.get(dev)?;
        clamp_pool::publish(&p);
        Some(p)
    }

    /// The global set-2 ring in global mode (made now if it is not yet), or
    /// `None` (arena mode, or the ring could not be made).
    fn rv_global(&self, dev: &crate::device::Device) -> Option<Arc<rv_ring::GlobalRing>> {
        if rv_ring::mode() != rv_ring::Mode::Global {
            return None;
        }
        if let Some(g) = self.rv_global.made() {
            return Some(g.clone());
        }
        let g = self.rv_global.get(dev)?;
        rv_ring::publish(&g);
        Some(g)
    }

    /// Takes a free arena (reset by the reset thread, or here when it is
    /// behind) or makes one.
    pub fn checkout(&self, dev: &crate::device::Device) -> Result<CmdArena> {
        self.tick();
        if self.dead_views_n.load(Ordering::Relaxed) != 0 {
            let dead = std::mem::take(&mut *lock(&self.dead_views));
            self.dead_views_n.fetch_sub(dead.len(), Ordering::Relaxed);
            destroy_views(dev, dead);
        }
        if self.doomed_n.load(Ordering::Relaxed) != 0 {
            let doomed = std::mem::take(&mut *lock(&self.doomed));
            self.doomed_n.fetch_sub(doomed.len(), Ordering::Relaxed);
            for mut a in doomed {
                if let Some(m) = a.marks.as_mut() {
                    m.harvest(&dev.device, f64::from(dev.props.limits.timestamp_period));
                }
                destroy_arena(dev, a);
                self.destroyed.fetch_add(1, Ordering::Relaxed);
            }
        }
        let live = self.live.fetch_add(1, Ordering::Relaxed) + 1;
        self.peak.fetch_max(live, Ordering::Relaxed);
        let made = self.checkout_inner(dev);
        if made.is_err() {
            self.live.fetch_sub(1, Ordering::Relaxed);
        }
        made
    }

    fn checkout_inner(&self, dev: &crate::device::Device) -> Result<CmdArena> {
        let rs = &self.resets.resets;
        // A ready arena (the reset thread's), else one still to reset (the
        // thread is behind, or there is none): reset here. One the thread is
        // resetting now is waited for (microseconds), not replaced by a new
        // arena.
        let taken = {
            let mut free = lock(&rs.free);
            loop {
                if let Some(a) = free.pop() {
                    if free.is_empty() {
                        rs.free_empty.store(true, Ordering::Relaxed);
                    }
                    rs.trim.ready(free.len());
                    break Some(a);
                }
                rs.free_empty.store(true, Ordering::Relaxed);
                let mut dirty = lock(&rs.dirty);
                if let Some(a) = dirty.pop() {
                    rs.trim.waiting(dirty.len());
                    break Some(a);
                }
                drop(dirty);
                if rs.inflight.load(Ordering::Relaxed) == 0 {
                    break None;
                }
                // (Bounded: should the thread never come back, a new arena.)
                let (f, waited) = rs
                    .ready
                    .wait_timeout(free, std::time::Duration::from_millis(20))
                    .unwrap_or_else(|p| p.into_inner());
                free = f;
                if waited.timed_out() {
                    let a = free.pop();
                    rs.trim.ready(free.len());
                    break a;
                }
            }
        };
        if rs.trim.taken() {
            let dirty = lock(&rs.dirty);
            let wake = rs.trim.returned();
            drop(dirty);
            if wake {
                rs.wake.notify_one();
            }
        }
        if let Some(mut a) = taken {
            let reset = if a.begun.is_some() {
                Ok(())
            } else {
                rs.by_checkout.fetch_add(1, Ordering::Relaxed);
                rs.reset(&mut a)
            };
            return match reset {
                Ok(()) => {
                    for r in &mut a.rings {
                        r.reset();
                    }
                    a.ring_at = 0;
                    a.table_rows = 0;
                    a.dgc.reset();
                    for b in a.dgc_retired_uploads.drain(..) {
                        dev.free(&b);
                    }
                    for p in a.dgc_retired_preprocess.drain(..) {
                        unsafe {
                            dev.device.destroy_buffer(p.buf, None);
                            dev.device.free_memory(p.mem, None);
                        }
                    }
                    // The previous list has run: its mesh audit is read.
                    a.audit_drain();
                    // The previous list has run: its set-2 records are free.
                    // Global mode: its chunks went back at `give_back`; its
                    // own (overflow) rings go now, so the next recording
                    // starts in the global ring again.
                    a.rv_return_chunks();
                    a.rv_global = self.rv_global(dev);
                    a.clamp_global = self.clamp_pool(dev);
                    // Likewise its own (overflow) clamp table: kept, it is
                    // an allocation for the arena's life (`clamp_pool`).
                    if a.clamp_global.is_some()
                        && let Some(t) = a.table.take()
                    {
                        dev.free(&t);
                    }
                    if a.rv_global.is_some() {
                        for r in a.rv_rings.drain(..) {
                            if let RvMem::Own(b) = &r.mem {
                                dev.free(b);
                            }
                        }
                    }
                    // Keep only the largest ring so arenas don't hoard stacks
                    // of superseded 64 KiB rings across the run.
                    if a.rv_rings.len() > 1 {
                        let keep = a.rv_rings.pop().unwrap();
                        for r in a.rv_rings.drain(..) {
                            if let RvMem::Own(b) = &r.mem {
                                dev.free(b);
                            }
                        }
                        a.rv_rings.push(keep);
                    }
                    for r in &mut a.rv_rings {
                        r.used = 0;
                    }
                    a.rv_at = 0;
                    Ok(a)
                }
                Err(e) => {
                    let mut free = lock(&rs.free);
                    free.push(a);
                    rs.trim.ready(free.len());
                    Err(e)
                }
            };
        }
        let ci = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::TRANSIENT)
            .queue_family_index(self.family);
        // SAFETY: a valid create info; destroyed by `destroy`.
        let pool = unsafe { dev.device.create_command_pool(&ci, None) }
            .map_err(|r| Error::vk("vkCreateCommandPool", r))?;
        self.made.fetch_add(1, Ordering::Relaxed);
        Ok(CmdArena {
            pool,
            family: self.family,
            bufs: Vec::new(),
            used: 0,
            ts_pools: Vec::new(),
            ts_used: 0,
            marks: None,
            rings: Vec::new(),
            ring_at: 0,
            clamp_global: self.clamp_pool(dev),
            clamp_chunks: Vec::new(),
            clamp_cur: clamp_pool::Cursor::default(),
            table_chunk: None,
            table: None,
            table_rows: 0,
            audit: None,
            audit_tags: Vec::new(),
            rv_rings: Vec::new(),
            rv_at: 0,
            rv_global: self.rv_global(dev),
            recorded: 0,
            reuses: 0,
            kept_calls: 0,
            begun: None,
            trips: Vec::new(),
            views: Vec::new(),
            dgc: dgc_rec::DgcArenaState::default(),
            dgc_retired_uploads: Vec::new(),
            dgc_retired_preprocess: Vec::new(),
            rt_pool: None,
            rt_bufs: Vec::new(),
            rt_used: 0,
            rt_has_res: false,
        })
    }

    /// An arena whose list has finished on the card (from the retire queue),
    /// or that was never submitted. It is not reset here: the pool's reset
    /// thread resets it (else the next checkout does). `trim`: one over the
    /// free list's cap (twice the most arenas out at once in the last
    /// 10-20 s, at least 16) is destroyed instead, at the next checkout.
    pub fn give_back(&self, mut a: CmdArena) {
        // Wave 17B: an arena of the compute sub-pool goes back there; one of
        // a family no pool here has is never reused (destroyed at the next
        // checkout).
        if a.family != self.family {
            match self.compute.get() {
                Some(sub) if sub.family == a.family => sub.give_back(a),
                _ => {
                    a.rv_return_chunks();
                    a.begun = None;
                    lock(&self.trips).append(&mut a.trips);
                    let nv = a.views.len();
                    if nv != 0 {
                        lock(&self.dead_views).append(&mut a.views);
                        self.dead_views_n.fetch_add(nv, Ordering::Relaxed);
                    }
                    lock(&self.doomed).push(a);
                    self.doomed_n.fetch_add(1, Ordering::Relaxed);
                    self.made.fetch_add(1, Ordering::Relaxed);
                }
            }
            return;
        }
        // T3.2 A1: the card is done with the arena's list, so its chunks of
        // the global ring are free now, not when the arena is next used
        // (arenas waiting in the free list hold none).
        a.rv_return_chunks();
        // So are its trip buffers.
        if !a.trips.is_empty() {
            lock(&self.trips).append(&mut a.trips);
        }
        // And its views (Wave 18A).
        let nv = a.views.len();
        if nv != 0 {
            lock(&self.dead_views).append(&mut a.views);
            self.dead_views_n.fetch_add(nv, Ordering::Relaxed);
        }
        a.begun = None;
        self.live.fetch_sub(1, Ordering::Relaxed);
        let rs = &self.resets.resets;
        if rs.mode == CmdPoolMode::Trim {
            let peak = self
                .peak
                .load(Ordering::Relaxed)
                .max(self.peak_last.load(Ordering::Relaxed));
            let back = lock(&rs.free).len() + lock(&rs.dirty).len();
            if back > 16.max(2 * peak) {
                lock(&self.doomed).push(a);
                self.doomed_n.fetch_add(1, Ordering::Relaxed);
                return;
            }
        }
        let wake = {
            let mut dirty = lock(&rs.dirty);
            dirty.push(a);
            rs.trim.waiting(dirty.len());
            rs.trim.returned()
        };
        if wake {
            rs.wake.notify_one();
        }
        self.resets.ensure();
    }

    /// Every 10 s: rolls the peak window and logs `vk cmd arenas`.
    fn tick(&self) {
        let now = self.started.elapsed().as_millis() as u64 + 1;
        let last = self.report_ms.load(Ordering::Relaxed);
        if now.saturating_sub(last) < 10_000
            || self
                .report_ms
                .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
                .is_err()
        {
            return;
        }
        let live = self.live.load(Ordering::Relaxed);
        let peak = self.peak.swap(live, Ordering::Relaxed);
        self.peak_last.store(peak, Ordering::Relaxed);
        let rs = &self.resets.resets;
        tracing::info!(
            family = self.family,
            mode = ?rs.mode,
            async_gfx_refused = ASYNC_COUNTERS[0].load(Ordering::Relaxed),
            async_family_skips = ASYNC_COUNTERS[1].load(Ordering::Relaxed),
            cq = %crate::device::cq::report(),
            made = self.made.load(Ordering::Relaxed),
            live,
            peak,
            free = lock(&rs.free).len(),
            dirty = lock(&rs.dirty).len(),
            destroyed = self.destroyed.load(Ordering::Relaxed),
            release_resets = rs.release_resets.swap(0, Ordering::Relaxed),
            w22a_kept_resets = rs.kept_resets.swap(0, Ordering::Relaxed),
            reset_ms = %format_args!(
                "plain:{}/release:{}",
                rs.reset_ns[0].swap(0, Ordering::Relaxed) / 1_000_000,
                rs.reset_ns[1].swap(0, Ordering::Relaxed) / 1_000_000
            ),
            release_every = w22a::release_every(),
            kept_calls = rs.kept.calls(),
            resets_thread = rs.by_thread.swap(0, Ordering::Relaxed),
            resets_checkout = rs.by_checkout.swap(0, Ordering::Relaxed),
            trips = %format_args!(
                "taken={} made={}/{}MB freed={} idle={}MB",
                TRIP_COUNTERS[0].swap(0, Ordering::Relaxed),
                TRIP_COUNTERS[1].load(Ordering::Relaxed),
                TRIP_COUNTERS[2].load(Ordering::Relaxed) >> 20,
                TRIP_COUNTERS[3].load(Ordering::Relaxed),
                lock(&self.trips).iter().map(|b| b.size).sum::<u64>() >> 20
            ),
            "vk cmd arenas"
        );
    }

    /// The device's clamp program (WP-10): made at the first call and kept
    /// (a failure is returned, and the next call tries again); destroyed by
    /// `destroy`. The recorder's inline clamps and submit's batches use it.
    pub fn clamp(&self, dev: &crate::device::Device) -> Result<&indirect::ClampProgram> {
        if let Some(p) = self.clamp.get() {
            return Ok(p);
        }
        let made = indirect::ClampProgram::new(dev)?;
        if let Err(lost) = self.clamp.set(made) {
            // Another thread made it first: ours is surplus.
            lost.destroy(dev);
        }
        self.clamp
            .get()
            .ok_or_else(|| Error::Other("clamp program missing".into()))
    }

    /// (arenas that exist, arenas back: free, waiting for or in their reset,
    /// or waiting to be destroyed).
    pub fn counts(&self) -> (usize, usize) {
        let rs = &self.resets.resets;
        // Both queues held: the reset thread is not between them, so
        // `inflight` counts the one it holds exactly once.
        let free = lock(&rs.free);
        let dirty = lock(&rs.dirty);
        let back = free.len() + dirty.len() + rs.inflight.load(Ordering::Relaxed);
        drop((free, dirty));
        // Wave 17B: the compute sub-pool's arenas count too.
        let (sub_made, sub_back) = self.compute.get().map_or((0, 0), |s| s.counts());
        (
            self.made.load(Ordering::Relaxed) - self.destroyed.load(Ordering::Relaxed) + sub_made,
            back + lock(&self.doomed).len() + sub_back,
        )
    }

    /// Destroys every arena (after a device wait; all must be back).
    pub fn destroy(mut self, dev: &crate::device::Device) {
        // Wave 17B: the compute sub-pool first (it may share the global
        // ring, which this pool destroys last).
        if let Some(sub) = self.compute.take() {
            match Arc::try_unwrap(sub) {
                Ok(s) => s.destroy(dev),
                Err(_) => tracing::warn!("vk: the compute arena pool is still held at destroy"),
            }
        }
        // The reset thread first: it may hold an arena (and calls the device).
        self.resets.stop();
        let rs = &self.resets.resets;
        let mut free = std::mem::take(&mut *lock(&rs.free));
        free.append(&mut lock(&rs.dirty));
        free.append(&mut lock(&self.doomed));
        debug_assert_eq!(
            free.len(),
            self.made.load(Ordering::Relaxed) - self.destroyed.load(Ordering::Relaxed),
            "arenas still out at destroy"
        );
        for a in free {
            destroy_arena(dev, a);
        }
        if let Some(c) = self.clamp.into_inner() {
            c.destroy(dev);
        }
        for b in std::mem::take(&mut *lock(&self.trips)) {
            dev.free(&b);
        }
        destroy_views(dev, std::mem::take(&mut *lock(&self.dead_views)));
        // Every arena is gone, so this is the last holder of the ring (the
        // report's copy aside, which only reads counters); a sub-pool's ring
        // is its parent's.
        if let Some(g) = self.rv_global.take()
            && !self.rv_shared
        {
            g.destroy(dev);
        }
        // Every arena is gone (their chunks came back with them).
        if let Some(p) = self.clamp_slot.take() {
            p.destroy(dev);
        }
        if let Some(rt) = self.dgc_rt.take()
            && let Ok(rt) = Arc::try_unwrap(rt)
        {
            rt.destroy(&dev.device);
        }
    }
}

/// A recorded list.
pub struct Recorded {
    pub segments: Vec<Segment>,
    /// Every indirect call's clamp, in call order (inline ones are already
    /// recorded in place; the hoisted ones are also in `hoisted`, and a
    /// part's are in its batch's command buffer in the segment's `run`).
    pub clamps: Vec<ClampEntry>,
    /// The hoisted clamps' table, which submit runs just before the list's
    /// first segment (`ClampProgram::record_batch`); `None` when there are none.
    pub hoisted: Option<HoistedClamps>,
    /// Ranges the list's commands write (UAV, copy, render destinations), for
    /// `victory_mem::OwnershipTable::note_gpu_write` at submit.
    pub gpu_writes: Vec<victory_mem::Range>,
    /// Title ranges the list names (root, vertex, index, copy, indirect
    /// addresses, bound heap views), for `Engine::begin_submission`
    /// (naming-by-bound). Holds every `gpu_writes` range too.
    pub named: Vec<victory_mem::Range>,
    /// `named` without the ranges too long to say what the list reads
    /// (`mem::sparse::strong`), if it has any such.
    pub named_exact: Option<Vec<victory_mem::Range>>,
    /// Weakly named ranges ([`Recorder::note_named_weak_as`]), for
    /// `Engine::name_weak`: page aligned, sorted, merged.
    pub named_weak: Vec<victory_mem::Range>,
    /// Staging-ring space the list uses, committed with the epoch at release.
    pub staged: Vec<Ticket>,
    /// What the list cost beyond its commands (D3, for rung 4's timing).
    pub counters: ListCounters,
    /// The command memory, returned by the retire queue after the list ran.
    pub arena: CmdArena,
    /// The recording's sequence number ([`Recorder::seq`]; the frontend ties
    /// its watched calls to the executions of their own list, r1z3).
    pub seq: u32,
    /// True when this list has at least one cross-list async RT build edge.
    pub has_rt_build: bool,
    /// True when any segment in this list reads RT acceleration structures.
    pub reads_rt: bool,
}

/// Per-list counters (D3, main 12-02: "a counter for descriptor writes
/// caused by root-view changes, so rung 4 timing shows whether the extra
/// write matters"). Filled by the recorder (WP-21); the submitter sums them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ListCounters {
    /// Set-2 descriptor sets written because a bounded root view changed
    /// (one per flush that found one changed, not one per view).
    pub root_view_sets: u32,
    /// Bounded root-view descriptors written (inside those sets).
    pub root_view_writes: u32,
    /// Draws and dispatches whose pipeline is robust (`Pipeline::robust`).
    pub robust_calls: u32,
}

/// A list's hoisted clamps (WP-10): `rows` [`indirect::ClampRow`]s at
/// `table` (host-visible memory of the list's arena, written at `finish`),
/// the largest `max_count` among them being `most`. Submit records
/// `ClampProgram::record_batch(table, rows, most, audit)` after a barrier that
/// makes earlier submissions' writes visible to compute reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HoistedClamps {
    pub table: vk::DeviceAddress,
    pub rows: u32,
    pub most: u32,
    /// The arena's mesh audit slots (0: none; `indirect` module notes).
    pub audit: vk::DeviceAddress,
}

/// Wave 37: one part's batched clamp on `cb` (its own command buffer, run
/// just before the part): every earlier write on the queue (the parts before
/// it included) before the clamp reads, then `record_batch`, which ends with
/// the clamp → indirect barrier. As an inline clamp's barriers, without the
/// pass break.
fn record_part_clamps(
    d: &ash::Device,
    clamp: &indirect::ClampProgram,
    cb: vk::CommandBuffer,
    h: HoistedClamps,
) {
    let mb = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .dst_access_mask(vk::AccessFlags2::SHADER_READ)];
    // SAFETY: `cb` is recording, outside a pass.
    unsafe { d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb)) };
    clamp.record_batch(d, cb, h.table, h.rows, h.most, h.audit);
}

/// Wave 37: the batches of a list's [`indirect::ClampAt::Part`] clamps, as
/// `(part, first row, rows, most)` in call order, their rows numbered from
/// `first_row` in the clamp table (after the hoisted ones). Parts begin in
/// call order, so a part's calls are consecutive.
fn part_batches(clamps: &[ClampEntry], first_row: u32) -> Vec<(u32, u32, u32, u32)> {
    let mut batches: Vec<(u32, u32, u32, u32)> = Vec::new();
    let mut row = first_row;
    for e in clamps {
        let indirect::ClampAt::Part(p) = e.at else {
            continue;
        };
        match batches.last_mut() {
            Some(b) if b.0 == p => {
                b.2 += 1;
                b.3 = b.3.max(e.max_count);
            }
            _ => {
                debug_assert!(batches.last().is_none_or(|b| b.0 < p), "parts out of order");
                batches.push((p, row, 1, e.max_count));
            }
        }
        row += 1;
    }
    batches
}

/// Wave 37: each of `segs` segments' [`Segment::run`] from the list's parts
/// (`(segment, command buffer)` in order) and the batched clamp's command
/// buffer before each part (`before[part]`): empty for a segment of one part
/// with no batch, else its parts in order, each after its batch.
fn segment_runs(
    parts: &[(usize, vk::CommandBuffer)],
    before: &[Option<vk::CommandBuffer>],
    segs: usize,
) -> Vec<Vec<vk::CommandBuffer>> {
    let mut runs = vec![Vec::new(); segs];
    let mut at = 0;
    for (i, run) in runs.iter_mut().enumerate() {
        let end = at + parts[at..].iter().take_while(|p| p.0 == i).count();
        if end - at > 1 || before[at..end].iter().any(Option::is_some) {
            for (p, &(_, cb)) in parts.iter().enumerate().take(end).skip(at) {
                run.extend(before[p]);
                run.push(cb);
            }
        }
        at = end;
    }
    runs
}

/// Dirty bits of the shadowed dynamic state (what the next draw must emit).
const D_VIEWPORT: u32 = 1;
const D_SCISSOR: u32 = 2;
const D_TOPOLOGY: u32 = 4;
const D_BLEND: u32 = 8;
const D_STENCIL: u32 = 16;
const D_BOUNDS: u32 = 32;
const D_INDEX: u32 = 64;
const D_VERTEX: u32 = 128;
const D_ALL: u32 = 255;

/// Index of a [`Bind`] in the shadow's per-bind-point arrays.
const GFX: usize = 0;
const CMP: usize = 1;

fn bi(b: Bind) -> usize {
    match b {
        Bind::Graphics => GFX,
        Bind::Compute => CMP,
    }
}

/// Most colour targets, vertex-buffer slots (D3D12's limits).
const MAX_TARGETS: usize = 8;
const MAX_VERTEX_SLOTS: usize = 32;
/// Most root views and user-data words one stage can have: the push block is
/// 256 bytes ([`crate::shader::pipeline::Layouts::plan`]).
const MAX_VIEWS: usize = 32;
const MAX_WORDS: usize = 64;
/// The push block (Vulkan's guaranteed `maxPushConstantsSize`).
const PUSH_BLOCK: usize = 256;
const _: () = assert!(PUSH_BLOCK <= w35::MEMO_BYTES);

/// One stage's root arguments as the title set them (raw words; laid out by
/// the bound pipeline at draw time).
#[derive(Clone, Copy)]
struct StageArgs {
    views: [u64; MAX_VIEWS],
    /// Each view's length as the title's resolve gave it (D3), or
    /// [`RANGE_UNKNOWN`]: only a bounded view of the bound pipeline reads it.
    ranges: [u64; MAX_VIEWS],
    words: [u32; MAX_WORDS],
}

/// The room words of the views `rooms` of `part` (see [`put_rooms`]).
#[inline]
fn rooms_of(part: &StageArgs, rooms: u32, limit: u64) -> impl Iterator<Item = u32> + '_ {
    let views = (0..MAX_VIEWS).filter(move |i| rooms & (1 << i) != 0);
    views.map(move |i| {
        if part.views[i] == 0 {
            0
        } else {
            u32::try_from(part.ranges[i].min(limit) / 4).unwrap_or(u32::MAX)
        }
    })
}

/// Wave 30: writes stage `sp`'s room words into `block` (the push block's
/// bytes): each room-checked view's length in 32-bit words, as a bounded
/// descriptor's `OpArrayLength` would be (its range cut to the card's
/// `limit`; a null view, or an empty range, 0), in view order from
/// `sp.rooms_at`, then the `sink` address. False (nothing written) if they
/// would pass the block.
fn put_rooms(
    block: &mut [u8],
    part: &StageArgs,
    sp: &crate::shader::pipeline::StagePush,
    limit: u64,
    sink: u64,
) -> bool {
    let mut at = usize::from(sp.rooms_at);
    let n = sp.rooms.count_ones() as usize;
    if at + n * 4 + 8 > block.len() {
        debug_assert!(false, "a stage's room words pass the push block");
        return false;
    }
    for room in rooms_of(part, sp.rooms, limit) {
        block[at..][..4].copy_from_slice(&room.to_le_bytes());
        at += 4;
    }
    block[at..][..8].copy_from_slice(&sink.to_le_bytes());
    true
}

impl Default for StageArgs {
    fn default() -> Self {
        StageArgs {
            views: [0; MAX_VIEWS],
            ranges: [RANGE_UNKNOWN; MAX_VIEWS],
            words: [0; MAX_WORDS],
        }
    }
}

/// The set-2 record a bind point's draws and dispatches read (D3): where it
/// is in the arena's rings, and the (address, range) of each binding it holds.
/// Wave 27+28: 10 s counters `[hoisted, inline, direct]` for
/// `Recorder::indirect*`; Wave 37 adds `[part, splits, part batches]`: calls
/// clamped before their part, parts begun before a render pass, and the
/// batched clamps run before parts.
pub(crate) static CLAMP_DIAG: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];
pub(crate) const CD_PART: usize = 3;
pub(crate) const CD_SPLITS: usize = 4;
pub(crate) const CD_PART_BATCHES: usize = 5;

/// Wave 37: an indirect call whose clamp can't be hoisted is clamped in a
/// batch before its own part when nothing earlier in the part writes buffer
/// memory, and a new part (command buffer) begins before a render pass that
/// follows such writes ([`Recorder::indirect`]); on unless
/// `VICTORY_VK_PART_CLAMPS=0` (every such clamp inline, as before).
#[inline]
pub fn part_clamps_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_VK_PART_CLAMPS").as_deref() != Ok("0");
        tracing::info!(
            on,
            "vk VICTORY_VK_PART_CLAMPS (indirect clamps batched before their part)"
        );
        on
    })
}

/// Wave 26: do not treat image-only ops (clears, image copies, resolves,
/// timestamps) or mesh draws as potential indirect-argument buffer writers,
/// so indirect mesh/draw calls hoist into the batched pre-pass without
/// breaking the render pass or inserting ALL_COMMANDS GPU pipeline drains.
/// Set `VICTORY_VK_HOIST_MESH=0` to restore conservative inline clamping.
#[inline]
fn hoist_mesh_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_HOIST_MESH").as_deref() != Ok("0"))
}

/// Only declared GPU writes that touch the call's args or count pages (and
/// writers that can't be resolved) make later indirect clamps inline (the
/// old `may_write` rule made every dispatch do): always on.
#[inline]
fn hoist_ranges_on() -> bool {
    true
}

/// A 1024-bit Bloom filter over the 64 KiB title pages the list has declared
/// GPU writes to. A false positive only turns a hoisted clamp inline, which
/// is always safe; there are no false negatives.
#[derive(Clone)]
struct WrittenPages {
    bits: [u64; 16],
    /// A range too wide to enumerate was declared: everything is "written".
    all: bool,
}

impl WrittenPages {
    const SHIFT: u32 = 16;
    /// Ranges past this many pages saturate the filter.
    const MAX_PAGES: u64 = 1024;

    const fn new() -> WrittenPages {
        WrittenPages {
            bits: [0; 16],
            all: false,
        }
    }

    /// No write declared yet.
    #[inline]
    fn is_empty(&self) -> bool {
        !self.all && self.bits.iter().all(|&b| b == 0)
    }

    /// Resets for a recycled recorder.
    #[inline]
    fn clear(&mut self) {
        if self.all || self.bits.iter().any(|&b| b != 0) {
            self.bits = [0; 16];
            self.all = false;
        }
    }

    #[inline]
    fn slot(page: u64) -> (usize, u64) {
        let h = (page.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 54) as usize;
        (h >> 6, 1u64 << (h & 63))
    }

    /// The pages `r` covers, or `None` when there are too many to walk.
    #[inline]
    fn pages(r: victory_mem::Range) -> Option<std::ops::Range<u64>> {
        if r.end <= r.start {
            return Some(0..0);
        }
        let (a, b) = (r.start >> Self::SHIFT, (r.end - 1) >> Self::SHIFT);
        (b - a < Self::MAX_PAGES).then_some(a..b + 1)
    }

    fn add(&mut self, r: victory_mem::Range) {
        if self.all {
            return;
        }
        match Self::pages(r) {
            None => self.all = true,
            Some(p) => {
                for page in p {
                    let (w, m) = Self::slot(page);
                    self.bits[w] |= m;
                }
            }
        }
    }

    /// `r` may touch a declared write (false positives possible).
    fn may_hit(&self, r: victory_mem::Range) -> bool {
        if self.all {
            return true;
        }
        let Some(p) = Self::pages(r) else {
            return true;
        };
        for page in p {
            let (w, m) = Self::slot(page);
            if self.bits[w] & m != 0 {
                return true;
            }
        }
        false
    }
}

#[derive(Clone)]
struct RvRec {
    /// A record exists (`ring` and `at` are its place).
    have: bool,
    ring: usize,
    at: u64,
    /// Bit `i` = binding `i` has been written into the record.
    valid: u32,
    content: [(u64, u64); crate::shader::layout::ROOT_VIEW_BINDINGS as usize],
    /// Wave 26: L1-cached CPU shadow of the current set-2 record so updating
    /// a few bindings never reads back from the write-combined GPU ring.
    shadow: Vec<u8>,
}

impl RvRec {
    fn new(shadow: Vec<u8>) -> RvRec {
        RvRec {
            have: false,
            ring: 0,
            at: 0,
            valid: 0,
            content: [(0, 0); crate::shader::layout::ROOT_VIEW_BINDINGS as usize],
            shadow,
        }
    }

    /// Resets for a recycled recorder, clearing only the bindings touched.
    fn reset(&mut self) {
        self.have = false;
        self.ring = 0;
        self.at = 0;
        let mut m = self.valid;
        while m != 0 {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            self.content[i] = (0, 0);
        }
        self.valid = 0;
        self.shadow.clear();
    }
}

/// A vertex-buffer view: (buffer, offset, len, stride).
type VertexView = (vk::Buffer, u64, u64, u64);

/// Everything the recorder shadows, re-emitted at the start of each segment
/// (review C4b): what the title has set, and what the open command buffer
/// has been told since its start.
struct Shadow {
    // What the title set.
    pipeline: [Option<Pipeline>; 2],
    args: rooms::ArgsTable,
    colors: Vec<ColorTarget>,
    depth: Option<DepthTarget>,
    viewports: Vec<vk::Viewport>,
    scissors: Vec<vk::Rect2D>,
    topology: vk::PrimitiveTopology,
    blend: [f32; 4],
    stencil_ref: u32,
    depth_bounds: (f32, f32),
    index: Option<(vk::Buffer, u64, u64, vk::IndexType)>,
    vertex: [Option<VertexView>; MAX_VERTEX_SLOTS],
    /// `vertex` as the bind takes it, and what the set pipelines ask ([`lean`]).
    vertex_args: lean::VertexArgs,
    facts: [lean::Facts; 2],
    /// The bind point's pipeline is not the one its block was last pushed for.
    push_whole: [bool; 2],
    // What the open command buffer lacks.
    /// The pipeline handle actually bound on the open command buffer for each
    /// bind point (`vk::Pipeline::null()` when unknown / invalidated). Avoids
    /// redundant `vkCmdBindPipeline` on A -> B -> A switches with no draw in
    /// between.
    bound_pipeline: [vk::Pipeline; 2],
    /// The bound pipeline of each bind point is not on this command buffer.
    pipe_dirty: [bool; 2],
    /// The arguments of a bind point changed since they were last pushed.
    args_dirty: [bool; 2],
    /// Bit `s`: stage `s` of bind point `b` changed since its arguments were
    /// last pushed (or `u8::MAX` after a pipeline shape/owner/reset change).
    args_dirty_stages: [u8; 2],
    /// True while dynamic `VERTEX_INPUT_BINDING_STRIDE` state on the open
    /// command buffer has not been invalidated by binding a graphics pipeline
    /// without that dynamic state.
    vb_strides_valid: bool,
    /// Whose push block the command buffer's push constants hold (they are
    /// one block for every bind point).
    push_owner: Option<usize>,
    /// Wave 35: the block and layout of the last push block this command
    /// buffer was given (trusted only while `push_owner` is set).
    push_memo: w35::PushMemo,
    /// The layout the heaps were last bound for, per bind point.
    heap_layout: [Option<vk::PipelineLayout>; 2],
    /// The device address bound as descriptor buffer 2 (the arena's set-2
    /// ring), and the (layout, offset) set 2 was last set to, per bind point.
    rv_buf: Option<vk::DeviceAddress>,
    rv_bound: [Option<(vk::PipelineLayout, u64)>; 2],
    /// Primitive restart as last set on the command buffer (dynamic:
    /// `Pipeline::strip_cut` on a strip topology only).
    restart: Option<bool>,
    /// `D_*` bits.
    dirty: u32,
}

impl Shadow {
    fn new(rooms: &mut rooms::Rooms) -> Shadow {
        use std::mem::take;
        Shadow {
            pipeline: [None; 2],
            args: take(&mut rooms.args),
            colors: take(&mut rooms.colors),
            depth: None,
            viewports: take(&mut rooms.viewports),
            scissors: take(&mut rooms.scissors),
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            blend: [1.0; 4],
            stencil_ref: 0,
            depth_bounds: (0.0, 1.0),
            index: None,
            vertex: [None; MAX_VERTEX_SLOTS],
            vertex_args: lean::VertexArgs::new(),
            facts: [lean::Facts::default(); 2],
            push_whole: [true; 2],
            bound_pipeline: [vk::Pipeline::null(); 2],
            pipe_dirty: [true; 2],
            args_dirty: [true; 2],
            args_dirty_stages: [u8::MAX; 2],
            vb_strides_valid: true,
            push_owner: None,
            push_memo: w35::PushMemo::default(),
            heap_layout: [None; 2],
            rv_buf: None,
            rv_bound: [None; 2],
            restart: None,
            dirty: D_ALL,
        }
    }

    /// A new command buffer starts with no state: everything is emitted again
    /// before the first command that needs it.
    fn reemit_all(&mut self) {
        self.bound_pipeline = [vk::Pipeline::null(); 2];
        self.pipe_dirty = [true; 2];
        self.args_dirty = [true; 2];
        self.args_dirty_stages = [u8::MAX; 2];
        self.vb_strides_valid = true;
        self.push_owner = None;
        self.push_memo.forget();
        self.heap_layout = [None; 2];
        self.rv_buf = None;
        self.rv_bound = [None; 2];
        self.restart = None;
        self.dirty = D_ALL;
        self.vertex_args.forget();
    }

    /// Updates vertex-buffer dynamic stride validity after binding a graphics
    /// pipeline on the open command buffer.
    ///
    /// Per the Vulkan spec, binding a graphics pipeline without
    /// `VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE` leaves dynamic strides
    /// undefined for any subsequent pipeline that enables it; switching
    /// between two pipelines that both enable it preserves bound strides.
    #[inline]
    pub(super) fn on_gfx_pipeline_bound(&mut self, has_dynamic_stride: bool, keep: bool) {
        if !keep {
            self.vertex_args.forget();
            return;
        }
        if !has_dynamic_stride {
            self.vb_strides_valid = false;
        } else if !self.vb_strides_valid {
            self.vb_strides_valid = true;
            if self.vertex_args.set_mask() != 0 {
                self.vertex_args.forget();
                self.dirty |= D_VERTEX;
            }
        }
    }

    /// Resets all shadowed title and command-buffer state for a recycled
    /// recorder, preserving allocated buffers (`args`, `colors`, `viewports`,
    /// `scissors`) and clearing only touched vertex slots.
    fn reset_for_reuse(&mut self) {
        self.pipeline = [None; 2];
        self.args.renew();
        self.colors.clear();
        self.depth = None;
        self.viewports.clear();
        self.scissors.clear();
        self.topology = vk::PrimitiveTopology::TRIANGLE_LIST;
        self.blend = [1.0; 4];
        self.stencil_ref = 0;
        self.depth_bounds = (0.0, 1.0);
        self.index = None;
        let mut vm = self.vertex_args.set_mask();
        while vm != 0 {
            let i = vm.trailing_zeros() as usize;
            vm &= vm - 1;
            self.vertex[i] = None;
        }
        self.vertex_args.clear_all();
        self.facts = [lean::Facts::default(); 2];
        self.push_whole = [true; 2];
        self.reemit_all();
    }
}

/// Whether a draw on `t` restarts at the strip cut index: D3D12 cuts strips
/// only (a list ignores the cut value), and restart on a list topology needs
/// primitiveTopologyListRestart (VUID-…-topology-06252; P4, 12-02).
fn restarts(strip_cut: bool, t: vk::PrimitiveTopology) -> bool {
    use vk::PrimitiveTopology as T;
    strip_cut
        && matches!(
            t,
            T::LINE_STRIP
                | T::TRIANGLE_STRIP
                | T::LINE_STRIP_WITH_ADJACENCY
                | T::TRIANGLE_STRIP_WITH_ADJACENCY
        )
}

/// The depth/stencil aspects a format has.
/// Pushes `r` unless it is the range pushed last (runs 1150-1152: a list
/// names the same UAV/target range once per draw, thousands of times at a
/// scene load; `finish` sorts and dedups the rest).
fn push_unless_last(v: &mut Vec<victory_mem::Range>, r: victory_mem::Range) {
    if v.last() != Some(&r) {
        v.push(r);
    }
}

/// Rounds each range out to whole 64 KiB pages, sorts them and merges the
/// overlapping or touching ones (empty ones dropped), so the release does
/// not walk thousands of sub-buffer ranges per list.
fn coalesce_pages(named: &mut Vec<victory_mem::Range>) {
    if named.is_empty() {
        return;
    }
    const P: u64 = victory_mem::PAGE;
    for r in named.iter_mut() {
        if !r.is_empty() {
            r.start &= !(P - 1);
            r.end = r.end.saturating_add(P - 1) & !(P - 1);
        }
    }
    named.sort_unstable();
    let mut w = 0;
    for i in 0..named.len() {
        let r = named[i];
        if r.is_empty() {
            continue;
        }
        if w > 0 && r.start <= named[w - 1].end {
            named[w - 1].end = named[w - 1].end.max(r.end);
        } else {
            named[w] = r;
            w += 1;
        }
    }
    named.truncate(w);
}

fn ds_aspects(f: vk::Format) -> vk::ImageAspectFlags {
    use vk::Format as F;
    match f {
        F::D16_UNORM | F::D32_SFLOAT | F::X8_D24_UNORM_PACK32 => vk::ImageAspectFlags::DEPTH,
        F::D16_UNORM_S8_UINT | F::D24_UNORM_S8_UINT | F::D32_SFLOAT_S8_UINT => {
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
        }
        F::S8_UINT => vk::ImageAspectFlags::STENCIL,
        _ => vk::ImageAspectFlags::empty(),
    }
}

/// A colour clear value for `format` from the title's float colour (an integer
/// format takes the converted value, as D3D12's clear does).
fn clear_color_value(format: vk::Format, c: [f32; 4]) -> vk::ClearColorValue {
    use vk::Format as F;
    match format {
        F::R8_UINT
        | F::R8G8_UINT
        | F::R8G8B8_UINT
        | F::B8G8R8_UINT
        | F::R8G8B8A8_UINT
        | F::B8G8R8A8_UINT
        | F::A8B8G8R8_UINT_PACK32
        | F::A2R10G10B10_UINT_PACK32
        | F::A2B10G10R10_UINT_PACK32
        | F::R16_UINT
        | F::R16G16_UINT
        | F::R16G16B16_UINT
        | F::R16G16B16A16_UINT
        | F::R32_UINT
        | F::R32G32_UINT
        | F::R32G32B32_UINT
        | F::R32G32B32A32_UINT => vk::ClearColorValue {
            uint32: c.map(|x| x as u32),
        },
        F::R8_SINT
        | F::R8G8_SINT
        | F::R8G8B8_SINT
        | F::B8G8R8_SINT
        | F::R8G8B8A8_SINT
        | F::B8G8R8A8_SINT
        | F::A8B8G8R8_SINT_PACK32
        | F::A2R10G10B10_SINT_PACK32
        | F::A2B10G10R10_SINT_PACK32
        | F::R16_SINT
        | F::R16G16_SINT
        | F::R16G16B16_SINT
        | F::R16G16B16A16_SINT
        | F::R32_SINT
        | F::R32G32_SINT
        | F::R32G32B32_SINT
        | F::R32G32B32A32_SINT => vk::ClearColorValue {
            int32: c.map(|x| x as i32),
        },
        _ => vk::ClearColorValue { float32: c },
    }
}

/// The render area and layer count of a pass over `colors` and `depth`
/// (what [`begin_rendering`] begins).
fn pass_geometry(
    colors: &[ColorTarget],
    depth: Option<&DepthTarget>,
    max_fb: (u32, u32),
) -> (vk::Rect2D, u32) {
    let n = colors.len().min(MAX_TARGETS);
    let (mut w, mut h, mut layers) = (u32::MAX, u32::MAX, u32::MAX);
    for c in &colors[..n] {
        w = w.min(c.extent.width);
        h = h.min(c.extent.height);
        layers = layers.min(c.layers);
    }
    if let Some(t) = depth {
        w = w.min(t.extent.width);
        h = h.min(t.extent.height);
        layers = layers.min(t.layers);
    }
    if w == u32::MAX {
        // No attachments at all: the card's largest framebuffer.
        (w, h, layers) = (max_fb.0, max_fb.1, 1);
    }
    let area = vk::Rect2D {
        offset: vk::Offset2D::default(),
        extent: vk::Extent2D {
            width: w,
            height: h,
        },
    };
    (area, layers.max(1))
}

/// Wave 19A: the load ops of a pass: per colour slot a clear value (`CLEAR`)
/// or none (`LOAD`), and the depth/stencil aspects cleared (with their
/// value). [`LoadOps::NONE`]: every attachment `LOAD`.
#[derive(Clone, Copy)]
struct LoadOps {
    colors: [Option<vk::ClearColorValue>; MAX_TARGETS],
    depth: Option<(vk::ImageAspectFlags, vk::ClearDepthStencilValue)>,
}

impl LoadOps {
    const NONE: LoadOps = LoadOps {
        colors: [None; MAX_TARGETS],
        depth: None,
    };
}

/// Per-attachment `LOAD_OP_DONT_CARE` flags when an image was invalidated by
/// `alias_discard_images` and has not been written since.
#[derive(Clone, Copy)]
struct DontCareOps {
    colors: [bool; MAX_TARGETS],
    depth: bool,
    stencil: bool,
}

impl DontCareOps {
    const NONE: DontCareOps = DontCareOps {
        colors: [false; MAX_TARGETS],
        depth: false,
        stencil: false,
    };
}

/// Begins a dynamic render pass over `colors` and `depth` (`LOAD`, or
/// `CLEAR` where `loads` says, or `DONT_CARE` where `dont_care` says; `STORE`,
/// layout `GENERAL`); returns the render area and layer count.
fn begin_rendering(
    d: &ash::Device,
    cb: vk::CommandBuffer,
    colors: &[ColorTarget],
    depth: Option<&DepthTarget>,
    max_fb: (u32, u32),
    loads: &LoadOps,
    dont_care: &DontCareOps,
) -> (vk::Rect2D, u32) {
    let attach = |view: vk::ImageView, clear: Option<vk::ClearValue>, dc: bool| {
        let a = vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::GENERAL)
            .store_op(vk::AttachmentStoreOp::STORE);
        match clear {
            Some(v) => a.load_op(vk::AttachmentLoadOp::CLEAR).clear_value(v),
            None if dc => a.load_op(vk::AttachmentLoadOp::DONT_CARE),
            None => a.load_op(vk::AttachmentLoadOp::LOAD),
        }
    };
    let n = colors.len().min(MAX_TARGETS);
    let mut ca = [vk::RenderingAttachmentInfo::default(); MAX_TARGETS];
    for (((slot, c), v), &dc) in ca
        .iter_mut()
        .zip(&colors[..n])
        .zip(&loads.colors)
        .zip(&dont_care.colors)
    {
        *slot = attach(c.view, v.map(|color| vk::ClearValue { color }), dc);
    }
    let (area, layers) = pass_geometry(colors, depth, max_fb);
    let aspects = depth.map_or(vk::ImageAspectFlags::empty(), |t| ds_aspects(t.format));
    let cleared = |aspect: vk::ImageAspectFlags| {
        loads
            .depth
            .filter(|(a, _)| a.contains(aspect))
            .map(|(_, depth_stencil)| vk::ClearValue { depth_stencil })
    };
    let da = depth.map(|t| {
        attach(
            t.view,
            cleared(vk::ImageAspectFlags::DEPTH),
            dont_care.depth,
        )
    });
    let sa = depth.map(|t| {
        attach(
            t.view,
            cleared(vk::ImageAspectFlags::STENCIL),
            dont_care.stencil,
        )
    });
    let mut info = vk::RenderingInfo::default()
        .render_area(area)
        .layer_count(layers)
        .color_attachments(&ca[..n]);
    if let Some(da) = da.as_ref()
        && aspects.contains(vk::ImageAspectFlags::DEPTH)
    {
        info = info.depth_attachment(da);
    }
    if let Some(sa) = sa.as_ref()
        && aspects.contains(vk::ImageAspectFlags::STENCIL)
    {
        info = info.stencil_attachment(sa);
    }
    // SAFETY: `cb` is recording outside a render pass (the caller's
    // contract); the views are alive until the list has run (the title keeps
    // its targets alive).
    unsafe { d.cmd_begin_rendering(cb, &info) };
    (area, layers)
}

/// Wave 19A: [`FAST_CLEAR_COUNTS`]: whole-target colour clears that became a
/// pass's `CLEAR` load op.
pub const FC_COLOR: usize = 0;
/// Wave 19A: depth/stencil clears that became a pass's `CLEAR` load op.
pub const FC_DEPTH: usize = 1;
/// Wave 19A: deferred clears recorded as clears after all (something else
/// came first).
pub const FC_FLUSHED: usize = 2;
/// Wave 19A: whole-target clears deferred.
pub const FC_DEFERRED: usize = 3;
/// Wave 19A's counts (victory-gpu's `vk w19a (10 s)` line).
pub static FAST_CLEAR_COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Wave 19A: at most this many clears wait at once (more: all recorded).
const MAX_PENDING_CLEARS: usize = 8;

/// Wave 19A: what a deferred clear writes.
#[derive(Clone, Copy)]
enum ClearOf {
    Color(vk::ClearColorValue),
    /// The aspects cleared and their values.
    Depth(vk::ImageAspectFlags, vk::ClearDepthStencilValue),
}

/// Wave 19A: a whole-view clear not yet recorded ([`Recorder::clear_color_as`],
/// [`Recorder::clear_depth_as`]): every texel of `view` (its mip, its
/// `layers` layers from `first_layer`), in the view's format. It becomes the
/// `CLEAR` load op of the next pass that has `view` as an attachment over
/// its whole extent and layers, or is recorded as a clear before anything
/// else is recorded ([`Recorder::flush_clears`]).
#[derive(Clone, Copy)]
struct PendingClear {
    view: vk::ImageView,
    image: vk::Image,
    format: vk::Format,
    extent: vk::Extent2D,
    mip: u32,
    first_layer: u32,
    layers: u32,
    what: ClearOf,
    /// Recorded (when it must be) by a pass on the view alone with
    /// `vkCmdClearAttachments` (the title cleared a bound target: the view's
    /// format applies), else by `vkCmdClear*Image` (the image's format,
    /// which is the view's: [`Recorder::clear_color_as`] checked).
    in_pass: bool,
}

impl PendingClear {
    /// Whether `self` and `o` write some texel in common.
    fn overlaps(&self, o: &PendingClear) -> bool {
        self.image == o.image
            && self.mip == o.mip
            && self.first_layer < o.first_layer + o.layers
            && o.first_layer < self.first_layer + self.layers
    }
}

/// Returns early from a recording method once an earlier call failed (the
/// error comes out of `finish`).
macro_rules! live {
    ($s:expr) => {
        if $s.fail.is_some() {
            return;
        }
    };
}

/// The device a recorder was begun on, for the calls that make memory
/// (`Recorder::indirect`'s rings, the clamp table at `finish`): the recorder
/// holds only `ash::Device`, and `Device` is neither `Clone` nor shared.
#[derive(Clone, Copy)]
struct DevRef(*const crate::device::Device);

// SAFETY: `Device` is `Send + Sync` (device.rs) and only read through this
// pointer.
unsafe impl Send for DevRef {}
// SAFETY: as above.
unsafe impl Sync for DevRef {}

impl DevRef {
    /// The device. The backend owns the `Device` (`Backend::dev`) and every
    /// recorder it hands out is finished or dropped before the backend is
    /// (the arenas must be back at `CmdArenaPool::destroy`), so the pointer
    /// taken at `Recorder::begin` is valid for the recorder's life.
    fn get<'a>(self) -> &'a crate::device::Device {
        // SAFETY: see above; a recorder never outlives its device.
        unsafe { &*self.0 }
    }
}

/// One title list being recorded.
///
/// **The push block** (spec, 12-02): user data and root views are kept per
/// (`Bind`, `Stage`) as the title sets them, in any order against
/// `set_pipeline` (D3D12 root arguments outlive a PSO change). At each
/// draw/dispatch whose block changed, the recorder lays them out by the
/// bound pipeline's [`crate::shader::pipeline::StagePush`] and pushes the
/// **whole** block (`Pipeline::push_bytes`, `ShaderStageFlags::ALL`), zeros
/// everywhere else (so every static base word is 0).
///
/// **Heaps** are bound with `heaps` after every pipeline-layout change and
/// at the start of every segment.
///
/// **Render passes** begin lazily at the first draw after `set_targets`
/// (`CLEAR` never: `LOAD`, store `STORE`), and end at anything that can't
/// be inside one (copies, dispatches, value writes, barriers, clears of
/// other images, the segment's end). They are begun again with `LOAD`.
///
/// **Emission is lazy.** A new segment marks every shadowed state dirty and
/// each state is emitted just before the first draw or dispatch that needs
/// it, so a segment with no draws costs nothing and no state is emitted twice.
pub struct Recorder {
    pub tracker: Tracker,
    dev: ash::Device,
    dbuf: ash::ext::descriptor_buffer::Device,
    pool: Arc<CmdArenaPool>,
    writer: Arc<ValueWriter>,
    heaps: crate::desc::HeapAddrs,
    /// `None` only after `finish` took it.
    arena: Option<CmdArena>,
    cb: vk::CommandBuffer,
    segments: Vec<Segment>,
    wait: Option<ValueWait>,
    writes: Vec<ValueWrite>,
    clamps: Vec<ClampEntry>,
    /// The device, for clamp rings and the clamp table.
    dev_ref: DevRef,
    /// Breadcrumbs (`Device::crumbs`): this recording's sequence number and
    /// its draws and dispatches so far.
    crumbs: Option<ash::nv::device_diagnostic_checkpoints::Device>,
    seq: u32,
    calls: u32,
    /// What the next draws and dispatches are named by in the breadcrumbs'
    /// tags (`sync::tag_crumb`; [`Self::tag_calls`]).
    call_tag: u64,
    /// The frontend's context id for the next draws and dispatches (r1t;
    /// `sync::tag_crumb_call`, [`Self::set_call_ctx`]); 0: none.
    call_ctx: u64,
    /// The list has recorded something that may write memory (or orders it
    /// after other work) before now: an indirect call's clamp can't be hoisted.
    may_write: bool,
    /// Objective 1 (`sync::console_flush_on`): shader writes outstanding
    /// since the last barrier that covered them (`sync::DIRTY_COMPUTE`: a
    /// compute dispatch; `sync::DIRTY_GFX_UAV`: a draw whose pipeline writes
    /// storage). A title barrier whose source covers them flushes them
    /// ([`Tracker::dependency_dirty`]); [`Self::queue_barrier`] and the alias
    /// discard clear what they cover.
    shader_dirty: u8,
    /// The 64 KiB pages of the declared GPU writes so far (`note_gpu_write`):
    /// with `VICTORY_VK_HOIST_RANGES` (default on) a dispatch no longer sets
    /// `may_write`; an indirect call stays hoisted unless its args or count
    /// pages may be among these.
    written: WrittenPages,
    /// Wave 37 ([`part_clamps_on`]): the command buffers closed so far
    /// (parts, in order: a part's id is its index), each with the index of
    /// its segment; `cb` is part `parts.len()`. A part ends at a segment's
    /// end or where [`Self::ensure_pass`] begins a new one.
    parts: Vec<(usize, vk::CommandBuffer)>,
    /// Something recorded in `cb` (outside the open pass) may write buffer
    /// memory: a dispatch, a buffer copy, a value write, a timestamp, the
    /// frontend's own commands, or a draw that writes storage in a pass
    /// that has ended. An indirect call's clamp can then not run before the
    /// part ([`indirect::ClampAt::Part`]).
    part_dirty: bool,
    /// A draw in the open pass writes storage: `part_dirty` once it ends.
    /// It does not hold back the pass's own indirect calls: a write in a pass
    /// that feeds an indirect call in the same pass needs a title barrier
    /// between them, which ends the pass.
    pass_dirty: bool,
    gpu_writes: Vec<victory_mem::Range>,
    /// The last of them that [`Self::note_gpu_write`] declared.
    writes_seen: named::Written,
    named: Vec<victory_mem::Range>,
    named_pages: named::NamedPages,
    named_weak: Vec<victory_mem::Range>,
    /// None of the switches that look at every name, write and call is on
    /// ([`lean::quiet`], asked once a recording).
    quiet: bool,
    /// Strong names whose length is our guess (`strong::UNKNOWN_SRV`).
    named_unknown: Vec<victory_mem::Range>,
    staged: Vec<Ticket>,
    counters: ListCounters,
    /// The set-2 record in use per bind point (D3).
    rv: [RvRec; 2],
    /// Per bind point: `rv` was brought up to date with the bound pipeline's
    /// bounded root views, and since then no root view's (address, range) and
    /// not the pipeline has changed (`root_views_ready` then checks only that
    /// the record is still in the bound ring; WPR 1736 / uProf 1737: the scan
    /// of every bounded view on every draw was a top hotspot of the render
    /// workers). Cleared by `set_root_view*` and `set_pipeline`.
    rv_clean: [bool; 2],
    /// The card's `maxStorageBufferRange`: a bounded view's range is cut to it.
    rv_limit: u64,
    st: Shadow,
    max_fb: (u32, u32),
    /// The card has `occlusionQueryPrecise`.
    precise_ok: bool,
    /// A render pass is open on `cb`, over `pass_area` and `pass_layers`.
    pass_open: bool,
    pass_area: vk::Rect2D,
    pass_layers: u32,
    open_queries: u32,
    /// Deferred memory barrier coalesced across back-to-back `barrier()` /
    /// `full_barrier()` / post-op barriers and flushed once before the next
    /// GPU command outside a render pass.
    pending_barrier: Option<(
        vk::PipelineStageFlags2,
        vk::AccessFlags2,
        vk::PipelineStageFlags2,
        vk::AccessFlags2,
    )>,
    /// `SRC_*` bits of the barriers merged into `pending_barrier`.
    pending_src: u8,
    /// What `cb` may have run since its last covering barrier (T2.6(1)).
    stages: StageTrack,
    /// W4 probe: work classes since the last emitted barrier (counters).
    w4: IdleProbe,
    /// Last barrier emitted in the current command buffer along with the
    /// `work_mark()` immediately after it, for deduplicating consecutive
    /// empty barriers when `value_barrier_opt_on()` is true.
    last_emitted_barrier: Option<(Dep, (usize, u32))>,
    /// The trip buffer this recording uses now ([`Self::trip_buffer`]) and
    /// its bytes; whether a copy has used it since it was handed out.
    trip: Option<(vk::Buffer, u64)>,
    trip_used: bool,
    /// Draws and in-pass clears since the open pass began (`PASS_COUNTERS`).
    pass_work: u32,
    /// Commands recorded since `cb` began (`PASS_COUNTERS`: empty segments).
    seg_work: u32,
    /// The visibility this command buffer owes indirect-argument reads, and
    /// whether the next command makes one ([`indirect_vis`]).
    owed: indirect_vis::Owed,
    read_next: bool,
    /// The graphics pipeline set when the open pass began
    /// ([`indirect_vis::Hints`]).
    pass_first: u64,
    read_feats: indirect_vis::Feats,
    /// T2.6b: value writes queued by [`Self::write_value_buf`] under
    /// [`value_defer_on`], in title order, not yet recorded on `cb`.
    deferred_values: Vec<(vk::Buffer, u64, ValueWrite)>,
    /// Wave 12B (`VICTORY_VK_RECORD_OPT`, the frontend's switch, set per
    /// recording by [`Self::set_record_opt`]; [`record_opt_default`] until
    /// then): a pipeline-layout change with the descriptor buffers already
    /// bound on this command buffer sets the heap offsets only
    /// ([`Self::bind_heaps`]).
    record_opt: bool,
    /// Wave 12B: [`HEAP_BIND_COUNTERS`] of this recording, added at drop.
    heap_binds: [u32; 2],
    /// Wave 28A (`VICTORY_VK_W28A_REC_OPT`, the frontend's switch, set per
    /// recording by [`Self::set_w28a`]; [`w28a_default`] until then): the
    /// set-2 records of [`Self::root_views_ready`] are written in one pass
    /// with the verified packing (no `vkGetDescriptorEXT`), only their
    /// written bindings' span is copied into the ring, and their counts are
    /// added once a recording. Off: as at `bd5960526`.
    w28a: bool,
    /// Wave 28A: root-view descriptors are packed directly
    /// (`RootViewLayout::fast` verified, [`w28a`] on, and no sampled check
    /// has found a difference: [`RV_FAST_BROKEN`]).
    rv_fast: bool,
    /// Wave 28A: this recording's [`W28A_COUNTS`], added at drop.
    w28a_counts: [u64; W28A_N],
    /// Wave 30 (`VICTORY_VK_W30_BDA_ROOTS` on and a sink made): pipelines
    /// may have room-checked root views (`StagePush::rooms`), whose room
    /// words and sink [`Self::push_block`] writes; a pipeline without
    /// bounded views takes no set-2 record, and while the arena has no set-2
    /// ring and the pipeline needs none, only the two heaps are bound
    /// ([`Self::bind_heaps`]). Off: exactly as before.
    w30: bool,
    /// Wave 30: this recording's [`W30_COUNTS`], added at drop.
    w30_counts: [u64; W30_N],
    /// Wave 35: this recording's [`w35::COUNTS`], added at drop.
    w35_counts: [u64; w35::N],
    /// `VICTORY_VK_REC_LEAN` ([`lean`]).
    lean: bool,
    /// This recording's drain, pass and sync counters, added at drop.
    counts: lean::Counts,
    /// The first failure; later calls do nothing and `finish` returns it.
    fail: Option<Error>,
    /// Wave 17B: a list of the title's compute queue ([`Recorder::begin_on`]
    /// with `Compute`).
    compute_list: bool,
    /// Pending DGC draw batch accumulated while `!self.pass_open`.
    dgc_batch: dgc_rec::DgcBatch,
    /// Pending DGC same-PSO compute dispatch batch accumulated without intervening barriers.
    dgc_compute: dgc_rec::DgcComputeBatch,
    /// Wave 17B: `cb` is of the compute-only family (`async_compute`):
    /// graphics-only commands fail the list ([`Recorder::gfx_refused`]).
    compute_only: bool,
    /// GPU Wave 1B (`VICTORY_VK_RT_ASYNC`): compute queue family index and
    /// whether it is distinct from the graphics family.
    compute_family: u32,
    compute_apart: bool,
    /// Pending async-compute RT batch `(pre_cb, rt_cb)` waiting for a lazy
    /// join before the next ray-query/UAV consumer or segment end.
    rt_async_pending: Option<(vk::CommandBuffer, vk::CommandBuffer)>,
    /// `work_mark()` immediately after opening the post-RT graphics CB, to
    /// tell whether any overlapping raster work was recorded in it.
    rt_async_post_mark: (usize, u32),
    /// Completed async-compute RT edges for the current segment.
    rt_async_edges: Vec<RtAsyncEdge>,
    /// True when the current segment bound a `uses_ray_query` pipeline or
    /// called a poisoned `external()`.
    reads_rt: bool,
    /// Images invalidated by `alias_discard_images` and not yet written,
    /// cleared, or rendered to (for `VK_ATTACHMENT_LOAD_OP_DONT_CARE`).
    /// Third tuple element is `may_uav_write`: `false` for depth/stencil and
    /// non-`STORAGE` color images so compute dispatches do not clear them.
    discarded_images: Vec<(vk::Image, vk::ImageAspectFlags, bool)>,
    /// True if a `BeforeIndirect` barrier was deferred while `pass_open`.
    deferred_indirect_barrier: bool,
    /// Wave 19A: whole-target clears not yet recorded, in title order (no
    /// two overlap); only while no pass is open ([`PendingClear`]).
    pending_clears: Vec<PendingClear>,
    /// Objective 1 (`sync::clear_fence_on`, read at the list's begin): a
    /// clear recorded outside the title's pass queues a barrier for what
    /// follows ([`Self::fence_clears`]).
    clear_fence: bool,
    /// Cached `hoist_ranges_on()` and `hoist_mesh_on()` for the hot draw/dispatch paths.
    hoist_ranges: bool,
    hoist_mesh: bool,
    /// Tests: what the recorder recorded, in order ([`FenceEv`]).
    #[cfg(test)]
    fence_log: Vec<FenceEv>,
    /// The memory barriers as recorded (the log has them as asked for:
    /// [`Self::exact`]).
    #[cfg(test)]
    exact_log: Vec<Dep>,
}

/// Tests: one recorder event, for the order of clears, barriers, passes
/// and dispatches (`Recorder::fence_log`).
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FenceEv {
    /// A clear outside the title's pass (an image clear or a pass of its own).
    Clear,
    /// A memory barrier as recorded: (source stages, source accesses,
    /// destination stages, destination accesses).
    Barrier(
        vk::PipelineStageFlags2,
        vk::AccessFlags2,
        vk::PipelineStageFlags2,
        vk::AccessFlags2,
    ),
    /// A pass over the shadowed targets began.
    Pass,
    /// A dispatch's state was emitted (it is recorded next).
    Dispatch,
}

/// Wave 12B: `VICTORY_VK_RECORD_OPT` as read from the environment (on
/// unless `0`), for recorders whose frontend does not set it
/// ([`Recorder::set_record_opt`]). `VICTORY_VK_RECORD_OPT_REBIND=0` keeps
/// the layout-change rebinds of [`Recorder::bind_heaps`] whatever the switch
/// (an escape hatch for the texture-header flush, `desc::tic_flush`).
pub fn record_opt_default() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_RECORD_OPT").as_deref() != Ok("0"))
}

fn record_opt_rebind_ok() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_RECORD_OPT_REBIND").as_deref() != Ok("0"))
}

/// Wave 28A: `VICTORY_VK_W28A_REC_OPT` as read from the environment (on
/// unless `0`), for recorders whose frontend does not set it
/// ([`Recorder::set_w28a`]; the frontend's is lap-flippable).
pub fn w28a_default() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_W28A_REC_OPT").as_deref() != Ok("0"))
}

/// Wave 28A: a sampled check found a directly packed root-view descriptor
/// that differs from the driver's: every recording asks the driver again
/// (never set back).
pub static RV_FAST_BROKEN: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Wave 28A: whether root views may be packed directly with `layout`.
fn rv_fast_ok(layout: &crate::desc::RootViewLayout) -> bool {
    layout.fast.is_some() && !RV_FAST_BROKEN.load(Ordering::Relaxed)
}

/// Wave 28A: one directly packed root-view descriptor in this many (per
/// recording thread, the first one included) is checked against
/// `vkGetDescriptorEXT`.
const W28A_CHECK_EVERY: u32 = 4096;

/// Wave 28A: whether this thread's next directly packed root view is
/// checked ([`W28A_CHECK_EVERY`]).
#[inline]
fn w28a_check_due() -> bool {
    std::thread_local! {
        static N: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }
    N.with(|n| {
        let v = n.get();
        n.set(if v + 1 >= W28A_CHECK_EVERY { 0 } else { v + 1 });
        v == 0
    })
}

/// Wave 28A counters ([`take_w28a_counts`], the `vk w28a rec (10 s)` line):
/// root-view descriptors packed directly / through the driver, set-2
/// records made, record bytes copied into the ring / reserved there (what
/// the copy was before), sampled checks / differences found.
pub const W28A_FAST_RV: usize = 0;
pub const W28A_DRIVER_RV: usize = 1;
pub const W28A_RV_SETS: usize = 2;
pub const W28A_RV_COPIED: usize = 3;
pub const W28A_RV_RESERVED: usize = 4;
pub const W28A_CHECKS: usize = 5;
pub const W28A_CHECK_BAD: usize = 6;
pub const W28A_N: usize = 7;
pub const W28A_NAMES: [&str; W28A_N] = [
    "fast_rv_writes",
    "driver_rv_writes",
    "rv_sets",
    "rv_bytes_copied",
    "rv_bytes_reserved",
    "rv_checks",
    "rv_check_bad",
];
pub static W28A_COUNTS: [AtomicU64; W28A_N] = [const { AtomicU64::new(0) }; W28A_N];

/// Wave 28A: the counters since the last call.
pub fn take_w28a_counts() -> [u64; W28A_N] {
    std::array::from_fn(|i| W28A_COUNTS[i].swap(0, Ordering::Relaxed))
}

/// Wave 30 counters ([`take_w30_counts`], the `vk w30 rec (10 s)` line):
/// draws and dispatches whose pipeline has room-checked root views; draws
/// and dispatches whose pipeline needed no set-2 record (the
/// `root_views_ready` early outs, set-2 ring untouched); set-2 records made
/// and bindings written (as `ListCounters`); the Vulkan commands the
/// recorder's draw and dispatch paths issued (state, binds, pushes and the
/// call itself); draws (mesh dispatches included) and dispatches.
pub const W30_BDA_CALLS: usize = 0;
pub const W30_RV_SKIPPED: usize = 1;
pub const W30_RV_SETS: usize = 2;
pub const W30_RV_WRITES: usize = 3;
pub const W30_VK_CMDS: usize = 4;
pub const W30_DRAWS: usize = 5;
pub const W30_DISPATCHES: usize = 6;
pub const W30_N: usize = 7;
pub const W30_NAMES: [&str; W30_N] = [
    "bda_roots",
    "rv_skipped_nonrobust",
    "rv_sets",
    "rv_writes",
    "vk_cmds",
    "draws",
    "dispatches",
];
pub static W30_COUNTS: [AtomicU64; W30_N] = [const { AtomicU64::new(0) }; W30_N];

/// Wave 30: the counters since the last call.
pub fn take_w30_counts() -> [u64; W30_N] {
    std::array::from_fn(|i| W30_COUNTS[i].swap(0, Ordering::Relaxed))
}

/// Wave 12B: heap binds that set offsets only (the buffers were bound on the
/// command buffer already), and those that bound the buffers (with the
/// texture-header flush). A 10 s log line's counts.
pub static HEAP_BIND_COUNTERS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

impl Recorder {
    /// Adds this recording's batched counters to the shared atomics and zeroes
    /// them (called both on drop and when recycling a finished recorder).
    pub(super) fn flush_counters(&mut self) {
        for (c, n) in HEAP_BIND_COUNTERS.iter().zip(self.heap_binds) {
            if n != 0 {
                c.fetch_add(u64::from(n), Ordering::Relaxed);
            }
        }
        self.heap_binds = [0; 2];
        // Wave 28A: one add a recording (they were one shared add a set-2
        // record, from every recording thread).
        for (c, &n) in W28A_COUNTS.iter().zip(&self.w28a_counts) {
            if n != 0 {
                c.fetch_add(n, Ordering::Relaxed);
            }
        }
        let reserved = self.w28a_counts[W28A_RV_RESERVED];
        if reserved != 0 {
            rv_ring::RECORD_BYTES.fetch_add(reserved, Ordering::Relaxed);
        }
        self.w28a_counts = [0; W28A_N];
        // Wave 30: one add a recording.
        for (c, &n) in W30_COUNTS.iter().zip(&self.w30_counts) {
            if n != 0 {
                c.fetch_add(n, Ordering::Relaxed);
            }
        }
        self.w30_counts = [0; W30_N];
        // Wave 35: one add a recording.
        for (c, &n) in w35::COUNTS.iter().zip(&self.w35_counts) {
            if n != 0 {
                c.fetch_add(n, Ordering::Relaxed);
            }
        }
        self.w35_counts = [0; w35::N];
        self.counts.add();
        self.counts = lean::Counts::new();
    }

    /// Whether all per-call diagnostic hooks (`named_sites`, `cb_verify`,
    /// `watch_write`, `card_time`, `chain_trace`) are off for this recording.
    #[inline]
    pub fn is_quiet(&self) -> bool {
        self.quiet
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        self.flush_counters();
        {
            use std::mem::take;
            rooms::give_back(rooms::Rooms {
                args: take(&mut self.st.args),
                named: take(&mut self.named_pages),
                shadows: self.rv.each_mut().map(|r| take(&mut r.shadow)),
                colors: take(&mut self.st.colors),
                viewports: take(&mut self.st.viewports),
                scissors: take(&mut self.st.scissors),
            });
        }
        // A list abandoned without `finish`: its arena is free again (its
        // buffers were never submitted; the pool's reset thread resets it).
        if let Some(mut a) = self.arena.take() {
            a.recorded = self.calls;
            self.pool.give_back(a);
        }
    }
}

/// Whether title lists' command buffers are begun `SIMULTANEOUS_USE`
/// (`VICTORY_VK_SIMULTANEOUS_USE=1`; off by default since 12-10).
///
/// D3D12 executes a closed list again until it is reset, even while an
/// earlier execution is in flight (rung 0, run 1113: the title re-executes
/// one list every frame). Before 12-10 every command buffer was begun
/// `SIMULTANEOUS_USE` for that, which NVIDIA's driver pays for at every
/// `vkQueueSubmit2` (vk-submit-gpu-bubble). Off, they are begun with no
/// flag (re-submittable once an execution completes) and the submitter
/// waits on the host for an execution still pending before it hands the
/// same command buffer again (`submit::Shared::release`, `sim_wait`).
pub fn simultaneous_use() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_SIMULTANEOUS_USE").is_ok_and(|v| v != "0"))
}

/// Begins `cb`, re-submittable (not one-time): a list's command buffers are
/// submitted any number of times (`submit::Executable`); at once only with
/// [`simultaneous_use`].
fn begin_cb(d: &ash::Device, cb: vk::CommandBuffer) -> Result<()> {
    let flags = if simultaneous_use() {
        vk::CommandBufferUsageFlags::SIMULTANEOUS_USE
    } else {
        vk::CommandBufferUsageFlags::empty()
    };
    let info = vk::CommandBufferBeginInfo::default().flags(flags);
    // SAFETY: `cb` is a fresh or reset buffer of a pool this thread owns.
    unsafe { d.begin_command_buffer(cb, &info) }.map_err(|r| Error::vk("vkBeginCommandBuffer", r))
}

impl Recorder {
    /// A recording for the graphics queue (or one of the graphics family):
    /// [`Recorder::begin_on`] with `Graphics`.
    pub fn begin(
        dev: &crate::device::Device,
        arenas: &std::sync::Arc<CmdArenaPool>,
        writer: &std::sync::Arc<ValueWriter>,
        heaps: crate::desc::HeapAddrs,
    ) -> Result<Box<Recorder>> {
        Self::begin_on(
            dev,
            arenas,
            writer,
            heaps,
            crate::submit::QueueKind::Graphics,
        )
    }

    /// A recording to be executed on the title's `queue`: its command
    /// buffers come from that queue's family (Wave 17B: the compute-only
    /// family for `Compute` under `async_compute`,
    /// [`CmdArenaPool::for_queue`]). Executing it on a queue of another
    /// family is refused at submit.
    pub fn begin_on(
        dev: &crate::device::Device,
        arenas: &std::sync::Arc<CmdArenaPool>,
        writer: &std::sync::Arc<ValueWriter>,
        heaps: crate::desc::HeapAddrs,
        queue: crate::submit::QueueKind,
    ) -> Result<Box<Recorder>> {
        let Some(dbuf) = dev.dbuf.clone() else {
            return Err(Error::Unsupported("VK_EXT_descriptor_buffer"));
        };
        let arenas = &arenas.for_queue(dev, queue);
        let mut arena = arenas.checkout(dev)?;
        let compute_only = arena.family != dev.family;
        // A reused arena's first command buffer was begun at its reset (the
        // pool's reset thread, `CmdArenaPool::give_back`).
        let started = match arena.begun.take() {
            Some(cb) => Ok(cb),
            None => arena
                .next_cb(&dev.device)
                .and_then(|cb| begin_cb(&dev.device, cb).map(|()| cb)),
        };
        let cb = match started {
            Ok(cb) => cb,
            Err(e) => {
                arenas.give_back(arena);
                return Err(e);
            }
        };
        let limits = &dev.props.limits;
        let mut rooms = rooms::take();
        static SEQ: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);
        // Boxed (WPR 1684: the ~14 KB recorder was memcpy'd at each list's
        // begin, close and discard); it stays at this address until dropped.
        let mut r = Box::new(Recorder {
            crumbs: dev.crumbs.clone(),
            seq: SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            calls: 0,
            call_tag: 0,
            call_ctx: 0,
            tracker: Tracker::new(),
            dev: dev.device.clone(),
            dbuf,
            pool: arenas.clone(),
            writer: writer.clone(),
            heaps,
            arena: Some(arena),
            cb,
            segments: Vec::new(),
            wait: None,
            writes: Vec::new(),
            clamps: Vec::new(),
            dev_ref: DevRef(std::ptr::from_ref(dev)),
            may_write: false,
            // The lists before may have left shader writes (no flush at
            // `ExecuteCommandLists` boundaries on the console).
            shader_dirty: crate::sync::LIST_START_DIRTY,
            written: WrittenPages::new(),
            parts: Vec::new(),
            part_dirty: false,
            pass_dirty: false,
            gpu_writes: Vec::new(),
            writes_seen: named::Written::new(),
            named: Vec::new(),
            named_pages: std::mem::take(&mut rooms.named),
            named_weak: Vec::new(),
            named_unknown: Vec::new(),
            staged: Vec::new(),
            counters: ListCounters::default(),
            rv: std::mem::take(&mut rooms.shadows).map(RvRec::new),
            rv_clean: [false; 2],
            rv_limit: u64::from(limits.max_storage_buffer_range),
            st: Shadow::new(&mut rooms),
            max_fb: (limits.max_framebuffer_width, limits.max_framebuffer_height),
            precise_ok: dev.feats.core.features.occlusion_query_precise == vk::TRUE,
            pass_open: false,
            pass_area: vk::Rect2D::default(),
            pass_layers: 1,
            open_queries: 0,
            pending_barrier: None,
            pending_src: 0,
            stages: if compute_only {
                StageTrack {
                    unknown: true,
                    gfx: false,
                    g_writes: vk::AccessFlags2::NONE,
                    cover_ds: vk::PipelineStageFlags2::NONE,
                }
            } else {
                StageTrack::START
            },
            owed: indirect_vis::Owed::start(),
            read_next: false,
            pass_first: 0,
            read_feats: dev.read_feats,
            w4: IdleProbe::default(),
            last_emitted_barrier: None,
            trip: None,
            trip_used: false,
            pass_work: 0,
            seg_work: 0,
            deferred_values: Vec::new(),
            quiet: lean::quiet(),
            record_opt: record_opt_default(),
            heap_binds: [0; 2],
            dgc_batch: dgc_rec::DgcBatch::new(),
            dgc_compute: dgc_rec::DgcComputeBatch::new(),
            w28a: w28a_default(),
            rv_fast: w28a_default() && rv_fast_ok(&heaps.root_views),
            w28a_counts: [0; W28A_N],
            w30: crate::shader::layout::w30_bda_roots() != 0 && heaps.root_views.sink != 0,
            w30_counts: [0; W30_N],
            w35_counts: [0; w35::N],
            lean: lean::on(),
            counts: lean::Counts::new(),
            fail: None,
            compute_list: queue == crate::submit::QueueKind::Compute,
            compute_only,
            compute_family: dev.queues.compute_family,
            compute_apart: dev.queues.compute_apart(),
            rt_async_pending: None,
            rt_async_post_mark: (0, 0),
            rt_async_edges: Vec::new(),
            reads_rt: false,
            discarded_images: Vec::new(),
            deferred_indirect_barrier: false,
            pending_clears: Vec::new(),
            clear_fence: crate::sync::clear_fence_on(),
            hoist_ranges: hoist_ranges_on(),
            hoist_mesh: hoist_mesh_on(),
            #[cfg(test)]
            fence_log: Vec::new(),
            #[cfg(test)]
            exact_log: Vec::new(),
        });
        r.card_mark(card_time::OWN);
        Ok(r)
    }

    /// Wave 17B: the family of this recording's command buffers.
    pub fn family(&self) -> Option<u32> {
        self.arena.as_ref().map(|a| a.family)
    }

    /// Wave 17B: a graphics-only command (`what`) on a list of the title's
    /// compute queue. On a command buffer of the compute-only family
    /// (`async_compute`) it is invalid: the list fails (said once per kind
    /// of command) and the caller records nothing. On a graphics-family one
    /// it is only counted (what `async_compute` would refuse). False: go on.
    fn gfx_refused(&mut self, what: &'static str) -> bool {
        if !self.compute_list || self.fail.is_some() {
            return false;
        }
        ASYNC_COUNTERS[0].fetch_add(1, Ordering::Relaxed);
        static SAID: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
        let first = {
            let mut s = lock(&SAID);
            let f = !s.contains(&what);
            if f {
                s.push(what);
            }
            f
        };
        if first {
            tracing::warn!(
                what,
                refused = self.compute_only,
                "vk: a graphics-only command on a title compute list (Wave 17B; said once per kind)"
            );
        }
        if !self.compute_only {
            return false;
        }
        self.failed(Error::Other(format!(
            "{what} on a compute-family list (VICTORY_VK_QUEUE_MODE=async_compute)"
        )));
        true
    }

    /// [`Self::gfx_refused`] for copy regions naming a depth or stencil
    /// aspect (a queue without `GRAPHICS` copies colour only).
    fn gfx_aspect_refused(&mut self, what: &'static str, aspects: vk::ImageAspectFlags) -> bool {
        aspects.intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
            && self.gfx_refused(what)
    }

    /// The frontend: the list names title range `r` (see the module notes).
    pub fn note_named(&mut self, r: victory_mem::Range) {
        crate::trace_hook::named(r.start, r.end.saturating_sub(r.start));
        self.named_pages.push(&mut self.named, r);
    }

    /// [`note_named`](Self::note_named), counting the pages per naming site
    /// (`VICTORY_VK_NAMED_SITES=1`).
    pub fn note_named_as(&mut self, r: victory_mem::Range, site: &'static str) {
        if self.quiet {
            // (The names of 1 to 16 MiB are looked at, below.)
            let small = r.end.saturating_sub(r.start) <= 1 << 20;
            if small && site != crate::mem::sparse::strong::UNKNOWN_SRV {
                return self.note_named(r);
            }
        }
        if crate::vram::named_sites_on() {
            crate::vram::note_named_site(r.start, r.end.saturating_sub(r.start), site);
        }
        use crate::mem::sparse::strong;
        if site == strong::UNKNOWN_SRV && strong::unknown_exact().is_some() {
            // Named as strongly as any other (`finish`), but not to be waited
            // for beyond its start by a page's remap.
            crate::trace_hook::named(r.start, r.end.saturating_sub(r.start));
            push_unless_last(&mut self.named_unknown, r);
            return;
        }
        strong::kinds::note(r, site);
        self.note_named(r);
    }

    /// The frontend: the list may read title range `r`, but the pages of it
    /// that live texture sources cover whole are not worth backing for it
    /// (`Engine::name_weak`; counted per site as `note_named_as`).
    pub fn note_named_weak_as(&mut self, r: victory_mem::Range, site: &'static str) {
        if crate::vram::named_sites_on() {
            crate::vram::note_named_site(r.start, r.end.saturating_sub(r.start), site);
        }
        crate::trace_hook::named(r.start, r.end.saturating_sub(r.start));
        push_unless_last(&mut self.named_weak, r);
    }

    /// The frontend: the list may write title range `r` (also named).
    pub fn note_gpu_write(&mut self, r: victory_mem::Range) {
        if self.writes_seen.again(r) {
            return;
        }
        self.written.add(r);
        push_unless_last(&mut self.gpu_writes, r);
    }

    /// The frontend: something recorded may write memory it could not name
    /// (a dispatch whose UAVs were not all resolved and claimed): later
    /// indirect clamps stay inline.
    pub fn note_unknown_writer(&mut self) {
        self.may_write = true;
    }

    /// The frontend records a buffer write of its own on [`Self::cb`] (a
    /// query resolve, outside a pass): later indirect calls of this part
    /// can't have their clamps batched before it (Wave 37).
    pub fn note_cb_write(&mut self) {
        self.part_dirty = true;
    }

    /// Whether no declared GPU write so far may touch `r` (title range): an
    /// indirect call reading `r` can have its clamp hoisted (false negatives
    /// only cost an inline clamp).
    pub fn title_range_clear(&self, r: victory_mem::Range) -> bool {
        !self.written.may_hit(r)
    }

    /// [`note_gpu_write`](Self::note_gpu_write), remembering which kind of
    /// write named `r` for the copy-back check (`VICTORY_VK_CB_VERIFY=1`).
    pub fn note_gpu_write_as(&mut self, r: victory_mem::Range, site: &'static str) {
        if !self.quiet {
            if crate::mem::copyback::verify_on() {
                crate::mem::copyback::note_write_site(r, site);
            }
            watch_write(r, site);
        }
        crate::mem::sparse::strong::kinds::note(r, site);
        self.note_gpu_write(r);
    }

    /// W40-2: [`note_gpu_write_as`](Self::note_gpu_write_as), and with the
    /// copy-back check on (`VICTORY_VK_CB_VERIFY=1`) the claiming shader's
    /// hash and whether it can store to buffer memory, for the check's
    /// `vk copy_back claim sources` line. Callers use it only with the
    /// check on.
    pub fn note_gpu_write_by(
        &mut self,
        r: victory_mem::Range,
        site: &'static str,
        shader: &str,
        stores: bool,
    ) {
        if crate::mem::copyback::verify_on() {
            crate::mem::copyback::note_write_shader(r, shader, stores);
        }
        self.note_gpu_write_as(r, site);
    }

    /// Keeps staging space alive until this list's epoch passes.
    pub fn hold(&mut self, t: Ticket) {
        self.staged.push(t);
    }

    /// The command buffer being recorded (for helpers that record directly:
    /// `tex`, `query`); the recorder's shadowed state is unchanged by them
    /// only if they restore what they bind. A helper that can't run inside a
    /// render pass (a query reset or resolve, a copy) is called where no pass
    /// is open: before the first draw, or right after a copy, barrier, clear
    /// of other images, value write or `wait_value`.
    pub fn cb(&self) -> vk::CommandBuffer {
        self.cb
    }

    /// Ends the open render pass, if any, counted under `why`.
    fn end_pass(&mut self, why: PassEnd) {
        self.flush_dgc();
        if self.pass_open {
            debug_assert_eq!(
                self.open_queries, 0,
                "a render pass break with a query open (vk-lead follow-up)"
            );
            // SAFETY: a pass we began on `cb` is open.
            unsafe { self.dev.cmd_end_rendering(self.cb) };
            chain_trace::note(|| format!("pass end ({why:?}) work={}", self.pass_work));
            self.pass_open = false;
            self.deferred_indirect_barrier = false;
            // Wave 37: the pass's storage writes come before what follows.
            self.part_dirty |= std::mem::take(&mut self.pass_dirty);
            self.counts.drain[0] += 1;
            self.counts.pass[why as usize] += 1;
            if self.pass_work == 0 {
                self.counts.pass[PC_EMPTY_PASSES] += 1;
            }
        }
    }

    /// Merges a pipeline memory barrier into `self.pending_barrier` so
    /// back-to-back barriers coalesce into one `vkCmdPipelineBarrier2`.
    #[inline]
    fn queue_barrier(
        &mut self,
        ss: vk::PipelineStageFlags2,
        sa: vk::AccessFlags2,
        ds: vk::PipelineStageFlags2,
        da: vk::AccessFlags2,
    ) {
        // Wave 19A: a deferred clear comes before this barrier in title
        // order (the barrier may order its writes for what follows).
        self.flush_dgc();
        self.flush_clears();
        // Objective 1: the shader writes this barrier makes available (it
        // is emitted before the next draw or dispatch).
        self.shader_dirty &= !crate::sync::shader_writes_covered(ss, sa);
        self.merge_pending((ss, sa, ds, da));
    }

    /// Merges `dep` into `pending_barrier` ([`merge_dep`]), counted when it
    /// coalesces with one already there.
    #[inline]
    fn merge_pending(&mut self, dep: Dep) {
        if self.pending_barrier.is_some() {
            self.counts.drain[DC_COALESCED] += 1;
        }
        self.pending_barrier = Some(merge_dep(self.pending_barrier, dep));
    }

    /// Records the deferred value writes ([`Self::flush_values`]), then
    /// emits any coalesced `pending_barrier`. Every op but a draw or a direct
    /// dispatch (T2.6b: those are what value writes may be deferred past;
    /// they use [`Self::emit_barrier`]) calls this before recording.
    #[inline]
    fn flush_barrier(&mut self) {
        self.flush_values(FlushWhy::Op);
        self.emit_barrier();
    }

    /// [`Self::flush_barrier`] before an op that touches images only (an
    /// image copy, resolve, fill or clear): under [`barrier_narrow_on`] the
    /// queued value writes (buffer memory) stay queued (T2.6c).
    #[inline]
    fn flush_barrier_images(&mut self) {
        if barrier_narrow_on() {
            if !self.deferred_values.is_empty() {
                self.counts.drain[DC_VALUE_KEPT] += 1;
            }
            self.emit_barrier();
        } else {
            self.flush_barrier();
        }
    }

    /// Emits any coalesced `pending_barrier` on `self.cb` (outside a pass),
    /// narrowed by [`StageTrack::emit`] under [`barrier_opt_on`], then
    /// records the deferred clears (Wave 19A; queued after that barrier):
    /// every caller records a command after this. The barrier
    /// [`Self::fence_clears`] queues after those clears is emitted too, so
    /// the command after this waits for them.
    #[inline]
    fn emit_barrier(&mut self) {
        self.flush_dgc();
        self.flush_clears();
        self.emit_pending_barrier();
    }

    /// Wave 19A: records the deferred clears ([`PendingClear`]) in title
    /// order, after the barrier pending when the first was deferred (nothing
    /// queued a barrier since: [`Self::queue_barrier`] flushes them first).
    /// Then queues the barrier that orders them for what follows
    /// ([`Self::fence_clears`]): the caller emits it before its own command,
    /// or merges a title barrier into it.
    fn flush_clears(&mut self) {
        if self.pending_clears.is_empty() {
            return;
        }
        let clears = std::mem::take(&mut self.pending_clears);
        debug_assert!(!self.pass_open, "a deferred clear with a pass open");
        self.emit_pending_barrier();
        chain_trace::note(|| format!("deferred clears recorded: {}", clears.len()));
        FAST_CLEAR_COUNTS[FC_FLUSHED].fetch_add(clears.len() as u64, Ordering::Relaxed);
        let mut src = (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE);
        for p in &clears {
            let (s, a) = self.record_clear(p);
            src.0 |= s;
            src.1 |= a;
        }
        self.fence_clears(src);
    }

    /// Objective 1 (`sync::clear_fence_on`): after clears recorded outside
    /// the title's pass (an image clear or a pass of their own) with source
    /// scope `src` (`sync::clear_src`), queues the barrier that makes every
    /// later stage wait for and see them (`sync::post_clear_dep`). Runs
    /// 2268/2279/2280: without it a `LOAD` pass, a dispatch, or a
    /// render-target barrier (which named no clear stage) came right after
    /// a clear of an alias-pool target, and its readers saw the previous
    /// owner's bytes. Merged straight into `pending_barrier` (not
    /// [`Self::queue_barrier`], which would flush the clears again): a
    /// title barrier queued next merges into the same barrier; any other
    /// command emits it first ([`Self::emit_barrier`]). It makes no shader
    /// writes available, so `shader_dirty` is unchanged.
    fn fence_clears(&mut self, src: (vk::PipelineStageFlags2, vk::AccessFlags2)) {
        if !self.clear_fence || src.0.is_empty() {
            return;
        }
        debug_assert!(!self.pass_open, "a clear fence with a pass open");
        let dep = crate::sync::post_clear_dep(src);
        chain_trace::note(|| format!("clear fence queued src={:?}/{:?}", dep.0, dep.1));
        self.merge_pending(dep);
    }

    /// Wave 19A: records `p` outside a pass, as the clear it stands for
    /// would have been recorded. Returns its source scope
    /// (`sync::clear_src`).
    fn record_clear(&mut self, p: &PendingClear) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
        #[cfg(test)]
        self.fence_log.push(FenceEv::Clear);
        let depth = matches!(p.what, ClearOf::Depth(..));
        let range = |aspect| {
            vk::ImageSubresourceRange::default()
                .aspect_mask(aspect)
                .base_mip_level(p.mip)
                .level_count(1)
                .base_array_layer(p.first_layer)
                .layer_count(p.layers)
        };
        if !p.in_pass {
            // SAFETY: recording outside a pass; the image rests in GENERAL
            // and is held by the list.
            unsafe {
                match p.what {
                    ClearOf::Color(value) => self.dev.cmd_clear_color_image(
                        self.cb,
                        p.image,
                        vk::ImageLayout::GENERAL,
                        &value,
                        &[range(vk::ImageAspectFlags::COLOR)],
                    ),
                    ClearOf::Depth(aspect, value) => self.dev.cmd_clear_depth_stencil_image(
                        self.cb,
                        p.image,
                        vk::ImageLayout::GENERAL,
                        &value,
                        &[range(aspect)],
                    ),
                }
            }
            return crate::sync::clear_src(depth, false);
        }
        // A pass on the view alone, cleared whole by `vkCmdClearAttachments`.
        self.stages.pass_began(false);
        self.last_emitted_barrier = None;
        let (att, area, layers) = match p.what {
            ClearOf::Color(value) => {
                let t = ColorTarget {
                    view: p.view,
                    image: p.image,
                    format: p.format,
                    extent: p.extent,
                    layers: p.layers,
                    mip: p.mip,
                    first_layer: p.first_layer,
                };
                let (area, layers) = begin_rendering(
                    &self.dev,
                    self.cb,
                    std::slice::from_ref(&t),
                    None,
                    self.max_fb,
                    &LoadOps::NONE,
                    &DontCareOps::NONE,
                );
                let att = vk::ClearAttachment::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .color_attachment(0)
                    .clear_value(vk::ClearValue { color: value });
                (att, area, layers)
            }
            ClearOf::Depth(aspect, value) => {
                let t = DepthTarget {
                    view: p.view,
                    image: p.image,
                    format: p.format,
                    extent: p.extent,
                    layers: p.layers,
                    mip: p.mip,
                    first_layer: p.first_layer,
                    read_only: false,
                };
                let (area, layers) = begin_rendering(
                    &self.dev,
                    self.cb,
                    &[],
                    Some(&t),
                    self.max_fb,
                    &LoadOps::NONE,
                    &DontCareOps::NONE,
                );
                let att = vk::ClearAttachment::default()
                    .aspect_mask(aspect)
                    .clear_value(vk::ClearValue {
                        depth_stencil: value,
                    });
                (att, area, layers)
            }
        };
        let r = Self::clear_rects(area, layers, &[]);
        // SAFETY: recording inside the pass begun above, which ends here.
        unsafe {
            self.dev.cmd_clear_attachments(self.cb, &[att], &r);
            self.dev.cmd_end_rendering(self.cb);
        }
        crate::sync::clear_src(depth, true)
    }

    /// Wave 19A: defers `p` (a whole-view clear; no pass is open) unless a
    /// waiting clear overlaps it in a way it can't be folded into: those are
    /// recorded first. The same view cleared again: one clear (the later
    /// value; the aspects of both for depth/stencil).
    fn defer_clear(&mut self, p: PendingClear) {
        debug_assert!(!self.pass_open);
        FAST_CLEAR_COUNTS[FC_DEFERRED].fetch_add(1, Ordering::Relaxed);
        if let Some(q) = self
            .pending_clears
            .iter_mut()
            .find(|q| q.view == p.view && q.image == p.image)
        {
            let folded = match (q.what, p.what) {
                (ClearOf::Color(_), ClearOf::Color(v)) => Some(ClearOf::Color(v)),
                (ClearOf::Depth(a, old), ClearOf::Depth(b, new)) => Some(ClearOf::Depth(
                    a | b,
                    vk::ClearDepthStencilValue {
                        depth: if b.contains(vk::ImageAspectFlags::DEPTH) {
                            new.depth
                        } else {
                            old.depth
                        },
                        stencil: if b.contains(vk::ImageAspectFlags::STENCIL) {
                            new.stencil
                        } else {
                            old.stencil
                        },
                    },
                )),
                _ => None,
            };
            if let Some(what) = folded {
                // The same texels and format: the later clear's values win.
                q.what = what;
                q.in_pass |= p.in_pass;
                return;
            }
        }
        if self.pending_clears.len() >= MAX_PENDING_CLEARS
            || self.pending_clears.iter().any(|q| q.overlaps(&p))
        {
            self.flush_clears();
        }
        self.pending_clears.push(p);
    }

    /// Emits any coalesced `pending_barrier` on `self.cb` (outside a pass),
    /// narrowed by [`StageTrack::emit`] under [`barrier_opt_on`].
    #[inline]
    fn emit_pending_barrier(&mut self) {
        let Some(want) = self.pending_barrier.take() else {
            return;
        };
        let src = std::mem::take(&mut self.pending_src);
        debug_assert!(!self.pass_open, "flush_barrier called inside an open pass");
        let saved_stages = self.stages;
        let (dep, narrowed) = self.stages.emit(barrier_opt_on(), want);
        let saved_owed = self.owed;
        let (mut ss, mut sa, mut ds, da) = self.exact(dep);
        if self.compute_only && crate::sync::console_block_narrow_on() {
            const COMPUTE_QUEUE_DST: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::from_raw(
                NON_GFX_STAGES.as_raw()
                    | vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR.as_raw(),
            );
            let all = ds.contains(vk::PipelineStageFlags2::ALL_COMMANDS);
            ds = (ds & !vk::PipelineStageFlags2::ALL_COMMANDS & !stage_track::G_ONLY)
                | if all {
                    COMPUTE_QUEUE_DST
                } else {
                    vk::PipelineStageFlags2::NONE
                };
            if ds.is_empty() {
                ds = COMPUTE_QUEUE_DST;
            }
        }
        if value_barrier_opt_on()
            && let Some((prev, mark)) = self.last_emitted_barrier
            && mark == self.work_mark()
            && stage_track::covers(prev, (ss, sa, ds, da))
        {
            self.stages = saved_stages;
            self.owed = saved_owed;
            self.counts.drain[DC_W4_DROPPABLE] += 1;
            chain_trace::note(|| {
                format!(
                    "SKIP redundant empty barrier cb={:?} src={ss:?}/{sa:?} dst={ds:?}/{da:?}",
                    self.cb
                )
            });
            return;
        }
        let idle = self.w4.judge((ss, sa, ds, da), self.seg_work);
        for (on, i) in [
            (idle.src_idle, DC_W4_SRC_IDLE),
            (idle.droppable, DC_W4_DROPPABLE),
            (idle.unexplained, DC_W4_UNEXPLAINED),
        ] {
            if on {
                self.counts.drain[i] += 1;
            }
        }
        if stage_track::w4_drop_on() && !saved_stages.unknown && idle.droppable {
            self.stages = saved_stages;
            self.owed = saved_owed;
            self.counts.drain[DC_DROPPED] += 1;
            chain_trace::note(|| {
                format!(
                    "DROP w4-droppable barrier cb={:?} src={ss:?}/{sa:?} dst={ds:?}/{da:?}",
                    self.cb
                )
            });
            return;
        }
        if stage_track::w4_src_strip_on() && !saved_stages.unknown {
            let ((ss2, sa2, _, _), stripped) = self.w4.strip_idle((ss, sa, ds, da), self.seg_work);
            if stripped {
                ss = ss2;
                sa = sa2;
                self.counts.drain[DC_NARROWED] += 1;
            }
        }
        self.count_narrow(narrowed);
        chain_trace::note(|| {
            format!(
                "EMIT barrier cb={:?} src={ss:?}/{sa:?} dst={ds:?}/{da:?} narrowed={narrowed:?} (wanted {want:?}) from={src:#x}",
                self.cb
            )
        });
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(ss)
            .src_access_mask(sa)
            .dst_stage_mask(ds)
            .dst_access_mask(da)];
        // SAFETY: `self.cb` is recording outside a render pass.
        unsafe {
            self.dev.cmd_pipeline_barrier2(
                self.cb,
                &vk::DependencyInfo::default().memory_barriers(&mb),
            );
        }
        self.card_step();
        #[cfg(test)]
        self.fence_log
            .push(FenceEv::Barrier(dep.0, dep.1, dep.2, dep.3));
        self.tracker.recorded += 1;
        self.seg_work += 1;
        self.last_emitted_barrier = Some(((ss, sa, ds, da), self.work_mark()));
        self.w4.emitted((ss, sa, ds, da), self.seg_work);
        self.counts.drain[1] += 1;
        if ss.contains(vk::PipelineStageFlags2::ALL_COMMANDS) {
            self.counts.drain[DC_SRC_ALL] += 1;
        }
        if ss.contains(vk::PipelineStageFlags2::ALL_COMMANDS)
            || ds.contains(vk::PipelineStageFlags2::ALL_COMMANDS)
        {
            self.counts.drain[2] += 1;
            for (i, bit) in [SRC_TITLE, SRC_VALUE, SRC_FULL].into_iter().enumerate() {
                if src & bit != 0 {
                    self.counts.drain[DC_ALL_TITLE + i] += 1;
                }
            }
            if src == 0 {
                self.counts.drain[DC_ALL_TITLE + 3] += 1;
            }
            if (src & SRC_VALUE != 0) && (src & SRC_TITLE != 0) {
                self.counts.drain[DC_ALL_VAL_HELD] += 1;
            }
        }
    }

    /// `dep` as it is recorded: without the indirect-argument read, unless
    /// the next command makes one ([`indirect_vis`]).
    #[inline]
    fn exact(&mut self, dep: Dep) -> Dep {
        let exact = self
            .owed
            .barrier(indirect_vis::on(), dep, self.read_next, self.read_feats);
        #[cfg(test)]
        self.exact_log.push(exact);
        exact
    }

    /// Before a command that reads indirect arguments (outside a pass, its
    /// barrier recorded): what is still owed to such reads.
    #[inline]
    fn pay_indirect(&mut self) {
        let Some((ss, sa, ds, da)) = self.owed.pay() else {
            return;
        };
        debug_assert!(!self.pass_open, "a payment inside an open pass");
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(ss)
            .src_access_mask(sa)
            .dst_stage_mask(ds)
            .dst_access_mask(da)];
        // SAFETY: `self.cb` is recording outside a render pass.
        unsafe {
            self.dev.cmd_pipeline_barrier2(
                self.cb,
                &vk::DependencyInfo::default().memory_barriers(&mb),
            );
        }
        self.last_emitted_barrier = None;
        #[cfg(test)]
        self.exact_log.push((ss, sa, ds, da));
    }

    /// The next command reads indirect arguments (or may, out of our sight):
    /// barriers until then are recorded whole, and an open pass ends if
    /// something is owed. [`Self::read_done`] after it.
    #[inline]
    fn reads_indirect(&mut self) {
        self.read_next = true;
        if self.pass_open && (self.owed.any() || self.deferred_indirect_barrier) {
            if self.owed.any() {
                indirect_vis::count(indirect_vis::Count::MidPass);
                indirect_vis::HINTS.learn(self.pass_first);
            }
            self.end_pass(PassEnd::Indirect);
        }
    }

    #[inline]
    fn read_done(&mut self) {
        self.read_next = false;
    }

    /// Begins the pass over the shadowed targets (`LOAD`) unless one is open.
    /// Wave 19A: a deferred clear of one of its attachments' views, over the
    /// pass's whole area and layers, is that attachment's `CLEAR` load op;
    /// the other deferred clears are recorded before the pass.
    /// Wave 38: never a new part (see [`Self::ensure_pass_split`]), unless
    /// the last pass that began with this pipeline had to end for one.
    #[inline]
    fn ensure_pass(&mut self) {
        self.open_pass(false, true);
    }

    /// Opens the render pass without ever splitting `self.cb` into a new part
    /// (required between `vkCmdPreprocessGeneratedCommandsEXT` and
    /// `vkCmdExecuteGeneratedCommandsEXT`!).
    #[inline]
    fn open_pass_no_split(&mut self) {
        self.open_pass(false, false);
    }

    /// Wave 38: [`Self::ensure_pass`] for a clamped indirect call
    /// ([`Self::indirect`]): the pass begins a new part when one is due
    /// ([`Self::split_due`]), so the call's clamp runs batched before it.
    /// Wave 37 split at every pass after a write, which for passes with no
    /// clamped call was a command buffer, `StageTrack::START` and
    /// `reemit_all` for nothing.
    fn ensure_pass_split(&mut self) {
        self.open_pass(true, true);
    }

    fn open_pass(&mut self, split: bool, allow_split: bool) {
        if self.pass_open {
            return;
        }
        debug_assert!(
            !self.dgc_batch.is_pending(),
            "open_pass reached with pending DGC batch"
        );
        self.flush_dgc();
        // The pass's clears are taken as load ops before the split's
        // `emit_barrier` records the others in the old part (as in Wave 37).
        let loads = self.take_load_clears();
        let dont_care = self.take_dont_care_ops(&loads);
        self.pass_first = self.st.pipeline[GFX].map_or(0, |p| vk::Handle::as_raw(p.pipeline));
        let hints = indirect_vis::on();
        if allow_split
            && (split || (hints && indirect_vis::SPLITS.has(self.pass_first)))
            && self.split_due()
        {
            self.split_part();
        }
        let read_next = self.read_next;
        self.read_next |= hints && indirect_vis::HINTS.has(self.pass_first);
        self.emit_barrier();
        if self.read_next {
            self.pay_indirect();
        }
        self.read_next = read_next;
        self.stages.pass_began(false);
        self.last_emitted_barrier = None;
        let (area, layers) = begin_rendering(
            &self.dev,
            self.cb,
            &self.st.colors,
            self.st.depth.as_ref(),
            self.max_fb,
            &loads,
            &dont_care,
        );
        self.counts.pass[PC_PASSES] += 1;
        chain_trace::note(|| format!("pass begin cb={:?}", self.cb));
        #[cfg(test)]
        self.fence_log.push(FenceEv::Pass);
        self.pass_work = 0;
        self.seg_work += 1;
        self.w4.note(stage_track::W_G);
        self.pass_open = true;
        self.pass_area = area;
        self.pass_layers = layers;
    }

    /// Wave 37: the pass about to begin goes into a new part, so that its
    /// indirect calls' clamps can run in one batch before it: something in
    /// `cb` may have written buffer memory (or value writes are queued), the
    /// list's clamps are no longer hoisted, and no query is open (a query
    /// begins and ends in one command buffer). Wave 38: asked only by a
    /// clamped indirect call's pass ([`Self::ensure_pass_split`]).
    #[inline]
    fn split_due(&self) -> bool {
        (self.part_dirty || !self.deferred_values.is_empty())
            && (self.may_write || !self.written.is_empty())
            && self.open_queries == 0
            && part_clamps_on()
    }

    /// Wave 37: ends `cb` (outside a pass) and continues the segment in a
    /// new command buffer, behind no wait and with no state emitted (as
    /// [`Self::open_segment`]). The queued value writes and the pending
    /// barrier are recorded at the end of the old part first, so a batched
    /// clamp before the new part sees them. Nothing changes if no command
    /// buffer can be had (the calls' clamps are then inline).
    fn split_part(&mut self) {
        self.flush_dgc();
        debug_assert!(!self.pass_open, "a part split with a pass open");
        let Some(arena) = self.arena.as_mut() else {
            return;
        };
        let Ok(next) = arena
            .next_cb(&self.dev)
            .and_then(|cb| begin_cb(&self.dev, cb).map(|()| cb))
        else {
            return;
        };
        self.flush_values(FlushWhy::Other);
        self.emit_barrier();
        self.card_mark(card_time::END);
        // SAFETY: `cb` is recording and no pass is open.
        if let Err(r) = unsafe { self.dev.end_command_buffer(self.cb) } {
            self.fail = Some(Error::vk("vkEndCommandBuffer", r));
        }
        chain_trace::note(|| format!("part split cb={:?} -> {next:?}", self.cb));
        self.parts.push((self.segments.len(), self.cb));
        self.cb = next;
        // GPU Wave 1B: `split_part` stays inside the same Recorder segment on
        // the same queue, and `record_part_clamps` only runs `COMPUTE_SHADER`
        // work (always included in `NON_GFX_STAGES`), so preserving `stages`
        // avoids poisoning `flush_values_pre_src` to `ALL_COMMANDS`.
        if !stage_track::w4_src_strip_on() {
            self.stages = StageTrack::START;
        }
        self.owed = indirect_vis::Owed::start();
        self.w4.reset(self.seg_work);
        self.last_emitted_barrier = None;
        self.st.reemit_all();
        self.part_dirty = false;
        self.pass_dirty = false;
        self.card_mark(card_time::OWN);
        CLAMP_DIAG[CD_SPLITS].fetch_add(1, Ordering::Relaxed);
    }

    /// Removes `aspect` from `img`'s discarded entry, returning whether it was
    /// present.
    #[inline]
    fn take_discarded_aspect(&mut self, img: vk::Image, aspect: vk::ImageAspectFlags) -> bool {
        if let Some(pos) = self.discarded_images.iter().position(|(i, _, _)| *i == img) {
            let entry = &mut self.discarded_images[pos];
            let had = entry.1.contains(aspect);
            entry.1 &= !aspect;
            if entry.1.is_empty() {
                self.discarded_images.swap_remove(pos);
            }
            had
        } else {
            false
        }
    }

    #[inline]
    fn note_discarded_image(
        &mut self,
        img: vk::Image,
        aspect: vk::ImageAspectFlags,
        may_uav_write: bool,
    ) {
        if aspect.is_empty() {
            return;
        }
        let uav = may_uav_write && aspect.contains(vk::ImageAspectFlags::COLOR);
        if let Some(entry) = self.discarded_images.iter_mut().find(|(i, _, _)| *i == img) {
            entry.1 |= aspect;
            entry.2 |= uav;
        } else {
            self.discarded_images.push((img, aspect, uav));
        }
    }

    /// Drops discarded images that a compute dispatch may write via UAV,
    /// keeping depth/stencil and non-`STORAGE` color render targets.
    #[inline]
    fn retain_non_uav_discarded(&mut self) {
        if self.discarded_images.is_empty() {
            return;
        }
        let before = self.discarded_images.len();
        self.discarded_images.retain(|&(_, _, may_uav)| !may_uav);
        let after = self.discarded_images.len();
        self.counts.drain[DC_DISCARD_KEPT_CMP] += after as u32;
        self.counts.drain[DC_DISCARD_WIPED_CMP] += (before - after) as u32;
    }

    #[inline]
    fn clear_discarded_image(&mut self, img: vk::Image, aspect: vk::ImageAspectFlags) {
        if !self.discarded_images.is_empty() {
            self.take_discarded_aspect(img, aspect);
        }
    }

    fn take_dont_care_ops(&mut self, loads: &LoadOps) -> DontCareOps {
        if self.discarded_images.is_empty() {
            return DontCareOps::NONE;
        }
        let on = discard_load_dont_care_on();
        let mut dc = DontCareOps::NONE;
        let n = self.st.colors.len().min(MAX_TARGETS);
        for i in 0..n {
            let img = self.st.colors[i].image;
            let had = self.take_discarded_aspect(img, vk::ImageAspectFlags::COLOR);
            if on && had && loads.colors[i].is_none() {
                dc.colors[i] = true;
                self.counts.drain[DC_DISCARD_LOAD_DC] += 1;
            }
        }
        if let Some(d) = self.st.depth {
            let aspects = ds_aspects(d.format);
            if aspects.contains(vk::ImageAspectFlags::DEPTH) {
                let had = self.take_discarded_aspect(d.image, vk::ImageAspectFlags::DEPTH);
                if on
                    && had
                    && loads
                        .depth
                        .is_none_or(|(a, _)| !a.contains(vk::ImageAspectFlags::DEPTH))
                {
                    dc.depth = true;
                    self.counts.drain[DC_DISCARD_LOAD_DC] += 1;
                }
            }
            if aspects.contains(vk::ImageAspectFlags::STENCIL) {
                let had = self.take_discarded_aspect(d.image, vk::ImageAspectFlags::STENCIL);
                if on
                    && had
                    && loads
                        .depth
                        .is_none_or(|(a, _)| !a.contains(vk::ImageAspectFlags::STENCIL))
                {
                    dc.stencil = true;
                    self.counts.drain[DC_DISCARD_LOAD_DC] += 1;
                }
            }
        }
        dc
    }

    /// Wave 19A: the deferred clears the pass about to begin over the
    /// shadowed targets takes as load ops (removed from `pending_clears`).
    fn take_load_clears(&mut self) -> LoadOps {
        let mut loads = LoadOps::NONE;
        if self.pending_clears.is_empty() {
            return loads;
        }
        let (area, layers) = pass_geometry(&self.st.colors, self.st.depth.as_ref(), self.max_fb);
        let whole = |p: &PendingClear| {
            area.offset == vk::Offset2D::default() && area.extent == p.extent && layers == p.layers
        };
        let colors = &self.st.colors;
        let depth = self.st.depth;
        let mut i = 0;
        while i < self.pending_clears.len() {
            let p = self.pending_clears[i];
            let taken = whole(&p)
                && match p.what {
                    ClearOf::Color(v) => {
                        let at = |c: &ColorTarget| c.view == p.view && c.image == p.image;
                        match colors.iter().position(at) {
                            // Bound once (a view in two slots keeps its clear).
                            Some(slot)
                                if slot < MAX_TARGETS
                                    && loads.colors[slot].is_none()
                                    && colors.iter().filter(|c| at(c)).count() == 1 =>
                            {
                                loads.colors[slot] = Some(v);
                                FAST_CLEAR_COUNTS[FC_COLOR].fetch_add(1, Ordering::Relaxed);
                                true
                            }
                            _ => false,
                        }
                    }
                    ClearOf::Depth(aspect, v) => {
                        let ok = depth.is_some_and(|d| {
                            d.view == p.view
                                && d.image == p.image
                                && !d.read_only
                                && ds_aspects(d.format).contains(aspect)
                        }) && loads.depth.is_none();
                        if ok {
                            loads.depth = Some((aspect, v));
                            FAST_CLEAR_COUNTS[FC_DEPTH].fetch_add(1, Ordering::Relaxed);
                        }
                        ok
                    }
                };
            if taken {
                self.pending_clears.remove(i);
            } else {
                i += 1;
            }
        }
        loads
    }

    /// Records the failure of a call that made memory (the first one is kept;
    /// `finish` returns it).
    fn failed(&mut self, e: Error) -> bool {
        if self.fail.is_none() {
            self.fail = Some(e);
        }
        false
    }

    /// D3: the set-2 record bind point `b` reads for pipeline `p`, up to date
    /// with the bounded root views the title has set; the arena's set-2 ring
    /// exists afterwards (`bind_all` binds it whatever the pipeline). A new
    /// record (a copy of the one in use) is taken only when a bounded view's
    /// (address, range) differs from what the record in use holds, or the
    /// record is in a ring other than the one bound; only the bindings that
    /// differ are written.
    fn root_views_ready(&mut self, b: usize, p: &Pipeline) -> bool {
        // Wave 30: a pipeline that reads no set-2 record returns before the
        // ring is asked for (`bind_heaps` asks for it, when it binds it).
        if !self.needs_rv(p) {
            self.w30_counts[W30_RV_SKIPPED] += 1;
            return self.arena.is_some()
                || self.failed(Error::Other("recorder already finished".into()));
        }
        if self.w28a {
            return self.root_views_ready_w28a(b, p);
        }
        let dev = self.dev_ref.get();
        let layout = self.heaps.root_views;
        let Some(arena) = self.arena.as_mut() else {
            return self.failed(Error::Other("recorder already finished".into()));
        };
        if let Err(e) = arena.rv_address(dev, layout.size) {
            return self.failed(e);
        }
        if self.rv_clean[b] && self.rv[b].have && self.rv[b].ring == arena.rv_key() {
            // Nothing the loop below reads has changed since it last found
            // the record up to date (or made it so): it would find n == 0.
            return true;
        }
        // What each bounded view should be now, against what the record holds.
        let mut want = [(0u32, 0u64, 0u64); crate::shader::layout::ROOT_VIEW_BINDINGS as usize];
        let mut n = 0;
        let rec = &self.rv[b];
        for (s, sp) in p.push.iter().enumerate() {
            let mut bits = sp.bounded;
            while bits != 0 {
                let i = bits.trailing_zeros();
                bits &= bits - 1;
                let binding = u32::from(sp.base) / 8 + i;
                let args = &self.st.args[b][s];
                if binding >= crate::shader::layout::ROOT_VIEW_BINDINGS || i as usize >= MAX_VIEWS {
                    debug_assert!(false, "a bounded root view past the set's bindings");
                    continue;
                }
                let address = args.views[i as usize];
                // A null address, or an empty range, is a null descriptor.
                let range = if address == 0 {
                    0
                } else {
                    args.ranges[i as usize].min(self.rv_limit)
                };
                let address = if range == 0 { 0 } else { address };
                if rec.valid & (1 << binding) == 0
                    || rec.content[binding as usize] != (address, range)
                {
                    want[n] = (binding, address, range);
                    n += 1;
                }
            }
        }
        let in_bound_ring = rec.have && rec.ring == arena.rv_key();
        if n == 0 && in_bound_ring {
            self.rv_clean[b] = true;
            return true;
        }
        let rec = &mut self.rv[b];
        if rec.shadow.len() != layout.size as usize {
            rec.shadow.resize(layout.size as usize, 0);
        }
        for &(binding, address, range) in &want[..n] {
            layout.write(&self.dbuf, &mut rec.shadow, binding, address, range);
            rec.valid |= 1 << binding;
            rec.content[binding as usize] = (address, range);
        }
        let (ring, at) = match arena.rv_record_from_shadow(dev, layout.align, &rec.shadow) {
            Ok(r) => r,
            Err(e) => return self.failed(e),
        };
        (rec.have, rec.ring, rec.at) = (true, ring, at);
        self.rv_clean[b] = true;
        self.counters.root_view_sets += 1;
        self.counters.root_view_writes += n as u32;
        self.w30_counts[W30_RV_SETS] += 1;
        self.w30_counts[W30_RV_WRITES] += n as u64;
        true
    }

    /// Whether pipeline `p` reads a set-2 record (D3): it is robust and (with
    /// Wave 30, whose room-checked views keep a stage robust without set 2)
    /// some stage has a bounded view. Off: `p.robust`, as before.
    #[inline]
    fn needs_rv(&self, p: &Pipeline) -> bool {
        p.robust && (!self.w30 || p.push.iter().any(|s| s.bounded != 0))
    }

    /// Wave 28A: [`Self::root_views_ready`] in one pass: each bounded view
    /// that differs from the record is written into the shadow as it is
    /// found (no list of them, no copy of the layout), packed directly when
    /// the packing is verified (no `vkGetDescriptorEXT`), and a new record
    /// copies only the span of the bindings the shadow holds into the ring
    /// (it reserves the whole set). The same records, offsets and counts as
    /// the path before it; its bytes outside that span are never read (a
    /// pipeline reads its bounded bindings only, and a record is used only
    /// when all of them are valid in it).
    fn root_views_ready_w28a(&mut self, b: usize, p: &Pipeline) -> bool {
        use crate::shader::layout::ROOT_VIEW_BINDINGS;
        let dev = self.dev_ref.get();
        let Some(arena) = self.arena.as_mut() else {
            return self.failed(Error::Other("recorder already finished".into()));
        };
        if let Err(e) = arena.rv_address(dev, self.heaps.root_views.size) {
            return self.failed(e);
        }
        let key = arena.rv_key();
        let rec = &mut self.rv[b];
        let in_bound_ring = rec.have && rec.ring == key;
        if self.rv_clean[b] && in_bound_ring {
            return true;
        }
        let layout = &self.heaps.root_views;
        let size = layout.size as usize;
        if rec.shadow.len() != size {
            rec.shadow.resize(size, 0);
        }
        let mut n = 0u32;
        for (sp, args) in p.push.iter().zip(&self.st.args[b]) {
            let mut bits = sp.bounded;
            let first = u32::from(sp.base) / 8;
            while bits != 0 {
                let i = bits.trailing_zeros();
                bits &= bits - 1;
                let binding = first + i;
                if binding >= ROOT_VIEW_BINDINGS || i as usize >= MAX_VIEWS {
                    debug_assert!(false, "a bounded root view past the set's bindings");
                    continue;
                }
                let address = args.views[i as usize];
                // A null address, or an empty range, is a null descriptor.
                let range = if address == 0 {
                    0
                } else {
                    args.ranges[i as usize].min(self.rv_limit)
                };
                let address = if range == 0 { 0 } else { address };
                if rec.valid & (1 << binding) != 0
                    && rec.content[binding as usize] == (address, range)
                {
                    continue;
                }
                if self.rv_fast
                    && layout.write_fast(&self.dbuf, &mut rec.shadow, binding, address, range)
                {
                    let c = &mut self.w28a_counts;
                    c[W28A_FAST_RV] += 1;
                    if w28a_check_due() {
                        // The sampled check against the driver.
                        c[W28A_CHECKS] += 1;
                        let want = layout.driver_bytes(&self.dbuf, address, range);
                        let at = layout.offsets[binding as usize] as usize;
                        let ds = layout.desc_size.min(16);
                        if rec.shadow[at..at + ds] != want[..ds] {
                            c[W28A_CHECK_BAD] += 1;
                            rec.shadow[at..at + ds].copy_from_slice(&want[..ds]);
                            self.rv_fast = false;
                            if !RV_FAST_BROKEN.swap(true, Ordering::Relaxed) {
                                tracing::error!(
                                    address = format_args!("{address:#x}"),
                                    range,
                                    "vk W28A: a directly packed root-view descriptor differs from the driver's; the driver writes them from now on"
                                );
                            }
                        }
                    }
                } else {
                    if !self.rv_fast {
                        layout.write(&self.dbuf, &mut rec.shadow, binding, address, range);
                    }
                    self.w28a_counts[W28A_DRIVER_RV] += 1;
                }
                rec.valid |= 1 << binding;
                rec.content[binding as usize] = (address, range);
                n += 1;
            }
        }
        if n == 0 && in_bound_ring {
            self.rv_clean[b] = true;
            return true;
        }
        let (lo, hi) = layout.span(rec.valid).unwrap_or((0, 0));
        let (ring, at) = match arena.rv_record_span(dev, layout.align, &rec.shadow, lo, hi) {
            Ok(r) => r,
            Err(e) => return self.failed(e),
        };
        (rec.have, rec.ring, rec.at) = (true, ring, at);
        self.rv_clean[b] = true;
        self.counters.root_view_sets += 1;
        self.counters.root_view_writes += n;
        self.w30_counts[W30_RV_SETS] += 1;
        self.w30_counts[W30_RV_WRITES] += u64::from(n);
        let c = &mut self.w28a_counts;
        c[W28A_RV_SETS] += 1;
        c[W28A_RV_COPIED] += (hi - lo) as u64;
        c[W28A_RV_RESERVED] += size as u64;
        true
    }

    /// Binds the heaps (and the set-2 ring) for pipeline `p` unless they are
    /// bound for its layout, and, for a pipeline with bounded root views,
    /// points set 2 at the record in use unless it already is.
    fn bind_heaps(&mut self, b: usize, p: &Pipeline) -> bool {
        let dev = self.dev_ref.get();
        let size = self.heaps.root_views.size;
        let needs_rv = !self.w30 || self.needs_rv(p);
        let Some(arena) = self.arena.as_mut() else {
            return self.failed(Error::Other("recorder already finished".into()));
        };
        if !needs_rv && arena.rv_rings.is_empty() {
            // Wave 30: no set-2 record is read and the arena has no set-2
            // ring: bind the two heaps only (`st.rv_buf == Some(0)`: bound
            // without buffer 2), so the ring is never made. A pipeline that
            // reads set 2 later binds all three (`rv_buf` differs).
            if self.st.heap_layout[b] != Some(p.layout) || self.st.rv_buf != Some(0) {
                if self.record_opt && self.st.rv_buf == Some(0) && record_opt_rebind_ok() {
                    // As Wave 12B's path below: the heaps are bound on this
                    // command buffer; a layout change sets their offsets.
                    // SAFETY: `cb` is recording; buffers 0 and 1 are the
                    // heaps `bind` bound on it, both read at offset 0.
                    unsafe {
                        self.dbuf.cmd_set_descriptor_buffer_offsets(
                            self.cb,
                            p.bind_point,
                            p.layout,
                            0,
                            &[0, 1],
                            &[0, 0],
                        );
                    }
                    self.heap_binds[0] += 1;
                    self.w30_counts[W30_VK_CMDS] += 1;
                } else {
                    self.heap_binds[1] += 1;
                    self.heaps.bind(&self.dbuf, self.cb, p.layout, p.bind_point);
                    self.st.rv_buf = Some(0);
                    self.st.heap_layout[1 - b] = None;
                    self.st.rv_bound = [None; 2];
                    self.w30_counts[W30_VK_CMDS] += 2;
                }
                self.st.heap_layout[b] = Some(p.layout);
            }
            if p.robust {
                self.counters.robust_calls += 1;
            }
            return true;
        }
        let ring = match arena.rv_address(dev, size) {
            Ok(a) => a,
            Err(e) => return self.failed(e),
        };
        if self.record_opt
            && self.st.rv_buf == Some(ring)
            && self.st.heap_layout[b] != Some(p.layout)
            && record_opt_rebind_ok()
        {
            // Wave 12B: the three descriptor buffers are bound on this
            // command buffer already (`rv_buf` is set only by the `bind_all`
            // below, and cleared with every other state at a new command
            // buffer), and a binding of descriptor buffers does not depend on
            // the pipeline layout: only the set offsets do. So a layout
            // change sets sets 0 and 1 again for the new layout (set 2 is
            // set below: `rv_bound` holds the layout it was set for), with no
            // `vkCmdBindDescriptorBuffersEXT` and no header flush (the
            // command buffer took its flush at its first bind, before any of
            // its draws). The other bind point's offsets are not disturbed.
            // SAFETY: `cb` is recording; buffers 0 and 1 are the heaps
            // `bind_all` bound on it, both read at offset 0.
            unsafe {
                self.dbuf.cmd_set_descriptor_buffer_offsets(
                    self.cb,
                    p.bind_point,
                    p.layout,
                    0,
                    &[0, 1],
                    &[0, 0],
                );
            }
            self.st.heap_layout[b] = Some(p.layout);
            self.heap_binds[0] += 1;
            self.w30_counts[W30_VK_CMDS] += 1;
        } else if self.st.heap_layout[b] != Some(p.layout) || self.st.rv_buf != Some(ring) {
            self.heap_binds[1] += 1;
            self.heaps
                .bind_all(&self.dbuf, self.cb, p.layout, p.bind_point, ring);
            self.st.heap_layout[b] = Some(p.layout);
            self.st.rv_buf = Some(ring);
            // Binding the descriptor buffers again forgets every offset, set 2's
            // included, and may disturb the offsets set for the other bind
            // point: set them again there too.
            self.st.heap_layout[1 - b] = None;
            self.st.rv_bound = [None; 2];
            self.w30_counts[W30_VK_CMDS] += 2;
        }
        if p.robust {
            // Wave 30: only a pipeline that reads set 2 points it at its
            // record (off: every robust one, as before).
            if needs_rv {
                let at = self.rv[b].at;
                if self.st.rv_bound[b] != Some((p.layout, at)) {
                    self.heaps
                        .set_root_views(&self.dbuf, self.cb, p.layout, p.bind_point, at);
                    self.st.rv_bound[b] = Some((p.layout, at));
                    self.w30_counts[W30_VK_CMDS] += 1;
                }
            }
            self.counters.robust_calls += 1;
        }
        true
    }

    /// Binds `p` on the command buffer unless it is bound.
    fn bind_pipeline(&mut self, b: usize, p: &Pipeline) {
        if !self.st.pipe_dirty[b] {
            return;
        }
        if p.pipeline == vk::Pipeline::null() || p.pipeline != self.st.bound_pipeline[b] {
            // SAFETY: recording; the pipeline is alive until the list has run
            // (the frontend holds it).
            unsafe {
                self.dev
                    .cmd_bind_pipeline(self.cb, p.bind_point, p.pipeline)
            };
            self.st.bound_pipeline[b] = p.pipeline;
            self.w30_counts[W30_VK_CMDS] += 1;
        }
        self.st.pipe_dirty[b] = false;
    }

    /// Pushes the whole block of bind point `b` laid out for `p`, unless the
    /// command buffer already holds it.
    fn push_block(&mut self, b: usize, p: &Pipeline) {
        if !self.st.args_dirty[b] && self.st.push_owner == Some(b) {
            return;
        }
        let size = (p.push_bytes as usize).min(PUSH_BLOCK);
        // Wave H14d: stack buffer aligned to 8 bytes with direct slice copies
        // on little-endian x86_64, skipping empty stage parts.
        let mut block = [0u8; PUSH_BLOCK];
        let mut parts = self.push_parts(b);
        while parts != 0 {
            let s = parts.trailing_zeros() as usize;
            parts &= parts - 1;
            let (Some(part), Some(sp)) = (self.st.args[b].get(s), p.push.get(s)) else {
                break;
            };
            let views = usize::from(sp.root_views).min(MAX_VIEWS);
            let words = usize::from(sp.user_words).min(MAX_WORDS);
            if views == 0 && words == 0 && sp.rooms == 0 {
                continue;
            }
            let base = usize::from(sp.base);
            if base + views * 8 + words * 4 > size {
                debug_assert!(false, "a stage part passes the push block");
                continue;
            }
            #[cfg(target_endian = "little")]
            {
                if views != 0 {
                    // SAFETY: `base + views * 8 <= size <= PUSH_BLOCK` and
                    // `part.views` has at least `views` `u64` elements.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            part.views.as_ptr().cast::<u8>(),
                            block.as_mut_ptr().add(base),
                            views * 8,
                        );
                    }
                }
                if words != 0 {
                    let user = base + views * 8;
                    // SAFETY: `user + words * 4 <= size <= PUSH_BLOCK` and
                    // `part.words` has at least `words` `u32` elements.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            part.words.as_ptr().cast::<u8>(),
                            block.as_mut_ptr().add(user),
                            words * 4,
                        );
                    }
                }
            }
            #[cfg(not(target_endian = "little"))]
            {
                for (i, v) in part.views[..views].iter().enumerate() {
                    block[base + i * 8..][..8].copy_from_slice(&v.to_le_bytes());
                }
                let user = base + views * 8;
                for (i, w) in part.words[..words].iter().enumerate() {
                    block[user + i * 4..][..4].copy_from_slice(&w.to_le_bytes());
                }
            }
            if sp.rooms != 0 {
                let sink = self.heaps.root_views.sink;
                put_rooms(&mut block[..size], part, sp, self.rv_limit, sink);
            }
        }
        // Wave 35 + Wave H2d: if the command buffer holds this bind point's
        // block under this layout, skip identical pushes or push only the
        // changed 4-byte-aligned sub-range `[lo..hi)` instead of all 128–256 B.
        let w35_on = w35::on();
        if w35_on
            && self.st.push_owner == Some(b)
            && let Some((lo, hi)) = self.st.push_memo.diff(p.layout, &block[..size])
        {
            if lo == hi {
                self.st.args_dirty[b] = false;
                self.st.args_dirty_stages[b] = 0;
                self.w35_counts[w35::PUSH_SKIPPED] += 1;
                return;
            }
            // SAFETY: recording; `p.layout` has one `ALL` range of at least
            // `p.push_bytes` bytes; `lo` and `hi - lo` are 4-byte aligned and
            // within `size <= p.push_bytes`.
            unsafe {
                self.dev.cmd_push_constants(
                    self.cb,
                    p.layout,
                    vk::ShaderStageFlags::ALL,
                    lo as u32,
                    &block[lo..hi],
                )
            };
            self.st.push_memo.patch(lo, &block[lo..hi]);
            self.st.args_dirty[b] = false;
            self.st.args_dirty_stages[b] = 0;
            self.w30_counts[W30_VK_CMDS] += 1;
            self.w35_counts[w35::PUSHED] += 1;
            return;
        }
        // SAFETY: recording; `p.layout` has one `ALL` range of at least
        // `p.push_bytes` bytes (Layouts::for_push_bytes).
        unsafe {
            self.dev.cmd_push_constants(
                self.cb,
                p.layout,
                vk::ShaderStageFlags::ALL,
                0,
                &block[..size],
            )
        };
        w35::pushed(w35_on, &mut self.st.push_memo, p.layout, &block[..size]);
        self.st.args_dirty[b] = false;
        self.st.args_dirty_stages[b] = 0;
        self.st.push_owner = Some(b);
        self.w30_counts[W30_VK_CMDS] += 1;
        self.w35_counts[w35::PUSHED] += 1;
    }

    /// Everything a draw needs on the command buffer: the pass, pipeline,
    /// heaps, push block, dynamic state and vertex/index buffers.
    fn flush_graphics(&mut self, indexed: bool) -> bool {
        self.flush_dgc();
        if self.gfx_refused("draw") {
            return false;
        }
        if let Some(p) = self.st.pipeline[GFX].as_ref() {
            if p.uses_ray_query {
                self.reads_rt = true;
            }
            if self.rt_async_pending.is_some() {
                if p.uses_ray_query {
                    self.rt_async_join(DC_RT_JOIN_RAYQ);
                } else if p.uav_writes && !crate::rt::cross_list_async_on() {
                    self.rt_async_join(DC_RT_JOIN_UAV);
                }
            }
        }
        if self.lean && self.st.pipeline[GFX].is_some() {
            return self.flush_graphics_lean(indexed);
        }
        let Some(p) = self.st.pipeline[GFX] else {
            debug_assert!(false, "a draw without a pipeline");
            return false;
        };
        self.ensure_pass();
        self.bind_pipeline(GFX, &p);
        if !self.root_views_ready(GFX, &p) || !self.bind_heaps(GFX, &p) {
            return false;
        }
        self.push_block(GFX, &p);
        self.fixed_state(p.strip_cut);
        if indexed && self.st.dirty & D_INDEX != 0 {
            self.bind_index();
        }
        let (d, cb) = (&self.dev, self.cb);
        let st = &mut self.st;
        // Wave 30: Vulkan commands issued here (the `vk w30 rec` line).
        let mut cmds = 0u64;
        // SAFETY: recording; the buffers are alive until the list has run
        // (the frontend names them).
        unsafe {
            if st.dirty & D_VERTEX != 0 {
                let mut slot = 0;
                while slot < MAX_VERTEX_SLOTS {
                    if st.vertex[slot].is_none() {
                        slot += 1;
                        continue;
                    }
                    // One call per run of bound slots.
                    let first = slot;
                    let mut buffers = [vk::Buffer::null(); MAX_VERTEX_SLOTS];
                    let mut offsets = [0u64; MAX_VERTEX_SLOTS];
                    let mut sizes = [0u64; MAX_VERTEX_SLOTS];
                    let mut strides = [0u64; MAX_VERTEX_SLOTS];
                    let mut n = 0;
                    while slot < MAX_VERTEX_SLOTS {
                        let Some((buffer, offset, len, stride)) = st.vertex[slot] else {
                            break;
                        };
                        buffers[n] = buffer;
                        offsets[n] = offset;
                        sizes[n] = if len == 0 { vk::WHOLE_SIZE } else { len };
                        strides[n] = stride;
                        n += 1;
                        slot += 1;
                    }
                    d.cmd_bind_vertex_buffers2(
                        cb,
                        first as u32,
                        &buffers[..n],
                        &offsets[..n],
                        Some(&sizes[..n]),
                        Some(&strides[..n]),
                    );
                    cmds += 1;
                }
                st.dirty &= !D_VERTEX;
            }
        }
        self.w30_counts[W30_VK_CMDS] += cmds;
        self.pass_work += 1;
        if p.uav_writes {
            self.shader_dirty |= crate::sync::DIRTY_GFX_UAV;
            self.pass_dirty = true;
            self.stages.storage_written();
        }
        self.w30_call(GFX);
        true
    }

    /// The dynamic state that changed, but the index and vertex buffers.
    fn fixed_state(&mut self, strip_cut: bool) {
        let (d, cb) = (&self.dev, self.cb);
        let st = &mut self.st;
        let m = st.dirty;
        let mut cmds = 0u64;
        // SAFETY: recording; every pipeline has these states dynamic
        // (`DYNAMIC_STATES`).
        unsafe {
            if m & D_VIEWPORT != 0 && !st.viewports.is_empty() {
                d.cmd_set_viewport_with_count(cb, &st.viewports);
                cmds += 1;
            }
            if m & D_SCISSOR != 0 && !st.scissors.is_empty() {
                d.cmd_set_scissor_with_count(cb, &st.scissors);
                cmds += 1;
            }
            if m & D_TOPOLOGY != 0 {
                d.cmd_set_primitive_topology(cb, st.topology);
                cmds += 1;
            }
            let restart = restarts(strip_cut, st.topology);
            if st.restart != Some(restart) {
                d.cmd_set_primitive_restart_enable(cb, restart);
                cmds += 1;
                st.restart = Some(restart);
            }
            if m & D_BLEND != 0 {
                d.cmd_set_blend_constants(cb, &st.blend);
                cmds += 1;
            }
            if m & D_STENCIL != 0 {
                d.cmd_set_stencil_reference(
                    cb,
                    vk::StencilFaceFlags::FRONT_AND_BACK,
                    st.stencil_ref,
                );
                cmds += 1;
            }
            if m & D_BOUNDS != 0 {
                d.cmd_set_depth_bounds(cb, st.depth_bounds.0, st.depth_bounds.1);
                cmds += 1;
            }
        }
        st.dirty &= D_INDEX | D_VERTEX;
        self.w30_counts[W30_VK_CMDS] += cmds;
    }

    /// The index buffer, which changed.
    fn bind_index(&mut self) {
        let Some((buffer, offset, _len, ty)) = self.st.index else {
            debug_assert!(false, "an indexed draw without an index buffer");
            return;
        };
        // SAFETY: recording; the buffer is alive until the list has run (the
        // frontend names it).
        unsafe { self.dev.cmd_bind_index_buffer(self.cb, buffer, offset, ty) };
        self.st.dirty &= !D_INDEX;
        self.w30_counts[W30_VK_CMDS] += 1;
    }

    /// Wave 30: counts one draw (`GFX`) or dispatch (`CMP`) about to be
    /// recorded with the bound pipeline: the call itself is a Vulkan command.
    #[inline]
    fn w30_call(&mut self, b: usize) {
        let rooms =
            self.w30 && self.st.pipeline[b].is_some_and(|p| p.push.iter().any(|s| s.rooms != 0));
        let c = &mut self.w30_counts;
        c[if b == CMP { W30_DISPATCHES } else { W30_DRAWS }] += 1;
        c[W30_VK_CMDS] += 1;
        if rooms {
            c[W30_BDA_CALLS] += 1;
        }
    }

    /// Everything a dispatch needs: no pass, the pipeline, heaps and push block.
    fn flush_compute(&mut self) -> bool {
        self.flush_dgc();
        if self.st.pipeline[CMP]
            .as_ref()
            .is_some_and(|p| p.uses_ray_query)
        {
            self.reads_rt = true;
            if self.rt_async_pending.is_some() {
                self.rt_async_join(DC_RT_JOIN_RAYQ);
            }
        }
        self.retain_non_uav_discarded();
        if self.lean && self.st.pipeline[CMP].is_some() {
            return self.flush_compute_lean();
        }
        let Some(p) = self.st.pipeline[CMP] else {
            debug_assert!(false, "a dispatch without a pipeline");
            return false;
        };
        self.end_pass(PassEnd::Compute);
        self.emit_barrier();
        if self.read_next {
            self.pay_indirect();
        }
        self.bind_pipeline(CMP, &p);
        if !self.root_views_ready(CMP, &p) || !self.bind_heaps(CMP, &p) {
            return false;
        }
        self.push_block(CMP, &p);
        self.shader_dirty |= crate::sync::DIRTY_COMPUTE;
        self.part_dirty = true;
        #[cfg(test)]
        self.fence_log.push(FenceEv::Dispatch);
        self.w30_call(CMP);
        true
    }

    pub fn set_pipeline(&mut self, p: &Pipeline) {
        let b = bi(match p.bind_point {
            vk::PipelineBindPoint::COMPUTE => Bind::Compute,
            _ => Bind::Graphics,
        });
        let fast = lean::rec_fast_path_on();
        let same = match &self.st.pipeline[b] {
            Some(cur) if fast && p.pipeline != vk::Pipeline::null() => cur.pipeline == p.pipeline,
            Some(cur) => cur == p,
            None => false,
        };
        if !same {
            let same_push_shape = fast
                && self.st.pipeline[b].as_ref().is_some_and(|cur| {
                    cur.layout == p.layout && cur.push_bytes == p.push_bytes && cur.push == p.push
                });
            self.st.pipeline[b] = Some(*p);
            self.st.facts[b] = lean::Facts::of(p, self.needs_rv(p));
            if !same_push_shape {
                self.st.push_whole[b] = true;
                self.st.args_dirty_stages[b] = u8::MAX;
            }
            self.st.pipe_dirty[b] = true;
            // Another pipeline: its layout and part offsets may differ.
            self.st.args_dirty[b] = true;
            self.rv_clean[b] = false;
        }
    }

    /// User-data words of `stage` from `first` (each stage has its own part
    /// of the push block; review D2).
    pub fn set_user_data(&mut self, bind: Bind, stage: Stage, first: u32, words: &[u32]) {
        let b = bi(bind);
        let first = first as usize;
        let end = (first + words.len()).min(MAX_WORDS);
        debug_assert!(
            first + words.len() <= MAX_WORDS,
            "user data past the push block"
        );
        if first >= end {
            return;
        }
        let dst = &mut self.st.args.stage(b, stage as usize).words[first..end];
        let src = &words[..end - first];
        if dst != src {
            dst.copy_from_slice(src);
            self.st.args_dirty[b] = true;
            self.st.args_dirty_stages[b] |= 1 << (stage as usize);
        }
    }

    /// Updates user-data words `[0..len)` of `stage` in place via `f`, which
    /// returns `(dirty, ret)` where `dirty` is true iff any word changed.
    /// Avoids an intermediate buffer copy/compare when writing straight from a
    /// precomputed stage plan.
    #[inline]
    pub fn update_user_data_in_place<R>(
        &mut self,
        bind: Bind,
        stage: Stage,
        len: usize,
        f: impl FnOnce(&mut [u32]) -> (bool, R),
    ) -> R {
        let b = bi(bind);
        let end = len.min(MAX_WORDS);
        debug_assert!(len <= MAX_WORDS, "user data past the push block");
        let dst = &mut self.st.args.stage(b, stage as usize).words[..end];
        let (dirty, ret) = f(dst);
        if dirty {
            self.st.args_dirty[b] = true;
            self.st.args_dirty_stages[b] |= 1 << (stage as usize);
        }
        ret
    }

    /// Root view `index` of `stage` (in `RootLayout::root_views` order) = `address`.
    pub fn set_root_view(
        &mut self,
        bind: Bind,
        stage: Stage,
        index: u32,
        address: vk::DeviceAddress,
    ) {
        let b = bi(bind);
        debug_assert!(
            (index as usize) < MAX_VIEWS,
            "root view past the push block"
        );
        let args = self.st.args.stage(b, stage as usize);
        let i = index as usize;
        if i >= MAX_VIEWS {
            return;
        }
        if args.views[i] != address {
            args.views[i] = address;
            self.st.args_dirty[b] = true;
            self.st.args_dirty_stages[b] |= 1 << (stage as usize);
            self.rv_clean[b] = false;
        }
        // Its length isn't known: a bounded descriptor over it is as long as
        // the card allows (raw-address behaviour, as before D3).
        if args.ranges[i] != RANGE_UNKNOWN {
            args.ranges[i] = RANGE_UNKNOWN;
            self.rv_clean[b] = false;
            // Wave 30: a room word is in the push block.
            if self.w30 {
                self.st.args_dirty[b] = true;
                self.st.args_dirty_stages[b] |= 1 << (stage as usize);
            }
        }
    }

    /// Root view `index` of `stage` = `address`, `range` bytes long (the
    /// resolved home's room, `Resolved::room`: D3D12 root views have no
    /// length). For a view the bound pipeline marks bounded
    /// (`StagePush::bounded`) the next draw or dispatch writes a set-2
    /// descriptor (`address`, `range`) at binding `base / 8 + index` and
    /// binds the set (`HeapAddrs::set_root_views`), counting
    /// [`ListCounters::root_view_sets`] / `root_view_writes`; an unchanged
    /// view writes nothing. The push slot is set as by [`Self::set_root_view`]
    /// either way, so a pipeline change that unbounds the view still reads
    /// it. `range` 0: a null descriptor (reads give zeros).
    pub fn set_root_view_range(
        &mut self,
        bind: Bind,
        stage: Stage,
        index: u32,
        address: vk::DeviceAddress,
        range: u64,
    ) {
        let b = bi(bind);
        debug_assert!(
            (index as usize) < MAX_VIEWS,
            "root view past the push block"
        );
        let args = self.st.args.stage(b, stage as usize);
        let i = index as usize;
        if i >= MAX_VIEWS {
            return;
        }
        if args.views[i] != address {
            args.views[i] = address;
            self.st.args_dirty[b] = true;
            self.st.args_dirty_stages[b] |= 1 << (stage as usize);
            self.rv_clean[b] = false;
        }
        // The descriptor is written at the next draw or dispatch that needs it
        // (`root_views_ready`), and only if (address, range) changed there.
        if args.ranges[i] != range {
            args.ranges[i] = range;
            self.rv_clean[b] = false;
            // Wave 30: a room word is in the push block.
            if self.w30 {
                self.st.args_dirty[b] = true;
                self.st.args_dirty_stages[b] |= 1 << (stage as usize);
            }
        }
    }

    pub fn set_targets(&mut self, colors: &[ColorTarget], depth: Option<DepthTarget>) {
        debug_assert!(colors.len() <= MAX_TARGETS, "more than 8 colour targets");
        let colors = &colors[..colors.len().min(MAX_TARGETS)];
        if self.st.colors == colors && self.st.depth == depth {
            return;
        }
        self.flush_dgc();
        self.end_pass(PassEnd::Targets);
        self.st.colors.clear();
        self.st.colors.extend_from_slice(colors);
        self.st.depth = depth;
    }

    pub fn set_viewports(&mut self, v: &[vk::Viewport]) {
        let same = |a: &vk::Viewport, b: &vk::Viewport| {
            (a.x, a.y, a.width, a.height, a.min_depth, a.max_depth)
                == (b.x, b.y, b.width, b.height, b.min_depth, b.max_depth)
        };
        if self.st.viewports.len() != v.len()
            || !self.st.viewports.iter().zip(v).all(|(a, b)| same(a, b))
        {
            self.flush_dgc();
            self.st.viewports.clear();
            self.st.viewports.extend_from_slice(v);
            self.st.dirty |= D_VIEWPORT;
        }
    }

    pub fn set_scissors(&mut self, r: &[vk::Rect2D]) {
        if self.st.scissors != r {
            self.flush_dgc();
            self.st.scissors.clear();
            self.st.scissors.extend_from_slice(r);
            self.st.dirty |= D_SCISSOR;
        }
    }

    pub fn set_topology(&mut self, t: vk::PrimitiveTopology) {
        if self.st.topology != t {
            self.flush_dgc();
            self.st.topology = t;
            self.st.dirty |= D_TOPOLOGY;
        }
    }

    pub fn set_blend_factor(&mut self, f: [f32; 4]) {
        if self.st.blend != f {
            self.flush_dgc();
            self.st.blend = f;
            self.st.dirty |= D_BLEND;
        }
    }

    pub fn set_stencil_ref(&mut self, r: u32) {
        if self.st.stencil_ref != r {
            self.flush_dgc();
            self.st.stencil_ref = r;
            self.st.dirty |= D_STENCIL;
        }
    }

    /// r1z2 (run 1153: the composite had good tables and drew black): the
    /// targets and dynamic state a draw recorded now would use, as text.
    pub fn state_text(&self) -> String {
        let st = &self.st;
        let colors: Vec<String> = st
            .colors
            .iter()
            .map(|c| {
                format!(
                    "{:?} {}x{} image {:?} mip {} layer {}",
                    c.format, c.extent.width, c.extent.height, c.image, c.mip, c.first_layer
                )
            })
            .collect();
        let depth = st.depth.map_or("none".to_string(), |d| {
            format!(
                "{:?} {}x{} image {:?} read_only {}",
                d.format, d.extent.width, d.extent.height, d.image, d.read_only
            )
        });
        let vps: Vec<String> = st
            .viewports
            .iter()
            .map(|v| {
                format!(
                    "({} {} {}x{} depth {}..{})",
                    v.x, v.y, v.width, v.height, v.min_depth, v.max_depth
                )
            })
            .collect();
        let scs: Vec<String> = st
            .scissors
            .iter()
            .map(|r| {
                format!(
                    "({} {} {}x{})",
                    r.offset.x, r.offset.y, r.extent.width, r.extent.height
                )
            })
            .collect();
        format!(
            "colors [{}] depth {depth} viewports [{}] scissors [{}] blend_factor {:?} stencil_ref {} depth_bounds {:?}",
            colors.join(", "),
            vps.join(" "),
            scs.join(" "),
            st.blend,
            st.stencil_ref,
            st.depth_bounds
        )
    }

    /// r1z2: colour target 0's format and extent, if one is bound.
    pub fn color0(&self) -> Option<(vk::Format, vk::Extent2D)> {
        self.st.colors.first().map(|c| (c.format, c.extent))
    }

    /// r1z2: colour target 0 as it is now (after the draws recorded so far)
    /// copied whole into `dst` (tight rows of `texel` bytes), with full
    /// barriers around the copy. False (nothing recorded) without a colour
    /// target or for a `dst` of the wrong size.
    pub fn snapshot_color0(&mut self, dst: vk::Buffer, dst_len: u64, texel: u32) -> bool {
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        let Some(c) = self.st.colors.first().copied() else {
            return false;
        };
        let len = u64::from(c.extent.width) * u64::from(c.extent.height) * u64::from(texel);
        if len == 0 || len != dst_len || self.fail.is_some() {
            return false;
        }
        self.end_pass(PassEnd::Copy);
        let all = [vk::MemoryBarrier2::default()
            .src_stage_mask(S::ALL_COMMANDS)
            .src_access_mask(A::MEMORY_WRITE)
            .dst_stage_mask(S::ALL_COMMANDS)
            .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)];
        let region = [vk::BufferImageCopy2::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .mip_level(c.mip)
                    .base_array_layer(c.first_layer)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width: c.extent.width,
                height: c.extent.height,
                depth: 1,
            })];
        let info = vk::CopyImageToBufferInfo2::default()
            .src_image(c.image)
            .src_image_layout(vk::ImageLayout::GENERAL)
            .dst_buffer(dst)
            .regions(&region);
        // SAFETY: recording outside a pass; the image rests in GENERAL and is
        // held by the list, the buffer is the caller's until the list has run.
        self.queue_barrier(
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_WRITE,
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        );
        self.flush_barrier();
        unsafe {
            self.dev.cmd_copy_image_to_buffer2(self.cb, &info);
        }
        self.queue_barrier(
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_WRITE,
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        );
        true
    }

    pub fn set_depth_bounds(&mut self, min: f32, max: f32) {
        if self.st.depth_bounds != (min, max) {
            self.flush_dgc();
            self.st.depth_bounds = (min, max);
            self.st.dirty |= D_BOUNDS;
        }
    }

    pub fn set_index_buffer(
        &mut self,
        buffer: vk::Buffer,
        offset: u64,
        len: u64,
        ty: vk::IndexType,
    ) {
        let v = Some((buffer, offset, len, ty));
        if self.st.index != v {
            self.st.index = v;
            self.st.dirty |= D_INDEX;
        }
    }

    /// Vertex buffers from `first`: (buffer, offset, len, stride).
    pub fn set_vertex_buffers(&mut self, first: u32, views: &[(vk::Buffer, u64, u64, u64)]) {
        let first = first as usize;
        debug_assert!(
            first + views.len() <= MAX_VERTEX_SLOTS,
            "vertex slot past 31"
        );
        for (i, v) in views
            .iter()
            .enumerate()
            .take(MAX_VERTEX_SLOTS - first.min(MAX_VERTEX_SLOTS))
        {
            let slot = &mut self.st.vertex[first + i];
            if *slot != Some(*v) {
                *slot = Some(*v);
                self.st.vertex_args.put(first + i, *v);
                self.st.dirty |= D_VERTEX;
            }
        }
    }

    /// This recording's sequence number (breadcrumbs name it; the frontend
    /// logs which title list it is).
    pub fn seq(&self) -> u32 {
        self.seq
    }

    /// Wave 12B: the frontend's `VICTORY_VK_RECORD_OPT` for this recording
    /// (an in-run A/B flips it between recordings, never inside one).
    pub fn set_record_opt(&mut self, on: bool) {
        self.record_opt = on;
    }

    /// Wave 28A: the frontend's `VICTORY_VK_W28A_REC_OPT` for this recording
    /// (an in-run A/B flips it between recordings, never inside one).
    pub fn set_w28a(&mut self, on: bool) {
        self.w28a = on;
        self.rv_fast = on && rv_fast_ok(&self.heaps.root_views);
    }

    /// Whether breadcrumbs are on (`Device::crumbs`): only then is
    /// [`Self::tag_calls`] worth calling.
    pub fn crumbs_on(&self) -> bool {
        self.crumbs.is_some()
    }

    /// The next draws and dispatches are named `tag` in a fault report's
    /// breadcrumbs (the frontend gives its shader's hash).
    pub fn tag_calls(&mut self, tag: u64) {
        self.call_tag = tag;
    }

    /// The next draws and dispatches carry the frontend's context `ctx`
    /// (its kept roots and tables) in a fault report's breadcrumbs (r1t).
    pub fn set_call_ctx(&mut self, ctx: u64) {
        self.call_ctx = ctx;
    }

    /// A card-time mark (`card_time`): the time from here to the next mark
    /// is charged to `label`.
    fn card_mark(&mut self, label: u64) {
        if !card_time::on() {
            return;
        }
        let Some(arena) = self.arena.as_mut() else {
            return;
        };
        if arena.marks.is_none() {
            arena.marks = card_time::Marks::new(&self.dev);
        }
        if let Some(m) = arena.marks.as_mut() {
            m.mark(&self.dev, self.cb, label);
        }
    }

    /// `VICTORY_VK_CARD_TIME=steps`: a mark just after a barrier (before
    /// one, NVIDIA's `ALL_COMMANDS` timestamp does not wait for dispatches
    /// still running: `victory-vk-probe`'s `scaling::stamps`).
    #[inline]
    fn card_step(&mut self) {
        if card_time::mode() == card_time::Mode::Steps {
            self.card_mark(card_time::STEP);
        }
    }

    /// `VICTORY_VK_CARD_TIME=steps`: the call just marked dispatches `n`
    /// workgroups.
    #[inline]
    fn card_groups(&mut self, n: u64) {
        if card_time::mode() == card_time::Mode::Steps
            && let Some(m) = self.arena.as_mut().and_then(|a| a.marks.as_mut())
        {
            m.groups(n);
        }
    }

    /// A card-time mark charging the interval after it to the recorder's
    /// own `op` (`card_time::own_op`).
    fn card_mark_op(&mut self, op: crate::sync::CrumbOp) {
        if card_time::on() {
            self.card_mark(card_time::own_op(op));
        }
    }

    /// A breadcrumb before one of the recorder's own writing commands, named
    /// by `op` and `detail` (run 1121).
    fn crumb_op(&mut self, op: crate::sync::CrumbOp, detail: u64) {
        self.seg_work += 1;
        {
            use crate::sync::CrumbOp as O;
            use stage_track::{W_C, W_G, W_X};
            self.w4.note(match op {
                O::WriteValue => W_C | W_X,
                O::ClearColor | O::ClearDepth => W_G | W_X,
                _ => W_X,
            });
        }
        self.card_mark_op(op);
        if let Some(c) = &self.crumbs {
            let m = crate::sync::crumb(self.seq, self.segments.len() as u32, self.calls);
            // SAFETY: recording; the marker is an opaque value the driver
            // keeps and never dereferences.
            unsafe { c.cmd_set_checkpoint(self.cb, m as usize as *const std::ffi::c_void) };
            crate::sync::tag_crumb_op(m, op, detail);
            self.calls += 1;
        }
    }

    /// A breadcrumb before the next draw or dispatch (`Device::crumbs`).
    fn crumb(&mut self) {
        self.seg_work += 1;
        self.w4.note(if self.pass_open {
            stage_track::W_G
        } else {
            stage_track::W_C
        });
        if !self.quiet {
            self.card_mark(self.call_tag);
        }
        if let Some(c) = &self.crumbs {
            let m = crate::sync::crumb(self.seq, self.segments.len() as u32, self.calls);
            // SAFETY: recording; the marker is an opaque value the driver
            // keeps and never dereferences.
            unsafe { c.cmd_set_checkpoint(self.cb, m as usize as *const std::ffi::c_void) };
            crate::sync::tag_crumb(m, self.call_tag);
            if self.call_ctx != 0 {
                crate::sync::tag_crumb_call(m, self.call_ctx);
            }
        }
        self.calls += 1;
    }

    pub fn draw(&mut self, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32) {
        live!(self);
        if self.dgc_try_draw(
            crate::dgc::DrawKind::Draw,
            dgc_rec::DgcAction::Draw {
                vertices,
                instances,
                first_vertex,
                first_instance,
            },
        ) {
            return;
        }
        if self.flush_graphics(false) {
            self.crumb();
            // SAFETY: recording inside the pass with the state emitted above.
            unsafe {
                self.dev
                    .cmd_draw(self.cb, vertices, instances, first_vertex, first_instance)
            };
        }
    }

    pub fn draw_indexed(
        &mut self,
        indices: u32,
        instances: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    ) {
        live!(self);
        if self.dgc_try_draw(
            crate::dgc::DrawKind::DrawIndexed,
            dgc_rec::DgcAction::DrawIndexed {
                indices,
                instances,
                first_index,
                vertex_offset,
                first_instance,
            },
        ) {
            return;
        }
        if self.flush_graphics(true) {
            self.crumb();
            // SAFETY: recording inside the pass with the state emitted above.
            unsafe {
                self.dev.cmd_draw_indexed(
                    self.cb,
                    indices,
                    instances,
                    first_index,
                    vertex_offset,
                    first_instance,
                )
            };
        }
    }

    pub fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        live!(self);
        if !self.hoist_ranges {
            self.may_write = true;
        }
        if self.dgc_try_dispatch(x, y, z) {
            return;
        }
        if self.flush_compute() {
            self.crumb();
            self.card_groups(u64::from(x) * u64::from(y) * u64::from(z));
            if !self.quiet {
                chain_trace::note(|| format!("dispatch {x}x{y}x{z} cb={:?}", self.cb));
            }
            // SAFETY: recording outside a pass with the state emitted above.
            unsafe { self.dev.cmd_dispatch(self.cb, x, y, z) };
        } else {
            chain_trace::note(|| format!("dispatch {x}x{y}x{z} SKIPPED (flush_compute false)"));
        }
    }

    pub fn dispatch_mesh(&mut self, x: u32, y: u32, z: u32) {
        live!(self);
        if !self.hoist_mesh {
            self.may_write = true;
        }
        if self.pool.mesh.is_none() {
            debug_assert!(false, "dispatch_mesh on a card without mesh shaders");
            return;
        }
        if self.dgc_try_draw(
            crate::dgc::DrawKind::Mesh,
            dgc_rec::DgcAction::Mesh { x, y, z },
        ) {
            return;
        }
        if self.flush_graphics(false) {
            self.crumb();
            if let Some(mesh) = self.pool.mesh.as_ref() {
                // SAFETY: recording inside the pass with the state emitted above.
                unsafe { mesh.cmd_draw_mesh_tasks(self.cb, x, y, z) };
            }
        }
    }

    /// One title ExecuteIndirect (spec: vk-lead 12-02, for WP-10; the
    /// contract and bounds are in [`indirect`]). `args` and `count_at` are
    /// device addresses (the frontend resolved them and names their title
    /// ranges with `note_named`); at most `max_count` records of `stride`
    /// bytes.
    ///
    /// 1. `max_count == 0`: nothing (no slot, no entry).
    /// 2. A slot of `max_count` records at `stride` from the arena's
    ///    [`indirect::ClampRing`]s. The arena keeps a list of rings, made on
    ///    demand at `max(1 MiB, the slot's bytes)`, used in order. A full ring
    ///    moves on to the next one, and checkout resets them all. Pool
    ///    `destroy` frees them.
    /// 3. **Hoisted or inline.** Inline once the list has recorded, before
    ///    this call, anything that may write memory or that orders it after
    ///    other work: a dispatch, `dispatch_mesh`, an indirect dispatch or
    ///    mesh call, a copy of any kind, a resolve, a clear, `write_value`,
    ///    `write_timestamp`, or a `wait_value` (the args may come from the work
    ///    the wait orders after). Draws don't count: a pixel-shader write
    ///    feeding a later indirect call in the same list is not something the
    ///    D3D12 path (`victory-gpu/src/indirect.rs`) guarded against, and
    ///    hoisting keeps the render pass open. Otherwise the clamp is hoisted.
    /// 4. **Inline:** end the pass; one `MemoryBarrier2` (`ALL_COMMANDS`
    ///    `MEMORY_WRITE` → `COMPUTE_SHADER` `SHADER_READ`) so the clamp reads
    ///    what the writers wrote (the title's own barrier only reaches the
    ///    indirect stage); then `ClampProgram::record_inline`, which ends with
    ///    its compute → indirect barrier. It binds its own pipeline and
    ///    pushes its own block, so afterwards set the compute pipeline dirty,
    ///    forget the compute heap layout and set `push_owner` to `None` (as
    ///    `write_value` does).
    /// 5. **Hoisted:** the entry's row goes into the arena's host-visible
    ///    clamp table at `finish`, as [`Recorded::hoisted`] (the table grows
    ///    as needed, like the rings, and is reset at checkout).
    ///
    ///    **Part** (Wave 37, [`part_clamps_on`]), in place of inline when
    ///    nothing recorded in the call's part (command buffer) before it may
    ///    write buffer memory (`part_dirty`; storage writes of draws in the
    ///    open pass don't count): the row goes into the table too, in the
    ///    part's batch, which `finish` records in a command buffer of its own
    ///    that the segment's `run` puts just before the part. A draw's pass
    ///    is begun first: a pass the call begins after such writes begins a
    ///    new part ([`Self::ensure_pass_split`]), so its calls are batched
    ///    with no pass break. Wave 38: a pass begun by anything else (a
    ///    plain draw) is never a new part, so a clamped call in it after
    ///    such writes is inline.
    /// 6. The call reads the slot: count at `+0`, records at
    ///    `+ RING_HEADER`.
    ///    - `Draw`: `vkCmdDrawIndirectCount`, after `flush_graphics(false)`.
    ///    - `DrawIndexed`: `vkCmdDrawIndexedIndirectCount`, after
    ///      `flush_graphics(true)`.
    ///    - `DispatchMesh`: `vkCmdDrawMeshTasksIndirectCountEXT`, after
    ///      `flush_graphics(false)` (no mesh device: as `dispatch_mesh`).
    ///    - `Dispatch` and `DispatchSingle`: Vulkan has no counted dispatch, so
    ///      `max_count` `vkCmdDispatchIndirect`s, one per record, after
    ///      `flush_compute`. The clamp program writes empty records
    ///      `(0, 0, 0)` from the count up to `max_count` for these kinds.
    ///
    ///    `maxDrawCount` is `max_count`.
    /// 7. The entry (with its `at`) goes into `clamps`, in call order.
    ///
    /// A failure (ring, table or clamp program) goes into `fail` like the
    /// other calls' failures.
    /// Wave 28: execute a graphics `ExecuteIndirect` (`Draw`, `DrawIndexed`,
    /// `DispatchMesh`) directly against the title's resolved Vulkan buffers
    /// inside the active render pass — zero `end_pass`, zero `ALL_COMMANDS`
    /// full-GPU drain barrier, zero inline clamp compute dispatch, and zero
    /// `begin_rendering` re-open. victory-gpu sends no `DispatchMesh` of an
    /// `ST_DS_…` pipeline here (12-13; Wave 38 `VICTORY_VK_MESH_DIRECT`
    /// sends the others): those mesh arguments are X only (`(X, 0, 0)` from
    /// terrain), which Vulkan runs as no groups, so they go through the clamp.
    pub fn indirect_direct(
        &mut self,
        kind: Indirect,
        args: (vk::Buffer, u64),
        stride: u32,
        max_count: u32,
        count: Option<(vk::Buffer, u64)>,
    ) {
        live!(self);
        if max_count == 0 {
            return;
        }
        if !self.quiet {
            chain_trace::note(|| format!("indirect {kind:?} max {max_count} (direct)"));
        }
        self.seg_work += 1;
        self.w4.note(match kind {
            Indirect::Dispatch | Indirect::DispatchSingle => stage_track::W_C,
            Indirect::Draw | Indirect::DrawIndexed | Indirect::DispatchMesh => stage_track::W_G,
        });
        // T2.6b: arguments may come from a value write just before (the
        // console's command processor runs both in order).
        if !self.deferred_values.is_empty() {
            self.flush_values(FlushWhy::Indirect);
        }
        if kind == Indirect::DispatchMesh && self.pool.mesh.is_none() {
            debug_assert!(false, "indirect mesh call on a card without mesh shaders");
            return;
        }
        // (Counts of 10 s lines, added when the recording ends.)
        self.counts.direct += 1;
        self.crumb();
        let (args_buf, args_off) = args;
        if max_count == 1
            && count.is_none()
            && matches!(
                kind,
                Indirect::Draw | Indirect::DrawIndexed | Indirect::DispatchMesh
            )
        {
            let (dk, dwords) = match kind {
                Indirect::Draw => (crate::dgc::DrawKind::Draw, 4u32),
                Indirect::DrawIndexed => (crate::dgc::DrawKind::DrawIndexed, 5u32),
                Indirect::DispatchMesh => (crate::dgc::DrawKind::Mesh, 3u32),
                _ => unreachable!(),
            };
            if self.dgc_try_draw(
                dk,
                dgc_rec::DgcAction::Indirect {
                    buf: args_buf,
                    offset: args_off,
                    src_va: 0,
                    stride,
                    dwords,
                },
            ) {
                return;
            }
        }
        self.reads_indirect();
        match kind {
            Indirect::Draw | Indirect::DrawIndexed => {
                let indexed = kind == Indirect::DrawIndexed;
                if self.flush_graphics(indexed) {
                    unsafe {
                        match (indexed, count) {
                            (true, Some((cbuf, coff))) => self.dev.cmd_draw_indexed_indirect_count(
                                self.cb, args_buf, args_off, cbuf, coff, max_count, stride,
                            ),
                            (true, None) => self.dev.cmd_draw_indexed_indirect(
                                self.cb, args_buf, args_off, max_count, stride,
                            ),
                            (false, Some((cbuf, coff))) => self.dev.cmd_draw_indirect_count(
                                self.cb, args_buf, args_off, cbuf, coff, max_count, stride,
                            ),
                            (false, None) => self
                                .dev
                                .cmd_draw_indirect(self.cb, args_buf, args_off, max_count, stride),
                        }
                    }
                }
            }
            Indirect::DispatchMesh => {
                if self.flush_graphics(false)
                    && let Some(mesh) = self.pool.mesh.as_ref()
                {
                    unsafe {
                        match count {
                            Some((cbuf, coff)) => mesh.cmd_draw_mesh_tasks_indirect_count(
                                self.cb, args_buf, args_off, cbuf, coff, max_count, stride,
                            ),
                            None => mesh.cmd_draw_mesh_tasks_indirect(
                                self.cb, args_buf, args_off, max_count, stride,
                            ),
                        }
                    }
                }
            }
            Indirect::Dispatch | Indirect::DispatchSingle => {
                debug_assert!(
                    count.is_none(),
                    "indirect_direct dispatch requires no count buffer"
                );
                if count.is_none()
                    && self.dgc_try_dispatch_indirect_batch(args_buf, args_off, stride, max_count)
                {
                    if !self.hoist_ranges {
                        self.may_write = true;
                    }
                    return;
                }
                if self.flush_compute() {
                    for i in 0..u64::from(max_count) {
                        unsafe {
                            self.dev.cmd_dispatch_indirect(
                                self.cb,
                                args_buf,
                                args_off + i * u64::from(stride),
                            )
                        };
                    }
                }
                if !self.hoist_ranges {
                    self.may_write = true;
                }
            }
        }
        self.read_done();
    }

    pub fn indirect(
        &mut self,
        kind: Indirect,
        args: vk::DeviceAddress,
        stride: u32,
        max_count: u32,
        count_at: Option<vk::DeviceAddress>,
        range_clear: bool,
    ) {
        self.indirect_audited(kind, args, stride, max_count, count_at, range_clear, None);
    }

    /// [`Self::indirect`], with the mesh audit (`indirect` module notes):
    /// a `DispatchMesh` call with an `audit` tag gets a slot in the arena's
    /// audit buffer, and its hits reach the sink tagged so once the list has
    /// run. `None` (and any other kind): exactly [`Self::indirect`].
    #[allow(clippy::too_many_arguments)]
    pub fn indirect_audited(
        &mut self,
        kind: Indirect,
        args: vk::DeviceAddress,
        stride: u32,
        max_count: u32,
        count_at: Option<vk::DeviceAddress>,
        range_clear: bool,
        audit: Option<u64>,
    ) {
        live!(self);
        self.flush_dgc();
        if max_count == 0 {
            return;
        }
        chain_trace::note(|| format!("indirect {kind:?} max {max_count}"));
        self.seg_work += 1;
        self.w4.note(match kind {
            Indirect::Dispatch | Indirect::DispatchSingle => stage_track::W_C,
            Indirect::Draw | Indirect::DrawIndexed | Indirect::DispatchMesh => stage_track::W_G,
        });
        // T2.6b: as in `indirect_direct`.
        self.flush_values(FlushWhy::Indirect);
        let mesh = if kind == Indirect::DispatchMesh {
            let Some(mesh) = self.pool.mesh.as_ref() else {
                debug_assert!(false, "indirect mesh call on a card without mesh shaders");
                return;
            };
            Some(mesh.clone())
        } else {
            None
        };
        let dev = self.dev_ref.get();
        let Some(arena) = self.arena.as_mut() else {
            return;
        };
        let (ring_buffer, slot_at, ring) = match arena.ring_slot(dev, stride, max_count) {
            Ok(x) => x,
            Err(e) => {
                self.fail = Some(e);
                return;
            }
        };
        let audit_slot = match audit {
            Some(tag) if kind == Indirect::DispatchMesh => match arena.audit_slot(dev, tag) {
                Ok(slot) => slot,
                Err(e) => {
                    self.fail = Some(e);
                    return;
                }
            },
            _ => 0,
        };
        let audit_base = arena.audit_base();
        let hoisted = !self.may_write && !(hoist_ranges_on() && !range_clear);
        let parts = part_clamps_on();
        // Wave 37/38b: a draw's pass begins here in a fresh part when writes
        // happened in the current part, so every clamped draw in the pass
        // batches into one part clamp before it. If a plain draw already
        // opened the pass while the part was dirty (e.g. terrain/shadow ST_DS
        // draws inside a shared pass), end the pass once and split the part
        // once rather than breaking the pass inline on every single call.
        if !hoisted
            && parts
            && !matches!(kind, Indirect::Dispatch | Indirect::DispatchSingle)
            && self.st.pipeline[GFX].is_some()
            && !(self.compute_list && self.compute_only)
        {
            if self.pass_open && self.part_dirty && self.open_queries == 0 && self.split_due() {
                indirect_vis::SPLITS.learn(self.pass_first);
                self.end_pass(PassEnd::Indirect);
            }
            if !self.pass_open {
                self.ensure_pass_split();
                if self.fail.is_some() {
                    return;
                }
            }
        }
        let (at, diag) = if hoisted {
            (indirect::ClampAt::Hoisted, 0)
        } else if parts && !self.part_dirty {
            (indirect::ClampAt::Part(self.parts.len() as u32), CD_PART)
        } else {
            (indirect::ClampAt::Inline, 1)
        };
        CLAMP_DIAG[diag].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let entry = ClampEntry {
            kind,
            args,
            stride,
            max_count,
            count_at,
            at,
            ring,
            audit: audit_slot,
        };
        if at == indirect::ClampAt::Inline {
            self.end_pass(PassEnd::Indirect);
            // The clamp reads what the writers before it wrote (the title's
            // own barrier only reaches the indirect stage).
            use vk::AccessFlags2 as A;
            use vk::PipelineStageFlags2 as S;
            self.queue_barrier(
                S::ALL_COMMANDS,
                A::MEMORY_WRITE,
                S::COMPUTE_SHADER,
                A::SHADER_READ,
            );
            self.flush_barrier();
            let clamp = match self.pool.clamp(dev) {
                Ok(c) => c,
                Err(e) => {
                    self.fail = Some(e);
                    return;
                }
            };
            clamp.record_inline(&self.dev, self.cb, &entry, audit_base);
            // The clamp bound its own compute pipeline and pushed its own
            // block: the title's compute state and push constants are gone.
            self.st.bound_pipeline[CMP] = vk::Pipeline::null();
            self.st.pipe_dirty[CMP] = true;
            self.st.heap_layout[CMP] = None;
            self.st.push_owner = None;
        }
        self.clamps.push(entry);
        // The call reads the slot: the count at its start, the records after
        // the header.
        let records = slot_at + indirect::RING_HEADER;
        self.crumb();
        match kind {
            Indirect::Draw | Indirect::DrawIndexed => {
                let indexed = kind == Indirect::DrawIndexed;
                if self.flush_graphics(indexed) {
                    // SAFETY: recording inside the pass with the state emitted
                    // above; the ring is the arena's, alive until the list has
                    // run, and the slot holds the clamped count and records.
                    unsafe {
                        if indexed {
                            self.dev.cmd_draw_indexed_indirect_count(
                                self.cb,
                                ring_buffer,
                                records,
                                ring_buffer,
                                slot_at,
                                max_count,
                                stride,
                            );
                        } else {
                            self.dev.cmd_draw_indirect_count(
                                self.cb,
                                ring_buffer,
                                records,
                                ring_buffer,
                                slot_at,
                                max_count,
                                stride,
                            );
                        }
                    }
                }
            }
            Indirect::DispatchMesh => {
                if let Some(mesh) = mesh {
                    if self.flush_graphics(false) {
                        // SAFETY: as the draws above.
                        unsafe {
                            mesh.cmd_draw_mesh_tasks_indirect_count(
                                self.cb,
                                ring_buffer,
                                records,
                                ring_buffer,
                                slot_at,
                                max_count,
                                stride,
                            )
                        };
                    }
                }
                if !hoist_mesh_on() {
                    self.may_write = true;
                }
            }
            Indirect::Dispatch | Indirect::DispatchSingle => {
                if self.flush_compute() {
                    for i in 0..u64::from(max_count) {
                        // SAFETY: recording outside a pass with the state
                        // emitted above; record `i` is inside the slot (the
                        // clamp wrote it, empty past the count).
                        unsafe {
                            self.dev.cmd_dispatch_indirect(
                                self.cb,
                                ring_buffer,
                                records + i * u64::from(stride),
                            )
                        };
                    }
                }
                if !hoist_ranges_on() {
                    self.may_write = true;
                }
            }
        }
    }

    pub fn copy_buffer(&mut self, dst: (vk::Buffer, u64), src: (vk::Buffer, u64), len: u64) {
        live!(self);
        if self.rt_async_pending.is_some() {
            self.rt_async_join(DC_RT_JOIN_COPY);
        }
        self.may_write = true;
        self.part_dirty = true;
        self.end_pass(PassEnd::Copy);
        self.flush_barrier();
        self.crumb_op(crate::sync::CrumbOp::CopyBuffer, dst.1);
        let region = [vk::BufferCopy2::default()
            .src_offset(src.1)
            .dst_offset(dst.1)
            .size(len)];
        let info = vk::CopyBufferInfo2::default()
            .src_buffer(src.0)
            .dst_buffer(dst.0)
            .regions(&region);
        // SAFETY: recording outside a pass; the buffers are alive until the
        // list has run.
        unsafe { self.dev.cmd_copy_buffer2(self.cb, &info) };
    }

    pub fn copy_image(&mut self, dst: vk::Image, src: vk::Image, regions: &[vk::ImageCopy2<'_>]) {
        live!(self);
        let aspects = regions.iter().fold(vk::ImageAspectFlags::empty(), |a, r| {
            a | r.src_subresource.aspect_mask | r.dst_subresource.aspect_mask
        });
        if self.gfx_aspect_refused("copy_image(depth)", aspects) {
            return;
        }
        if !hoist_mesh_on() {
            self.may_write = true;
        }
        self.end_pass(PassEnd::Copy);
        self.clear_discarded_image(dst, aspects);
        self.flush_barrier_images();
        self.crumb_op(crate::sync::CrumbOp::CopyImage, 0);
        let info = vk::CopyImageInfo2::default()
            .src_image(src)
            .src_image_layout(vk::ImageLayout::GENERAL)
            .dst_image(dst)
            .dst_image_layout(vk::ImageLayout::GENERAL)
            .regions(regions);
        // SAFETY: recording outside a pass; the images rest in GENERAL.
        unsafe { self.dev.cmd_copy_image2(self.cb, &info) };
    }

    pub fn copy_buffer_to_image(
        &mut self,
        dst: vk::Image,
        src: vk::Buffer,
        regions: &[vk::BufferImageCopy2<'_>],
    ) {
        live!(self);
        let aspects = regions.iter().fold(vk::ImageAspectFlags::empty(), |a, r| {
            a | r.image_subresource.aspect_mask
        });
        if self.gfx_aspect_refused("copy_buffer_to_image(depth)", aspects) {
            return;
        }
        if !hoist_mesh_on() {
            self.may_write = true;
        }
        self.end_pass(PassEnd::Copy);
        self.clear_discarded_image(dst, aspects);
        self.flush_barrier();
        self.crumb_op(crate::sync::CrumbOp::BufferToImage, 0);
        let info = vk::CopyBufferToImageInfo2::default()
            .src_buffer(src)
            .dst_image(dst)
            .dst_image_layout(vk::ImageLayout::GENERAL)
            .regions(regions);
        // SAFETY: recording outside a pass; the image rests in GENERAL.
        unsafe { self.dev.cmd_copy_buffer_to_image2(self.cb, &info) };
    }

    pub fn copy_image_to_buffer(
        &mut self,
        dst: vk::Buffer,
        src: vk::Image,
        regions: &[vk::BufferImageCopy2<'_>],
    ) {
        live!(self);
        let aspects = regions.iter().fold(vk::ImageAspectFlags::empty(), |a, r| {
            a | r.image_subresource.aspect_mask
        });
        if self.gfx_aspect_refused("copy_image_to_buffer(depth)", aspects) {
            return;
        }
        self.may_write = true;
        self.part_dirty = true;
        self.end_pass(PassEnd::Copy);
        self.flush_barrier();
        self.crumb_op(crate::sync::CrumbOp::ImageToBuffer, 0);
        let info = vk::CopyImageToBufferInfo2::default()
            .src_image(src)
            .src_image_layout(vk::ImageLayout::GENERAL)
            .dst_buffer(dst)
            .regions(regions);
        // SAFETY: recording outside a pass; the image rests in GENERAL.
        unsafe { self.dev.cmd_copy_image_to_buffer2(self.cb, &info) };
    }

    /// MSAA resolve (`ResolveSubresource`).
    pub fn resolve(&mut self, dst: vk::Image, src: vk::Image, regions: &[vk::ImageResolve2<'_>]) {
        live!(self);
        if self.gfx_refused("resolve") {
            return;
        }
        if !hoist_mesh_on() {
            self.may_write = true;
        }
        self.end_pass(PassEnd::Copy);
        let aspects = regions.iter().fold(vk::ImageAspectFlags::empty(), |a, r| {
            a | r.dst_subresource.aspect_mask
        });
        self.clear_discarded_image(dst, aspects);
        self.flush_barrier_images();
        self.crumb_op(crate::sync::CrumbOp::Resolve, 0);
        let info = vk::ResolveImageInfo2::default()
            .src_image(src)
            .src_image_layout(vk::ImageLayout::GENERAL)
            .dst_image(dst)
            .dst_image_layout(vk::ImageLayout::GENERAL)
            .regions(regions);
        // SAFETY: recording outside a pass; the images rest in GENERAL.
        unsafe { self.dev.cmd_resolve_image2(self.cb, &info) };
    }

    /// `ClearRect`s of `rects` over `layers` array layers; no rects: all of `area`.
    fn clear_rects(area: vk::Rect2D, layers: u32, rects: &[vk::Rect2D]) -> Vec<vk::ClearRect> {
        let rect = |rect| vk::ClearRect {
            rect,
            base_array_layer: 0,
            layer_count: layers,
        };
        if rects.is_empty() {
            vec![rect(area)]
        } else {
            rects.iter().map(|&r| rect(r)).collect()
        }
    }

    /// Fills every level and layer of a 32-bit integer storage image (resting
    /// in GENERAL) with `value`, between full barriers: shader writes before
    /// it land first, shader reads after it see it (main 12-03: the ambient
    /// stand-in, `VICTORY_AMBIENT`, after the probe resolve).
    pub fn fill_storage_u32(&mut self, image: vk::Image, value: u32) {
        live!(self);
        if !hoist_mesh_on() {
            self.may_write = true;
        }
        self.end_pass(PassEnd::Copy);
        let all = |src: vk::PipelineStageFlags2, dst: vk::PipelineStageFlags2| {
            vk::MemoryBarrier2::default()
                .src_stage_mask(src)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(dst)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
        };
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .base_mip_level(0)
            .level_count(vk::REMAINING_MIP_LEVELS)
            .base_array_layer(0)
            .layer_count(vk::REMAINING_ARRAY_LAYERS);
        let value = vk::ClearColorValue {
            uint32: [value, 0, 0, 0],
        };
        let rw = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
        self.queue_barrier(
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_WRITE,
            vk::PipelineStageFlags2::CLEAR,
            rw,
        );
        self.flush_barrier_images();
        // SAFETY: recording outside a pass; the image is live for the list
        // and rests in GENERAL.
        unsafe {
            self.dev.cmd_clear_color_image(
                self.cb,
                image,
                vk::ImageLayout::GENERAL,
                &value,
                &[range],
            );
        }
        self.queue_barrier(
            vk::PipelineStageFlags2::CLEAR,
            vk::AccessFlags2::MEMORY_WRITE,
            vk::PipelineStageFlags2::ALL_COMMANDS,
            rw,
        );
    }

    pub fn clear_color(&mut self, target: &ColorTarget, rgba: [f32; 4], rects: &[vk::Rect2D]) {
        self.clear_color_as(target, rgba, rects, None);
    }

    /// Wave 19A: [`Self::clear_color`], and with `image_format` (the format
    /// `target.image` was made with: `Some` asks for it) a whole-target
    /// clear is deferred to the next pass's `CLEAR` load op on the view
    /// ([`PendingClear`]) when that gives the same texels: not inside an
    /// open pass, on a graphics list, and (unless it's a bound target, whose
    /// clear goes by the view's format already) with the view's format the
    /// image's.
    pub fn clear_color_as(
        &mut self,
        target: &ColorTarget,
        rgba: [f32; 4],
        rects: &[vk::Rect2D],
        image_format: Option<vk::Format>,
    ) {
        live!(self);
        if !hoist_mesh_on() {
            self.may_write = true;
        }
        self.clear_discarded_image(target.image, vk::ImageAspectFlags::COLOR);
        self.crumb_op(
            crate::sync::CrumbOp::ClearColor,
            vk::Handle::as_raw(target.image),
        );
        let value = clear_color_value(target.format, rgba);
        let own = self.st.colors.iter().position(|c| c.view == target.view);
        // Wave 17B: only a whole-image clear outside a pass is a compute
        // queue's (`vkCmdClearColorImage`).
        if (own.is_some() || !rects.is_empty()) && self.gfx_refused("clear_color(pass)") {
            return;
        }
        if let Some(image_format) = image_format
            && rects.is_empty()
            && !self.pass_open
            && !self.compute_list
        {
            let pending = PendingClear {
                view: target.view,
                image: target.image,
                format: target.format,
                extent: target.extent,
                mip: target.mip,
                first_layer: target.first_layer,
                layers: target.layers.max(1),
                what: ClearOf::Color(value),
                in_pass: own.is_some(),
            };
            let ok = if own.is_some() {
                // Bound: the clear covers the pass's area and layers; only
                // if those are the whole view.
                let (area, layers) =
                    pass_geometry(&self.st.colors, self.st.depth.as_ref(), self.max_fb);
                area.offset == vk::Offset2D::default()
                    && area.extent == target.extent
                    && layers == pending.layers
            } else {
                image_format == target.format
            };
            if ok {
                self.defer_clear(pending);
                return;
            }
        }
        if let Some(i) = own {
            // One of the pass's own targets: clear inside it.
            self.ensure_pass();
            let att = [vk::ClearAttachment::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .color_attachment(i as u32)
                .clear_value(vk::ClearValue { color: value })];
            let r = Self::clear_rects(self.pass_area, self.pass_layers, rects);
            // SAFETY: recording inside the pass; attachment `i` is bound.
            unsafe { self.dev.cmd_clear_attachments(self.cb, &att, &r) };
            self.pass_work += 1;
            return;
        }
        self.end_pass(PassEnd::Clear);
        self.flush_barrier_images();
        if rects.is_empty() {
            let range = vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .base_mip_level(target.mip)
                .level_count(1)
                .base_array_layer(target.first_layer)
                .layer_count(target.layers);
            // SAFETY: recording outside a pass; the image rests in GENERAL.
            unsafe {
                self.dev.cmd_clear_color_image(
                    self.cb,
                    target.image,
                    vk::ImageLayout::GENERAL,
                    &value,
                    &[range],
                )
            };
            #[cfg(test)]
            self.fence_log.push(FenceEv::Clear);
            self.fence_clears(crate::sync::clear_src(false, false));
            return;
        }
        // Rects can't be expressed by an image clear: a pass on this target alone.
        self.stages.pass_began(false);
        self.last_emitted_barrier = None;
        let (area, layers) = begin_rendering(
            &self.dev,
            self.cb,
            std::slice::from_ref(target),
            None,
            self.max_fb,
            &LoadOps::NONE,
            &DontCareOps::NONE,
        );
        let att = [vk::ClearAttachment::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .color_attachment(0)
            .clear_value(vk::ClearValue { color: value })];
        let r = Self::clear_rects(area, layers, rects);
        // SAFETY: recording inside the pass begun above, which ends here.
        unsafe {
            self.dev.cmd_clear_attachments(self.cb, &att, &r);
            self.dev.cmd_end_rendering(self.cb);
        }
        #[cfg(test)]
        self.fence_log.push(FenceEv::Clear);
        self.fence_clears(crate::sync::clear_src(false, true));
    }

    pub fn clear_depth(
        &mut self,
        target: &DepthTarget,
        depth: Option<f32>,
        stencil: Option<u8>,
        rects: &[vk::Rect2D],
    ) {
        self.clear_depth_as(target, depth, stencil, rects, false);
    }

    /// Wave 19A: [`Self::clear_depth`], and with `defer` a whole-target clear
    /// is deferred to the next pass's `CLEAR` load op on the view
    /// ([`PendingClear`]): not inside an open pass, and for a bound target
    /// only if the pass would cover the whole view.
    pub fn clear_depth_as(
        &mut self,
        target: &DepthTarget,
        depth: Option<f32>,
        stencil: Option<u8>,
        rects: &[vk::Rect2D],
        defer: bool,
    ) {
        live!(self);
        if self.gfx_refused("clear_depth") {
            return;
        }
        if !hoist_mesh_on() {
            self.may_write = true;
        }
        // Its image (run 1122: the device was lost while a depth clear ran).
        self.crumb_op(
            crate::sync::CrumbOp::ClearDepth,
            vk::Handle::as_raw(target.image),
        );
        let has = ds_aspects(target.format);
        let mut aspect = vk::ImageAspectFlags::empty();
        if depth.is_some() {
            aspect |= vk::ImageAspectFlags::DEPTH & has;
        }
        if stencil.is_some() {
            aspect |= vk::ImageAspectFlags::STENCIL & has;
        }
        if aspect.is_empty() {
            return;
        }
        self.clear_discarded_image(target.image, aspect);
        let value = vk::ClearDepthStencilValue {
            depth: depth.unwrap_or(0.0),
            stencil: u32::from(stencil.unwrap_or(0)),
        };
        let bound = self.st.depth.is_some_and(|d| d.view == target.view);
        if defer && rects.is_empty() && !self.pass_open {
            let pending = PendingClear {
                view: target.view,
                image: target.image,
                format: target.format,
                extent: target.extent,
                mip: target.mip,
                first_layer: target.first_layer,
                layers: target.layers.max(1),
                what: ClearOf::Depth(aspect, value),
                in_pass: bound,
            };
            let ok = !bound || {
                let (area, layers) =
                    pass_geometry(&self.st.colors, self.st.depth.as_ref(), self.max_fb);
                area.offset == vk::Offset2D::default()
                    && area.extent == target.extent
                    && layers == pending.layers
            };
            if ok {
                self.defer_clear(pending);
                return;
            }
        }
        if bound {
            self.ensure_pass();
            let att = [vk::ClearAttachment::default()
                .aspect_mask(aspect)
                .clear_value(vk::ClearValue {
                    depth_stencil: value,
                })];
            let r = Self::clear_rects(self.pass_area, self.pass_layers, rects);
            // SAFETY: recording inside the pass, whose depth target this is.
            unsafe { self.dev.cmd_clear_attachments(self.cb, &att, &r) };
            self.pass_work += 1;
            return;
        }
        self.end_pass(PassEnd::Clear);
        self.flush_barrier_images();
        if rects.is_empty() {
            let range = vk::ImageSubresourceRange::default()
                .aspect_mask(aspect)
                .base_mip_level(target.mip)
                .level_count(1)
                .base_array_layer(target.first_layer)
                .layer_count(target.layers);
            // SAFETY: recording outside a pass; the image rests in GENERAL.
            unsafe {
                self.dev.cmd_clear_depth_stencil_image(
                    self.cb,
                    target.image,
                    vk::ImageLayout::GENERAL,
                    &value,
                    &[range],
                )
            };
            #[cfg(test)]
            self.fence_log.push(FenceEv::Clear);
            self.fence_clears(crate::sync::clear_src(true, false));
            return;
        }
        self.stages.pass_began(false);
        self.last_emitted_barrier = None;
        let (area, layers) = begin_rendering(
            &self.dev,
            self.cb,
            &[],
            Some(target),
            self.max_fb,
            &LoadOps::NONE,
            &DontCareOps::NONE,
        );
        let att = [vk::ClearAttachment::default()
            .aspect_mask(aspect)
            .clear_value(vk::ClearValue {
                depth_stencil: value,
            })];
        let r = Self::clear_rects(area, layers, rects);
        // SAFETY: recording inside the pass begun above, which ends here.
        unsafe {
            self.dev.cmd_clear_attachments(self.cb, &att, &r);
            self.dev.cmd_end_rendering(self.cb);
        }
        #[cfg(test)]
        self.fence_log.push(FenceEv::Clear);
        self.fence_clears(crate::sync::clear_src(true, true));
    }

    /// Every write before is seen by every access after (main 12-04: the
    /// copies between a depth texture and its colour twin). Ends an open pass.
    pub fn full_barrier(&mut self) {
        live!(self);
        chain_trace::note(|| "full barrier (ours)".to_string());
        self.counts.drain[3] += 1;
        self.end_pass(PassEnd::Barrier);
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        self.queue_barrier(
            S::ALL_COMMANDS,
            A::MEMORY_WRITE,
            S::ALL_COMMANDS,
            A::MEMORY_READ | A::MEMORY_WRITE,
        );
        self.pending_src |= SRC_FULL;
        self.flush_values(FlushWhy::Other);
    }

    /// A device-local buffer of at least `len` bytes (`TRANSFER_SRC |
    /// TRANSFER_DST`) for a copy that goes through a buffer inside this
    /// recording (a depth plane between two formats, r1z2), in place of host
    /// staging: the card's own memory, not the bus both ways. Held until the
    /// list has run (the arena goes back to the pool). One buffer serves the
    /// recording's trips in turn: handing it out again queues the barrier
    /// that orders the earlier trip's reads of it before the next one's
    /// writes. The caller orders its write and read of it
    /// ([`Self::own_barrier`]). `None`: none could be made (use staging).
    pub fn trip_buffer(&mut self, len: u64) -> Option<vk::Buffer> {
        if self.fail.is_some() {
            return None;
        }
        if let Some((b, size)) = self.trip
            && size >= len
        {
            if self.trip_used {
                // Write-after-read of the buffer: an execution dependency.
                use vk::AccessFlags2 as A;
                use vk::PipelineStageFlags2 as S;
                self.end_pass(PassEnd::Copy);
                self.queue_barrier(S::ALL_TRANSFER, A::NONE, S::ALL_TRANSFER, A::NONE);
            }
            self.trip_used = true;
            return Some(b);
        }
        let dev = self.dev_ref.get();
        let arena = self.arena.as_mut()?;
        let buf = self.pool.trip(dev, len)?;
        let out = (buf.buffer, buf.size);
        arena.trips.push(buf);
        self.trip = Some(out);
        self.trip_used = true;
        Some(out.0)
    }

    /// A barrier between two of the frontend's own commands whose stages and
    /// accesses it knows (T2.6(1): the twin copies' staging round trips):
    /// `(ss, sa) -> (ds, da)`; a [`Self::full_barrier`] when
    /// `VICTORY_VK_BARRIER_OPT=0`. Ends an open pass.
    pub fn own_barrier(
        &mut self,
        ss: vk::PipelineStageFlags2,
        sa: vk::AccessFlags2,
        ds: vk::PipelineStageFlags2,
        da: vk::AccessFlags2,
    ) {
        if !barrier_opt_on() {
            self.full_barrier();
            return;
        }
        live!(self);
        self.end_pass(PassEnd::Barrier);
        self.counts.drain[DC_NARROWED] += 1;
        self.queue_barrier(ss, sa, ds, da);
    }

    /// Main 12-04: converts `pairs` pairs of 16-bit unorm depths at `half`
    /// to 24-bit ones (a D24 aspect's buffer layout, one per uint) at `full`
    /// if `to_full`, else back (`programs::DEPTH24`). The caller orders it
    /// with barriers ([`Self::full_barrier`]). False if the program could
    /// not be made.
    pub fn depth24(
        &mut self,
        half: vk::DeviceAddress,
        full: vk::DeviceAddress,
        pairs: u32,
        to_full: bool,
    ) -> bool {
        self.depth24_as(half, full, pairs, to_full, false)
    }

    /// AMD blocker 2: [`Self::depth24`] with the full side's depths as f32
    /// if `full_f32` (a D24 plane made as D32S8: `programs::DEPTH24F`, D24's
    /// steps exactly), else 24-bit unorms (`programs::DEPTH24`, as before).
    pub fn depth24_as(
        &mut self,
        half: vk::DeviceAddress,
        full: vk::DeviceAddress,
        pairs: u32,
        to_full: bool,
        full_f32: bool,
    ) -> bool {
        self.depth24_mode(half, full, pairs, u32::from(to_full), full_f32)
    }

    /// AMD blocker 2: converts `words` raw D24 depths at `at` in place, to
    /// the D24S8 fallback's f32 depths if `to_f32` (24-bit unorms, the top
    /// 8 bits ignored: `fmt::unorm24_to_f32`), else back
    /// (`fmt::f32_to_unorm24`, the top 8 bits 0): what a D24 depth aspect
    /// copied through a buffer holds on a card with D24S8, from or for a
    /// D32S8 one's (`programs::DEPTH24F` modes 2 and 3). Ordered by the
    /// caller's barriers; false if the program could not be made.
    pub fn d24_raw_f32(&mut self, at: vk::DeviceAddress, words: u32, to_f32: bool) -> bool {
        self.depth24_mode(0, at, words, if to_f32 { 2 } else { 3 }, true)
    }

    fn depth24_mode(
        &mut self,
        half: vk::DeviceAddress,
        full: vk::DeviceAddress,
        pairs: u32,
        mode: u32,
        full_f32: bool,
    ) -> bool {
        if self.fail.is_some() {
            return false;
        }
        let p = if full_f32 {
            depth24f(&self.dev)
        } else {
            depth24(&self.dev)
        };
        let Some(p) = p else {
            return false;
        };
        self.may_write = true;
        self.part_dirty = true;
        self.end_pass(PassEnd::Copy);
        self.flush_barrier();
        self.seg_work += 1;
        self.w4.note(stage_track::W_C);
        let groups = pairs.div_ceil(64).max(1);
        let (x, y) = (groups.min(65_535), groups.div_ceil(65_535));
        let mut push = [0u8; DEPTH24_PUSH as usize];
        push[0..8].copy_from_slice(&half.to_le_bytes());
        push[8..16].copy_from_slice(&full.to_le_bytes());
        push[16..20].copy_from_slice(&pairs.to_le_bytes());
        push[20..24].copy_from_slice(&mode.to_le_bytes());
        // SAFETY: recording outside a pass; our pipeline and layout.
        unsafe {
            self.dev
                .cmd_bind_pipeline(self.cb, vk::PipelineBindPoint::COMPUTE, p.pipeline);
            self.dev
                .cmd_push_constants(self.cb, p.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
            self.dev.cmd_dispatch(self.cb, x, y, 1);
        }
        // Our pipeline and push block replaced the title's compute state.
        self.st.bound_pipeline[CMP] = vk::Pipeline::null();
        self.st.pipe_dirty[CMP] = true;
        self.st.heap_layout[CMP] = None;
        self.st.push_owner = None;
        true
    }

    pub fn barrier(&mut self, b: &[ConsoleBarrier]) {
        self.barrier_scoped(b, false);
    }

    /// A console pipeline sync, `SyncBottomOfPipeX` / `SyncTopOfPipeX`
    /// (`D3D12XBOX_SYNC_FLAGS`; main 12-12). The title orders work with
    /// these as well as with barriers: between the exposure chain's
    /// histogram clear and the pass that adds into it there is only a
    /// `CS_PARTIAL_FLUSH`, and with nothing recorded for it the two
    /// dispatches overlapped on ~10% of frames (an empty histogram, the
    /// DLSS brightness flash, runs 2199-2204). On the console the waits are
    /// the partial flushes (`CS`/`VS`/`PS`), the colour and depth block
    /// flushes (their writes done), `SYNC_CPDMA` (the command processor's
    /// copies) and `IDLE` (everything); the cache flags only say which
    /// caches to write back or drop, which a Vulkan memory dependency
    /// covers. So: a barrier from the stages waited for, every write made
    /// visible to everything after; nothing when only cache flags are set.
    /// Ends an open pass. `VICTORY_VK_CONSOLE_SYNC=0` records nothing (the
    /// old behaviour, for A/B).
    pub fn console_sync(&mut self, flags: u32) {
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        live!(self);
        static ON: OnceLock<bool> = OnceLock::new();
        let on = *ON.get_or_init(|| {
            let on = std::env::var("VICTORY_VK_CONSOLE_SYNC").as_deref() != Ok("0");
            tracing::info!(
                on,
                "vk VICTORY_VK_CONSOLE_SYNC (console pipeline syncs recorded as barriers)"
            );
            on
        });
        const CS_PARTIAL: u32 = 0x0010_0000;
        const VS_PARTIAL: u32 = 0x0020_0000;
        const PS_PARTIAL: u32 = 0x0040_0000;
        const COLOR_DATA: u32 = 0x0004_0000;
        const COLOR_META: u32 = 0x0800_0000;
        const DEPTH_DATA: u32 = 0x0008_0000;
        const DEPTH_META: u32 = 0x1000_0000;
        const CPDMA: u32 = 0x0002_0000;
        const IDLE: u32 = 0x8000_0000;
        let mut ss = S::NONE;
        if flags & CS_PARTIAL != 0 {
            ss |= S::COMPUTE_SHADER;
        }
        if flags & VS_PARTIAL != 0 {
            ss |= S::PRE_RASTERIZATION_SHADERS;
        }
        if flags & PS_PARTIAL != 0 {
            ss |= S::FRAGMENT_SHADER;
        }
        if flags & (COLOR_DATA | COLOR_META) != 0 {
            ss |= S::COLOR_ATTACHMENT_OUTPUT;
        }
        if flags & (DEPTH_DATA | DEPTH_META) != 0 {
            ss |= S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS;
        }
        if flags & CPDMA != 0 {
            ss |= S::ALL_TRANSFER;
        }
        if flags & IDLE != 0 {
            ss = S::ALL_COMMANDS;
        }
        let in_pass = self.pass_open;
        chain_trace::note(|| {
            format!("console sync {flags:#x} -> src {ss:?} (pass open {in_pass}, on {on})")
        });
        let kind = if ss.is_empty() {
            0
        } else if !on {
            1
        } else if in_pass {
            3
        } else {
            2
        };
        self.counts.sync[kind] += 1;
        if kind < 2 {
            return;
        }
        self.end_pass(PassEnd::Barrier);
        self.queue_barrier(
            ss,
            A::MEMORY_WRITE,
            S::ALL_COMMANDS,
            A::MEMORY_READ | A::MEMORY_WRITE,
        );
        self.pending_src |= SRC_TITLE;
        self.flush_values(FlushWhy::Title);
    }

    /// A title barrier; `textures_only`: the frontend knows every part of it
    /// orders texture memory only (enhanced `TEXTURE` groups, transitions and
    /// UAV barriers of textures; never a buffer, global, aliasing or unknown
    /// one). Then, under [`barrier_narrow_on`], queued value writes (buffer
    /// memory, T2.6b) stay queued instead of being flushed behind an
    /// `ALL_COMMANDS` pre-barrier merged into this one (T2.6c).
    pub fn barrier_scoped(&mut self, b: &[ConsoleBarrier], textures_only: bool) {
        live!(self);
        let block = crate::sync::console_block_on();
        let flush = block && crate::sync::console_flush_on();
        let dirty = if flush { self.shader_dirty } else { 0 };
        let dep = Tracker::dependency_dirty(b, block, flush, dirty);
        chain_trace::note(|| {
            format!("title barrier {b:?} textures_only={textures_only} dirty={dirty} -> {dep:?}")
        });
        // Objective 1: on the console a barrier with a `SyncBefore` blocks
        // the ME behind the value-write packets before it, whatever its
        // type, so a texture-only one keeps values queued only without one.
        let keep_values =
            textures_only && barrier_narrow_on() && !(flush && Tracker::has_source(b));
        // A read-to-read barrier records nothing: the pass stays open.
        if let Some((ss, sa, mut ds, da)) = dep {
            if crate::sync::console_block_narrow_on()
                && !self.stages.unknown
                && !self.stages.gfx
                && ds.contains(vk::PipelineStageFlags2::ALL_COMMANDS)
                && !b.is_empty()
                && b.iter().all(|x| matches!(x, ConsoleBarrier::Uav { .. }))
            {
                ds = vk::PipelineStageFlags2::COMPUTE_SHADER
                    | vk::PipelineStageFlags2::ALL_TRANSFER
                    | vk::PipelineStageFlags2::DRAW_INDIRECT;
            }
            let values_ok = self.deferred_values.is_empty() || keep_values;
            if stage_track::w4_drop_on()
                && !self.stages.unknown
                && self.pending_barrier.is_none()
                && values_ok
            {
                let mut st = self.stages;
                let (emit_dep, _) = st.emit(barrier_opt_on(), (ss, sa, ds, da));
                let mut owed = self.owed;
                let actual = owed.barrier(
                    indirect_vis::on(),
                    emit_dep,
                    self.read_next,
                    self.read_feats,
                );
                if self.w4.judge(actual, self.seg_work).droppable {
                    self.counts.drain[DC_W4_DROPPABLE] += 1;
                    self.counts.drain[DC_DROPPED] += 1;
                    chain_trace::note(|| {
                        format!("DROP w4-droppable title barrier before pass end: {actual:?}")
                    });
                    return;
                }
            }
            // GPU Wave 1B: defer non-attachment barriers (compute/copy/RT-build
            // globals or non-attachment transfer transitions) into
            // `pending_barrier` while a render pass is open, avoiding
            // unnecessary `vkCmdEndRendering` + `vkCmdBeginRendering`.
            if self.pass_open {
                if self.pending_clears.is_empty() && stage_track::defer_non_att_barrier_on() {
                    if !values_ok {
                        self.counts.drain[DC_NAB_VALUES] += 1;
                    } else {
                        match classify_non_att_deferrable_for_pass(
                            b,
                            &self.st.colors,
                            self.st.depth.as_ref(),
                        ) {
                            PassBarrierDefer::Always => {
                                self.shader_dirty &= !crate::sync::shader_writes_covered(ss, sa);
                                self.merge_pending((ss, sa, ds, da));
                                self.pending_src |= SRC_TITLE;
                                self.counts.drain[DC_NON_ATT_DEFERRED] += 1;
                                return;
                            }
                            PassBarrierDefer::BeforeIndirect => {
                                self.shader_dirty &= !crate::sync::shader_writes_covered(ss, sa);
                                self.merge_pending((ss, sa, ds, da));
                                self.pending_src |= SRC_TITLE;
                                self.deferred_indirect_barrier = true;
                                self.counts.drain[DC_NON_ATT_DEFERRED] += 1;
                                self.counts.drain[DC_NON_ATT_IND_DEFERRED] += 1;
                                return;
                            }
                            PassBarrierDefer::No => {
                                let idx = non_att_reject_counter(
                                    b,
                                    &self.st.colors,
                                    self.st.depth.as_ref(),
                                );
                                self.counts.drain[idx] += 1;
                            }
                        }
                    }
                } else {
                    let idx = non_att_reject_counter(b, &self.st.colors, self.st.depth.as_ref());
                    self.counts.drain[idx] += 1;
                }
            }
            if self.rt_async_pending.is_some()
                && !crate::rt::cross_list_async_on()
                && barrier_mentions_rt(b)
            {
                self.rt_async_join(DC_RT_JOIN_BAR);
            }
            self.end_pass(PassEnd::Barrier);
            self.queue_barrier(ss, sa, ds, da);
            self.pending_src |= SRC_TITLE;
            if keep_values {
                if !self.deferred_values.is_empty() {
                    self.counts.drain[DC_VALUE_KEPT] += 1;
                }
            } else {
                self.flush_values(FlushWhy::Title);
            }
        } else if flush
            && !keep_values
            && !self.deferred_values.is_empty()
            && Tracker::has_source(b)
        {
            // Objective 1: no shader writes outstanding, but the console's
            // BlockME still waits for the value writes queued before it.
            self.flush_values(FlushWhy::Title);
        }
    }

    /// [`Self::barrier`] for a title barrier recorded right after
    /// [`Self::alias_discard_images`] with nothing in between (the caller
    /// knows): under [`barrier_opt_on`] it records nothing, as the discard's
    /// `ALL_COMMANDS` -> `ALL_COMMANDS` memory barrier already orders and
    /// makes visible everything this one would. True if it was dropped.
    pub fn barrier_after_discard(&mut self, b: &[ConsoleBarrier]) -> bool {
        self.barrier_after_discard_scoped(b, false)
    }

    /// [`Self::barrier_after_discard`] with [`Self::barrier_scoped`]'s
    /// `textures_only`. The discard keeps queued value writes queued under
    /// [`barrier_narrow_on`], so a barrier that is not texture-only is
    /// recorded (and flushes them) while any are queued.
    pub fn barrier_after_discard_scoped(
        &mut self,
        b: &[ConsoleBarrier],
        textures_only: bool,
    ) -> bool {
        if self.fail.is_some() {
            return false;
        }
        // Queued value writes are never left behind a sourced barrier under
        // the console flush (Objective 1, as in `barrier_scoped`).
        let flush = crate::sync::console_block_on() && crate::sync::console_flush_on();
        let values_ok = self.deferred_values.is_empty()
            || (textures_only && !(flush && Tracker::has_source(b)));
        if barrier_opt_on()
            && values_ok
            && self.pending_barrier.is_none()
            && self.pending_clears.is_empty()
            && !self.pass_open
        {
            if Tracker::dependency(b).is_some() {
                // The discard's ALL_COMMANDS barrier cleared `shader_dirty`.
                self.counts.drain[DC_DROPPED] += 1;
            }
            chain_trace::note(|| format!("title barrier DROPPED after a discard {b:?}"));
            return true;
        }
        self.barrier_scoped(b, textures_only);
        false
    }

    /// Transitions aliased render/depth/UAV targets from `UNDEFINED -> GENERAL`
    /// so hardware compression (DCC / fast-clear metadata) from a previous
    /// aliased owner of the same physical tiles is cleanly invalidated.
    ///
    /// The same `vkCmdPipelineBarrier2` carries a global `ALL_COMMANDS`
    /// memory dependency (image barriers only make their own image's memory
    /// visible; [`Self::barrier_after_discard`] drops the title barrier after
    /// this on the strength of it) and, under [`barrier_narrow_on`], the
    /// pending memory barrier, in place of a barrier of its own just before;
    /// queued value writes stay queued then (images only: T2.6c).
    pub fn alias_discard_images(&mut self, imgs: &[(vk::Image, vk::ImageAspectFlags)]) {
        self.alias_discard_images_inner(
            imgs.iter()
                .map(|&(i, a)| (i, a, a.contains(vk::ImageAspectFlags::COLOR))),
        );
    }

    /// [`Self::alias_discard_images`] with an explicit `may_uav_write` flag per
    /// image so non-`STORAGE` color targets can retain their `LOAD_OP_DONT_CARE`
    /// eligibility across compute dispatches.
    pub fn alias_discard_images_typed(&mut self, imgs: &[(vk::Image, vk::ImageAspectFlags, bool)]) {
        self.alias_discard_images_inner(imgs.iter().copied());
    }

    fn alias_discard_images_inner(
        &mut self,
        imgs: impl IntoIterator<Item = (vk::Image, vk::ImageAspectFlags, bool)> + Clone,
    ) {
        live!(self);
        let list: Vec<(vk::Image, vk::ImageAspectFlags, bool)> = imgs.into_iter().collect();
        if list.is_empty() {
            return;
        }
        let imgs = &list;
        self.end_pass(PassEnd::Barrier);
        chain_trace::note(|| {
            format!(
                "alias discard of {} images (pending barrier {:?} merged)",
                imgs.len(),
                self.pending_barrier
            )
        });
        // Wave 19A: clears deferred before the discard land before it.
        self.flush_clears();
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        // (Not one of them for indirect reads: owed.)
        const FULL: Dep = (
            S::ALL_COMMANDS,
            A::MEMORY_WRITE,
            S::ALL_COMMANDS,
            A::from_raw(A::MEMORY_READ.as_raw() | A::MEMORY_WRITE.as_raw()),
        );
        let to = self.exact(FULL).3;
        let mut mem: [vk::MemoryBarrier2<'_>; 2] = [vk::MemoryBarrier2::default()
            .src_stage_mask(S::ALL_COMMANDS)
            .src_access_mask(A::MEMORY_WRITE)
            .dst_stage_mask(S::ALL_COMMANDS)
            .dst_access_mask(to); 2];
        let mut n_mem = 1;
        if barrier_narrow_on() {
            if !self.deferred_values.is_empty() {
                self.counts.drain[DC_VALUE_KEPT] += 1;
            }
            if let Some(want) = self.pending_barrier.take() {
                self.pending_src = 0;
                let (dep, narrowed) = self.stages.emit(barrier_opt_on(), want);
                self.count_narrow(narrowed);
                let (ss, sa, ds, da) = self.exact(dep);
                self.counts.drain[DC_COALESCED] += 1;
                // Kept beside the global one: it may name the host stage
                // (value writes), which `ALL_COMMANDS` does not cover.
                mem[1] = vk::MemoryBarrier2::default()
                    .src_stage_mask(ss)
                    .src_access_mask(sa)
                    .dst_stage_mask(ds)
                    .dst_access_mask(da);
                n_mem = 2;
            }
        } else {
            self.flush_barrier();
        }
        let barriers: Vec<vk::ImageMemoryBarrier2<'_>> = imgs
            .iter()
            .map(|&(image, aspect_mask, _)| {
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(S::ALL_COMMANDS)
                    .src_access_mask(A::MEMORY_WRITE)
                    .dst_stage_mask(S::ALL_COMMANDS)
                    .dst_access_mask(to)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(image)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask,
                        base_mip_level: 0,
                        level_count: vk::REMAINING_MIP_LEVELS,
                        base_array_layer: 0,
                        layer_count: vk::REMAINING_ARRAY_LAYERS,
                    })
            })
            .collect();
        let dep = vk::DependencyInfo::default()
            .memory_barriers(&mem[..n_mem])
            .image_memory_barriers(&barriers);
        // SAFETY: `self.cb` is recording outside a render pass and every image
        // is kept alive by the caller's list holds until submission completes.
        unsafe { self.dev.cmd_pipeline_barrier2(self.cb, &dep) };
        self.card_step();
        self.seg_work += 1;
        {
            use vk::AccessFlags2 as A;
            use vk::PipelineStageFlags2 as S;
            self.w4.emitted(
                (
                    S::ALL_COMMANDS,
                    A::MEMORY_WRITE,
                    S::ALL_COMMANDS,
                    A::MEMORY_READ | A::MEMORY_WRITE,
                ),
                self.seg_work,
            );
        }
        self.counts.drain[DC_DISCARDS] += 1;
        self.counts.drain[DC_SRC_ALL] += 1;
        // Every stage and write before it is waited for and made visible:
        // later barriers chain from here (T2.6(1)).
        self.stages = StageTrack::COVERED;
        self.shader_dirty = 0;
        if discard_load_dont_care_on() {
            for &(image, aspect_mask, may_uav_write) in imgs {
                self.note_discarded_image(image, aspect_mask, may_uav_write);
            }
        }
    }

    /// Zero-clears aliased colour images immediately after a takeover discard
    /// (`alias_discard_images`), preventing stale raw bytes from previous
    /// aliased targets from decoding as NaN/Inf/neon fringes in float HDR
    /// formats (`dxgi=10`, `dxgi=26`). Valid on both graphics and compute queues.
    pub fn alias_clear_color_images(&mut self, imgs: &[vk::Image]) {
        live!(self);
        if imgs.is_empty() {
            return;
        }
        self.end_pass(PassEnd::Barrier);
        for &img in imgs {
            self.clear_discarded_image(img, vk::ImageAspectFlags::COLOR);
        }
        let range = [vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: vk::REMAINING_MIP_LEVELS,
            base_array_layer: 0,
            layer_count: vk::REMAINING_ARRAY_LAYERS,
        }];
        let zero = vk::ClearColorValue {
            float32: [0.0, 0.0, 0.0, 0.0],
        };
        for &image in imgs {
            // SAFETY: caller just transitioned each image to GENERAL outside a
            // render pass, and every texture carries TRANSFER_DST.
            unsafe {
                self.dev.cmd_clear_color_image(
                    self.cb,
                    image,
                    vk::ImageLayout::GENERAL,
                    &zero,
                    &range,
                );
            }
        }
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        let (ss, sa, ds, da) = self.exact((
            S::CLEAR,
            A::TRANSFER_WRITE,
            S::ALL_COMMANDS,
            A::MEMORY_READ | A::MEMORY_WRITE,
        ));
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(ss)
            .src_access_mask(sa)
            .dst_stage_mask(ds)
            .dst_access_mask(da)];
        let dep = vk::DependencyInfo::default().memory_barriers(&mb);
        // SAFETY: recording outside a render pass.
        unsafe { self.dev.cmd_pipeline_barrier2(self.cb, &dep) };
        self.card_step();
        self.seg_work += 1;
        self.w4.emitted((ss, sa, ds, da), self.seg_work);
        self.stages = StageTrack::COVERED;
        self.shader_dirty = 0;
        self.last_emitted_barrier = None;
    }

    /// `write32` / `write64`: the card writes `w.value` at `w.gpu` after the
    /// work before it (one aligned store by the [`ValueWriter`], visible to
    /// the host); recorded in the segment's `writes`, and its title range
    /// `[address, address + 4 or 8)` goes into `gpu_writes` and `named`.
    /// An open render pass is ended and later begun again with `LOAD`.
    pub fn write_value(&mut self, w: ValueWrite) {
        live!(self);
        self.flush_dgc();
        // Stores to one address stay in title order.
        self.flush_values(FlushWhy::Other);
        self.counts.drain[4] += 1;
        self.may_write = true;
        self.part_dirty = true;
        self.end_pass(PassEnd::Value);
        self.crumb_op(crate::sync::CrumbOp::WriteValue, w.gpu);
        // The store comes after the work before it, and orders against the
        // next store (two writes to one address stay in order) and the work
        // after it.
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        self.queue_barrier(
            S::ALL_COMMANDS,
            A::MEMORY_WRITE,
            S::COMPUTE_SHADER,
            A::SHADER_READ | A::SHADER_WRITE,
        );
        self.pending_src |= SRC_VALUE;
        self.flush_barrier();
        self.writer
            .record(&self.dev, self.cb, w.gpu, w.value, w.wide);
        // Also to the host: the submitter's watcher reads written values in
        // memory to release held waits (submit.rs).
        if value_post_narrow_on() {
            self.queue_barrier(
                S::COMPUTE_SHADER,
                A::SHADER_WRITE,
                VALUE_READERS.0,
                VALUE_READERS.1,
            );
        } else {
            self.queue_barrier(
                S::COMPUTE_SHADER,
                A::SHADER_WRITE,
                S::ALL_COMMANDS | S::HOST,
                A::MEMORY_READ | A::MEMORY_WRITE | A::HOST_READ,
            );
        }
        self.pending_src |= SRC_VALUE;
        // The helper bound its compute pipeline and layout and pushed its own
        // block: the title's compute state and push constants are gone.
        self.st.bound_pipeline[CMP] = vk::Pipeline::null();
        self.st.pipe_dirty[CMP] = true;
        self.st.heap_layout[CMP] = None;
        self.st.push_owner = None;
        self.writes.push(w);
        // `finish` names every written range.
        self.gpu_writes.push(victory_mem::Range::new(
            w.address,
            if w.wide { 8 } else { 4 },
        ));
    }

    /// Fast path for [`Recorder::write_value`] when the resolved Vulkan buffer
    /// and 4-byte-aligned offset are known: uses inline `vkCmdUpdateBuffer` on
    /// the `TRANSFER` stage instead of launching a `ValueWriter` compute
    /// dispatch, avoiding SM teardown, compute pipeline dirtying, and a
    /// post-write `ALL_COMMANDS` stall (~91 calls/frame on city-loop).
    pub fn write_value_buf(&mut self, w: ValueWrite, buffer: vk::Buffer, offset: u64) {
        chain_trace::note(|| {
            format!(
                "value write {:#x} = {:#x} (queued {})",
                w.address,
                w.value,
                self.deferred_values.len()
            )
        });
        if buffer == vk::Buffer::null() || offset % 4 != 0 {
            self.write_value(w);
            return;
        }
        live!(self);
        self.flush_dgc();
        self.counts.drain[4] += 1;
        self.may_write = true;
        if value_defer_on() {
            // T2.6b: no drain and no pass break here; see `flush_values`.
            self.counts.drain[DC_VALUE_DEFERRED] += 1;
            self.deferred_values.push((buffer, offset, w));
            self.writes.push(w);
            self.gpu_writes.push(victory_mem::Range::new(
                w.address,
                if w.wide { 8 } else { 4 },
            ));
            if self.deferred_values.len() >= MAX_DEFERRED_VALUES {
                self.flush_values(FlushWhy::Other);
            }
            return;
        }
        self.part_dirty = true;
        self.end_pass(PassEnd::Value);
        self.crumb_op(crate::sync::CrumbOp::WriteValue, w.gpu);
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        self.queue_barrier(
            S::ALL_COMMANDS,
            A::MEMORY_WRITE,
            S::TRANSFER,
            A::TRANSFER_WRITE,
        );
        self.pending_src |= SRC_VALUE;
        self.flush_barrier();
        let bytes = w.value.to_le_bytes();
        let len = if w.wide { 8 } else { 4 };
        // SAFETY: `cb` is recording outside a render pass; `buffer` is valid,
        // `offset` and `len` are multiples of 4, and `len <= 65536`.
        unsafe {
            self.dev
                .cmd_update_buffer(self.cb, buffer, offset, &bytes[..len]);
        }
        // Make the store visible to the host watcher (`submit.rs`) and later
        // shader/indirect/transfer readers without stalling all graphics stages.
        self.queue_barrier(
            S::TRANSFER,
            A::TRANSFER_WRITE,
            VALUE_READERS.0,
            VALUE_READERS.1,
        );
        self.pending_src |= SRC_VALUE;
        self.writes.push(w);
        self.gpu_writes.push(victory_mem::Range::new(
            w.address,
            if w.wide { 8 } else { 4 },
        ));
    }

    /// T2.6b: records the value writes [`Self::write_value_buf`] queued, in
    /// title order: one `ALL_COMMANDS` pre-barrier (what is pending, as the
    /// title's when called from [`Self::barrier`], goes behind: [`value_order`]),
    /// the `vkCmdUpdateBuffer`s (a transfer-to-transfer barrier between two
    /// that overlap, so stores to one address stay in order), and the same
    /// post-barrier as the undeferred path, left pending. Ends an open pass.
    fn flush_values(&mut self, why: FlushWhy) {
        if self.deferred_values.is_empty() || self.fail.is_some() {
            return;
        }
        self.counts.drain[DC_VALUE_FLUSHES] += 1;
        self.counts.drain[why as usize] += 1;
        if barrier_narrow_on() {
            let dead = drop_overwritten(&mut self.deferred_values);
            if dead > 0 {
                self.counts.drain[DC_VALUE_DEAD] += dead as u32;
            }
        }
        self.end_pass(PassEnd::Value);
        self.part_dirty = true;
        // What was asked for so far goes behind the writes (`value_order`).
        let held = value_order::on().then(|| {
            self.flush_clears();
            let src = std::mem::take(&mut self.pending_src);
            (self.pending_barrier.take(), src)
        });
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        let opt = value_barrier_opt_on();
        let has_held_dep = matches!(held, Some((Some(_), _)));
        let (pss, psa) = flush_values_pre_src_for(self.stages, opt, has_held_dep);
        if pss.contains(S::ALL_COMMANDS) {
            self.counts.drain[DC_ALL_VAL_PRE] += 1;
        }
        self.queue_barrier(pss, psa, S::TRANSFER, A::TRANSFER_WRITE);
        self.pending_src |= SRC_VALUE;
        let mut vals = std::mem::take(&mut self.deferred_values);
        self.emit_barrier();
        if opt {
            let batches = plan_value_batches(&vals, MAX_UPDATE_BUFFER_BYTES);
            for (bi, batch) in batches.iter().enumerate() {
                if bi > 0 {
                    self.queue_barrier(
                        S::TRANSFER,
                        A::TRANSFER_WRITE,
                        S::TRANSFER,
                        A::TRANSFER_WRITE,
                    );
                    self.emit_barrier();
                }
                for chunk in batch {
                    self.crumb_op(crate::sync::CrumbOp::WriteValue, chunk.first_gpu);
                    // SAFETY: `cb` is recording outside a render pass; `buffer` is
                    // valid (resolved this recording), `offset` and `bytes.len()` are
                    // multiples of 4 (`write_value_buf` checked), and
                    // `bytes.len() <= 65536`.
                    unsafe {
                        self.dev.cmd_update_buffer(
                            self.cb,
                            chunk.buffer,
                            chunk.offset,
                            &chunk.bytes,
                        );
                    }
                }
            }
        } else {
            let mut group: Vec<(vk::DeviceAddress, vk::DeviceAddress)> = Vec::new();
            for &(buffer, offset, w) in &vals {
                let len: usize = if w.wide { 8 } else { 4 };
                let r = (w.gpu, w.gpu + len as u64);
                if group.iter().any(|g| g.0 < r.1 && r.0 < g.1) {
                    self.queue_barrier(
                        S::TRANSFER,
                        A::TRANSFER_WRITE,
                        S::TRANSFER,
                        A::TRANSFER_WRITE,
                    );
                    self.emit_barrier();
                    group.clear();
                }
                group.push(r);
                self.crumb_op(crate::sync::CrumbOp::WriteValue, w.gpu);
                let bytes = w.value.to_le_bytes();
                // SAFETY: `cb` is recording outside a render pass; `buffer` is
                // valid (resolved this recording), `offset` and `len` are
                // multiples of 4 (`write_value_buf` checked), `len <= 65536`.
                unsafe {
                    self.dev
                        .cmd_update_buffer(self.cb, buffer, offset, &bytes[..len]);
                }
            }
        }
        vals.clear();
        self.deferred_values = vals;
        self.queue_barrier(
            S::TRANSFER,
            A::TRANSFER_WRITE,
            VALUE_READERS.0,
            VALUE_READERS.1,
        );
        self.pending_src |= SRC_VALUE;
        if let Some((Some(dep), src)) = held {
            self.merge_pending(dep);
            self.pending_src |= src;
        }
    }

    /// The frontend's own commands at this place of the title's order
    /// (`VICTORY_VK_HW_RT=1`: the ray-tracing structure builds and the TLAS
    /// instance remap, step 5c/d). An open render pass is ended (and later
    /// begun again with `LOAD`); `f` records into the command buffer, outside
    /// a pass, and returns whatever the frontend wants back. It is
    /// responsible for the barriers around its work: this one only orders
    /// every earlier write before it and its own writes before everything
    /// after (a global barrier each side, the structure builds read and write
    /// anywhere). The title's compute pipeline, push block and heap layout
    /// are taken as gone (`f` may bind a compute pipeline and push).
    /// `None`: the recording had failed, `f` did not run.
    /// Wave 16A (audit): a mark of the work recorded so far (the command
    /// buffers closed, the work in the open one). Two equal marks: nothing
    /// that counts as work (a draw, dispatch, copy, clear, value write or
    /// [`Self::external`] call) was recorded between them.
    pub fn work_mark(&self) -> (usize, u32) {
        (self.segments.len(), self.seg_work)
    }

    pub fn external<R>(&mut self, f: impl FnOnce(vk::CommandBuffer) -> R) -> Option<R> {
        self.external_inner(true, card_time::RT, f)
    }

    /// [`Self::external`] for callers that only execute `AS_BUILD | COMPUTE |
    /// TRANSFER` work and emit their own closing barrier (such as `vkrt` and
    /// `mist`): does NOT poison [`StageTrack`] with `unknown_work()`.
    /// When `VICTORY_VK_RT_ASYNC` is on and we are on a graphics list with a
    /// distinct compute-only queue family `(2,0)`, records `f` into a side
    /// compute-family command buffer and joins lazily before the first
    /// ray-query/UAV consumer.
    pub fn external_rt<R>(&mut self, f: impl FnOnce(vk::CommandBuffer) -> R) -> Option<R> {
        if (crate::rt::cross_list_async_on() || crate::rt::async_on())
            && !self.compute_only
            && self.compute_apart
            && self.open_queries == 0
        {
            return self.external_rt_async(f);
        }
        self.external_inner(false, card_time::RT, f)
    }

    fn end_rt_cb(&mut self, rt_cb: vk::CommandBuffer) {
        // SAFETY: `rt_cb` is open and recording outside any render pass.
        if let Err(r) = unsafe { self.dev.end_command_buffer(rt_cb) } {
            self.fail = Some(Error::vk("vkEndCommandBuffer (rt_async)", r));
        }
    }

    fn external_rt_async<R>(&mut self, f: impl FnOnce(vk::CommandBuffer) -> R) -> Option<R> {
        if self.fail.is_some() {
            return None;
        }
        if let Some((_pre_cb, rt_cb)) = self.rt_async_pending {
            if self.rt_async_post_mark == self.work_mark() && !self.pass_open {
                // Coalesce adjacent RT ops into the same open `rt_cb` with an
                // in-CB barrier (e.g. TLAS-after-BLAS or shared scratch reuse).
                use vk::AccessFlags2 as A;
                use vk::PipelineStageFlags2 as S;
                let mem = [vk::MemoryBarrier2::default()
                    .src_stage_mask(
                        S::ACCELERATION_STRUCTURE_BUILD_KHR | S::COMPUTE_SHADER | S::ALL_TRANSFER,
                    )
                    .src_access_mask(
                        A::ACCELERATION_STRUCTURE_WRITE_KHR | A::SHADER_WRITE | A::TRANSFER_WRITE,
                    )
                    .dst_stage_mask(
                        S::ACCELERATION_STRUCTURE_BUILD_KHR | S::COMPUTE_SHADER | S::ALL_TRANSFER,
                    )
                    .dst_access_mask(
                        A::ACCELERATION_STRUCTURE_READ_KHR
                            | A::ACCELERATION_STRUCTURE_WRITE_KHR
                            | A::SHADER_READ
                            | A::SHADER_WRITE
                            | A::TRANSFER_READ
                            | A::TRANSFER_WRITE,
                    )];
                let dep = vk::DependencyInfo::default().memory_barriers(&mem);
                // SAFETY: `rt_cb` is open and recording outside any render pass.
                unsafe { self.dev.cmd_pipeline_barrier2(rt_cb, &dep) };
                let out = f(rt_cb);
                self.seg_work += 1;
                self.rt_async_post_mark = self.work_mark();
                self.counts.drain[DC_RT_COALESCED] += 1;
                return Some(out);
            }
            self.rt_async_join(DC_RT_JOIN_EXT);
        }
        self.may_write = true;
        self.flush_values(FlushWhy::Other);
        self.end_pass(PassEnd::External);
        self.part_dirty = true;
        self.reads_indirect();
        self.flush_barrier();
        self.pay_indirect();
        self.read_done();
        let compute_family = self.compute_family;
        let (rt_cb, next_cb) = {
            let arena = self.arena.as_mut()?;
            let rt_cb = match arena.next_rt_cb(&self.dev, compute_family) {
                Ok(cb) => cb,
                Err(e) => {
                    self.fail = Some(e);
                    return None;
                }
            };
            let next_cb = match arena.next_cb(&self.dev) {
                Ok(cb) => cb,
                Err(e) => {
                    self.fail = Some(e);
                    return None;
                }
            };
            (rt_cb, next_cb)
        };
        if let Err(e) = begin_cb(&self.dev, rt_cb) {
            self.fail = Some(e);
            return None;
        }
        if crate::rt::cross_list_async_on() {
            // Earlier cross-list RT CBs on `(2,0)` run ahead in FIFO order
            // (e.g. BLAS list -> TLAS list): ensure prior AS/compute/transfer
            // writes on `(2,0)` are visible to this `rt_cb`.
            use vk::AccessFlags2 as A;
            use vk::PipelineStageFlags2 as S;
            let mem = [vk::MemoryBarrier2::default()
                .src_stage_mask(
                    S::ACCELERATION_STRUCTURE_BUILD_KHR | S::COMPUTE_SHADER | S::ALL_TRANSFER,
                )
                .src_access_mask(
                    A::ACCELERATION_STRUCTURE_WRITE_KHR | A::SHADER_WRITE | A::TRANSFER_WRITE,
                )
                .dst_stage_mask(
                    S::ACCELERATION_STRUCTURE_BUILD_KHR | S::COMPUTE_SHADER | S::ALL_TRANSFER,
                )
                .dst_access_mask(
                    A::ACCELERATION_STRUCTURE_READ_KHR
                        | A::ACCELERATION_STRUCTURE_WRITE_KHR
                        | A::SHADER_READ
                        | A::SHADER_WRITE
                        | A::TRANSFER_READ
                        | A::TRANSFER_WRITE,
                )];
            let dep = vk::DependencyInfo::default().memory_barriers(&mem);
            // SAFETY: `rt_cb` is open and recording outside any render pass.
            unsafe { self.dev.cmd_pipeline_barrier2(rt_cb, &dep) };
        }
        let out = f(rt_cb);
        if let Err(e) = begin_cb(&self.dev, next_cb) {
            self.end_rt_cb(rt_cb);
            self.fail = Some(e);
            return Some(out);
        }
        // End the pre-RT graphics CB so `submit.rs` can signal `rt_kick`.
        let pre_cb = self.cb;
        self.card_mark(card_time::END);
        // SAFETY: `pre_cb` is recording and no pass is open.
        if let Err(r) = unsafe { self.dev.end_command_buffer(pre_cb) } {
            self.end_rt_cb(rt_cb);
            self.fail = Some(Error::vk("vkEndCommandBuffer (rt_async pre)", r));
            return Some(out);
        }
        self.parts.push((self.segments.len(), pre_cb));
        self.cb = next_cb;
        self.st.reemit_all();
        self.seg_work += 1;
        self.w4.note(stage_track::W_C | stage_track::W_X);
        self.rt_async_pending = Some((pre_cb, rt_cb));
        self.rt_async_post_mark = self.work_mark();
        self.card_mark(card_time::OWN_AFTER_RT);
        // `f` runs on the compute queue and emits its own closing barrier;
        // graphics state/bindings in `next_cb` were reset by `reemit_all()`.
        self.st.bound_pipeline[CMP] = vk::Pipeline::null();
        self.st.pipe_dirty[CMP] = true;
        self.st.heap_layout[CMP] = None;
        self.st.push_owner = None;
        Some(out)
    }

    /// Closes any pending async-compute RT batch before a consumer that may
    /// read TLAS/AS or overwrite vertex buffers read by BLAS refits.
    fn rt_async_join(&mut self, why: usize) {
        let Some((pre_cb, rt_cb)) = self.rt_async_pending.take() else {
            return;
        };
        self.counts.drain[why] += 1;
        self.end_rt_cb(rt_cb);
        if self.rt_async_post_mark == self.work_mark() && !self.pass_open {
            // No overlapping work recorded in `self.cb`: wait directly on it.
            self.counts.drain[DC_RT_NO_OVERLAP] += 1;
            self.rt_async_edges.push(RtAsyncEdge {
                pre_cb,
                rt_cb,
                join_before_cb: Some(self.cb),
                cross_list: false,
            });
            return;
        }
        self.counts.drain[DC_RT_OVERLAPPED] += 1;
        self.end_pass(PassEnd::External);
        let Some(arena) = self.arena.as_mut() else {
            self.rt_async_edges.push(RtAsyncEdge {
                pre_cb,
                rt_cb,
                join_before_cb: None,
                cross_list: false,
            });
            return;
        };
        let next_cb = match arena
            .next_cb(&self.dev)
            .and_then(|cb| begin_cb(&self.dev, cb).map(|()| cb))
        {
            Ok(cb) => cb,
            Err(e) => {
                self.fail = Some(e);
                self.rt_async_edges.push(RtAsyncEdge {
                    pre_cb,
                    rt_cb,
                    join_before_cb: None,
                    cross_list: false,
                });
                return;
            }
        };
        let post_cb = self.cb;
        self.card_mark(card_time::END);
        // SAFETY: `post_cb` is recording and no pass is open.
        if let Err(r) = unsafe { self.dev.end_command_buffer(post_cb) } {
            self.fail = Some(Error::vk("vkEndCommandBuffer (rt_async post)", r));
        }
        self.parts.push((self.segments.len(), post_cb));
        self.cb = next_cb;
        self.st.reemit_all();
        self.card_mark(card_time::OWN);
        self.rt_async_edges.push(RtAsyncEdge {
            pre_cb,
            rt_cb,
            join_before_cb: Some(next_cb),
            cross_list: false,
        });
    }

    /// Closes any pending async-compute RT batch at segment end: when
    /// `VICTORY_VK_RT_ASYNC_CROSS_LIST` is on, marks `cross_list: true` so
    /// `submit.rs` defers the wait across list boundaries until a `reads_rt`
    /// consumer or `Present`. Otherwise waits at the end of this segment.
    fn rt_async_join_end(&mut self) {
        let Some((pre_cb, rt_cb)) = self.rt_async_pending.take() else {
            return;
        };
        self.counts.drain[DC_RT_JOIN_END] += 1;
        self.end_rt_cb(rt_cb);
        let cross_list = crate::rt::cross_list_async_on();
        if self.rt_async_post_mark != self.work_mark() || self.pass_open {
            self.counts.drain[DC_RT_OVERLAPPED] += 1;
        } else if !cross_list {
            self.counts.drain[DC_RT_NO_OVERLAP] += 1;
        }
        self.rt_async_edges.push(RtAsyncEdge {
            pre_cb,
            rt_cb,
            join_before_cb: None,
            cross_list,
        });
    }

    fn external_inner<R>(
        &mut self,
        poison: bool,
        card_label: u64,
        f: impl FnOnce(vk::CommandBuffer) -> R,
    ) -> Option<R> {
        if self.fail.is_some() {
            return None;
        }
        if poison {
            self.reads_rt = true;
        }
        if self.rt_async_pending.is_some() && (poison || !crate::rt::cross_list_async_on()) {
            self.rt_async_join(DC_RT_JOIN_EXT);
        }
        if poison {
            self.discarded_images.clear();
        }
        self.may_write = true;
        self.flush_values(FlushWhy::Other);
        self.end_pass(PassEnd::External);
        self.part_dirty = true;
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        self.queue_barrier(
            S::ALL_COMMANDS,
            A::MEMORY_WRITE,
            S::ACCELERATION_STRUCTURE_BUILD_KHR | S::COMPUTE_SHADER | S::TRANSFER,
            A::ACCELERATION_STRUCTURE_READ_KHR | A::SHADER_READ | A::MEMORY_READ,
        );
        // `f` may read indirect arguments: nothing is owed when it runs.
        self.reads_indirect();
        self.flush_barrier();
        self.pay_indirect();
        self.read_done();
        self.card_mark(card_label);
        let out = f(self.cb);
        self.seg_work += 1;
        self.w4.note(if poison {
            stage_track::W_ALL
        } else {
            stage_track::W_C | stage_track::W_X
        });
        self.card_mark(card_time::OWN_AFTER_RT);
        if poison {
            // `f`'s stages are not known: later barriers wait for everything
            // until one covers it.
            self.stages.unknown_work();
        }
        // `vkrt::execute_op` emits its own `rt::barrier` / `refresh_slots`
        // barrier at the end of BLAS/TLAS builds, so no redundant full-GPU
        // `ALL_COMMANDS -> ALL_COMMANDS` stall is needed here.
        // `f` may have bound its own compute pipeline, layout and push block.
        self.st.bound_pipeline[CMP] = vk::Pipeline::null();
        self.st.pipe_dirty[CMP] = true;
        self.st.heap_layout[CMP] = None;
        self.st.push_owner = None;
        Some(out)
    }

    /// [`Self::external`] for a foreign library's commands (DLSS through
    /// Streamline, which with manual hooking leaves the command buffer's
    /// state to us): it may bind pipelines, descriptor sets and push
    /// constants on either bind point, which also unbinds our descriptor
    /// buffers. Every piece of state is emitted again before the next command
    /// that needs it (as on a new command buffer), and an exit barrier orders
    /// everything `f` wrote before what follows.
    pub fn external_foreign<R>(&mut self, f: impl FnOnce(vk::CommandBuffer) -> R) -> Option<R> {
        self.external_foreign_tagged(card_time::EXT_FOREIGN, f)
    }

    /// [`Self::external_foreign`] with an explicit [`card_time`] sentinel
    /// label so `VICTORY_VK_CARD_TIME=steps` reports DLSS SR, DLSS RR, and
    /// smooth mist separately from `vkrt` BLAS/TLAS builds.
    pub fn external_foreign_tagged<R>(
        &mut self,
        card_label: u64,
        f: impl FnOnce(vk::CommandBuffer) -> R,
    ) -> Option<R> {
        let out = self.external_inner(true, card_label, f)?;
        self.st.reemit_all();
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        if ext_foreign_narrow_on() {
            self.queue_barrier(
                S::COMPUTE_SHADER
                    | S::ALL_TRANSFER
                    | S::COLOR_ATTACHMENT_OUTPUT
                    | S::LATE_FRAGMENT_TESTS,
                A::SHADER_WRITE
                    | A::TRANSFER_WRITE
                    | A::COLOR_ATTACHMENT_WRITE
                    | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
                S::COMPUTE_SHADER
                    | S::FRAGMENT_SHADER
                    | S::ALL_TRANSFER
                    | S::COLOR_ATTACHMENT_OUTPUT
                    | S::EARLY_FRAGMENT_TESTS
                    | S::LATE_FRAGMENT_TESTS,
                A::SHADER_READ
                    | A::SHADER_WRITE
                    | A::TRANSFER_READ
                    | A::TRANSFER_WRITE
                    | A::COLOR_ATTACHMENT_READ
                    | A::COLOR_ATTACHMENT_WRITE
                    | A::DEPTH_STENCIL_ATTACHMENT_READ
                    | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
            );
        } else {
            self.queue_barrier(
                S::ALL_COMMANDS,
                A::MEMORY_WRITE,
                S::ALL_COMMANDS,
                A::MEMORY_READ | A::MEMORY_WRITE,
            );
        }
        self.flush_barrier();
        Some(out)
    }

    /// The card's timestamp (64-bit) into `dst` (the frontend resolved the
    /// title address): a timestamp query then a copy of its result.
    pub fn write_timestamp(&mut self, dst: (vk::Buffer, u64)) {
        live!(self);
        if !hoist_mesh_on() {
            self.may_write = true;
        }
        self.end_pass(PassEnd::Timestamp);
        // The query result is copied into a buffer.
        self.part_dirty = true;
        let Some(arena) = self.arena.as_mut() else {
            return;
        };
        let (qp, slot) = match arena.next_timestamp(&self.dev) {
            Ok(x) => x,
            Err(e) => {
                self.fail = Some(e);
                return;
            }
        };
        self.crumb_op(crate::sync::CrumbOp::Timestamp, dst.1);
        self.flush_barrier();
        // SAFETY: recording outside a pass; the pool is the arena's, the slot
        // is used once in this recording, and `dst` has 8 bytes.
        unsafe {
            self.dev.cmd_reset_query_pool(self.cb, qp, slot, 1);
            self.dev
                .cmd_write_timestamp2(self.cb, vk::PipelineStageFlags2::ALL_COMMANDS, qp, slot);
            self.dev.cmd_copy_query_pool_results(
                self.cb,
                qp,
                slot,
                1,
                dst.0,
                dst.1,
                8,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            );
        }
    }

    /// Ends the segment; the next waits for `w` and re-emits the state.
    pub fn wait_value(&mut self, w: ValueWait) {
        live!(self);
        self.flush_dgc();
        self.may_write = true;
        self.counts.pass[PC_WAITS] += 1;
        // Nothing recorded in this command buffer yet (no command, no queued
        // value write, no open pass): `VICTORY_VK_WAIT_MERGE`.
        let empty = self.seg_work == 0
            && self.deferred_values.is_empty()
            && self.writes.is_empty()
            && !self.pass_open;
        if empty {
            self.counts.pass[PC_WAIT_ON_EMPTY] += 1;
            if wait_merge_on() {
                let merged = match self.wait {
                    None => Some(w),
                    Some(cur) => stronger_wait(&cur, &w),
                };
                if let Some(m) = merged {
                    self.counts.pass[PC_WAIT_MERGED] += 1;
                    self.wait = Some(m);
                    return;
                }
            }
        }
        if let Err(e) = self
            .close_segment()
            .and_then(|()| self.open_segment(Some(w)))
        {
            self.fail = Some(e);
        }
    }

    /// Ends the open pass and command buffer; the segment goes to the list.
    fn close_segment(&mut self) -> Result<()> {
        // The segment's `writes` name the deferred stores: record them here.
        self.flush_values(FlushWhy::End);
        self.end_pass(PassEnd::Segment);
        self.flush_barrier();
        self.rt_async_join_end();
        self.card_mark(card_time::END);
        self.counts.pass[PC_SEGMENTS] += 1;
        if self.seg_work == 0 {
            self.counts.pass[PC_EMPTY_SEGMENTS] += 1;
        }
        // SAFETY: `cb` is recording and no pass is open.
        let ended = unsafe { self.dev.end_command_buffer(self.cb) }
            .map_err(|r| Error::vk("vkEndCommandBuffer", r));
        let seg = self.segments.len();
        self.parts.push((seg, self.cb));
        // The segment's first part (`finish` lists the others in `run`).
        let first = self
            .parts
            .iter()
            .rev()
            .take_while(|p| p.0 == seg)
            .last()
            .map_or(self.cb, |p| p.1);
        self.segments.push(Segment {
            cb: first,
            wait: self.wait.take(),
            writes: std::mem::take(&mut self.writes),
            run: Vec::new(),
            rt_async: std::mem::take(&mut self.rt_async_edges),
            reads_rt: std::mem::take(&mut self.reads_rt),
        });
        ended
    }

    /// Starts the next command buffer, behind `wait`, with no state emitted.
    fn open_segment(&mut self, wait: Option<ValueWait>) -> Result<()> {
        let arena = self
            .arena
            .as_mut()
            .ok_or_else(|| Error::Other("recorder already finished".into()))?;
        let cb = arena.next_cb(&self.dev)?;
        begin_cb(&self.dev, cb)?;
        self.cb = cb;
        self.wait = wait;
        self.stages = StageTrack::START;
        self.owed = indirect_vis::Owed::start();
        self.st.reemit_all();
        self.seg_work = 0;
        self.w4.reset(0);
        self.last_emitted_barrier = None;
        self.discarded_images.clear();
        self.reads_rt = false;
        self.part_dirty = false;
        self.pass_dirty = false;
        self.card_mark(card_time::OWN);
        Ok(())
    }

    /// Begins query `index` (occlusion: `precise` sets `PRECISE`; a binary
    /// occlusion query never does). Vulkan ends a query in the render-pass
    /// instance that began it; a pass break while a query is open is a
    /// vk-lead follow-up, not WP-09 (`debug_assert!` it doesn't happen).
    pub fn query_begin(&mut self, heap: &crate::query::QueryHeap, index: u32, precise: bool) {
        live!(self);
        self.flush_dgc();
        // Occlusion and pipeline-statistics queries are graphics-queue ones.
        if heap.kind != crate::query::QueryKind::Timestamp && self.gfx_refused("query_begin") {
            return;
        }
        self.seg_work += 1;
        self.w4
            .note(if heap.kind == crate::query::QueryKind::Timestamp {
                stage_track::W_X
            } else {
                stage_track::W_G
            });
        // A pass can't be broken while a query is open: what a later
        // indirect draw in it would need is paid now.
        self.reads_indirect();
        // The draws that follow are in the pass: begin the query in it too.
        if !self.st.colors.is_empty() || self.st.depth.is_some() {
            self.ensure_pass();
        } else {
            self.flush_barrier();
            self.pay_indirect();
        }
        self.read_done();
        let flags = if precise && self.precise_ok && heap.kind == crate::query::QueryKind::Occlusion
        {
            vk::QueryControlFlags::PRECISE
        } else {
            vk::QueryControlFlags::empty()
        };
        // SAFETY: recording; the pool is the heap's, reset by the title's
        // `record_reset`.
        unsafe { self.dev.cmd_begin_query(self.cb, heap.pool, index, flags) };
        self.open_queries += 1;
    }

    pub fn query_end(&mut self, heap: &crate::query::QueryHeap, index: u32) {
        live!(self);
        self.flush_dgc();
        self.seg_work += 1;
        self.w4
            .note(if heap.kind == crate::query::QueryKind::Timestamp {
                stage_track::W_X
            } else {
                stage_track::W_G
            });
        debug_assert!(self.open_queries > 0, "query_end without query_begin");
        // SAFETY: recording; the query was begun on this command buffer.
        unsafe { self.dev.cmd_end_query(self.cb, heap.pool, index) };
        self.open_queries = self.open_queries.saturating_sub(1);
    }

    pub fn finish(mut self: Box<Self>) -> Result<Recorded> {
        let res = self.finish_inner();
        if res.is_ok() && barrier_only::rec_reuse_on() {
            self.reset_and_keep();
        }
        res
    }

    fn finish_inner(&mut self) -> Result<Recorded> {
        self.flush_dgc();
        if let Some(e) = self.fail.take() {
            return Err(e);
        }
        self.close_segment()?;
        debug_assert_eq!(self.open_queries, 0, "a query left open at the list's end");
        let mut named = std::mem::take(&mut self.named);
        let mut gpu_writes = std::mem::take(&mut self.gpu_writes);
        // Runs 1150-1152 (vk-mem: the release resolved every copy): a range
        // written by many calls is one entry.
        gpu_writes.sort_unstable();
        gpu_writes.dedup();
        // Every written range is named too (S3).
        named::name_writes(&mut named, &gpu_writes);
        let mut named_exact = {
            use crate::mem::sparse::strong;
            strong::narrow_unknown(
                &mut named,
                &std::mem::take(&mut self.named_unknown),
                strong::strong_max(),
                strong::unknown_exact().unwrap_or(u64::MAX),
            )
        };
        named_exact.iter_mut().for_each(coalesce_pages);
        coalesce_pages(&mut named);
        let mut named_weak = std::mem::take(&mut self.named_weak);
        coalesce_pages(&mut named_weak);
        // The hoisted clamps' rows go into the arena's table, in call order,
        // then (Wave 37) each part's batch, its rows in call order.
        let mut rows: Vec<indirect::ClampRow> = Vec::new();
        let mut most = 0;
        for e in self
            .clamps
            .iter()
            .filter(|e| e.at == indirect::ClampAt::Hoisted)
        {
            rows.push(e.row());
            most = most.max(e.max_count);
        }
        let hoisted_rows = rows.len() as u32;
        let batches = part_batches(&self.clamps, hoisted_rows);
        rows.extend(
            self.clamps
                .iter()
                .filter(|e| matches!(e.at, indirect::ClampAt::Part(_)))
                .map(ClampEntry::row),
        );
        let mut hoisted = None;
        // Per part: the command buffer of its batched clamp, if it has one.
        let mut before: Vec<Option<vk::CommandBuffer>> = vec![None; self.parts.len()];
        if !rows.is_empty() {
            let dev = self.dev_ref.get();
            let arena = self
                .arena
                .as_mut()
                .ok_or_else(|| Error::Other("recorder already finished".into()))?;
            let table = arena.write_table(dev, &rows)?;
            let audit = arena.audit_base();
            if hoisted_rows > 0 {
                hoisted = Some(HoistedClamps {
                    table,
                    rows: hoisted_rows,
                    most,
                    audit,
                });
            }
            if !batches.is_empty() {
                let clamp = self.pool.clamp(dev)?;
                for &(part, first, n, most) in &batches {
                    let cb = arena.next_cb(&self.dev)?;
                    begin_cb(&self.dev, cb)?;
                    record_part_clamps(
                        &self.dev,
                        clamp,
                        cb,
                        HoistedClamps {
                            table: table
                                + u64::from(first) * size_of::<indirect::ClampRow>() as u64,
                            rows: n,
                            most,
                            audit,
                        },
                    );
                    // SAFETY: recording, no pass open.
                    unsafe { self.dev.end_command_buffer(cb) }
                        .map_err(|r| Error::vk("vkEndCommandBuffer", r))?;
                    before[part as usize] = Some(cb);
                    CLAMP_DIAG[CD_PART_BATCHES].fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        let runs = segment_runs(&self.parts, &before, self.segments.len());
        for (seg, run) in self.segments.iter_mut().zip(runs) {
            seg.run = run;
        }
        let mut arena = self
            .arena
            .take()
            .ok_or_else(|| Error::Other("recorder already finished".into()))?;
        arena.recorded = self.calls;
        let segments = std::mem::take(&mut self.segments);
        let has_rt_build = segments
            .iter()
            .any(|s| s.rt_async.iter().any(|e| e.cross_list));
        let reads_rt = segments.iter().any(|s| s.reads_rt);
        Ok(Recorded {
            segments,
            clamps: std::mem::take(&mut self.clamps),
            hoisted,
            gpu_writes,
            named,
            named_exact,
            named_weak,
            staged: std::mem::take(&mut self.staged),
            counters: self.counters,
            arena,
            seq: self.seq,
            has_rt_build,
            reads_rt,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    #[test]
    fn vk_cpu_written_pages_see_every_declared_page_and_saturate_when_wide() {
        use victory_mem::Range;
        let mut w = WrittenPages::new();
        assert!(!w.may_hit(Range::new(0x1_0000, 0x100)), "nothing declared");
        // No false negatives: any byte of a declared range hits.
        w.add(Range::new(0x40_0000 + 0xff00, 0x200)); // straddles two pages
        for r in [
            Range::new(0x40_0000 + 0xff00, 4),
            Range::new(0x41_0000, 4),
            Range::new(0x40_0000, 0x2_0000),
        ] {
            assert!(w.may_hit(r), "{r:?}");
        }
        // A far-away page stays clear (the filter is sparse here).
        assert!(!w.may_hit(Range::new(0x7000_0000, 16)));
        // Empty ranges neither add nor hit.
        let mut e = WrittenPages::new();
        e.add(Range::new(0x1000, 0));
        assert!(!e.may_hit(Range::new(0x1000, 4)));
        // A range over the page cap saturates: everything is "written".
        let mut a = WrittenPages::new();
        a.add(Range::new(0, 128 << 20));
        assert!(a.may_hit(Range::new(0x7000_0000, 16)));
    }

    #[test]
    fn vk_cpu_w30_room_words_follow_the_layout_and_null_views_get_none() {
        // Wave 30: a stage with views (0 CBV) (1 SRV) (2 UAV) (3 SRV), the
        // SRVs and the UAV room-checked, its rooms after the addresses and 2
        // user words at 64: each room word is the view's range in words cut
        // to the card's limit (a null view, an unknown range cut to it),
        // then the sink.
        use crate::shader::layout::RootLayout;
        let mut root = RootLayout::for_title(&[0], &[1, 3], &[2], 2, true);
        root.use_bda_rooms(1);
        root.push_base = 64;
        let (push, total) =
            crate::shader::pipeline::Layouts::plan(&[(Stage::Compute, &root)]).unwrap();
        let sp = push[Stage::Compute as usize];
        assert_eq!(sp.rooms, 0b1110);
        assert_eq!(u32::from(sp.rooms_at), 64 + 4 * 8 + 2 * 4);
        assert_eq!(total, 64 + 4 * 8 + 2 * 4 + 3 * 4 + 8);
        let mut part = StageArgs::default();
        part.views[1] = 0x1000;
        part.ranges[1] = 4 * 10 + 3; // 10 words and a part word
        part.views[2] = 0; // a null UAV
        part.ranges[2] = 64;
        part.views[3] = 0x2000; // `set_root_view`: unknown range
        let limit = 1 << 20;
        let mut block = [0u8; PUSH_BLOCK];
        assert!(put_rooms(
            &mut block[..total as usize],
            &part,
            &sp,
            limit,
            0xABCD_0000
        ));
        let at = usize::from(sp.rooms_at);
        let word = |b: &[u8], o: usize| u32::from_le_bytes(b[at + o..][..4].try_into().unwrap());
        assert_eq!(
            [word(&block, 0), word(&block, 4), word(&block, 8)],
            [10, 0, (limit / 4) as u32]
        );
        assert_eq!(
            u64::from_le_bytes(block[at + 12..][..8].try_into().unwrap()),
            0xABCD_0000
        );
        assert_eq!(at + 20, total as usize, "the part ends with the sink");
        // A range past 16 GiB saturates.
        part.ranges[1] = u64::MAX - 1;
        assert!(put_rooms(
            &mut block[..total as usize],
            &part,
            &sp,
            u64::MAX,
            1
        ));
        assert_eq!(word(&block, 0), u32::MAX);
    }

    use super::*;
    use crate::desc::{Heap, SamplerHeap};
    use crate::device::{Buf, Device};
    use crate::shader::cache::Cache;
    use crate::shader::layout::{RootLayout, Spirv};
    use crate::shader::pipeline::{Blend, CompilePool, DepthStencil, GraphicsKey, Layouts, Raster};
    use crate::shader::test_shaders::{TRI_FRAG, TRI_VERT};
    use crate::testkit::Kit;

    // Wave 18A: the depth twins' copies with no buffer (maintenance8, the
    // D24 programs of `twin_copy`).
    mod twin_copy_tests;

    // AMD blocker 2: the title's D24S8 on D32S8 images (`DEPTH24F`, the twin
    // programs and the twins' buffer route on a D32S8 plane).
    mod d32s8_tests;

    // The counters every recording thread adds to.
    mod lean_tests;
    mod rec_cost_tests;
    mod tally_tests;
    mod value_order_tests;
    mod value_write_bench;

    // Mesh pipelines among vertex ones: no state of the input assembly's.
    mod mesh_tests;

    // Arenas between a coordinator and the reset thread.
    mod arena_wake_tests;

    // Wave 19A: whole-target clears as the next pass's load op.
    mod fast_clear_tests;

    // DLSS on Vulkan: RGBA16F packed into an R9G9B9E5 image (`rgb9e5`).
    mod rgb9e5_tests;

    // Wave C: DLSS Ray Reconstruction's guides and the bias mask (`rr_guides`).
    mod rr_guides_tests;

    // H27A: graphics stages dropped from barrier sources after a cover.
    mod h27a_tests;

    // P1: indirect arguments shown only before the calls that read them.
    mod exact_indirect_tests;

    /// Wave 22A (`ARENA`): a reused arena's pool is reset keeping its
    /// memory (the default `release` mode would release it), and the
    /// recordings into it run.
    #[test]
    fn vk_gpu_w22a_reused_arenas_keep_their_memory() {
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let w = world(dev, "w22a-arena");
        let _ = k.vvl_check();
        let cs = counter_pipeline(&w);
        let cnt = args_buffer(dev);
        let rs = &w.arenas.resets.resets;
        let kept = rs.kept_resets.load(Ordering::Relaxed);
        for _ in 0..4 {
            let mut r = w.recorder(dev);
            r.set_pipeline(&cs);
            r.set_root_view(Bind::Compute, Stage::Compute, 0, cnt.address);
            r.dispatch(1, 1, 1);
            w.run(dev, r.finish().unwrap());
        }
        assert_eq!(cnt.words()[0], 4);
        if rs.mode == CmdPoolMode::Release && w22a::opt() & w22a::ARENA != 0 {
            // Four recordings, at least two on a reset (reused) arena.
            assert!(
                rs.kept_resets.load(Ordering::Relaxed) >= kept + 2,
                "reused arenas kept their memory"
            );
        }
        dev.free(&cnt);
        w.end(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_cpu_a_range_named_again_by_the_next_call_is_kept_once() {
        // Runs 1150-1152 (vk-mem): the same UAV range per draw, thousands of times,
        // each resolved by the release; a repeat of the last range is not pushed.
        let (a, b) = (
            victory_mem::Range::new(0x1000, 64),
            victory_mem::Range::new(0x2000, 64),
        );
        let mut v = Vec::new();
        for r in [a, a, a, b, b, a] {
            push_unless_last(&mut v, r);
        }
        assert_eq!(v, [a, b, a]);
    }

    fn host() -> vk::MemoryPropertyFlags {
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
    }

    #[test]
    fn vk_gpu_value_writer_stores_whole_values() {
        // vk-lead's helper: one aligned store, 64- or 32-bit, nothing around it.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let w = ValueWriter::new(dev).unwrap();
        let buf = dev
            .buffer(32, vk::BufferUsageFlags::STORAGE_BUFFER, host())
            .unwrap();
        buf.words().fill(0xFFFF_FFFF);
        dev.once(|cb| {
            w.record(
                &dev.device,
                cb,
                buf.address + 8,
                0x0123_4567_89AB_CDEF,
                true,
            );
            w.record(
                &dev.device,
                cb,
                buf.address + 20,
                0xFFFF_FFFF_AABB_CCDD,
                false,
            );
            dev.host_read_barrier(cb);
        })
        .unwrap();
        let x = buf.words().to_vec();
        assert_eq!(&x[..2], &[0xFFFF_FFFF; 2]);
        assert_eq!((x[2], x[3]), (0x89AB_CDEF, 0x0123_4567), "the 64-bit store");
        assert_eq!(x[4], 0xFFFF_FFFF);
        assert_eq!(x[5], 0xAABB_CCDD, "the 32-bit store takes the low half");
        assert_eq!(&x[6..], &[0xFFFF_FFFF; 2], "nothing past it");
        w.destroy(dev);
        dev.free(&buf);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_a_value_write_to_a_low_card_address_is_refused_not_stored() {
        // vk-lead 12-03 (run 1121: a write at 0x0..0x1000 after the last checkpointed
        // dispatch): a store below LOW_CARD_ADDRESSES is refused and counted; the card runs the
        // rest (a good store beside it lands) and is not lost.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let w = ValueWriter::new(dev).unwrap();
        let buf = dev
            .buffer(16, vk::BufferUsageFlags::STORAGE_BUFFER, host())
            .unwrap();
        buf.words().fill(0);
        let before = LOW_WRITES.load(std::sync::atomic::Ordering::Relaxed);
        dev.once(|cb| {
            w.record(&dev.device, cb, 0x40, 0xBAD, true);
            w.record(&dev.device, cb, buf.address, 0x600D, false);
            dev.host_read_barrier(cb);
        })
        .expect("the card ran it");
        assert_eq!(
            LOW_WRITES.load(std::sync::atomic::Ordering::Relaxed) - before,
            1
        );
        assert_eq!(buf.words()[0], 0x600D, "the good store lands");
        w.destroy(dev);
        dev.free(&buf);
        k.vvl_check().unwrap();
    }

    /// A recorder's world: heaps, a pool with the triangle pipeline, arenas,
    /// the value writer, and the RGBA8 + R32_UINT targets (8x4).
    struct World {
        heap: Heap,
        samplers: SamplerHeap,
        layouts: Arc<Layouts>,
        pool: CompilePool,
        arenas: Arc<CmdArenaPool>,
        writer: Arc<ValueWriter>,
        tri: Pipeline,
        colors: [ColorTarget; 2],
        mem: [vk::DeviceMemory; 2],
        back: Buf,
        dir: std::path::PathBuf,
    }

    const W: u32 = 8;
    const H: u32 = 4;
    const FORMATS: [vk::Format; 2] = [vk::Format::R8G8B8A8_UNORM, vk::Format::R32_UINT];

    fn key() -> GraphicsKey {
        let blend = |write_mask| Blend {
            enable: false,
            color: (
                vk::BlendFactor::ONE,
                vk::BlendFactor::ZERO,
                vk::BlendOp::ADD,
            ),
            alpha: (
                vk::BlendFactor::ONE,
                vk::BlendFactor::ZERO,
                vk::BlendOp::ADD,
            ),
            write_mask,
            logic_op: None,
        };
        GraphicsKey {
            stages: vec![(Stage::Vertex, [1; 32]), (Stage::Pixel, [2; 32])],
            color_formats: FORMATS.to_vec(),
            depth_format: vk::Format::UNDEFINED,
            stencil_format: vk::Format::UNDEFINED,
            samples: vk::SampleCountFlags::TYPE_1,
            sample_mask: !0,
            blend: vec![
                blend(vk::ColorComponentFlags::RGBA),
                blend(vk::ColorComponentFlags::R),
            ],
            alpha_to_coverage: false,
            raster: Raster {
                cull: vk::CullModeFlags::NONE,
                front_ccw: false,
                fill_wireframe: false,
                depth_bias: None,
                depth_bias_d24: false,
                depth_clip: true,
                conservative: false,
            },
            depth_stencil: DepthStencil {
                depth_test: false,
                depth_write: false,
                depth_compare: vk::CompareOp::ALWAYS,
                depth_bounds_test: false,
                stencil: None,
                stencil_read_mask: 0xFF,
                stencil_write_mask: 0xFF,
            },
            vertex_input: Vec::new(),
            topology_class: vk::PrimitiveTopology::TRIANGLE_LIST,
            strip_cut: false,
            rect_list: false,
        }
    }

    fn world(dev: &Device, tag: &str) -> World {
        world_with(dev, tag, crate::shader::pipeline::one_layout())
    }

    /// [`world`] with Wave 33's one layout on or off (`one`).
    fn world_with(dev: &Device, tag: &str, one: bool) -> World {
        let d = &dev.device;
        let dir = std::env::temp_dir().join(format!("vk-list-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let heap = Heap::new(dev, 1024).unwrap();
        let samplers = SamplerHeap::new(dev, 16, &dir).unwrap();
        let layouts = Arc::new(Layouts::new_with(
            dev,
            heap.set_layout,
            samplers.set_layout,
            heap.root_views.set_layout,
            one,
        ));
        let cache = Arc::new(Cache::open(&dir).unwrap());
        let pool = CompilePool::new(dev, layouts.clone(), cache, 1).unwrap();
        let spirv = |w: &[u32]| {
            Arc::new(Spirv {
                words: w.to_vec(),
                wave_size: 0,
            })
        };
        let root = |user, base| RootLayout {
            user_data_words: user,
            push_base: base,
            ..Default::default()
        };
        let tri = pool
            .wait(pool.graphics(
                &key(),
                vec![
                    (Stage::Vertex, spirv(TRI_VERT), root(2, 0)),
                    (Stage::Pixel, spirv(TRI_FRAG), root(4, 16)),
                ],
            ))
            .unwrap();
        let mut mem = [vk::DeviceMemory::null(); 2];
        let colors = std::array::from_fn(|i| {
            let format = FORMATS[i];
            let ci = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D {
                    width: W,
                    height: H,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .usage(
                    vk::ImageUsageFlags::COLOR_ATTACHMENT
                        | vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::TRANSFER_DST,
                );
            // SAFETY: valid create infos; freed in `end`.
            unsafe {
                let image = d.create_image(&ci, None).unwrap();
                let req = d.get_image_memory_requirements(image);
                let ty = dev
                    .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                    .unwrap();
                mem[i] = d
                    .allocate_memory(
                        &vk::MemoryAllocateInfo::default()
                            .allocation_size(req.size)
                            .memory_type_index(ty),
                        None,
                    )
                    .unwrap();
                d.bind_image_memory(image, mem[i], 0).unwrap();
                let view = d
                    .create_image_view(
                        &vk::ImageViewCreateInfo::default()
                            .image(image)
                            .view_type(vk::ImageViewType::TYPE_2D)
                            .format(format)
                            .subresource_range(
                                vk::ImageSubresourceRange::default()
                                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                                    .level_count(1)
                                    .layer_count(1),
                            ),
                        None,
                    )
                    .unwrap();
                ColorTarget {
                    view,
                    image,
                    format,
                    extent: vk::Extent2D {
                        width: W,
                        height: H,
                    },
                    layers: 1,
                    mip: 0,
                    first_layer: 0,
                }
            }
        });
        // The images start in GENERAL, as every image does (the creation prelude).
        let prelude = crate::sync::Prelude::default();
        for c in &colors {
            prelude.add_image(c.image, vk::ImageAspectFlags::COLOR, true);
        }
        dev.once(|cb| prelude.record(d, cb)).unwrap();
        let back = dev
            .buffer(
                2 * u64::from(W * H) * 4 + 64,
                vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::STORAGE_BUFFER,
                host(),
            )
            .unwrap();
        World {
            arenas: Arc::new(CmdArenaPool::new(dev)),
            writer: Arc::new(ValueWriter::new(dev).unwrap()),
            heap,
            samplers,
            layouts,
            pool,
            tri,
            colors,
            mem,
            back,
            dir,
        }
    }

    impl World {
        fn recorder(&self, dev: &Device) -> Box<Recorder> {
            Recorder::begin(
                dev,
                &self.arenas,
                &self.writer,
                self.heap.addrs(&self.samplers),
            )
            .unwrap()
        }

        /// Submits the segments in order (their waits are already met: nothing
        /// in these tests waits on an unwritten value), waits, takes the arena back.
        fn run(&self, dev: &Device, r: Recorded) {
            let d = &dev.device;
            let cbs: Vec<_> = r
                .segments
                .iter()
                .flat_map(|s| s.cbs())
                .map(|&cb| vk::CommandBufferSubmitInfo::default().command_buffer(cb))
                .collect();
            // SAFETY: recorded, ended command buffers of ours; waited below.
            unsafe {
                let fence = d
                    .create_fence(&vk::FenceCreateInfo::default(), None)
                    .unwrap();
                d.queue_submit2(
                    dev.queue,
                    &[vk::SubmitInfo2::default().command_buffer_infos(&cbs)],
                    fence,
                )
                .unwrap();
                d.wait_for_fences(&[fence], true, u64::MAX).unwrap();
                d.destroy_fence(fence, None);
            }
            self.arenas.give_back(r.arena);
            // The host reads what the lists wrote (a barrier's first scope
            // takes in every earlier submission on the queue).
            dev.once(|cb| dev.host_read_barrier(cb)).unwrap();
        }

        /// Both targets' pixels, row by row (copied by a recorder of its own).
        fn pixels(&self, dev: &Device) -> [Vec<u32>; 2] {
            let mut r = self.recorder(dev);
            // Earlier lists' colour writes before these copies (a full barrier).
            r.barrier(&[crate::sync::ConsoleBarrier::Global {
                sync_before: 0,
                sync_after: 0,
                access_before: 0,
                access_after: 0,
            }]);
            for (i, c) in self.colors.iter().enumerate() {
                r.copy_image_to_buffer(
                    self.back.buffer,
                    c.image,
                    &[vk::BufferImageCopy2::default()
                        .buffer_offset(i as u64 * u64::from(W * H) * 4)
                        .image_subresource(
                            vk::ImageSubresourceLayers::default()
                                .aspect_mask(vk::ImageAspectFlags::COLOR)
                                .layer_count(1),
                        )
                        .image_extent(vk::Extent3D {
                            width: W,
                            height: H,
                            depth: 1,
                        })],
                );
            }
            self.run(dev, r.finish().unwrap());
            let n = (W * H) as usize;
            let w = self.back.words();
            [w[..n].to_vec(), w[n..2 * n].to_vec()]
        }

        fn end(self, dev: &Device) {
            assert_eq!(
                self.arenas.counts().0,
                self.arenas.counts().1,
                "every arena back"
            );
            Arc::into_inner(self.arenas).unwrap().destroy(dev);
            Arc::into_inner(self.writer).unwrap().destroy(dev);
            self.pool.destroy(dev);
            Arc::into_inner(self.layouts).unwrap().destroy(dev);
            // SAFETY: idle; ours.
            unsafe {
                for (c, m) in self.colors.iter().zip(self.mem) {
                    dev.device.destroy_image_view(c.view, None);
                    dev.device.destroy_image(c.image, None);
                    dev.device.free_memory(m, None);
                }
            }
            dev.free(&self.back);
            self.heap.destroy(dev);
            self.samplers.destroy(dev);
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    const RGBA: u32 = u32::from_le_bytes([10, 200, 30, 255]);

    /// The triangle's state: user data first (any order against the
    /// pipeline), then pipeline, targets and every dynamic state.
    fn setup(r: &mut Recorder, w: &World, scissor_x: i32) {
        r.set_user_data(Bind::Graphics, Stage::Pixel, 0, &[10, 200, 30, 0xDEAD_BEEF]);
        r.set_user_data(Bind::Graphics, Stage::Vertex, 0, &[0.5f32.to_bits(), 0]);
        r.set_pipeline(&w.tri);
        r.set_targets(&w.colors, None);
        r.set_viewports(&[vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: W as f32,
            height: H as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }]);
        r.set_scissors(&[half(scissor_x)]);
        r.set_topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        r.set_blend_factor([0.0; 4]);
        r.set_stencil_ref(0);
        r.set_depth_bounds(0.0, 1.0);
    }

    fn half(x: i32) -> vk::Rect2D {
        vk::Rect2D {
            offset: vk::Offset2D { x, y: 0 },
            extent: vk::Extent2D {
                width: W / 2,
                height: H,
            },
        }
    }

    /// Pixel (x, y) of a target dump is the shader's colour.
    fn drawn(p: &[Vec<u32>; 2], x: u32, y: u32) -> bool {
        let i = (y * W + x) as usize;
        p[0][i] == RGBA && p[1][i] == 0xDEAD_BEEF
    }

    #[test]
    fn vk_gpu_a_clear_outside_a_pass_hits_the_views_mip_and_layer() {
        // A target on mip 1, layer 1 of a 2-mip, 2-layer image, cleared with
        // no rects outside any pass: exactly that subresource changes (the
        // clear addresses the image, so it takes the view's mip and layer).
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let d = &dev.device;
        let w = world(dev, "clear-mip");
        let format = vk::Format::R32_UINT;
        let ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: W,
                height: H,
                depth: 1,
            })
            .mip_levels(2)
            .array_layers(2)
            .samples(vk::SampleCountFlags::TYPE_1)
            .usage(
                vk::ImageUsageFlags::COLOR_ATTACHMENT
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST,
            );
        // SAFETY: valid create infos; destroyed at the end.
        let (image, mem, view) = unsafe {
            let image = d.create_image(&ci, None).unwrap();
            let req = d.get_image_memory_requirements(image);
            let ty = dev
                .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                .unwrap();
            let mem = d
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(ty),
                    None,
                )
                .unwrap();
            d.bind_image_memory(image, mem, 0).unwrap();
            let view = d
                .create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(format)
                        .subresource_range(
                            vk::ImageSubresourceRange::default()
                                .aspect_mask(vk::ImageAspectFlags::COLOR)
                                .base_mip_level(1)
                                .level_count(1)
                                .base_array_layer(1)
                                .layer_count(1),
                        ),
                    None,
                )
                .unwrap();
            (image, mem, view)
        };
        let prelude = crate::sync::Prelude::default();
        prelude.add_image(image, vk::ImageAspectFlags::COLOR, true);
        dev.once(|cb| prelude.record(d, cb)).unwrap();
        let t = ColorTarget {
            view,
            image,
            format,
            extent: vk::Extent2D {
                width: W / 2,
                height: H / 2,
            },
            layers: 1,
            mip: 1,
            first_layer: 1,
        };
        let mut r = w.recorder(dev);
        r.clear_color(&t, [7.0, 0.0, 0.0, 0.0], &[]);
        r.barrier(&[crate::sync::ConsoleBarrier::Global {
            sync_before: 0,
            sync_after: 0,
            access_before: 0,
            access_after: 0,
        }]);
        // Both mips, both layers: mip 0 at 0 (2 x 128 bytes), mip 1 at 256
        // (2 x 32 bytes); `back` holds exactly that.
        let region = |mip: u32, at: u64, (width, height)| {
            vk::BufferImageCopy2::default()
                .buffer_offset(at)
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .mip_level(mip)
                        .layer_count(2),
                )
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })
        };
        r.copy_image_to_buffer(
            w.back.buffer,
            image,
            &[region(0, 0, (W, H)), region(1, 256, (W / 2, H / 2))],
        );
        w.run(dev, r.finish().unwrap());
        let x = w.back.words()[..80].to_vec();
        assert_eq!(&x[..64], &[0; 64][..], "mip 0, both layers: untouched");
        assert_eq!(&x[64..72], &[0; 8][..], "mip 1, layer 0: untouched");
        assert_eq!(&x[72..80], &[7; 8][..], "mip 1, layer 1: cleared");
        // SAFETY: idle (run waited); ours.
        unsafe {
            d.destroy_image_view(view, None);
            d.destroy_image(image, None);
            d.free_memory(mem, None);
        }
        w.end(dev);
        k.vvl_check().unwrap();
    }

    /// `Recorder::trip_buffer` (r1z2's device-local round trips): two trips
    /// through one buffer in one recording, A -> B, then B -> C, each half
    /// ordered by a transfer barrier and the buffer's reuse by the barrier
    /// `trip_buffer` queues; C holds A's texels, a larger request gets a new
    /// buffer, and the pool takes the buffers back with the arena (VVL with
    /// sync validation sees no hazard).
    #[test]
    fn vk_gpu_trips_through_one_device_local_buffer_keep_their_order() {
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let d = &dev.device;
        let w = world(dev, "trips");
        // The heap's own setup reports (the null-descriptor probe's fake
        // addresses; every list test on t3, before this one existed) are not
        // this test's: start the validation messages from here.
        let _ = k.vvl_check();
        let format = vk::Format::R32_UINT;
        let ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: W,
                height: H,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .usage(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST);
        let prelude = crate::sync::Prelude::default();
        // SAFETY: valid create infos; destroyed at the end.
        let images: Vec<(vk::Image, vk::DeviceMemory)> = (0..3)
            .map(|_| unsafe {
                let image = d.create_image(&ci, None).unwrap();
                let req = d.get_image_memory_requirements(image);
                let ty = dev
                    .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                    .unwrap();
                let mem = d
                    .allocate_memory(
                        &vk::MemoryAllocateInfo::default()
                            .allocation_size(req.size)
                            .memory_type_index(ty),
                        None,
                    )
                    .unwrap();
                d.bind_image_memory(image, mem, 0).unwrap();
                prelude.add_image(image, vk::ImageAspectFlags::COLOR, true);
                (image, mem)
            })
            .collect();
        dev.once(|cb| prelude.record(d, cb)).unwrap();
        let (a, b, c) = (images[0].0, images[1].0, images[2].0);
        let texels = (W * H) as usize;
        let len = (texels * 4) as u64;
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let src = dev
            .buffer(len, vk::BufferUsageFlags::TRANSFER_SRC, host)
            .unwrap();
        let want: Vec<u32> = (0..texels as u32).map(|i| i * 3 + 1).collect();
        src.words()[..texels].copy_from_slice(&want);
        let region = vk::BufferImageCopy2::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width: W,
                height: H,
                depth: 1,
            });
        let mut r = w.recorder(dev);
        r.copy_buffer_to_image(a, src.buffer, &[region]);
        r.full_barrier();
        let t1 = r.trip_buffer(len).expect("a trip buffer");
        r.copy_image_to_buffer(t1, a, &[region]);
        r.own_barrier(
            S::ALL_TRANSFER,
            A::TRANSFER_WRITE,
            S::ALL_TRANSFER,
            A::TRANSFER_READ,
        );
        r.copy_buffer_to_image(b, t1, &[region]);
        r.full_barrier();
        let t2 = r.trip_buffer(len).expect("a trip buffer");
        assert_eq!(t1, t2, "the recording's buffer serves its next trip");
        r.copy_image_to_buffer(t2, b, &[region]);
        r.own_barrier(
            S::ALL_TRANSFER,
            A::TRANSFER_WRITE,
            S::ALL_TRANSFER,
            A::TRANSFER_READ,
        );
        r.copy_buffer_to_image(c, t2, &[region]);
        r.full_barrier();
        r.copy_image_to_buffer(w.back.buffer, c, &[region]);
        let big = r.trip_buffer(TRIP_STEP * 2).expect("a bigger trip buffer");
        assert_ne!(big, t1, "a bigger request gets a buffer of its own");
        w.run(dev, r.finish().unwrap());
        assert_eq!(&w.back.words()[..texels], &want[..], "C holds A's texels");
        // The arena went back with its two buffers: both are idle again and
        // the next recording takes one.
        assert_eq!(lock(&w.arenas.trips).len(), 2);
        let mut r = w.recorder(dev);
        assert!(r.trip_buffer(len).is_some());
        assert_eq!(lock(&w.arenas.trips).len(), 1);
        w.run(dev, r.finish().unwrap());
        dev.free(&src);
        // SAFETY: idle (run waited); ours.
        unsafe {
            for (image, mem) in images {
                d.destroy_image(image, None);
                d.free_memory(mem, None);
            }
        }
        w.end(dev);
        k.vvl_check().unwrap();
    }

    /// `VICTORY_VK_WAIT_MERGE`: a wait met before anything was recorded in
    /// the command buffer folds into its wait when one implies the other
    /// (the list's first buffer has none), and ends the buffer otherwise.
    #[test]
    fn vk_gpu_waits_on_an_empty_segment_fold_only_when_one_implies_the_other() {
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let w = world(dev, "wait-merge");
        let _ = k.vvl_check();
        let wait = |address: u64, comparison: u32, reference: u64| ValueWait {
            address,
            comparison,
            reference,
            wide: false,
        };
        let mut r = w.recorder(dev);
        // The list's first buffer: nothing recorded, no wait of its own.
        r.wait_value(wait(0x100, 7, 1));
        // `>= 3` implies `>= 1`: one wait, the stronger.
        r.wait_value(wait(0x100, 7, 3));
        // A barrier alone records nothing yet; `>= 2` is implied by `>= 3`.
        r.full_barrier();
        r.wait_value(wait(0x100, 7, 2));
        // Another address: a buffer of its own.
        r.wait_value(wait(0x200, 3, 5));
        // Work, then a wait the empty-buffer rule does not apply to.
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let src = dev
            .buffer(64, vk::BufferUsageFlags::TRANSFER_SRC, host)
            .unwrap();
        r.copy_buffer((w.back.buffer, 64), (src.buffer, 0), 16);
        r.wait_value(wait(0x200, 7, 5));
        let rec = r.finish().unwrap();
        let waits: Vec<Option<ValueWait>> = rec.segments.iter().map(|s| s.wait).collect();
        if wait_merge_on() {
            assert_eq!(
                waits,
                [
                    Some(wait(0x100, 7, 3)),
                    Some(wait(0x200, 3, 5)),
                    Some(wait(0x200, 7, 5)),
                ]
            );
        } else {
            // The first buffer (no wait) and one per wait.
            assert_eq!(waits.len(), 6);
        }
        w.run(dev, rec);
        dev.free(&src);
        w.end(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_cpu_restart_is_on_for_cut_strips_only() {
        // D3D12 applies the strip cut to strips only (P4, p4-sonnet 12-02).
        use vk::PrimitiveTopology as T;
        for t in [
            T::LINE_STRIP,
            T::TRIANGLE_STRIP,
            T::TRIANGLE_STRIP_WITH_ADJACENCY,
        ] {
            assert!(restarts(true, t), "{t:?}");
            assert!(!restarts(false, t), "{t:?}");
        }
        for t in [T::POINT_LIST, T::LINE_LIST, T::TRIANGLE_LIST, T::PATCH_LIST] {
            assert!(!restarts(true, t), "{t:?}");
        }
    }

    #[test]
    fn vk_gpu_a_strip_cut_pipeline_draws_a_list_without_restart() {
        // P4's finding (p4-sonnet 12-02): a PSO with a strip cut and a
        // triangle topology type baked primitive restart into a list
        // topology (VUID-VkPipelineInputAssemblyStateCreateInfo-topology-06252
        // without primitiveTopologyListRestart). Restart is dynamic now and
        // off for lists: the same draw as `vk_gpu_clear_and_draw_offscreen`'s
        // right half, VVL clean.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let w = world(dev, "cut");
        let spirv = |words: &[u32]| {
            Arc::new(Spirv {
                words: words.to_vec(),
                wave_size: 0,
            })
        };
        let root = |user, base| RootLayout {
            user_data_words: user,
            push_base: base,
            ..Default::default()
        };
        let mut cut_key = key();
        cut_key.strip_cut = true;
        let cut = w
            .pool
            .wait(w.pool.graphics(
                &cut_key,
                vec![
                    (Stage::Vertex, spirv(TRI_VERT), root(2, 0)),
                    (Stage::Pixel, spirv(TRI_FRAG), root(4, 16)),
                ],
            ))
            .unwrap();
        assert!(cut.strip_cut);
        let mut r = w.recorder(dev);
        setup(&mut r, &w, (W / 2) as i32);
        r.set_pipeline(&cut);
        r.draw(3, 1, 0, 0);
        let rec = r.finish().unwrap();
        w.run(dev, rec);
        let p = w.pixels(dev);
        for y in 0..H {
            for x in W / 2..W {
                assert!(drawn(&p, x, y), "drawn ({x},{y})");
            }
        }
        w.end(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_clear_and_draw_offscreen() {
        // clear_color the left half red, draw the right half; an occlusion query
        // counts the drawn pixels; arenas come back and are reused.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let w = world(dev, "draw");
        let q = crate::query::QueryHeap::new(dev, crate::query::QueryKind::Occlusion, 1).unwrap();
        let mut r = w.recorder(dev);
        q.record_reset(dev, r.cb(), 0, 1);
        r.clear_color(&w.colors[0], [1.0, 0.0, 0.0, 1.0], &[half(0)]);
        setup(&mut r, &w, (W / 2) as i32);
        r.query_begin(&q, 0, true);
        r.draw(3, 1, 0, 0);
        r.query_end(&q, 0);
        let mut rec = r.finish().unwrap();
        assert_eq!(rec.segments.len(), 1);
        assert!(rec.segments[0].wait.is_none());
        // The query result after the list.
        let r2 = w.recorder(dev);
        q.record_resolve(
            dev,
            r2.cb(),
            0,
            1,
            (w.back.buffer, 2 * u64::from(W * H) * 4),
        );
        let rec2 = r2.finish().unwrap();
        rec.segments.extend(rec2.segments);
        w.run(dev, rec);
        w.arenas.give_back(rec2.arena);
        let samples = {
            let n = (2 * W * H) as usize;
            let x = w.back.words();
            u64::from(x[n]) | (u64::from(x[n + 1]) << 32)
        };
        assert_eq!(
            samples,
            u64::from(W / 2 * H),
            "the right half's pixels, 1 sample each"
        );
        let p = w.pixels(dev);
        let red = u32::from_le_bytes([255, 0, 0, 255]);
        for y in 0..H {
            for x in 0..W {
                let i = (y * W + x) as usize;
                if x < W / 2 {
                    assert_eq!(p[0][i], red, "cleared ({x},{y})");
                } else {
                    assert!(drawn(&p, x, y), "drawn ({x},{y})");
                }
            }
        }
        // Arenas: made on demand, reused once given back (reset by the next owner).
        let (made, free) = w.arenas.counts();
        assert_eq!(made, free);
        let again = w.recorder(dev).finish().unwrap();
        assert_eq!(w.arenas.counts().0, made, "a free arena was reused");
        w.arenas.give_back(again.arena);
        q.destroy(dev);
        w.end(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_state_survives_a_wait_value_split() {
        // Pipeline, push block, viewport and targets set before a wait_value;
        // a draw after it renders the same as one before, and the pass resumes
        // with LOAD (the left half drawn before the split stays).
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let w = world(dev, "split");
        let mut r = w.recorder(dev);
        setup(&mut r, &w, 0);
        r.draw(3, 1, 0, 0);
        let wait = ValueWait {
            address: 0x1_0000,
            comparison: 3,
            reference: 1,
            wide: false,
        };
        r.wait_value(wait);
        r.set_scissors(&[half((W / 2) as i32)]);
        r.draw(3, 1, 0, 0);
        let rec = r.finish().unwrap();
        assert_eq!(rec.segments.len(), 2);
        assert_eq!(rec.segments[0].wait, None);
        assert_eq!(rec.segments[1].wait, Some(wait));
        w.run(dev, rec);
        let p = w.pixels(dev);
        for y in 0..H {
            for x in 0..W {
                assert!(drawn(&p, x, y), "({x},{y})");
            }
        }
        w.end(dev);
        k.vvl_check().unwrap();
    }

    /// The recorded list keeps names of its own for the sparse pool's exact
    /// waits, without the broad ones (`mem::sparse::strong`).
    #[test]
    fn vk_gpu_a_list_with_a_broad_name_keeps_the_others_apart() {
        use victory_mem::{PAGE, Range};
        let Some(k) = Kit::for_test() else { return };
        let w = world(&k.dev, "broad");
        for broad in [false, true] {
            let mut r = w.recorder(&k.dev);
            let small = Range::new(1 << 32, PAGE);
            r.note_named(small);
            let long = Range::new(1 << 32, 1 << 30);
            if broad {
                r.note_named(long);
            }
            let rec = r.finish().unwrap();
            let on = broad && crate::mem::sparse::strong::strong_max() < 1 << 30;
            assert_eq!(rec.named, [if broad { long } else { small }]);
            assert_eq!(rec.named_exact, on.then(|| vec![small]));
        }
    }

    /// Of a root SRV in no known buffer only the start is an exact name; one with
    /// a known buffer is exact whole. Both are named whole.
    #[test]
    fn vk_gpu_p99_an_unknown_root_srv_is_exact_at_its_start_only() {
        use crate::mem::sparse::strong;
        use victory_mem::Range;
        let Some(k) = Kit::for_test() else { return };
        let Some(exact) = strong::unknown_exact().filter(|_| strong::strong_max() >= 4 << 20)
        else {
            return;
        };
        let w = world(&k.dev, "unknown");
        let mut r = w.recorder(&k.dev);
        let view = |mb: u64| Range::new((1 << 32) + (mb << 20), 4 << 20);
        r.note_named_as(view(0), "root-srv-unknown");
        r.note_named_as(view(8), "root-srv");
        let rec = r.finish().unwrap();
        assert_eq!(rec.named, [view(0), view(8)]);
        let start = Range::new(view(0).start, exact);
        assert_eq!(rec.named_exact, Some(vec![start, view(8)]));
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_write64_is_never_seen_torn() {
        // Value writes inside an open pass: whole stores (one aligned 64-bit
        // store each, the ValueWriter's), in order, listed in the segment; the
        // pass resumes with LOAD; named and gpu_writes reach `Recorded`.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let w = world(dev, "write");
        let at = 2 * u64::from(W * H) * 4;
        w.back.words()[(at / 4) as usize..].fill(0xFFFF_FFFF);
        let base = w.back.address + at;
        let mut r = w.recorder(dev);
        r.note_named(victory_mem::Range::new(0x5000, 0x100));
        r.note_gpu_write(victory_mem::Range::new(0x9000, 0x40));
        setup(&mut r, &w, 0);
        r.draw(3, 1, 0, 0);
        let writes = [
            ValueWrite {
                address: 0x9000,
                gpu: base + 8,
                value: 0x1111_1111_2222_2222,
                wide: true,
            },
            ValueWrite {
                address: 0x9010,
                gpu: base + 20,
                value: 0xFFFF_FFFF_3333_3333,
                wide: false,
            },
            ValueWrite {
                address: 0x9000,
                gpu: base + 8,
                value: 0x4444_4444_5555_5555,
                wide: true,
            },
        ];
        for x in writes {
            r.write_value(x);
        }
        r.set_scissors(&[half((W / 2) as i32)]);
        r.draw(3, 1, 0, 0);
        let rec = r.finish().unwrap();
        assert_eq!(rec.segments.len(), 1);
        assert_eq!(rec.segments[0].writes, writes.to_vec());
        // (`finish` rounds names to whole pages.)
        let named = |start: u64, len: u64| {
            let mut all = rec.named.iter();
            all.any(|r| r.start <= start && start + len <= r.end)
        };
        assert!(named(0x5000, 0x100));
        assert!(named(0x9000, 0x40), "a written range is named too (S3)");
        assert!(
            rec.gpu_writes
                .contains(&victory_mem::Range::new(0x9000, 0x40))
        );
        // The recorder adds each value write's own range (written and named).
        assert!(rec.gpu_writes.contains(&victory_mem::Range::new(0x9010, 4)));
        assert!(named(0x9010, 4));
        w.run(dev, rec);
        let x = w.back.words()[(at / 4) as usize..(at / 4) as usize + 8].to_vec();
        assert_eq!(
            (x[2], x[3]),
            (0x5555_5555, 0x4444_4444),
            "the last 64-bit write"
        );
        assert_eq!(x[5], 0x3333_3333, "the 32-bit write's low half");
        assert_eq!(
            (x[4], x[6]),
            (0xFFFF_FFFF, 0xFFFF_FFFF),
            "nothing around them"
        );
        let p = w.pixels(dev);
        for y in 0..H {
            for x in 0..W {
                assert!(drawn(&p, x, y), "({x},{y}): both halves, around the writes");
            }
        }
        w.end(dev);
        k.vvl_check().unwrap();
    }

    // ---- WP-10 (vk-lead, 12-02): `Recorder::indirect`. ----

    /// The group counter's compute pipeline (`COUNT_GROUPS`: root UAV 0).
    fn counter_pipeline(w: &World) -> Pipeline {
        let root = RootLayout {
            root_views: vec![(0, crate::shader::layout::RootViewKind::Uav)],
            ..Default::default()
        };
        let spirv = Arc::new(Spirv {
            words: super::test_shaders::COUNT_GROUPS.to_vec(),
            wave_size: 0,
        });
        w.pool.wait(w.pool.compute(spirv, root)).unwrap()
    }

    /// Runs `rec` as submit will: its hoisted clamps first (after the
    /// barrier submit puts before them), then its segments.
    fn run_clamped(w: &World, dev: &Device, rec: Recorded) {
        if let Some(h) = rec.hoisted {
            let clamp = w.arenas.clamp(dev).unwrap();
            dev.once(|cb| {
                let mb = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_READ)];
                // SAFETY: recording outside a pass.
                unsafe {
                    dev.device.cmd_pipeline_barrier2(
                        cb,
                        &vk::DependencyInfo::default().memory_barriers(&mb),
                    )
                };
                clamp.record_batch(&dev.device, cb, h.table, h.rows, h.most, h.audit);
            })
            .unwrap();
        }
        w.run(dev, rec);
    }

    fn args_buffer(dev: &Device) -> Buf {
        let b = dev
            .buffer(
                4096,
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
                host(),
            )
            .unwrap();
        b.words().fill(0);
        b
    }

    #[test]
    fn vk_gpu_deferred_value_writes_land_in_order_before_an_indirect_read() {
        // T2.6b: buffer value writes may be deferred past a dispatch; two
        // stores to one address keep their order, and an indirect call
        // reading them (the console's command processor runs both in order)
        // sees them.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let w = world(dev, "deferred-values");
        let count = counter_pipeline(&w);
        let args = args_buffer(dev);
        let cnt = args_buffer(dev);
        let mut r = w.recorder(dev);
        r.set_pipeline(&count);
        r.set_root_view(Bind::Compute, Stage::Compute, 0, cnt.address);
        let vw = |address: u64, gpu: u64, value: u64, wide: bool| ValueWrite {
            address,
            gpu,
            value,
            wide,
        };
        r.write_value_buf(vw(0x7000, args.address, 9, false), args.buffer, 0);
        r.write_value_buf(
            vw(0x7000, args.address, 2 | (3u64 << 32), true),
            args.buffer,
            0,
        );
        r.write_value_buf(vw(0x7008, args.address + 8, 4, false), args.buffer, 8);
        r.dispatch(1, 1, 1);
        r.indirect(Indirect::DispatchSingle, args.address, 12, 1, None, true);
        let rec = r.finish().unwrap();
        assert_eq!(
            rec.segments.iter().map(|s| s.writes.len()).sum::<usize>(),
            3
        );
        run_clamped(&w, dev, rec);
        assert_eq!(&args.words()[..3], &[2, 3, 4], "the later store wins");
        assert_eq!(
            cnt.words()[0],
            1 + 2 * 3 * 4,
            "the dispatch, then 2x3x4 groups"
        );
        dev.free(&args);
        dev.free(&cnt);
        w.end(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_indirect_dispatch_single_0x69_and_inline_clamp() {
        // indirect.rs contract: a 0x69 (DispatchSingle) whose arguments a value
        // write in the same list just made is clamped inline; one with nothing
        // before it is hoisted (run by "submit" before the list); a wait_value
        // makes the next one inline. Bounds: y and z at most 65,535.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let w = world(dev, "indirect-0x69");
        let count = counter_pipeline(&w);
        let args = args_buffer(dev);
        let cnt = args_buffer(dev);
        let counter = || cnt.words()[0];

        // 1. A writer before the call: inline.
        let mut r = w.recorder(dev);
        r.set_pipeline(&count);
        r.set_root_view(Bind::Compute, Stage::Compute, 0, cnt.address);
        r.write_value(ValueWrite {
            address: 0x7000,
            gpu: args.address,
            value: 1 | (70_000u64 << 32),
            wide: true,
        });
        r.write_value(ValueWrite {
            address: 0x7008,
            gpu: args.address + 8,
            value: 1,
            wide: false,
        });
        r.indirect(Indirect::DispatchSingle, args.address, 12, 1, None, true);
        let rec = r.finish().unwrap();
        assert_eq!(rec.clamps.len(), 1);
        let e = rec.clamps[0];
        assert_eq!(
            (e.kind, e.args, e.stride, e.max_count, e.count_at, e.at),
            (
                Indirect::DispatchSingle,
                args.address,
                12,
                1,
                None,
                indirect::ClampAt::Inline
            ),
            "after a value write: inline (indirect.rs: a writer before the call)"
        );
        assert_eq!(rec.hoisted, None, "nothing hoisted");
        run_clamped(&w, dev, rec);
        assert_eq!(
            counter(),
            65_535,
            "y clamped to 65,535 (indirect.rs bounds)"
        );

        // 2. Nothing before the call: hoisted; after a wait_value: inline.
        cnt.words()[0] = 0;
        args.words()[..3].copy_from_slice(&[2, 1, 100_000]);
        let mut r = w.recorder(dev);
        r.set_pipeline(&count);
        r.set_root_view(Bind::Compute, Stage::Compute, 0, cnt.address);
        r.indirect(Indirect::DispatchSingle, args.address, 12, 1, None, true);
        r.wait_value(ValueWait {
            address: 0x7100,
            comparison: 7,
            reference: 0,
            wide: false,
        });
        r.indirect(Indirect::DispatchSingle, args.address, 12, 1, None, true);
        let rec = r.finish().unwrap();
        assert_eq!(rec.segments.len(), 2);
        let at: Vec<_> = rec.clamps.iter().map(|e| e.at).collect();
        assert_eq!(
            at,
            vec![indirect::ClampAt::Hoisted, indirect::ClampAt::Part(1)],
            "a wait_value orders the list after other work: not hoisted after it, \
             but batched before its segment (Wave 37), behind the wait"
        );
        assert_ne!(rec.clamps[0].ring, rec.clamps[1].ring, "a slot per call");
        let h = rec.hoisted.expect("one hoisted clamp");
        assert_eq!((h.rows, h.most), (1, 1));
        assert!(rec.segments[0].run.is_empty());
        assert_eq!(rec.segments[1].run.len(), 2, "the batch, then the part");
        assert_eq!(rec.segments[1].run[1], rec.segments[1].cb);
        run_clamped(&w, dev, rec);
        // z clamped to 65,535: 2 x 65,535 groups, twice.
        assert_eq!(counter(), 4 * 65_535);

        dev.free(&args);
        dev.free(&cnt);
        w.end(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_indirect_dispatch_count_empties_records_past_it_on_a_reused_arena() {
        // Vulkan has no counted dispatch: one vkCmdDispatchIndirect per record
        // up to max_count, and the clamp writes the records past the count
        // empty. Run once with a count of 3 (the third record runs 50 groups),
        // then again on the same arena and ring slot with a count of 2: the
        // third record's stale 50 must not run.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let w = world(dev, "indirect-count");
        let count = counter_pipeline(&w);
        let args = args_buffer(dev);
        let cnt = args_buffer(dev);
        // Records at stride 16 (a word past the arguments), count at 256.
        args.words()[..12].copy_from_slice(&[2, 1, 1, 0, 3, 1, 1, 0, 50, 1, 1, 0]);
        let count_at = args.address + 256;
        let mut slots = Vec::new();
        for (n, expect) in [(3u32, 55u32), (2, 5)] {
            args.words()[64] = n;
            cnt.words()[0] = 0;
            let made = w.arenas.counts().0;
            let mut r = w.recorder(dev);
            r.set_pipeline(&count);
            r.set_root_view(Bind::Compute, Stage::Compute, 0, cnt.address);
            r.indirect(
                Indirect::Dispatch,
                args.address,
                16,
                3,
                Some(count_at),
                true,
            );
            let rec = r.finish().unwrap();
            assert_eq!(rec.clamps[0].at, indirect::ClampAt::Hoisted);
            assert_eq!(rec.clamps[0].count_at, Some(count_at));
            assert_eq!(rec.hoisted.map(|h| (h.rows, h.most)), Some((1, 3)));
            slots.push(rec.clamps[0].ring);
            if n == 2 {
                assert_eq!(w.arenas.counts().0, made, "the arena was reused");
            }
            run_clamped(&w, dev, rec);
            assert_eq!(cnt.words()[0], expect, "count {n}");
        }
        assert_eq!(slots[0], slots[1], "the same ring slot both times");
        dev.free(&args);
        dev.free(&cnt);
        w.end(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_indirect_draw_count_hoisted_then_part_after_a_copy() {
        // Draws: vkCmdDrawIndirectCount from the slot. The first (left half,
        // count 1 of 4) is hoisted: state setting and draws don't make a call
        // inline. A copy then makes the second (right half) not hoistable:
        // its pass begins a new part, clamped before it (Wave 37); the pass
        // resumes with LOAD, so the left half stays drawn.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let w = world(dev, "indirect-draw");
        let args = args_buffer(dev);
        // Draw records (3 vertices, 1 instance) at 0 and 64; a count of 1 at 128.
        args.words()[..4].copy_from_slice(&[3, 1, 0, 0]);
        args.words()[16..20].copy_from_slice(&[3, 1, 0, 0]);
        args.words()[32] = 1;
        let mut r = w.recorder(dev);
        setup(&mut r, &w, 0);
        r.draw(0, 0, 0, 0);
        r.indirect(
            Indirect::Draw,
            args.address,
            16,
            4,
            Some(args.address + 128),
            true,
        );
        r.copy_buffer((args.buffer, 1024), (args.buffer, 2048), 16);
        r.set_scissors(&[half((W / 2) as i32)]);
        r.indirect(Indirect::Draw, args.address + 64, 16, 1, None, true);
        let rec = r.finish().unwrap();
        let at: Vec<_> = rec.clamps.iter().map(|e| e.at).collect();
        assert_eq!(
            at,
            vec![indirect::ClampAt::Hoisted, indirect::ClampAt::Part(1)],
            "a draw before the call: still hoisted; a copy: batched before the next part"
        );
        assert_eq!(rec.hoisted.map(|h| (h.rows, h.most)), Some((1, 4)));
        assert_eq!(rec.segments[0].run.len(), 3, "part 0, the batch, part 1");
        run_clamped(&w, dev, rec);
        let p = w.pixels(dev);
        for y in 0..H {
            for x in 0..W {
                assert!(drawn(&p, x, y), "({x},{y})");
            }
        }
        dev.free(&args);
        w.end(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_part_clamps_batch_a_pass_after_a_copy_with_no_pass_break() {
        // Wave 37 (run 2327: every mesh call after a write ended its pass,
        // 432k pass breaks a 10 s). A clean list's call is hoisted, with no
        // part split. Then a copy writes the draw record (the record's slot
        // starts empty: a clamp that ran before the copy would draw
        // nothing), and a pass holds three indirect draws: the pass begins a
        // new part, the three clamps run in one batch before it, after the
        // copy, and the pass is never ended for them.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let w = world(dev, "part-clamps");
        let args = args_buffer(dev);
        args.words()[..4].fill(0);
        args.words()[16..20].copy_from_slice(&[3, 1, 0, 0]);

        // 1. Nothing written: hoisted, one part.
        let mut r = w.recorder(dev);
        setup(&mut r, &w, 0);
        r.indirect(Indirect::Draw, args.address + 64, 16, 1, None, true);
        let rec = r.finish().unwrap();
        assert_eq!(rec.clamps[0].at, indirect::ClampAt::Hoisted);
        assert!(rec.segments[0].run.is_empty(), "no part split");
        run_clamped(&w, dev, rec);

        // 2. A copy, then a pass of three indirect draws.
        let mut r = w.recorder(dev);
        r.copy_buffer((args.buffer, 0), (args.buffer, 64), 16);
        setup(&mut r, &w, 0);
        r.indirect(Indirect::Draw, args.address, 16, 1, None, true);
        r.set_scissors(&[half((W / 2) as i32)]);
        r.indirect(Indirect::Draw, args.address, 16, 1, None, true);
        r.indirect(Indirect::Draw, args.address, 16, 1, None, true);
        let passes = r
            .fence_log
            .iter()
            .filter(|e| matches!(e, FenceEv::Pass))
            .count();
        assert_eq!(passes, 1, "one pass: no break for the clamps");
        let rec = r.finish().unwrap();
        let at: Vec<_> = rec.clamps.iter().map(|e| e.at).collect();
        assert_eq!(at, vec![indirect::ClampAt::Part(1); 3]);
        assert_eq!(rec.hoisted, None);
        assert_eq!(rec.segments.len(), 1);
        let run = &rec.segments[0].run;
        assert_eq!(
            run.len(),
            3,
            "part 0 (the copy), the batch, part 1 (the pass)"
        );
        assert_eq!(run[0], rec.segments[0].cb);
        run_clamped(&w, dev, rec);
        let p = w.pixels(dev);
        for y in 0..H {
            for x in 0..W {
                assert!(
                    drawn(&p, x, y),
                    "({x},{y}): the batch saw the copied record"
                );
            }
        }
        dev.free(&args);
        w.end(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_part_split_only_for_a_clamped_calls_pass() {
        // Wave 38: after a write, a pass a plain draw begins is not a new
        // part (Wave 37 split there for nothing); a clamped indirect call
        // with no pass open still begins its pass in a new part, batched;
        // one in a pass that is already open after the write is inline.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let w = world(dev, "part-split-w38");
        // (Another test may have had a pipeline of this handle.)
        indirect_vis::SPLITS.forget();
        let args = args_buffer(dev);
        args.words()[..4].fill(0);
        args.words()[16..20].copy_from_slice(&[3, 1, 0, 0]);
        let passes = |r: &Recorder| {
            r.fence_log
                .iter()
                .filter(|e| matches!(e, FenceEv::Pass))
                .count()
        };

        // 1. A copy, then a plain draw's pass: no split.
        let mut r = w.recorder(dev);
        r.copy_buffer((args.buffer, 1024), (args.buffer, 2048), 16);
        setup(&mut r, &w, 0);
        r.draw(3, 1, 0, 0);
        assert_eq!(passes(&r), 1);
        assert!(r.parts.is_empty(), "the draw's pass is not a new part");
        let rec = r.finish().unwrap();
        assert!(rec.clamps.is_empty());
        assert!(rec.segments[0].run.is_empty(), "no part split, no batch");
        run_clamped(&w, dev, rec);

        // 2. A copy, then a clamped call with no pass open: its pass begins
        //    a new part, its clamp batched before it.
        let mut r = w.recorder(dev);
        r.copy_buffer((args.buffer, 0), (args.buffer, 64), 16);
        setup(&mut r, &w, 0);
        r.indirect(Indirect::Draw, args.address, 16, 1, None, true);
        assert_eq!(passes(&r), 1);
        let rec = r.finish().unwrap();
        assert_eq!(rec.clamps[0].at, indirect::ClampAt::Part(1));
        assert_eq!(rec.segments[0].run.len(), 3, "part 0, the batch, part 1");
        run_clamped(&w, dev, rec);
        let p = w.pixels(dev);
        assert!(drawn(&p, 0, 0), "the batch saw the copied record");

        // 3. Wave 38b: a copy, a plain draw's pass, then two clamped calls in
        //    it: the first breaks the pass once and splits a new part, and
        //    both clamped calls batch into that part with no further breaks.
        let mut r = w.recorder(dev);
        r.copy_buffer((args.buffer, 0), (args.buffer, 64), 16);
        setup(&mut r, &w, 0);
        r.draw(3, 1, 0, 0);
        r.indirect(Indirect::Draw, args.address, 16, 1, None, true);
        r.indirect(Indirect::Draw, args.address, 16, 1, None, true);
        assert_eq!(passes(&r), 2, "one pass break to split into a clean part");
        let rec = r.finish().unwrap();
        assert_eq!(rec.clamps[0].at, indirect::ClampAt::Part(1));
        assert_eq!(rec.clamps[1].at, indirect::ClampAt::Part(1));
        assert_eq!(rec.segments[0].run.len(), 3, "part 0, the batch, part 1");
        run_clamped(&w, dev, rec);

        // 4. The same again: the plain draw's pass begins the new part.
        let mut r = w.recorder(dev);
        r.copy_buffer((args.buffer, 0), (args.buffer, 64), 16);
        setup(&mut r, &w, 0);
        r.draw(3, 1, 0, 0);
        r.indirect(Indirect::Draw, args.address, 16, 1, None, true);
        r.indirect(Indirect::Draw, args.address, 16, 1, None, true);
        assert_eq!(passes(&r), if indirect_vis::on() { 1 } else { 2 });
        let rec = r.finish().unwrap();
        assert_eq!(rec.clamps[0].at, indirect::ClampAt::Part(1));
        assert_eq!(rec.clamps[1].at, indirect::ClampAt::Part(1));
        assert_eq!(rec.segments[0].run.len(), 3, "part 0, the batch, part 1");
        run_clamped(&w, dev, rec);
        let p = w.pixels(dev);
        assert!(drawn(&p, 0, 0), "the batch saw the copied record");
        dev.free(&args);
        w.end(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_part_clamps_a_dispatch_after_a_dispatch_stays_inline() {
        // Wave 37: an indirect dispatch (no pass) after a dispatch in its own
        // part, whose args a declared write may touch: inline, as before.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let w = world(dev, "part-inline");
        let count = counter_pipeline(&w);
        let args = args_buffer(dev);
        let cnt = args_buffer(dev);
        args.words()[..3].copy_from_slice(&[2, 3, 1]);
        let mut r = w.recorder(dev);
        r.set_pipeline(&count);
        r.set_root_view(Bind::Compute, Stage::Compute, 0, cnt.address);
        r.dispatch(1, 1, 1);
        r.indirect(Indirect::DispatchSingle, args.address, 12, 1, None, false);
        let rec = r.finish().unwrap();
        assert_eq!(rec.clamps[0].at, indirect::ClampAt::Inline);
        assert_eq!(rec.hoisted, None);
        assert!(rec.segments[0].run.is_empty(), "no part split, no batch");
        run_clamped(&w, dev, rec);
        assert_eq!(cnt.words()[0], 1 + 2 * 3, "the dispatch, then 2x3 groups");
        dev.free(&args);
        dev.free(&cnt);
        w.end(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_cpu_part_batches_group_each_parts_calls() {
        let e = |at, max_count| ClampEntry {
            kind: Indirect::DispatchMesh,
            args: 0x1000,
            stride: 12,
            max_count,
            count_at: None,
            at,
            ring: 0x2000,
            audit: 0,
        };
        use indirect::ClampAt as A;
        let clamps = [
            e(A::Hoisted, 9),
            e(A::Part(1), 3),
            e(A::Part(1), 7),
            e(A::Inline, 50),
            e(A::Part(3), 2),
        ];
        // One hoisted row first: the part rows start at 1.
        assert_eq!(
            part_batches(&clamps, 1),
            vec![(1, 1, 2, 7), (3, 3, 1, 2)],
            "(part, first row, rows, most)"
        );
        assert!(part_batches(&clamps[..1], 1).is_empty());
    }

    #[test]
    fn vk_cpu_segment_runs_put_each_batch_before_its_part() {
        use ash::vk::Handle;
        let cb = |n: u64| vk::CommandBuffer::from_raw(n);
        // Segment 0: parts 0 and 1 (a batch before 1); segment 1: part 2
        // alone, no batch; segment 2: part 3 alone, a batch before it.
        let parts = [(0, cb(1)), (0, cb(2)), (1, cb(3)), (2, cb(4))];
        let before = [None, Some(cb(10)), None, Some(cb(11))];
        assert_eq!(
            segment_runs(&parts, &before, 3),
            vec![vec![cb(1), cb(10), cb(2)], vec![], vec![cb(11), cb(4)]]
        );
        // Two parts, no batch: both listed.
        assert_eq!(
            segment_runs(&parts[..2], &[None, None], 1),
            vec![vec![cb(1), cb(2)]]
        );
        let seg = Segment {
            cb: cb(3),
            wait: None,
            writes: Vec::new(),
            run: Vec::new(),
            rt_async: Vec::new(),
            reads_rt: false,
        };
        assert_eq!(seg.cbs(), &[cb(3)]);
    }

    // ---- WP-21 (D3, main 12-02): bounded root views. ----

    /// The bounded-read program (`BOUNDED_READ`): root view 0 is a bounded
    /// SRV (set 2 binding 0), root view 1 an unbounded UAV (the output's
    /// address); `user` more user-data words make the push block bigger.
    fn bounded_pipeline(w: &World, user: u32) -> Pipeline {
        use crate::shader::layout::RootViewKind;
        let root = RootLayout {
            user_data_words: user,
            root_views: vec![(0, RootViewKind::Srv), (1, RootViewKind::Uav)],
            bounded: 0b01,
            ..Default::default()
        };
        assert!(root.robust());
        let spirv = Arc::new(Spirv {
            words: super::test_shaders::BOUNDED_READ.to_vec(),
            wave_size: 0,
        });
        let p = w.pool.wait(w.pool.compute(spirv, root)).unwrap();
        assert!(p.robust, "a pipeline with a bounded view is robust");
        p
    }

    /// A zeroed host buffer of 4 KiB whose first words are `words`.
    fn filled(dev: &Device, words: &[u32]) -> Buf {
        let b = args_buffer(dev);
        b.words()[..words.len()].copy_from_slice(words);
        b
    }

    const SRC: [u32; 8] = [1, 2, 3, 4, 5, 6, 7, 8];

    #[test]
    fn vk_gpu_a_bounded_root_view_reads_zeros_past_its_range() {
        // D3, main 12-02: a title root SRV is read through a bounded
        // storage-buffer descriptor (set 2): the source holds 1..8, the
        // range is 16 bytes, so the program reads [1, 2, 3, 4, 0, 0, 0, 0];
        // range 0 reads all zeros.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let w = world(dev, "bounded-zeros");
        let cs = bounded_pipeline(&w, 0);
        let src = filled(dev, &SRC);
        let out = filled(dev, &[]);
        for (range, want) in [(16, [1, 2, 3, 4, 0, 0, 0, 0]), (0, [0; 8]), (32, SRC)] {
            out.words()[..8].fill(0xFFFF_FFFF);
            let mut r = w.recorder(dev);
            r.set_pipeline(&cs);
            r.set_root_view_range(Bind::Compute, Stage::Compute, 0, src.address, range);
            r.set_root_view(Bind::Compute, Stage::Compute, 1, out.address);
            r.dispatch(1, 1, 1);
            let rec = r.finish().unwrap();
            assert_eq!(
                rec.counters,
                ListCounters {
                    root_view_sets: 1,
                    root_view_writes: 1,
                    robust_calls: 1
                }
            );
            w.run(dev, rec);
            assert_eq!(&out.words()[..8], &want, "range {range}");
        }
        dev.free(&src);
        dev.free(&out);
        w.end(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_root_view_descriptors_are_written_only_on_change() {
        // D3, main 12-02: one record per change of a bounded view's (address,
        // range), not per draw: two dispatches with the same bounded view take
        // one record; changing only the unbounded view takes none; changing
        // the bounded view takes the second. Every dispatch is robust.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let w = world(dev, "bounded-writes");
        let cs = bounded_pipeline(&w, 0);
        let other: Vec<u32> = SRC.iter().map(|x| x + 10).collect();
        let (a, b) = (filled(dev, &SRC), filled(dev, &other));
        let outs = [filled(dev, &[]), filled(dev, &[]), filled(dev, &[])];
        let mut r = w.recorder(dev);
        r.set_pipeline(&cs);
        let (c, s) = (Bind::Compute, Stage::Compute);
        r.set_root_view_range(c, s, 0, a.address, 32);
        r.set_root_view(c, s, 1, outs[0].address);
        r.dispatch(1, 1, 1);
        r.dispatch(1, 1, 1);
        assert_eq!(r.counters.root_view_sets, 1, "the same view twice");
        r.set_root_view(c, s, 1, outs[1].address);
        r.dispatch(1, 1, 1);
        assert_eq!(
            r.counters.root_view_sets, 1,
            "only the unbounded view changed"
        );
        // The same (address, range) again is no change either.
        r.set_root_view_range(c, s, 0, a.address, 32);
        r.dispatch(1, 1, 1);
        assert_eq!(r.counters.root_view_sets, 1, "set again, unchanged");
        r.set_root_view(c, s, 1, outs[2].address);
        r.set_root_view_range(c, s, 0, b.address, 32);
        r.dispatch(1, 1, 1);
        let rec = r.finish().unwrap();
        assert_eq!(
            rec.counters,
            ListCounters {
                root_view_sets: 2,
                root_view_writes: 2,
                robust_calls: 5
            },
            "robust_calls counts every dispatch"
        );
        w.run(dev, rec);
        assert_eq!(&outs[0].words()[..8], &SRC);
        assert_eq!(&outs[1].words()[..8], &SRC);
        assert_eq!(&outs[2].words()[..8], &other[..]);
        for buf in [&a, &b, &outs[0], &outs[1], &outs[2]] {
            dev.free(buf);
        }
        w.end(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_w28a_set_2_records_read_the_same_on_and_off() {
        // Wave 28A (`VICTORY_VK_W28A_REC_OPT`): the one-pass records with
        // the direct packing and the span-only copy give every dispatch the
        // same bytes, records and counts as the path before them: a partial
        // range, a null (range 0), a layout change with another view, back
        // to the first layout (the same record), and a change again.
        let Some(k) = Kit::for_test() else { return };
        // Earlier tests' messages are theirs.
        let _ = k.vvl_check();
        let dev = &k.dev;
        let w = world(dev, "w28a-records");
        let (a16, b32) = (bounded_pipeline(&w, 0), bounded_pipeline(&w, 4));
        let other: Vec<u32> = SRC.iter().map(|x| x + 10).collect();
        let (src, src2) = (filled(dev, &SRC), filled(dev, &other));
        let fast = w.heap.addrs(&w.samplers).root_views.fast.is_some();
        let mut got = Vec::new();
        for on in [false, true] {
            let outs: Vec<Buf> = (0..5).map(|_| filled(dev, &[])).collect();
            for o in &outs {
                o.words()[..8].fill(0xFFFF_FFFF);
            }
            let (c, s) = (Bind::Compute, Stage::Compute);
            let mut r = w.recorder(dev);
            r.set_w28a(on);
            r.set_pipeline(&a16);
            r.set_root_view_range(c, s, 0, src.address + 16, 16);
            r.set_root_view(c, s, 1, outs[0].address);
            r.dispatch(1, 1, 1);
            r.set_root_view_range(c, s, 0, src.address, 0);
            r.set_root_view(c, s, 1, outs[1].address);
            r.dispatch(1, 1, 1);
            r.set_pipeline(&b32);
            r.set_root_view_range(c, s, 0, src2.address, 32);
            r.set_root_view(c, s, 1, outs[2].address);
            r.dispatch(1, 1, 1);
            r.set_pipeline(&a16);
            r.set_root_view(c, s, 1, outs[3].address);
            r.dispatch(1, 1, 1);
            r.set_root_view_range(c, s, 0, src.address, 32);
            r.set_root_view(c, s, 1, outs[4].address);
            r.dispatch(1, 1, 1);
            let wc = r.w28a_counts;
            if on {
                assert_eq!(wc[W28A_RV_SETS], 4, "{wc:?}");
                assert_eq!(wc[W28A_FAST_RV] + wc[W28A_DRIVER_RV], 4, "{wc:?}");
                if fast {
                    assert_eq!(wc[W28A_DRIVER_RV], 0, "every view packed directly: {wc:?}");
                }
                assert!(
                    wc[W28A_RV_COPIED] < wc[W28A_RV_RESERVED],
                    "binding 0 only is copied: {wc:?}"
                );
            } else {
                assert_eq!(wc, [0; W28A_N], "off counts nothing");
            }
            let rec = r.finish().unwrap();
            let counters = rec.counters;
            w.run(dev, rec);
            let words: Vec<Vec<u32>> = outs.iter().map(|o| o.words()[..8].to_vec()).collect();
            for o in &outs {
                dev.free(o);
            }
            got.push((counters, words));
        }
        assert_eq!(got[0], got[1], "on and off read the same");
        let (counters, words) = &got[1];
        assert_eq!(
            *counters,
            ListCounters {
                root_view_sets: 4,
                root_view_writes: 4,
                robust_calls: 5
            }
        );
        assert_eq!(words[0], [5, 6, 7, 8, 0, 0, 0, 0]);
        assert_eq!(words[1], [0; 8]);
        assert_eq!(words[2], other);
        assert_eq!(words[3], other);
        assert_eq!(words[4], SRC);
        dev.free(&src);
        dev.free(&src2);
        w.end(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_set_2_survives_a_layout_change() {
        // D3, main 12-02: a pipeline-layout change (another push size)
        // disturbs sets 0-2: dispatch A (push 16), then B (push 32, the same
        // bounded view) re-binds the buffers and set 2's offset, and both
        // read the right data. B takes no new record: nothing changed.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let w = world(dev, "bounded-layout");
        let (a16, b32) = (bounded_pipeline(&w, 0), bounded_pipeline(&w, 4));
        // Wave 33's one layout (`VICTORY_VK_W33_ONE_LAYOUT=1`): no change.
        assert_eq!(a16.layout == b32.layout, w.layouts.is_one());
        assert_eq!((a16.push_bytes, b32.push_bytes), (16, 32));
        let src = filled(dev, &SRC);
        let outs = [filled(dev, &[]), filled(dev, &[])];
        let (c, s) = (Bind::Compute, Stage::Compute);
        let mut r = w.recorder(dev);
        r.set_root_view_range(c, s, 0, src.address, 32);
        r.set_pipeline(&a16);
        r.set_root_view(c, s, 1, outs[0].address);
        r.dispatch(1, 1, 1);
        r.set_pipeline(&b32);
        r.set_root_view(c, s, 1, outs[1].address);
        r.dispatch(1, 1, 1);
        // And back to the first layout.
        r.set_pipeline(&a16);
        r.dispatch(1, 1, 1);
        let rec = r.finish().unwrap();
        assert_eq!(
            rec.counters,
            ListCounters {
                root_view_sets: 1,
                root_view_writes: 1,
                robust_calls: 3
            }
        );
        w.run(dev, rec);
        assert_eq!(&outs[0].words()[..8], &SRC);
        assert_eq!(&outs[1].words()[..8], &SRC);
        for buf in [&src, &outs[0], &outs[1]] {
            dev.free(buf);
        }
        w.end(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_w12b_a_layout_change_sets_offsets_without_a_rebind() {
        // Wave 12B (`VICTORY_VK_RECORD_OPT`): with the switch, a layout
        // change after the command buffer's first bind sets the heap
        // offsets only (no `vkCmdBindDescriptorBuffersEXT`, no header
        // flush); off, every layout change binds the buffers again. Either
        // way each dispatch reads its bounded view right (and VVL is clean:
        // the offsets are set for the layout of each dispatch).
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let w = world(dev, "w12b-layout");
        let (a16, b32) = (bounded_pipeline(&w, 0), bounded_pipeline(&w, 4));
        // Wave 33's one layout: no layout change, so one full bind only.
        let one = w.layouts.is_one();
        assert_eq!(a16.layout == b32.layout, one);
        let other: Vec<u32> = SRC.iter().map(|x| x + 10).collect();
        let (src, src2) = (filled(dev, &SRC), filled(dev, &other));
        let wants = if one {
            [(true, [0, 1]), (false, [0, 1])]
        } else {
            [(true, [2, 1]), (false, [0, 3])]
        };
        for (opt, want) in wants {
            let outs = [filled(dev, &[]), filled(dev, &[]), filled(dev, &[])];
            let (c, s) = (Bind::Compute, Stage::Compute);
            let mut r = w.recorder(dev);
            r.set_record_opt(opt);
            r.set_root_view_range(c, s, 0, src.address, 32);
            r.set_pipeline(&a16);
            r.set_root_view(c, s, 1, outs[0].address);
            r.dispatch(1, 1, 1);
            r.set_pipeline(&b32);
            r.set_root_view(c, s, 1, outs[1].address);
            r.dispatch(1, 1, 1);
            // Back to the first layout, with another bounded view (a new
            // set-2 record at a new offset, set for that layout).
            r.set_pipeline(&a16);
            r.set_root_view_range(c, s, 0, src2.address, 32);
            r.set_root_view(c, s, 1, outs[2].address);
            r.dispatch(1, 1, 1);
            assert_eq!(r.heap_binds, want, "opt {opt}: (offsets only, full binds)");
            let rec = r.finish().unwrap();
            w.run(dev, rec);
            assert_eq!(&outs[0].words()[..8], &SRC, "opt {opt}");
            assert_eq!(&outs[1].words()[..8], &SRC, "opt {opt}");
            assert_eq!(&outs[2].words()[..8], &other[..], "opt {opt}");
            for buf in &outs {
                dev.free(buf);
            }
        }
        dev.free(&src);
        dev.free(&src2);
        w.end(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_w33_one_layout_keeps_the_heaps_bound_across_push_sizes() {
        // Wave 33 (`VICTORY_VK_W33_ONE_LAYOUT`): pipelines of push blocks of
        // 16, 32, 64, 128 and 256 bytes, dispatched in turn and back to the
        // first. With the one layout they share it, so the heaps are bound
        // once and never again (no offsets either); each dispatch pushes its
        // own block only and reads its bounded view right, the same as
        // with a layout per size; VVL clean (push ranges, layouts, sets).
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let other: Vec<u32> = SRC.iter().map(|x| x + 10).collect();
        let (src, src2) = (filled(dev, &SRC), filled(dev, &other));
        let users = [0u32, 4, 12, 28, 60, 0];
        let mut reads = Vec::new();
        for one in [true, false] {
            let w = world_with(dev, if one { "w33-one" } else { "w33-per-size" }, one);
            let ps: Vec<Pipeline> = users.iter().map(|&u| bounded_pipeline(&w, u)).collect();
            let sizes: Vec<u32> = ps.iter().map(|p| p.push_bytes).collect();
            assert_eq!(sizes, [16, 32, 64, 128, 256, 16]);
            assert_eq!(
                ps.iter().all(|p| p.layout == ps[0].layout),
                one,
                "one {one}: one layout for every size"
            );
            let outs: Vec<Buf> = users.iter().map(|_| filled(dev, &[])).collect();
            let (c, s) = (Bind::Compute, Stage::Compute);
            let mut r = w.recorder(dev);
            for (i, p) in ps.iter().enumerate() {
                // Every other one reads the second source (a new set-2
                // record, at a new offset).
                let from = if i % 2 == 0 { &src } else { &src2 };
                r.set_pipeline(p);
                r.set_root_view_range(c, s, 0, from.address, 32);
                r.set_root_view(c, s, 1, outs[i].address);
                r.dispatch(1, 1, 1);
            }
            if one {
                assert_eq!(r.heap_binds, [0, 1], "one bind, no offsets");
            } else {
                assert!(r.heap_binds[0] + r.heap_binds[1] > 1, "{:?}", r.heap_binds);
            }
            let rec = r.finish().unwrap();
            w.run(dev, rec);
            let got: Vec<Vec<u32>> = outs.iter().map(|o| o.words()[..8].to_vec()).collect();
            for (i, g) in got.iter().enumerate() {
                let want: &[u32] = if i % 2 == 0 { &SRC } else { &other };
                assert_eq!(&g[..], want, "one {one}: dispatch {i}");
            }
            reads.push(got);
            for o in &outs {
                dev.free(o);
            }
            w.end(dev);
        }
        assert_eq!(reads[0], reads[1], "one layout and per size read the same");
        dev.free(&src);
        dev.free(&src2);
        k.vvl_check().unwrap();
    }

    // ---- T2.6c (`VICTORY_VK_BARRIER_NARROW`): values past texture barriers. ----

    fn vw(address: u64, gpu: u64, value: u64, wide: bool) -> ValueWrite {
        ValueWrite {
            address,
            gpu,
            value,
            wide,
        }
    }

    #[test]
    fn vk_cpu_queued_values_overwritten_whole_are_dropped() {
        let b = vk::Buffer::null();
        let mut v = vec![
            (b, 0, vw(0x100, 0x1000, 1, false)),
            (b, 0, vw(0x104, 0x1004, 2, false)),
            // Covers both: they go.
            (b, 0, vw(0x100, 0x1000, 3, true)),
            // Overlaps the wide one only in part: both stay.
            (b, 0, vw(0x104, 0x1004, 4, false)),
            (b, 0, vw(0x200, 0x2000, 5, false)),
            // Same place and width: the earlier one goes.
            (b, 0, vw(0x200, 0x2000, 6, false)),
        ];
        assert_eq!(drop_overwritten(&mut v), 3);
        let left: Vec<u64> = v.iter().map(|x| x.2.value).collect();
        assert_eq!(left, [3, 4, 6], "title order kept");
        // A narrow store never covers a wide one at the same address.
        let mut v = vec![
            (b, 0, vw(0x100, 0x1000, 1, true)),
            (b, 0, vw(0x100, 0x1000, 2, false)),
        ];
        assert_eq!(drop_overwritten(&mut v), 0);
        let mut one = vec![(b, 0, vw(0x100, 0x1000, 1, true))];
        assert_eq!(drop_overwritten(&mut one), 0);
    }

    #[test]
    fn vk_cpu_plan_value_batches_coalesces_contiguous_and_splits_overlaps() {
        let b1 = <vk::Buffer as vk::Handle>::from_raw(1);
        let b2 = <vk::Buffer as vk::Handle>::from_raw(2);

        // Contiguous 4B + 8B + 4B on same buffer coalesce into one 16B chunk.
        let vals = vec![
            (b1, 0x10, vw(0x100, 0x1000, 0x1122_3344, false)),
            (b1, 0x14, vw(0x104, 0x1004, 0x0102_0304_0506_0708, true)),
            (b1, 0x1c, vw(0x10c, 0x100c, 0xdead_beef, false)),
        ];
        let batches = plan_value_batches(&vals, MAX_UPDATE_BUFFER_BYTES);
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].len(), 1);
        let c = &batches[0][0];
        assert_eq!(c.buffer, b1);
        assert_eq!(c.offset, 0x10);
        assert_eq!(c.first_gpu, 0x1000);
        let mut expected = Vec::new();
        expected.extend_from_slice(&0x1122_3344u32.to_le_bytes());
        expected.extend_from_slice(&0x0102_0304_0506_0708u64.to_le_bytes());
        expected.extend_from_slice(&0xdead_beefu32.to_le_bytes());
        assert_eq!(c.bytes, expected);

        // Max-chunk cap splits contiguous writes within the same batch (no overlap).
        let capped = plan_value_batches(&vals, 12);
        assert_eq!(capped.len(), 1);
        assert_eq!(capped[0].len(), 2);
        assert_eq!(capped[0][0].bytes.len(), 12);
        assert_eq!(capped[0][1].bytes.len(), 4);
        assert_eq!(capped[0][1].offset, 0x1c);

        // Different buffer or gap stays in same batch as separate chunks.
        let sep = vec![
            (b1, 0x10, vw(0x100, 0x1000, 1, false)),
            (b1, 0x20, vw(0x110, 0x1010, 2, false)),
            (b2, 0x24, vw(0x114, 0x1014, 3, false)),
        ];
        let batches = plan_value_batches(&sep, MAX_UPDATE_BUFFER_BYTES);
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].len(), 3);

        // Overlapping GPU range splits into a new barrier-separated batch in title order.
        let ov = vec![
            (b1, 0x10, vw(0x100, 0x1000, 1, true)),
            (b1, 0x18, vw(0x108, 0x1008, 2, false)),
            (b1, 0x14, vw(0x104, 0x1004, 3, false)),
            (b1, 0x18, vw(0x108, 0x1008, 4, false)),
        ];
        let batches = plan_value_batches(&ov, MAX_UPDATE_BUFFER_BYTES);
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0].len(), 1, "first 12B coalesced");
        assert_eq!(batches[0][0].bytes.len(), 12);
        assert_eq!(batches[1].len(), 1, "second 8B coalesced after barrier");
        assert_eq!(batches[1][0].offset, 0x14);
        assert_eq!(batches[1][0].bytes.len(), 8);
    }

    #[test]
    fn vk_cpu_flush_values_pre_src_narrows_without_rop_flush() {
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;

        // Opt off: narrowed to NON_GFX_STAGES when `VICTORY_VK_VALUE_POST_NARROW`
        // is on (no render pass ran since the last cover), else ALL_COMMANDS.
        let (ss, sa) = flush_values_pre_src(StageTrack::COVERED, false);
        if value_post_narrow_on() {
            assert_eq!(
                (ss, sa),
                (NON_GFX_STAGES, A::SHADER_WRITE | A::TRANSFER_WRITE)
            );
        } else {
            assert_eq!((ss, sa), (S::ALL_COMMANDS, A::MEMORY_WRITE));
        }

        // Unknown stages (start of CB / after external): narrowed to
        // `VALUE_BUFFER_STAGES` when `VICTORY_VK_VALUE_BARRIER_NARROW` is on,
        // else `ALL_COMMANDS`.
        let (ss, sa) = flush_values_pre_src(StageTrack::START, true);
        if value_barrier_narrow_on() {
            assert_eq!(
                (ss, sa),
                (VALUE_BUFFER_STAGES, A::SHADER_WRITE | A::TRANSFER_WRITE)
            );
        } else {
            assert_eq!((ss, sa), (S::ALL_COMMANDS, A::MEMORY_WRITE));
        }

        // Covered / no graphics pass: NON_GFX_STAGES only.
        let (ss, sa) = flush_values_pre_src(StageTrack::COVERED, true);
        assert_eq!(ss, NON_GFX_STAGES);
        assert_eq!(sa, A::SHADER_WRITE | A::TRANSFER_WRITE);
        assert!(!ss.contains(S::ALL_COMMANDS));
        assert!(!sa.contains(A::MEMORY_WRITE));

        // Graphics pass ran with only color/depth writes: shader stages (or
        // ALL_GRAPHICS when narrow is off) for WAR, NO color/depth attachment
        // write access flush, NO MEMORY_WRITE.
        let mut st = StageTrack::COVERED;
        st.pass_began(false);
        let (ss, sa) = flush_values_pre_src(st, true);
        assert!(!ss.contains(S::ALL_COMMANDS));
        if value_barrier_narrow_on() {
            assert_eq!(ss, VALUE_BUFFER_STAGES);
        } else {
            assert!(ss.contains(S::ALL_GRAPHICS | NON_GFX_STAGES));
        }
        assert_eq!(sa, A::SHADER_WRITE | A::TRANSFER_WRITE);
        assert!(!sa.intersects(
            A::COLOR_ATTACHMENT_WRITE | A::DEPTH_STENCIL_ATTACHMENT_WRITE | A::MEMORY_WRITE
        ));
    }

    #[test]
    fn vk_cpu_non_att_deferrable_and_rt_barrier_checks() {
        use crate::sync::{ConsoleBarrier as B, barrier_sync as BS, state};

        // Pure compute / copy / RT-build global barriers are deferrable.
        assert!(is_non_att_deferrable(&[B::Global {
            sync_before: BS::COMPUTE_SHADING,
            sync_after: BS::COMPUTE_SHADING,
            access_before: 0,
            access_after: 0,
        }]));
        assert!(is_non_att_deferrable(&[B::Global {
            sync_before: BS::COPY,
            sync_after: BS::BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
            access_before: 0,
            access_after: 0,
        }]));
        // Global whose `sync_after` touches graphics is never deferrable;
        // `sync_before = ALL` with strictly non-graphics `sync_after` is
        // deferrable because `pending_barrier` waits for the whole pass.
        assert!(!is_non_att_deferrable(&[B::Global {
            sync_before: BS::COMPUTE_SHADING,
            sync_after: BS::PIXEL_SHADING,
            access_before: 0,
            access_after: 0,
        }]));
        assert!(is_non_att_deferrable(&[B::Global {
            sync_before: BS::ALL,
            sync_after: BS::COMPUTE_SHADING,
            access_before: 0,
            access_after: 0,
        }]));
        // Transfer-only transitions are deferrable; attachment/SRV transitions are not.
        assert!(is_non_att_deferrable(&[B::Transition {
            image: None,
            buffer: None,
            subresource: 0,
            before: state::COPY_DEST,
            after: state::COPY_SOURCE,
        }]));
        assert!(!is_non_att_deferrable(&[B::Transition {
            image: None,
            buffer: None,
            subresource: 0,
            before: state::RENDER_TARGET,
            after: state::PIXEL_SHADER_RESOURCE,
        }]));
        // UAV and Aliasing are never deferrable.
        assert!(!is_non_att_deferrable(&[B::Uav {
            image: None,
            buffer: None,
        }]));
        assert!(!is_non_att_deferrable(&[B::Aliasing {
            before: None,
            after: None,
        }]));

        // `barrier_mentions_rt` detects RT sync stages and RT AS resource state.
        assert!(barrier_mentions_rt(&[B::Global {
            sync_before: BS::BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
            sync_after: BS::COMPUTE_SHADING,
            access_before: 0,
            access_after: 0,
        }]));
        assert!(barrier_mentions_rt(&[B::Transition {
            image: None,
            buffer: None,
            subresource: 0,
            before: state::RAYTRACING_ACCELERATION_STRUCTURE,
            after: state::NON_PIXEL_SHADER_RESOURCE,
        }]));
        assert!(!barrier_mentions_rt(&[B::Transition {
            image: None,
            buffer: None,
            subresource: 0,
            before: state::COPY_DEST,
            after: state::COPY_SOURCE,
        }]));
    }

    #[test]
    fn vk_cpu_wave4_broadened_non_att_deferrable() {
        use crate::sync::{ConsoleBarrier as B, barrier_sync as BS, state};

        let att_img = vk::Handle::from_raw(0x101);
        let other_img = vk::Handle::from_raw(0x202);
        let colors = [ColorTarget {
            view: vk::ImageView::null(),
            image: att_img,
            format: vk::Format::R8G8B8A8_UNORM,
            extent: vk::Extent2D {
                width: 64,
                height: 64,
            },
            mip: 0,
            first_layer: 0,
            layers: 1,
        }];

        // Global with graphics `sync_before` but strictly non-graphics
        // `sync_after` is deferrable past the open pass.
        assert!(is_non_att_deferrable_for_pass(
            &[B::Global {
                sync_before: BS::PIXEL_SHADING,
                sync_after: BS::COMPUTE_SHADING,
                access_before: 0,
                access_after: 0,
            }],
            &colors,
            None,
        ));
        assert!(is_non_att_deferrable_for_pass(
            &[B::Global {
                sync_before: BS::ALL,
                sync_after: BS::COPY,
                access_before: 0,
                access_after: 0,
            }],
            &colors,
            None,
        ));
        // Global with graphics `sync_after` is NOT deferrable.
        assert!(!is_non_att_deferrable_for_pass(
            &[B::Global {
                sync_before: BS::COMPUTE_SHADING,
                sync_after: BS::PIXEL_SHADING,
                access_before: 0,
                access_after: 0,
            }],
            &colors,
            None,
        ));

        // Transition on a NON-attachment image to a non-graphics destination
        // state is deferrable; transitioning a CURRENT attachment is NOT.
        assert!(is_non_att_deferrable_for_pass(
            &[B::Transition {
                image: Some(other_img),
                buffer: None,
                subresource: 0,
                before: state::RENDER_TARGET,
                after: state::COPY_SOURCE,
            }],
            &colors,
            None,
        ));
        assert!(!is_non_att_deferrable_for_pass(
            &[B::Transition {
                image: Some(att_img),
                buffer: None,
                subresource: 0,
                before: state::RENDER_TARGET,
                after: state::COPY_SOURCE,
            }],
            &colors,
            None,
        ));
        assert!(!is_non_att_deferrable_for_pass(
            &[B::Transition {
                image: Some(att_img),
                buffer: None,
                subresource: 0,
                before: state::COPY_DEST,
                after: state::COPY_SOURCE,
            }],
            &colors,
            None,
        ));
        // Buffer transition to RT AS state is deferrable.
        assert!(is_non_att_deferrable_for_pass(
            &[B::Transition {
                image: None,
                buffer: Some(vk::Handle::from_raw(0x303)),
                subresource: 0,
                before: state::COPY_DEST,
                after: state::RAYTRACING_ACCELERATION_STRUCTURE,
            }],
            &colors,
            None,
        ));
    }

    #[test]
    fn vk_cpu_wave4_flush_values_pre_src_narrows_unknown() {
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;

        let (ss, sa) = flush_values_pre_src(StageTrack::START, true);
        if value_barrier_narrow_on() {
            assert_eq!(ss, VALUE_BUFFER_STAGES);
            assert!(!ss.contains(S::ALL_COMMANDS));
            assert!(!ss.contains(S::COLOR_ATTACHMENT_OUTPUT));
            assert!(!ss.contains(S::EARLY_FRAGMENT_TESTS));
            assert!(ss.contains(S::COMPUTE_SHADER));
            assert!(ss.contains(S::ALL_TRANSFER));
            assert!(ss.contains(S::PRE_RASTERIZATION_SHADERS));
            assert!(ss.contains(S::FRAGMENT_SHADER));
            assert_eq!(sa, A::SHADER_WRITE | A::TRANSFER_WRITE);
        } else {
            assert_eq!(ss, S::ALL_COMMANDS);
            assert_eq!(sa, A::MEMORY_WRITE);
        }
        // `opt = false` always falls back to ALL_COMMANDS / MEMORY_WRITE.
        assert_eq!(
            flush_values_pre_src(StageTrack::START, false),
            (S::ALL_COMMANDS, A::MEMORY_WRITE)
        );
    }

    #[test]
    fn vk_cpu_wave8_flush_values_pre_src_held_dep_and_non_gfx() {
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;

        // With `opt = false` and NO held title barrier, unknown/gfx stages
        // keep ALL_COMMANDS / MEMORY_WRITE (preserving c76da32c0 ROP flushes).
        assert_eq!(
            flush_values_pre_src_for(StageTrack::START, false, false),
            (S::ALL_COMMANDS, A::MEMORY_WRITE)
        );
        let mut gfx = StageTrack::COVERED;
        gfx.pass_began(false);
        assert_eq!(
            flush_values_pre_src_for(gfx, false, false),
            (S::ALL_COMMANDS, A::MEMORY_WRITE)
        );

        // With a held title barrier right behind the value write, or when no
        // graphics pass ran since the last cover, `VICTORY_VK_VALUE_POST_NARROW`
        // narrows the pre-barrier without ALL_COMMANDS or ROP flushes.
        let (ss, sa) = flush_values_pre_src_for(StageTrack::START, false, true);
        if value_post_narrow_on() && value_barrier_narrow_on() {
            assert_eq!(ss, VALUE_BUFFER_STAGES);
            assert!(!ss.contains(S::ALL_COMMANDS));
            assert!(!ss.contains(S::COLOR_ATTACHMENT_OUTPUT));
            assert_eq!(sa, A::SHADER_WRITE | A::TRANSFER_WRITE);
        }
        let (ss, sa) = flush_values_pre_src_for(StageTrack::COVERED, false, false);
        if value_post_narrow_on() {
            assert_eq!(ss, NON_GFX_STAGES);
            assert!(!ss.contains(S::ALL_COMMANDS));
            assert_eq!(sa, A::SHADER_WRITE | A::TRANSFER_WRITE);
        }
    }

    #[test]
    fn vk_cpu_wave8_classify_non_att_deferrable_indirect_and_reject_reasons() {
        use crate::sync::{ConsoleBarrier as B, barrier_sync as BS, state};

        let att_img: vk::Image = vk::Handle::from_raw(0x101);
        let other_img: vk::Image = vk::Handle::from_raw(0x202);
        let colors = [ColorTarget {
            view: vk::Handle::from_raw(1),
            image: att_img,
            format: vk::Format::R8G8B8A8_UNORM,
            extent: vk::Extent2D {
                width: 64,
                height: 64,
            },
            mip: 0,
            first_layer: 0,
            layers: 1,
        }];

        // Strictly non-graphics -> Always.
        assert_eq!(
            classify_non_att_deferrable_for_pass(
                &[B::Transition {
                    image: Some(other_img),
                    buffer: None,
                    subresource: 0,
                    before: state::RENDER_TARGET,
                    after: state::COPY_SOURCE,
                }],
                &colors,
                None,
            ),
            PassBarrierDefer::Always
        );

        // Indirect-argument transition on a non-attachment -> BeforeIndirect.
        assert_eq!(
            classify_non_att_deferrable_for_pass(
                &[B::Transition {
                    image: None,
                    buffer: Some(vk::Handle::from_raw(0x303)),
                    subresource: 0,
                    before: state::UNORDERED_ACCESS,
                    after: state::INDIRECT_ARGUMENT,
                }],
                &colors,
                None,
            ),
            PassBarrierDefer::BeforeIndirect
        );
        assert_eq!(
            classify_non_att_deferrable_for_pass(
                &[B::Global {
                    sync_before: BS::COMPUTE_SHADING,
                    sync_after: BS::EXECUTE_INDIRECT | BS::COMPUTE_SHADING,
                    access_before: 0,
                    access_after: 0,
                }],
                &colors,
                None,
            ),
            PassBarrierDefer::BeforeIndirect
        );

        // Transition on a bound attachment -> No, classified as DC_NAB_TRANS_ATT.
        let att_b = [B::Transition {
            image: Some(att_img),
            buffer: None,
            subresource: 0,
            before: state::RENDER_TARGET,
            after: state::INDIRECT_ARGUMENT,
        }];
        assert_eq!(
            classify_non_att_deferrable_for_pass(&att_b, &colors, None),
            PassBarrierDefer::No
        );
        assert_eq!(
            non_att_reject_counter(&att_b, &colors, None),
            DC_NAB_TRANS_ATT
        );

        // Reject reason classification.
        assert_eq!(
            non_att_reject_counter(
                &[B::Transition {
                    image: Some(other_img),
                    buffer: None,
                    subresource: 0,
                    before: state::COPY_DEST,
                    after: state::UNORDERED_ACCESS,
                }],
                &colors,
                None,
            ),
            DC_NAB_TRANS_UAV
        );
        assert_eq!(
            non_att_reject_counter(
                &[B::Transition {
                    image: Some(other_img),
                    buffer: None,
                    subresource: 0,
                    before: state::RENDER_TARGET,
                    after: state::PIXEL_SHADER_RESOURCE,
                }],
                &colors,
                None,
            ),
            DC_NAB_TRANS_SRV
        );
        assert_eq!(
            non_att_reject_counter(
                &[B::Uav {
                    image: Some(other_img),
                    buffer: None,
                }],
                &colors,
                None,
            ),
            DC_NAB_UAV
        );
        assert_eq!(
            non_att_reject_counter(
                &[B::Global {
                    sync_before: BS::COMPUTE_SHADING,
                    sync_after: BS::PIXEL_SHADING,
                    access_before: 0,
                    access_after: 0,
                }],
                &colors,
                None,
            ),
            DC_NAB_GLOBAL_GFX
        );
    }

    #[test]
    fn vk_cpu_empty_barrier_covers_check() {
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        let full = (
            S::ALL_COMMANDS,
            A::MEMORY_WRITE,
            S::ALL_COMMANDS,
            A::MEMORY_READ | A::MEMORY_WRITE,
        );
        let narrower = (
            S::COMPUTE_SHADER,
            A::SHADER_WRITE,
            S::TRANSFER,
            A::TRANSFER_WRITE,
        );
        assert!(stage_track::covers(full, narrower));

        let no_ind = (
            S::COMPUTE_SHADER,
            A::SHADER_WRITE,
            S::COMPUTE_SHADER | S::DRAW_INDIRECT,
            A::SHADER_STORAGE_READ,
        );
        let with_ind = (
            S::COMPUTE_SHADER,
            A::SHADER_WRITE,
            S::DRAW_INDIRECT,
            A::INDIRECT_COMMAND_READ,
        );
        assert!(!stage_track::covers(no_ind, with_ind));
    }

    #[test]
    fn vk_gpu_values_stay_queued_past_texture_barriers_and_land_before_buffer_readers() {
        // T2.6c: buffer value writes stay queued past a texture-only title
        // barrier and an alias discard (images only), are flushed by a
        // barrier that may order buffer memory, before the dispatch after
        // it reads them; the rest land at the segment's end, the last of
        // two stores to one word winning. Sync validation checks the
        // barriers (`vvl_check`).
        use crate::sync::{barrier_access as BA, barrier_sync as BS};
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let w = world(dev, "values-narrow");
        let cs = bounded_pipeline(&w, 0);
        let vals = filled(dev, &[]);
        let out = filled(dev, &[]);
        out.words()[..8].fill(0xFFFF_FFFF);
        // Objective 1: under the console flush a sourced barrier (this RT
        // one) flushes them, texture-only or not.
        let flush = crate::sync::console_block_on() && crate::sync::console_flush_on();
        let queued = value_defer_on() && barrier_narrow_on() && !flush;
        let texture_barrier = [ConsoleBarrier::Global {
            sync_before: BS::RENDER_TARGET,
            sync_after: BS::PIXEL_SHADING,
            access_before: BA::RENDER_TARGET,
            access_after: BA::SHADER_RESOURCE,
        }];
        let mut r = w.recorder(dev);
        r.write_value_buf(vw(0x7000, vals.address, 11, false), vals.buffer, 0);
        r.write_value_buf(vw(0x7004, vals.address + 4, 22, false), vals.buffer, 4);
        r.barrier_scoped(&texture_barrier, true);
        if queued {
            assert_eq!(r.deferred_values.len(), 2, "kept past a texture barrier");
        }
        if flush {
            assert!(r.deferred_values.is_empty(), "flushed by a sourced barrier");
        }
        r.alias_discard_images(&[(w.colors[0].image, vk::ImageAspectFlags::COLOR)]);
        if queued {
            assert_eq!(r.deferred_values.len(), 2, "kept past an alias discard");
        }
        // Texture-only, right after the discard: dropped.
        assert!(r.barrier_after_discard_scoped(&texture_barrier, true));
        // One that may order buffer memory: the values go before it.
        r.barrier_scoped(
            &[ConsoleBarrier::Uav {
                image: None,
                buffer: None,
            }],
            false,
        );
        assert!(r.deferred_values.is_empty(), "flushed by a buffer barrier");
        r.set_pipeline(&cs);
        r.set_root_view_range(Bind::Compute, Stage::Compute, 0, vals.address, 32);
        r.set_root_view(Bind::Compute, Stage::Compute, 1, out.address);
        r.dispatch(1, 1, 1);
        // After the dispatch: two stores to one word, the later wins.
        r.write_value_buf(vw(0x7008, vals.address + 8, 33, false), vals.buffer, 8);
        r.write_value_buf(vw(0x7008, vals.address + 8, 44, false), vals.buffer, 8);
        r.barrier_scoped(&texture_barrier, true);
        if queued {
            assert_eq!(r.deferred_values.len(), 2);
        }
        let rec = r.finish().unwrap();
        assert_eq!(rec.segments.len(), 1);
        assert_eq!(rec.segments[0].writes.len(), 4, "every store is listed");
        w.run(dev, rec);
        assert_eq!(
            &out.words()[..8],
            &[11, 22, 0, 0, 0, 0, 0, 0],
            "the dispatch saw the values written before it, not those after"
        );
        assert_eq!(&vals.words()[..3], &[11, 22, 44]);
        dev.free(&vals);
        dev.free(&out);
        w.end(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_a_buffer_barrier_after_a_discard_is_kept_while_values_are_queued() {
        // T2.6c: the discard keeps values queued, so a title barrier after it
        // that may order buffer memory is not dropped: it flushes them.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let w = world(dev, "values-discard");
        let vals = filled(dev, &[]);
        let mut r = w.recorder(dev);
        r.write_value_buf(vw(0x7000, vals.address, 7, false), vals.buffer, 0);
        r.alias_discard_images(&[(w.colors[1].image, vk::ImageAspectFlags::COLOR)]);
        let uav = [ConsoleBarrier::Uav {
            image: None,
            buffer: None,
        }];
        let dropped = r.barrier_after_discard_scoped(&uav, false);
        if value_defer_on() && barrier_narrow_on() {
            assert!(!dropped, "recorded: values were queued");
        }
        assert!(r.deferred_values.is_empty());
        let rec = r.finish().unwrap();
        w.run(dev, rec);
        assert_eq!(vals.words()[0], 7);
        dev.free(&vals);
        w.end(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_cpu_wave_g_rt_pool_reset_and_batch_rules() {
        // Empty rt_pool with no kept resources skips vkResetCommandPool.
        assert!(!should_reset_rt_pool(true, 0, false, false));
        assert!(!should_reset_rt_pool(true, 0, false, true));
        // Empty rt_pool with kept resources resets only when releasing.
        assert!(!should_reset_rt_pool(true, 0, true, false));
        assert!(should_reset_rt_pool(true, 0, true, true));
        // Used rt_pool always resets.
        assert!(should_reset_rt_pool(true, 1, false, false));
        assert!(should_reset_rt_pool(true, 2, true, true));
        // Escape hatch disables skipping.
        assert!(should_reset_rt_pool(false, 0, false, false));

        // Batch parser defaults to 8 and clamps to [1, 32].
        assert_eq!(parse_arena_reset_batch(None, false), 8);
        assert_eq!(parse_arena_reset_batch(None, true), 16);
        assert_eq!(parse_arena_reset_batch(Some("0"), true), 1);
        assert_eq!(parse_arena_reset_batch(Some("1"), true), 1);
        assert_eq!(parse_arena_reset_batch(Some("12"), true), 12);
        assert_eq!(parse_arena_reset_batch(Some("99"), true), 64);
        assert_eq!(parse_arena_reset_batch(Some("bad"), false), 8);
        assert_eq!(parse_arena_reset_batch(Some("bad"), true), 16);
    }
}

/// `VICTORY_VK_WATCH_WRITE=<start hex>-<end hex>` (main 12-04, the title
/// crash at +0x4e9b54a reading a clobbered pointer near 0x1041_8000): logs
/// each card write a list records over the range (site, range; the first
/// 256, then powers of two).
fn watch_write(r: victory_mem::Range, site: &'static str) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static N: AtomicU64 = AtomicU64::new(0);
    let Some((a, z)) = watched_write() else {
        return;
    };
    if r.start < z && r.end > a {
        let n = N.fetch_add(1, Relaxed) + 1;
        if n <= 256 || n.is_power_of_two() {
            tracing::info!(
                n,
                site,
                start = format_args!("{:#x}", r.start),
                end = format_args!("{:#x}", r.end),
                "vk: a card write over the watched range (VICTORY_VK_WATCH_WRITE)"
            );
        }
    }
}

/// The range of `VICTORY_VK_WATCH_WRITE`.
fn watched_write() -> Option<(u64, u64)> {
    static W: std::sync::OnceLock<Option<(u64, u64)>> = std::sync::OnceLock::new();
    *W.get_or_init(|| {
        let v = std::env::var("VICTORY_VK_WATCH_WRITE").ok()?;
        let (a, z) = v.split_once('-')?;
        let p = |x: &str| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok();
        Some((p(a)?, p(z)?))
    })
}
