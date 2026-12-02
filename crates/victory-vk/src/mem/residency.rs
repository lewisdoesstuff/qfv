//! Texture residency **mechanism** (S8, accepted 12-02): the policy (which
//! levels a texture should hold, what to evict, use stamps) is
//! `victory_mem::resid::ResidencyPolicy`, CPU-tested in victory-mem. This
//! module carries it out on the card. Package: WP-20b (vk-mem's Sonnet,
//! victory-vk half; L6, L29, L31; review B2b). Design and calls:
//! `victory-notes/vk/wp20b-design-2026-12-02.md` (vk-lead 12-02 and vk-mem's
//! review additions).
//!
//! # One swap, two phases
//!
//! A title's shaders index the descriptor heap by the title's own slot
//! numbers, so **slots never move and an old image is never nulled under a
//! reader.** A grow or a shrink makes a *new image* and re-points the
//! texture's existing slots at it once it is ready:
//!
//! - **Phase 1** ([`Residency::grow`], [`Residency::shrink`]), here:
//!   1. allocate the new image ([`crate::tex::create_levels`]; the arena's
//!      lock, taken outside the submitter's `st`);
//!   2. one [`ItemRunner::run_item`] whose callback records, in order,
//!      `UNDEFINED → GENERAL` of the new image, the old→new copies of every
//!      level both images hold (one barrier, one `vkCmdCopyImage2` per
//!      level), and the uploads of the levels only the new image has, from
//!      title memory (CPU detile into the staging ring, as
//!      [`crate::tex::record_upload`]; a grow only);
//!   3. the ring tickets of those uploads are committed at the epoch
//!      `run_item` returned, `E_copy` (after the call, outside `st`).
//!
//!   The callback runs under `st` and takes no lock the release hook may
//!   not take: the page table and sparse (through `record_upload`) and the
//!   ring are fine; the backend's addr lock, the arena glue's state, the
//!   drain and the table are not. The item is ordered after everything
//!   submitted so far (`after = submitted()`), so the old image's earlier
//!   uploads are in what is copied.
//! - **Phase 2**, a later pass, once `E_copy` has been reached (the caller
//!   checks it; lock-free): the caller swaps the texture's image, calls
//!   `vkdesc::repoint` (which re-decodes every slot that names the texture
//!   against the new image, with fresh views from the [`ViewCache`]), reads
//!   `last = submitted()`, and hands the old image to
//!   [`Residency::retire_replaced`] with it. Lists submitted before the
//!   re-point read the old image, which stays correct for the levels it
//!   holds until `last`.
//!
//! Shrink is the same scheme with fewer levels in the new image; it
//! replaces this module's first design ("null the dropped levels' slots
//! first"), which would show a wrong picture to a list in flight.
//!
//! Who does what: this module is phase 1 and the old image's retirement. The
//! swap of `VkTexture`'s image, the re-point, the dirty-set rule and the
//! pending list are victory-gpu's `vk_tex` (`Textures::residency_step`).
//! `policy.set_resident` is called by that step at the re-point, not here
//! (the policy must go on saying the old levels until the slots do).
//!
//! # Not done here (and why)
//!
//! - No engine watch or policy entry is made or dropped: the texture keeps
//!   both across swaps, so [`Residency::retire_replaced`] is not
//!   [`crate::tex::retire`].
//! - The *new* image does not use the creation prelude: it flushes at the next
//!   title release, after the copy; the item transitions it itself. The *old*
//!   image may still have its own creation transition queued there (a texture
//!   swapped before any release): the item takes it out
//!   (`Prelude::take_image`) and records it first, so it never copies from an
//!   `UNDEFINED` image. If a flush already took it, that flush was handed to
//!   the card before the item's `after` was read, so the copy waits for it.

use std::sync::{Arc, Mutex};

use ash::vk;
use victory_mem::GpuEpoch;

use crate::device::Device;
use crate::error::{Error, Result};
use crate::mem::image_arena::ImageArena;
use crate::mem::staging::Ticket;
use crate::submit::{QueueKind, SubmitHandle};
use crate::tex::Texture;

/// Where phase 1's one card item goes: [`SubmitHandle`] in the backend, a
/// one-shot command buffer in the card tests (no `Submitter` there).
pub trait ItemRunner {
    /// `SubmitHandle::submitted()`: the epoch everything handed to the
    /// card so far is in. Takes the submitter's lock.
    fn submitted(&self) -> GpuEpoch;

    /// `SubmitHandle::run_item`: `record` fills a command buffer that runs
    /// once every queue reached `after`; returns the epoch it signals
    /// (`E_copy`). `record` runs under the submitter's lock.
    fn run_item(
        &self,
        after: GpuEpoch,
        record: &mut dyn FnMut(&ash::Device, vk::CommandBuffer),
    ) -> Result<GpuEpoch>;
}

impl ItemRunner for SubmitHandle {
    fn submitted(&self) -> GpuEpoch {
        SubmitHandle::submitted(self)
    }

    fn run_item(
        &self,
        after: GpuEpoch,
        record: &mut dyn FnMut(&ash::Device, vk::CommandBuffer),
    ) -> Result<GpuEpoch> {
        // The transfer queue: the copies need nothing of the others, and
        // `run_item` moves an item there anyway when its queue holds title work.
        SubmitHandle::run_item(self, QueueKind::Transfer, after, record)
    }
}

/// Everything grow and shrink touch, borrowed for one call (re-review 2:
/// "Residency lacks handles").
pub struct ResidencyCtx<'a> {
    pub dev: &'a Device,
    pub arena: &'a Arc<Mutex<ImageArena>>,
    pub views: &'a crate::desc::ViewCache,
    /// The creation prelude: a swap whose old image has not had its first
    /// transition yet takes it over ([`swap`]).
    pub prelude: &'a crate::sync::Prelude,
    /// For the slots a replaced image still names after the re-point (none
    /// if `repoint` took them all; each gets a same-kind null).
    pub heap: &'a crate::desc::Heap,
    pub retire: &'a crate::submit::Retire,
    pub ring: &'a crate::mem::staging::StagingRing,
    pub engine: &'a victory_mem::Engine,
    pub policy: &'a victory_mem::resid::ResidencyPolicy,
    pub run: &'a dyn ItemRunner,
}

/// A swap whose phase 1 has run: the new image exists and its copy and
/// uploads are on the card, signalling `e_copy`. The new image is not
/// visible to any list until the caller's phase 2.
pub struct Swap {
    pub new: Texture,
    /// The epoch the copy item signals: phase 2 waits until every queue has
    /// reached it.
    pub e_copy: GpuEpoch,
    /// Subresources (title numbering) that the new image got from the
    /// *title* (levels only it holds); those it got from the old image are
    /// everything else it holds. For the caller's counters and tests.
    pub uploaded: Vec<u32>,
    /// Subresources `record_upload` returned as not done (card-owned or
    /// unmapped pages, ring full): the new image does not hold their bytes
    /// yet. The caller keeps them as outstanding dirty subresources of the
    /// new image (design call 4), so the release hook uploads them next.
    pub not_done: Vec<u32>,
}

/// Stateless today; kept as the backend's handle (`Backend::residency`) so
/// counters have a home.
pub struct Residency {
    _private: (),
}

impl Residency {
    pub fn new(dev: &Device) -> Result<Residency> {
        let _ = dev;
        Ok(Residency { _private: () })
    }

    /// Phase 1 of a grow: `old` holds levels `old.first_level..`; the new
    /// image holds `first..` (`first < old.first_level`; the policy's
    /// `wanted`). Levels `old.first_level..` are copied on the card, levels
    /// `first..old.first_level` are uploaded from title memory. `old` is not
    /// touched (lists in flight read it).
    pub fn grow(&self, cx: &ResidencyCtx<'_>, old: &Texture, first: u32) -> Result<Swap> {
        if first >= old.first_level {
            return Err(Error::Other(format!(
                "grow of texture {:?} to level {first}: it holds {}.. already",
                old.id, old.first_level
            )));
        }
        let Some(src) = &old.desc.source else {
            return Err(Error::Other(format!(
                "texture {:?} has no title source to grow from",
                old.id
            )));
        };
        // The subresources only the new image holds: levels first..old.first.
        let wanted: Vec<u32> = (0..src.subresources.len() as u32)
            .filter(|i| (first..old.first_level).contains(&(i % old.desc.mips)))
            .collect();
        swap(cx, old, first, wanted)
    }

    /// Phase 1 of a shrink: the new image holds `first..` (`first >
    /// old.first_level`, below the mip tail, as the policy's eviction picks
    /// it): those levels are copied from `old`. Nothing is uploaded. The
    /// bytes freed are `old`'s minus the new image's, once `old` retires.
    pub fn shrink(&self, cx: &ResidencyCtx<'_>, old: &Texture, first: u32) -> Result<Swap> {
        if first <= old.first_level || first >= old.desc.mips {
            return Err(Error::Other(format!(
                "shrink of texture {:?} to level {first}: it holds {}.. of {} levels",
                old.id, old.first_level, old.desc.mips
            )));
        }
        swap(cx, old, first, Vec::new())
    }

    /// Phase 2's end: `old` was replaced and re-pointed away from; `last` was
    /// read from `submitted()` after the re-point. Its views go to the retire
    /// queue at `last` (`ViewCache::forget_image`; any slot that still names it
    /// gets a same-kind null first), then the image and its arena place, at
    /// `last`. The engine watch and the policy entry stay (the texture lives).
    pub fn retire_replaced(&self, cx: &ResidencyCtx<'_>, old: Texture, last: GpuEpoch) {
        crate::tex::retire_image(old, cx.dev, cx.views, cx.heap, cx.arena, cx.retire, last);
    }

    pub fn destroy(self, dev: &Device) {
        // Nothing of ours is on the card: no pool, no objects.
        let _ = dev;
    }
}

/// Both phase-1s: the new image for `first..`, one item that transitions it,
/// copies the levels both images hold (everything the old image has at or
/// below `max(first, old.first_level)`) and uploads `wanted` from the title.
fn swap(cx: &ResidencyCtx<'_>, old: &Texture, first: u32, wanted: Vec<u32>) -> Result<Swap> {
    let new = crate::tex::create_levels(cx.dev, cx.arena, old.id, &old.desc, first)?;
    // The old image's creation transition (UNDEFINED -> GENERAL and the zero
    // fill) is queued in the prelude until some release flushes it, which can
    // come after this item. If it is still queued, this item takes it over and
    // records it first; if a flush already took it, that flush is in a
    // submission handed to the card before `submitted()` (read below, after
    // this, under the submitter's lock), so the copy waits for it.
    let taken = cx.prelude.take_image(old.image);
    // Read before `run_item`: everything handed so far is in what the copy
    // waits for (the item clamps it to what was handed).
    let after = cx.run.submitted();
    let mut tickets: Vec<Ticket> = Vec::new();
    let mut rest: Vec<u32> = Vec::new();
    let mut failed: Option<Error> = None;
    let mut recorded = false;
    let ran = cx.run.run_item(after, &mut |d, cb| {
        recorded = true;
        if let Some(t) = &taken {
            t.record(d, cb);
        }
        if let Err(e) = record_swap(d, cb, cx, old, &new, &wanted, &mut tickets, &mut rest) {
            failed = Some(e);
        }
    });
    let e_copy = match ran {
        Ok(e) => e,
        Err(e) => {
            // The item did not go out (or the device is lost for good): the
            // image was never used by the card.
            cx.ring.cancel(&tickets);
            free_now(cx, new);
            // If the item was never recorded the old image's transition goes
            // back to the prelude; if it was, the submission failed for good.
            if !recorded && let Some(t) = taken {
                cx.prelude.restore(t);
            }
            return Err(e);
        }
    };
    if !tickets.is_empty() {
        cx.ring.commit(&tickets, e_copy);
    }
    if let Some(e) = failed {
        // The item went out with whatever was recorded before the error: the
        // image waits for it.
        crate::tex::retire_image(new, cx.dev, cx.views, cx.heap, cx.arena, cx.retire, e_copy);
        return Err(e);
    }
    let uploaded = wanted.into_iter().filter(|i| !rest.contains(i)).collect();
    Ok(Swap {
        new,
        e_copy,
        uploaded,
        not_done: rest,
    })
}

/// Destroys an image and frees its place now: it never reached the card.
fn free_now(cx: &ResidencyCtx<'_>, t: Texture) {
    // SAFETY: `t` was made by `create_levels` and no submission names it.
    unsafe { cx.dev.device.destroy_image(t.image, None) };
    cx.arena
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .free(&cx.dev.device, t.place);
}

/// What the item records (under the submitter's lock): see the module doc.
#[allow(clippy::too_many_arguments)]
fn record_swap(
    d: &ash::Device,
    cb: vk::CommandBuffer,
    cx: &ResidencyCtx<'_>,
    old: &Texture,
    new: &Texture,
    wanted: &[u32],
    tickets: &mut Vec<Ticket>,
    rest: &mut Vec<u32>,
) -> Result<()> {
    let aspect = crate::tex::image_aspect(new.format);
    // The new image: UNDEFINED -> GENERAL, and everything the old image's
    // earlier writes did, visible to the copies' reads.
    let range = vk::ImageSubresourceRange::default()
        .aspect_mask(aspect)
        .base_mip_level(0)
        .level_count(vk::REMAINING_MIP_LEVELS)
        .base_array_layer(0)
        .layer_count(vk::REMAINING_ARRAY_LAYERS);
    let image_barriers = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::empty())
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
        .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::GENERAL)
        .image(new.image)
        .subresource_range(range)];
    let memory_barriers = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
        .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
    // SAFETY: `cb` is recording, outside a render pass (run_item's contract).
    unsafe {
        d.cmd_pipeline_barrier2(
            cb,
            &vk::DependencyInfo::default()
                .memory_barriers(&memory_barriers)
                .image_memory_barriers(&image_barriers),
        )
    };

    // The levels both images hold, one region each, all layers.
    let three_d = old.desc.image_type == vk::ImageType::TYPE_3D;
    let layers = if three_d { 1 } else { old.desc.layers };
    let from = old.first_level.max(new.first_level);
    let regions: Vec<vk::ImageCopy2<'static>> = (from..old.desc.mips)
        .map(|level| {
            let at = |v: u32| (v >> level.min(31)).max(1);
            let layers_at = |mip: u32| {
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(aspect)
                    .mip_level(mip)
                    .base_array_layer(0)
                    .layer_count(layers)
            };
            vk::ImageCopy2::default()
                .src_subresource(layers_at(level - old.first_level))
                .dst_subresource(layers_at(level - new.first_level))
                .extent(vk::Extent3D {
                    width: at(old.desc.extent.width),
                    height: at(old.desc.extent.height),
                    depth: at(old.desc.extent.depth),
                })
        })
        .collect();
    if !regions.is_empty() {
        let info = vk::CopyImageInfo2::default()
            .src_image(old.image)
            .src_image_layout(vk::ImageLayout::GENERAL)
            .dst_image(new.image)
            .dst_image_layout(vk::ImageLayout::GENERAL)
            .regions(&regions);
        // SAFETY: both images are ours and alive until the epoch this item
        // signals (the old one until `last`); `cb` is recording.
        unsafe { d.cmd_copy_image2(cb, &info) };
    }

    // The levels only the new image holds, from the title (a grow). The
    // upload's own barriers order it after the copies.
    if !wanted.is_empty() {
        *rest = crate::tex::record_upload(d, cb, cx.ring, cx.engine, new, wanted, tickets)?;
    }
    // Everything this item wrote, visible to all later commands (the
    // timeline signal orders the other queues).
    let after = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
    // SAFETY: `cb` is recording.
    unsafe { d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&after)) };
    Ok(())
}
