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
//! - The creation prelude is not used: it flushes at the next title release,
//!   after the copy.

use std::sync::{Arc, Mutex};

use ash::vk;
use victory_mem::GpuEpoch;

use crate::device::Device;
use crate::error::Result;
use crate::mem::image_arena::ImageArena;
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
        todo!("WP-20b")
    }

    /// Phase 1 of a shrink: the new image holds `first..` (`first >
    /// old.first_level`, below the mip tail, as the policy's eviction picks
    /// it): those levels are copied from `old`. Nothing is uploaded. The
    /// bytes freed are `old`'s minus the new image's, once `old` retires.
    pub fn shrink(&self, cx: &ResidencyCtx<'_>, old: &Texture, first: u32) -> Result<Swap> {
        todo!("WP-20b")
    }

    /// Phase 2's end: `old` was replaced and re-pointed away from; `last` was
    /// read from `submitted()` after the re-point. Its views go to the retire
    /// queue at `last` (`ViewCache::forget_image`; any slot that still names it
    /// gets a same-kind null first), then the image and its arena place, at
    /// `last`. The engine watch and the policy entry stay (the texture lives).
    pub fn retire_replaced(&self, cx: &ResidencyCtx<'_>, old: Texture, last: GpuEpoch) {
        todo!("WP-20b")
    }

    pub fn destroy(self, dev: &Device) {
        // Nothing of ours is on the card: no pool, no objects.
        let _ = dev;
    }
}
