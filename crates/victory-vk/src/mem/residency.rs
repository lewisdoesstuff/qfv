//! Texture residency **mechanism** (S8, accepted 12-02): the policy (which
//! levels a texture should hold, what to evict, use stamps) is
//! `victory_mem::resid::ResidencyPolicy`, CPU-tested in victory-mem. This
//! module carries it out on the card. Package: WP-20b (vk-mem's Sonnet,
//! victory-vk half; L6, L29, L31; review B2b).
//!
//! - **Grow** ([`Residency::grow`]): a new image with the finer levels (one
//!   unbroken run down to the mip tail, `TILES_TAIL`), the resident levels
//!   copied across on the card, the new levels uploaded from title memory
//!   (CPU detile into the staging ring, as `tex`), the views re-pointed
//!   (each slot naming the old image gets the new view's bytes), the old
//!   image retired after `last`.
//! - **Shrink** ([`Residency::shrink`]): the reverse, for an eviction: the
//!   slots of dropped levels' views become same-kind nulls first
//!   (`ViewCache::forget_image` order), then the image is replaced.
//! - The backend runs the loops (`policy.to_grow`, `policy.pick_evictions`)
//!   between submissions and calls these per texture; nothing here runs on
//!   a title thread.

use std::sync::Mutex;

use crate::device::Device;
use crate::error::Result;
use crate::mem::image_arena::ImageArena;

/// Everything grow and shrink touch, borrowed for one call (re-review 2:
/// "Residency lacks handles").
pub struct ResidencyCtx<'a> {
    pub dev: &'a Device,
    pub arena: &'a Mutex<ImageArena>,
    pub prelude: &'a crate::sync::Prelude,
    pub views: &'a crate::desc::ViewCache,
    pub heap: &'a crate::desc::Heap,
    pub retire: &'a crate::submit::Retire,
    pub ring: &'a crate::mem::staging::StagingRing,
    pub engine: &'a victory_mem::Engine,
    pub policy: &'a victory_mem::resid::ResidencyPolicy,
    /// The last epoch that may still use what is replaced.
    pub last: victory_mem::GpuEpoch,
}

/// The card work a grow or shrink recorded, for the next submission.
pub struct ResidencyWork {
    pub cb: ash::vk::CommandBuffer,
    pub staged: Vec<crate::mem::staging::Ticket>,
}

pub struct Residency {
    /// Its own command pool for the grow/shrink copies (one family: no
    /// ownership transfers). Used by the backend thread only.
    pool: ash::vk::CommandPool,
    // (WP-20b: the rest)
}

impl Residency {
    pub fn new(dev: &Device) -> Result<Residency> {
        let ci = ash::vk::CommandPoolCreateInfo::default()
            .queue_family_index(dev.family)
            .flags(ash::vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: valid create info; destroyed by `destroy`.
        let pool = unsafe { dev.device.create_command_pool(&ci, None) }
            .map_err(|r| crate::error::Error::vk("vkCreateCommandPool (residency)", r))?;
        Ok(Residency { pool })
    }

    /// Makes `t` hold levels `first..` (the policy's `wanted`), then
    /// `policy.set_resident`. Returns the card work to submit before any
    /// list that reads `t`.
    pub fn grow(
        &mut self,
        cx: &ResidencyCtx<'_>,
        t: &mut crate::tex::Texture,
        first: u32,
    ) -> Result<ResidencyWork> {
        todo!("WP-20b")
    }

    /// Makes `t` hold only levels `first..` (an eviction); returns the
    /// bytes freed and the card work.
    pub fn shrink(
        &mut self,
        cx: &ResidencyCtx<'_>,
        t: &mut crate::tex::Texture,
        first: u32,
    ) -> Result<(u64, ResidencyWork)> {
        todo!("WP-20b")
    }

    pub fn destroy(self, dev: &Device) {
        // SAFETY: ours; the caller waited for the card (teardown), so no
        // command buffer from it is pending.
        unsafe { dev.device.destroy_command_pool(self.pool, None) };
    }
}
