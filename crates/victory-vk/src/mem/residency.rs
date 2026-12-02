//! Texture residency: levels on demand and eviction under the budget (L6,
//! L29, L31; review B2b). Package: WP-20 (Sonnet under vk-mem).
//!
//! - **Levels on demand.** A texture over title memory gets only the mip
//!   levels whose bytes are mapped and written; finer levels arrive later
//!   (the title streams them in place). Uses the D3D12 path's rule: levels
//!   are created as one unbroken run down to the mip tail (`TILES_TAIL`).
//!   With all levels eager, run 361 took +3.6 GB and broke the picture.
//! - **Use stamps.** A texture is stamped when a submission names one of its
//!   views; eviction drops the least recently used levels first, off the
//!   submit path, when `victory_mem::Budget::reclaim` asks.
//! - **Invalidation.** `victory_mem::log::Drained::dirty_textures` lists
//!   subresources to re-upload (CPU detile into the staging ring).

use victory_mem::TextureId;

use crate::device::Device;
use crate::error::Result;

/// What a texture holds now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Resident {
    /// Finest level present (0 = all).
    pub first_level: u32,
    pub bytes: u64,
    pub last_used_frame: u32,
}

pub struct Residency {
    // (implementation: WP-20)
}

impl Residency {
    pub fn new() -> Residency {
        todo!("WP-20")
    }

    /// The title mapped or wrote levels of `t`: grow it to the finest
    /// unbroken run now present (re-create or promote, keeping views).
    pub fn levels_arrived(
        &mut self,
        dev: &Device,
        t: TextureId,
        finest_written: u32,
    ) -> Result<()> {
        todo!("WP-20")
    }

    /// A submission in `frame` names `t`.
    pub fn stamp(&self, t: TextureId, frame: u32) {
        todo!("WP-20")
    }

    /// Drops levels from the coldest textures until `bytes` are freed (the
    /// views of dropped levels become same-kind nulls first).
    pub fn evict(&mut self, dev: &Device, bytes: u64) -> u64 {
        todo!("WP-20")
    }
}
