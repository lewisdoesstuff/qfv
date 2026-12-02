//! Content-keyed image views and samplers (WP-06, Haiku, t3-OK).
//!
//! - One `VkImageView` per distinct [`ViewDesc`]; its descriptor bytes are
//!   kept, so writing it to another slot is a small store.
//! - **Reverse index** image → heap slots. Before a view or image dies (evicted,
//!   destroyed, re-created by `residency`), every slot naming it gets a
//!   same-kind null *first*; then the view is handed to the retire queue
//!   (review B1; L7/L12: PLACED_SHELLS' use-after-free).
//! - Views of ring memory get a new address each time the ring moves: a
//!   view is retired when a newer view overlaps it or it ages out (L12).
//! - Halves twin views (`HALVES_AS_BITS`, L17): whether any live view needs
//!   one is checked on the house + mission1 `halves::note` logs before WP-06
//!   starts (triage U3); if so, [`ViewDesc::twin`] asks for the unsigned view.

use ash::vk;

use crate::device::Device;
use crate::error::Result;

/// A decoded image view (victory-gpu's console decode → here).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ViewDesc {
    pub image: vk::Image,
    pub view_type: vk::ImageViewType,
    pub format: vk::Format,
    pub components: [vk::ComponentSwizzle; 4],
    pub base_mip: u32,
    pub mips: u32,
    pub base_layer: u32,
    pub layers: u32,
    pub aspect: vk::ImageAspectFlags,
    pub storage: bool,
    /// The unsigned twin of a 16-bit float/sint view (`HALVES_AS_BITS`).
    pub twin: bool,
}

/// A sampler, decoded (the content key of a sampler object).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SamplerDesc {
    pub mag: vk::Filter,
    pub min: vk::Filter,
    pub mip: vk::SamplerMipmapMode,
    pub address: [vk::SamplerAddressMode; 3],
    /// f32 bits (exact compare and hash).
    pub mip_bias: u32,
    pub max_anisotropy: u32,
    pub compare: Option<vk::CompareOp>,
    pub min_lod: u32,
    pub max_lod: u32,
    pub border: vk::BorderColor,
    /// `VK_EXT_custom_border_color`, f32 bits.
    pub border_rgba: Option<[u32; 4]>,
    pub reduction: vk::SamplerReductionMode,
    pub unnormalized: bool,
}

pub struct ViewCache {
    // (implementation: WP-06; sharded map, lock-light hits)
}

impl ViewCache {
    pub fn new() -> ViewCache {
        todo!("WP-06")
    }

    /// The view for `key` and its descriptor bytes, made on first use.
    pub fn get(&self, dev: &Device, key: &ViewDesc) -> Result<(vk::ImageView, &[u8])> {
        todo!("WP-06")
    }

    /// Notes that heap `slot` names a view of `image` (the reverse index).
    pub fn note_slot(&self, image: vk::Image, slot: u32) {
        todo!("WP-06")
    }

    /// The sampler for `d`, made on first use.
    pub fn sampler(&self, dev: &Device, d: &SamplerDesc) -> Result<vk::Sampler> {
        todo!("WP-06")
    }

    /// `image` is going: returns the heap slots that name it (the caller nulls
    /// them) and hands its views to the retire queue after `last`.
    pub fn forget_image(
        &self,
        image: vk::Image,
        retire: &crate::submit::Retire,
        last: victory_mem::GpuEpoch,
    ) -> Vec<u32> {
        todo!("WP-06")
    }

    /// (views, samplers) alive.
    pub fn counts(&self) -> (usize, usize) {
        todo!("WP-06")
    }

    pub fn destroy(self, dev: &Device) {
        todo!("WP-06")
    }
}

impl Default for ViewCache {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "WP-06: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_same_key_same_view_and_forget_returns_slots() {
        todo!("WP-06")
    }
}
