//! vk_desc: the descriptor heap the card reads (descriptors as data).
//!
//! The SM 6.6 heap of the translated shaders is set 0 binding 0
//! ([`crate::shader::dxil::HEAP_SET`]): one `MUTABLE_EXT` array over a
//! host-visible descriptor buffer (`VK_EXT_descriptor_buffer`; the
//! `VK_EXT_descriptor_heap` path is the same interface). Two families share
//! it, as in the plan:
//! - **image/texel views**, content-keyed (`~8k–39k` live): one
//!   `VkImageView`/texel view per distinct [`ViewKey`], cached;
//! - **buffer/CBV descriptors** written from a device address + length
//!   (`vkGetDescriptorEXT` into mapped memory; no view object at all).
//!
//! Samplers: their own heap (set 1) and static samplers (set 2).
//! Null descriptors (`VK_EXT_robustness2`) fill unused slots.
//!
//! The console descriptor decode (T#/V#/S#) stays in victory-gpu; this
//! takes the decoded [`ViewDesc`].
//!
//! Packages: WP-05 (heap + buffer descriptors), WP-06 (view cache).

use ash::vk;

use crate::device::Device;
use crate::error::Result;

/// What a buffer descriptor is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BufferDesc {
    /// Constant buffer (uniform), `len` bytes from `address`.
    Cbv {
        address: vk::DeviceAddress,
        len: u64,
    },
    /// Raw / structured: storage buffer.
    Storage {
        address: vk::DeviceAddress,
        len: u64,
        writable: bool,
    },
    /// Typed: a texel buffer view in `format`.
    Texel {
        address: vk::DeviceAddress,
        len: u64,
        format: vk::Format,
        writable: bool,
    },
}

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
}

/// The content key of a view (what makes two views the same view).
pub type ViewKey = ViewDesc;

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
    /// f32 bits.
    pub min_lod: u32,
    pub max_lod: u32,
    pub border: vk::BorderColor,
    /// Custom border colour (f32 bits), `VK_EXT_custom_border_color`.
    pub border_rgba: Option<[u32; 4]>,
    pub reduction: vk::SamplerReductionMode,
    pub unnormalized: bool,
}

/// The resource heap: `slots` slots of the largest descriptor size, in one
/// host-visible descriptor buffer, mapped.
pub struct Heap {
    pub buffer: vk::Buffer,
    pub address: vk::DeviceAddress,
    pub mapped: *mut u8,
    pub slots: u32,
    pub stride: u64,
}

impl Heap {
    pub fn new(dev: &Device, slots: u32) -> Result<Heap> {
        todo!("WP-05")
    }

    /// Writes a buffer descriptor into `slot` (no view object).
    pub fn write_buffer(&self, dev: &Device, slot: u32, d: &BufferDesc) {
        todo!("WP-05")
    }

    /// Writes an image view into `slot` (from [`ViewCache::get`]).
    pub fn write_image(&self, dev: &Device, slot: u32, view: vk::ImageView, storage: bool) {
        todo!("WP-05")
    }

    /// Writes a null descriptor into `slot`.
    pub fn write_null(&self, dev: &Device, slot: u32) {
        todo!("WP-05")
    }

    /// Binds the heap (set 0) on `cb` for `bind_point`.
    pub fn bind(
        &self,
        dev: &Device,
        cb: vk::CommandBuffer,
        layout: vk::PipelineLayout,
        bind_point: vk::PipelineBindPoint,
    ) {
        todo!("WP-05")
    }

    pub fn destroy(self, dev: &Device) {
        todo!("WP-05")
    }
}

/// The sampler heap (set 1).
pub struct SamplerHeap {
    pub buffer: vk::Buffer,
    pub address: vk::DeviceAddress,
    pub mapped: *mut u8,
    pub slots: u32,
}

impl SamplerHeap {
    pub fn new(dev: &Device, slots: u32) -> Result<SamplerHeap> {
        todo!("WP-05")
    }

    pub fn write(&self, dev: &Device, slot: u32, sampler: vk::Sampler) {
        todo!("WP-05")
    }
}

/// Content-keyed image views and samplers: one object per distinct key.
pub struct ViewCache {
    // (implementation: WP-06; a sharded hash map, keys → views; counters)
}

impl ViewCache {
    pub fn new() -> ViewCache {
        todo!("WP-06")
    }

    /// The view for `key`, made on first use.
    pub fn get(&self, dev: &Device, key: &ViewKey) -> Result<vk::ImageView> {
        todo!("WP-06")
    }

    /// The sampler for `d`, made on first use.
    pub fn sampler(&self, dev: &Device, d: &SamplerDesc) -> Result<vk::Sampler> {
        todo!("WP-06")
    }

    /// Drops every view of `image` (the image is being destroyed).
    pub fn forget_image(&self, dev: &Device, image: vk::Image) {
        todo!("WP-06")
    }

    /// (views, samplers) alive.
    pub fn counts(&self) -> (usize, usize) {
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
    #[ignore = "WP-05: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_buffer_descriptors_are_read_through_the_heap() {
        // WP-05: a compute program reading a raw SRV, a CBV and a typed SRV at
        // heap slots 0..3 and writing a raw UAV at slot 3 (testkit's programs),
        // with the descriptors written by Heap::write_buffer only.
        todo!("WP-05")
    }

    #[test]
    #[ignore = "WP-06: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_same_key_same_view() {
        // WP-06: two gets of an equal ViewKey give the same VkImageView; a
        // different swizzle gives another; forget_image drops both.
        todo!("WP-06")
    }
}
