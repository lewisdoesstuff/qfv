//! The resource heap (set 0), the sampler heap (set 1) and the t255 strides
//! table. Package: WP-05 (Haiku; t3-OK, plus a Windows timing).
//!
//! **CPU shadow.** The heap's memory is host-visible and write-combined:
//! reading it costs ~300 ns per 16-byte slot (probe Q5). Every slot is
//! written to a cached CPU shadow and to the heap; reads and slot copies
//! (the title's table fillers copy records as bytes) use the shadow.

use ash::vk;

use crate::device::Device;
use crate::error::Result;

/// What a buffer descriptor is (no view object; written from an address).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BufferDesc {
    Cbv {
        address: vk::DeviceAddress,
        len: u64,
    },
    Storage {
        address: vk::DeviceAddress,
        len: u64,
        writable: bool,
    },
    Texel {
        address: vk::DeviceAddress,
        len: u64,
        format: vk::Format,
        writable: bool,
    },
}

/// The kind of a null descriptor: a stale or refused slot reads a null *of
/// the kind the shader expects* (L14: a wrong-kind null hung run 384).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NullKind {
    SampledImage,
    StorageImage,
    UniformTexel,
    StorageTexel,
    Uniform,
    Storage,
}

/// The resource heap.
pub struct Heap {
    pub buffer: vk::Buffer,
    pub address: vk::DeviceAddress,
    pub slots: u32,
    pub stride: u64,
    // (implementation: WP-05; mapped pointer, CPU shadow)
}

impl Heap {
    pub fn new(dev: &Device, slots: u32) -> Result<Heap> {
        todo!("WP-05")
    }

    /// A buffer descriptor into `slot`. `Exhausted` past the end (R9).
    pub fn write_buffer(&self, dev: &Device, slot: u32, d: &BufferDesc) -> Result<()> {
        todo!("WP-05")
    }

    /// An image view's descriptor into `slot` (bytes cached by `ViewCache`,
    /// so a repeat is a 4-byte store, no driver call).
    pub fn write_image(&self, slot: u32, bytes: &[u8]) -> Result<()> {
        todo!("WP-05")
    }

    /// An acceleration structure (ray query) into `slot`.
    pub fn write_accel(&self, dev: &Device, slot: u32, address: vk::DeviceAddress) -> Result<()> {
        todo!("WP-05 (used after M2: WP-16)")
    }

    /// A null of `kind` into `slot`.
    pub fn write_null(&self, dev: &Device, slot: u32, kind: NullKind) -> Result<()> {
        todo!("WP-05")
    }

    /// The title copied `count` records from `src` to `dst`: copy the slots
    /// from the shadow (16 B memcpy each; no driver call, no WC read).
    pub fn copy_slots(&self, dst: u32, src: u32, count: u32) -> Result<()> {
        todo!("WP-05")
    }

    /// Binds the resource heap (set 0) and the sampler heap (set 1).
    pub fn bind(
        &self,
        dev: &Device,
        samplers: &SamplerHeap,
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

/// The sampler heap (set 1): the title's samplers and every static sampler
/// of every program (deduplicated by words *and* comparison: upstream
/// #1477), so pipeline layouts don't depend on static samplers.
pub struct SamplerHeap {
    pub buffer: vk::Buffer,
    pub address: vk::DeviceAddress,
    pub slots: u32,
    // (implementation: WP-05)
}

impl SamplerHeap {
    pub fn new(dev: &Device, slots: u32) -> Result<SamplerHeap> {
        todo!("WP-05")
    }

    pub fn write(&self, dev: &Device, slot: u32, sampler: vk::Sampler) -> Result<()> {
        todo!("WP-05")
    }

    /// The slot of a static sampler (made and written on first ask).
    pub fn static_slot(
        &self,
        dev: &Device,
        cache: &crate::desc::ViewCache,
        d: &crate::desc::SamplerDesc,
    ) -> Result<u32> {
        todo!("WP-05")
    }

    pub fn destroy(self, dev: &Device) {
        todo!("WP-05")
    }
}

/// victory-shader's t255 (`SLOT_STRIDES`): per heap slot, the stride and
/// 40-bit title address of a buffer view, read by shaders that index
/// buffer descriptors dynamically (`victory-shader/src/emit/shader.rs`).
/// Filled when buffer descriptors are written; bound as a root view.
pub struct StridesTable {
    pub buffer: vk::Buffer,
    pub address: vk::DeviceAddress,
    // (implementation: WP-05)
}

impl StridesTable {
    pub fn new(dev: &Device, slots: u32) -> Result<StridesTable> {
        todo!("WP-05")
    }

    pub fn set(&self, slot: u32, stride: u32, title_address: u64) {
        todo!("WP-05")
    }
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "WP-05: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_buffer_descriptors_and_nulls_are_read_through_the_heap() {
        // A compute program reading a raw SRV, a CBV and a typed SRV at heap slots
        // 1,245,180.. (the top, as probe Q5), a null of each kind reading zero, and a
        // slot copied with copy_slots reading the same as its source.
        todo!("WP-05")
    }
}
