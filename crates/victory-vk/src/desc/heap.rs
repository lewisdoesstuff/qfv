//! The resource heap (set 0), the sampler heap (set 1) and the t255 strides
//! table. Package: WP-05 (Haiku; t3-OK, plus a Windows timing).
//!
//! **CPU shadow.** The heap's memory is host-visible and write-combined:
//! reading it costs ~300 ns per 16-byte slot (probe Q5). Every slot is
//! written to a cached CPU shadow and to the heap; reads and slot copies
//! (the title's table fillers copy records as bytes) use the shadow.
//! Title threads write disjoint slots at once: the shadow is atomics (two
//! `AtomicU64` per 16-byte slot), never `&mut` aliasing (re-review 2).
//!
//! **Nulls** are made once in [`Heap::new`] (one per [`NullKind`]), so
//! writing one needs no device (a retire path has none).
//!
//! **Title ranges (S5).** A buffer record over class B title memory names
//! those pages for as long as it sits in the heap. The heap keeps each
//! slot's title range; every write returns the range it replaced, and the
//! caller (the backend) does `engine.unpin(old)` / `engine.pin(new)`.
//!
//! **Mutable types.** The heap's mutable list is the six view types, plus
//! `ACCELERATION_STRUCTURE_KHR` when the device has ray query (8 B on
//! NVIDIA, inside the 16 B stride; re-review 2 L13 follow-up).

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

    /// A buffer descriptor into `slot`; `title` is the title range it views
    /// (for class B pinning). Returns the title range the slot held before.
    /// `Exhausted` past the end (R11).
    pub fn write_buffer(
        &self,
        dev: &Device,
        slot: u32,
        d: &BufferDesc,
        title: Option<victory_mem::Range>,
    ) -> Result<Option<victory_mem::Range>> {
        todo!("WP-05")
    }

    /// An image view's descriptor into `slot` (bytes cached by `ViewCache`,
    /// so a repeat is a 16-byte store, no driver call). Returns the title
    /// range the slot held before.
    pub fn write_image(
        &self,
        slot: u32,
        bytes: &crate::desc::DescBytes,
    ) -> Result<Option<victory_mem::Range>> {
        todo!("WP-05")
    }

    /// An acceleration structure (ray query) into `slot`.
    pub fn write_accel(
        &self,
        dev: &Device,
        slot: u32,
        address: vk::DeviceAddress,
    ) -> Result<Option<victory_mem::Range>> {
        todo!("WP-05 (used after M2: WP-16)")
    }

    /// A null of `kind` into `slot` (the precomputed bytes; no device).
    /// Returns the title range the slot held before.
    pub fn write_null(&self, slot: u32, kind: NullKind) -> Result<Option<victory_mem::Range>> {
        todo!("WP-05")
    }

    /// The title copied `count` records from `src` to `dst`: copy the slots
    /// (and their title ranges) from the shadow (16 B each; no driver call,
    /// no WC read). Returns the title ranges `dst..` held before; the
    /// caller pins the copies' ranges again (they are now named twice).
    pub fn copy_slots(&self, dst: u32, src: u32, count: u32) -> Result<Vec<victory_mem::Range>> {
        todo!("WP-05")
    }

    /// The title range `slot` names (`None`: not a buffer over title memory).
    pub fn title_of(&self, slot: u32) -> Option<victory_mem::Range> {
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
///
/// Title slot i = host slot i for the title's samplers. Static samplers take
/// slots from the top down. Their slot numbers are baked into translated
/// SPIR-V and its cache keys, so the assignment **is kept on disk**
/// (`static-samplers.bin` in the cache dir, loaded at `new`, appended on
/// each new sampler): the same sampler gets the same slot every run, or the
/// translation cache would miss every launch (re-review 2 C-new-4).
pub struct SamplerHeap {
    pub buffer: vk::Buffer,
    pub address: vk::DeviceAddress,
    pub slots: u32,
    // (implementation: WP-05)
}

impl SamplerHeap {
    /// `cache_dir`: where the static-sampler assignment is kept.
    pub fn new(dev: &Device, slots: u32, cache_dir: &std::path::Path) -> Result<SamplerHeap> {
        todo!("WP-05")
    }

    pub fn write(&self, dev: &Device, slot: u32, sampler: vk::Sampler) -> Result<()> {
        todo!("WP-05")
    }

    /// The slot of a static sampler: the kept assignment, or the next free
    /// one from the top (made, written and appended to the file on first
    /// ask). `Exhausted` when the static range meets the title's samplers.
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
///
/// The layout is the shader's, fixed (re-review 2 D6): `[u32; 1 << 21]`
/// strides at byte 0 (`SLOT_STRIDES_COUNT`), then `[u64; 1 << 21]` title
/// addresses at byte 8 MiB (`SLOT_ADDRESSES_AT`): 24 MiB in all. The later
/// tables of that file (`SLOT_VIEW_AT`, ...) are D3D12-path options and are
/// not built here (title slot = host slot).
pub struct StridesTable {
    pub buffer: vk::Buffer,
    pub address: vk::DeviceAddress,
    // (implementation: WP-05)
}

/// Entries in each table (victory-shader `SLOT_STRIDES_COUNT`).
pub const STRIDES_COUNT: u32 = 1 << 21;
/// Byte offset of the address table (victory-shader `SLOT_ADDRESSES_AT`).
pub const ADDRESSES_AT: u64 = (STRIDES_COUNT as u64) * 4;
/// Bytes of the whole buffer.
pub const STRIDES_BYTES: u64 = ADDRESSES_AT + (STRIDES_COUNT as u64) * 8;

impl StridesTable {
    pub fn new(dev: &Device) -> Result<StridesTable> {
        todo!("WP-05")
    }

    pub fn set(&self, slot: u32, stride: u32, title_address: u64) {
        todo!("WP-05")
    }

    /// A slot that is no longer a buffer reads 0 stride, 0 address.
    pub fn clear(&self, slot: u32) {
        todo!("WP-05")
    }

    /// Mirrors [`Heap::copy_slots`] (a copied buffer record keeps its stride).
    pub fn copy_slots(&self, dst: u32, src: u32, count: u32) {
        todo!("WP-05")
    }

    pub fn destroy(self, dev: &Device) {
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
