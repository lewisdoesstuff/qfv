//! vk_desc: the descriptor heap the card reads (descriptors as data).
//!
//! The SM 6.6 heap of the translated shaders is set 0 binding 0: one
//! `MUTABLE_EXT` array over a host-visible descriptor buffer, **title slot i
//! = host slot i**, 1,245,184 slots (the title's size). Probe Q5 (12-02):
//! 1.245M and 2.1M slots are supported and VVL-clean, read correctly at the
//! top; stride 16 B (19.9 MB); warm `vkGetDescriptorEXT` 31–37 ns.
//!
//! - [`heap`]: the resource heap, the sampler heap (static samplers are
//!   entries of it, review D2), the t255 strides table. WP-05.
//! - [`cache`]: content-keyed image views and samplers, with the reverse
//!   index from image to heap slots (nulled before a view dies). WP-06.
//!
//! The console decode (T#/V#/S#) stays in victory-gpu; this takes decoded
//! records.

pub mod cache;
pub mod heap;
#[cfg(test)]
mod test_shaders;

pub use cache::{DescBytes, SamplerDesc, ViewCache, ViewDesc};
pub use heap::{
    BufferDesc, Heap, HeapAddrs, NullKind, RootViewLayout, RootViewSet, SamplerHeap, StridesTable,
};

/// The title's heap size; one host slot per title slot.
pub const TITLE_SLOTS: u32 = 1_245_184;
