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

/// The batched TLAS slot refresh program (`VICTORY_VK_RT_SLOT_BATCH`).
pub mod accel_refresh_batch_spv;
/// The TLAS slot refresh program: its GLSL and SPIR-V.
pub mod accel_refresh_spv;
pub mod cache;
pub mod cbv_vec4;
pub mod gpu;
pub mod grave;
pub mod heap;
#[cfg(test)]
mod test_shaders;
pub mod tic_flush;
pub mod tic_hold;
pub mod view_table;
/// True Architecture A: plain buffer descriptors decoded on the card.
pub mod xlat;

pub use cache::{Born, DESC_BYTES_MAX, DescBytes, SamplerDesc, Tombstone, ViewCache, ViewDesc};
pub use cbv_vec4::{heap_cbv_vec4, root_cbv_a16};
pub use heap::{
    BufferDesc, CopyFlags, Heap, HeapAddrs, IMAGE_BINDING, NullKind, RootViewFast, RootViewLayout,
    RootViewSet, SamplerHeap, StridesTable, TEXEL_BINDING, WIDE_MAX, cbv_ssbo, force_wide_desc,
    image_array, root_view_fast_verified, texel_array, wide_check_counts,
};

/// The title's heap size; one host slot per title slot.
pub const TITLE_SLOTS: u32 = 1_245_184;

/// r1u (static pass 12-03): the host view heap's one slot past the title's,
/// never written, so it reads the image null the heap is filled with.
/// Translated shaders clamp every view index to it (`set_view_heap_limit`),
/// as the D3D12 path does: a view index read from data past the title's
/// heap reads this null, not whatever lies past the heap.
pub const NULL_VIEW_SLOT: u32 = TITLE_SLOTS;

/// The host view heap's slots: the title's, [`NULL_VIEW_SLOT`], then the
/// memory path's run of copy views (`mempath::RUN` slots from the null slot
/// on: the null is the run's slot 0; vk-lead 12-03).
pub const HOST_VIEW_SLOTS: u32 = TITLE_SLOTS + crate::mempath::RUN;
