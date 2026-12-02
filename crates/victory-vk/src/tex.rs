//! vk_tex: textures and targets. Package: WP-11 (Haiku; needs WP-01, WP-06,
//! WP-09, WP-14, WP-19). Residency (levels on demand, eviction): WP-20.
//!
//! - **Creation**: `VK_KHR_image_format_list` + `MUTABLE_FORMAT` +
//!   `EXTENDED_USAGE` with the cast family from [`crate::fmt::view_family`]
//!   (e.g. `R32_UINT` ↔ `RGB9E5`, run 1019), memory from the image arena,
//!   then the one `UNDEFINED → GENERAL` transition and zero fill in the
//!   submission prelude (`sync::Prelude`).
//! - **Uploads** of title texture memory: **detiled on the CPU**
//!   (`victory-formats`, 19–27 GB/s; 4–7 thread-ms in the worst bursts:
//!   `gpu/gpu-detile-2026-12-01.md` §0a) straight into the staging ring,
//!   then one copy. Only subresources a producer wrote (`Drained::dirty_textures`),
//!   never "the whole texture just in case". GPU detile: Stage 4.
//!   The BC7/BCPack decode stays our `bcpack.rs` (L30).
//! - **Readback** of shader-written textures the title's CPU reads
//!   (`texback`): bounded, named subresources only, into the down ring.
//! - Destruction: views nulled in the heap first (`ViewCache::forget_image`),
//!   then retired.
//! - **Invalidation (S7):** `create` registers the texture's title range
//!   with the engine (`engine.textures.watch(id, extent)`) and its levels
//!   with the residency policy; `retire` forgets both. A submission's
//!   `SubmissionPlan::dirty_textures` gives `(TextureId, title Range)`;
//!   [`dirty_subresources`] maps the bytes to the subresources to re-upload.
//! - **Staging epochs:** uploads and readbacks take ring space with a
//!   ticket and hand it to the recorder (`Recorder::hold`); the submitter
//!   commits it with the epoch at release (see `mem::staging`).

use ash::vk;
use victory_mem::TextureId;

use crate::device::Device;
use crate::error::Result;
use crate::mem::image_arena::{ImageArena, ImagePlace};

/// What the frontend asks for (decoded from the title's resource desc).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextureDesc {
    pub dxgi: u32,
    pub image_type: vk::ImageType,
    pub extent: vk::Extent3D,
    pub mips: u32,
    pub layers: u32,
    pub samples: vk::SampleCountFlags,
    pub usage: vk::ImageUsageFlags,
    /// The title memory the texture's bytes live in, if the title writes it.
    pub source: Option<Source>,
}

/// Where a texture's bytes are in title memory and how they are laid out
/// (victory-gpu's decode of the console's tiling; the detile entry point is
/// `victory-formats`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Source {
    pub address: u64,
    pub tiling: u32,
    /// Byte offset and size of each subresource in title memory.
    pub subresources: Vec<(u64, u64)>,
}

pub struct Texture {
    pub id: TextureId,
    pub image: vk::Image,
    pub format: vk::Format,
    pub desc: TextureDesc,
    pub place: ImagePlace,
}

/// Creates texture `id` (image + memory; prelude transition and zero fill
/// queued; its title range watched by the engine and its levels tracked by
/// the residency policy, if it has a [`Source`]). Only the levels the
/// policy wants are made (levels on demand).
pub fn create(
    dev: &Device,
    arena: &std::sync::Mutex<ImageArena>,
    prelude: &crate::sync::Prelude,
    engine: &victory_mem::Engine,
    policy: &victory_mem::resid::ResidencyPolicy,
    id: TextureId,
    desc: &TextureDesc,
) -> Result<Texture> {
    todo!("WP-11")
}

/// Retires `t`: every heap slot naming it gets a same-kind null first, the
/// engine and policy forget it, and the image and its arena place are
/// freed after `last`.
pub fn retire(
    t: Texture,
    views: &crate::desc::ViewCache,
    heap: &crate::desc::Heap,
    arena: &std::sync::Mutex<ImageArena>,
    engine: &victory_mem::Engine,
    policy: &victory_mem::resid::ResidencyPolicy,
    retire: &crate::submit::Retire,
    last: victory_mem::GpuEpoch,
) {
    todo!("WP-11")
}

/// The subresources of `t` whose title bytes overlap `r` (a dirty range from
/// the engine), in subresource order. Any count (no 64-entry mask).
pub fn dirty_subresources(t: &Texture, r: victory_mem::Range) -> Vec<u32> {
    todo!("WP-11")
}

/// Detiles `subresources` of `t` from title memory into the staging ring and
/// records the copies on `rec` (the ring tickets go to `rec.hold`). An
/// `Exhausted` ring returns the subresources not done, for the next
/// submission.
pub fn record_upload(
    rec: &mut crate::list::Recorder,
    ring: &crate::mem::staging::StagingRing,
    t: &Texture,
    subresources: &[u32],
) -> Result<Vec<u32>> {
    todo!("WP-11")
}

/// A readback in flight: where its bytes land, and the subresource.
pub struct Readback {
    pub staged: crate::mem::staging::Staged,
    pub subresource: u32,
    pub row_pitch: u64,
}

/// Records a readback of one subresource into the down ring (the ticket
/// goes to `rec.hold`). When the submission's epoch has passed, the caller
/// re-tiles [`Readback::staged`] into title memory with [`finish_readback`].
pub fn record_readback(
    rec: &mut crate::list::Recorder,
    ring: &crate::mem::staging::StagingRing,
    t: &Texture,
    subresource: u32,
) -> Result<Readback> {
    todo!("WP-11")
}

/// Writes a landed readback into the title's memory (re-tiled as the
/// texture's `Source` says).
pub fn finish_readback(t: &Texture, r: &Readback) -> Result<()> {
    todo!("WP-11")
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "WP-11: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_r32_uint_texture_reads_as_rgb9e5() {
        todo!("WP-11")
    }

    #[test]
    #[ignore = "WP-11: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_upload_and_readback_round_trip_linear_and_tiled() {
        todo!("WP-11")
    }
}
