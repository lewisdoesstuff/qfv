//! vk_tex: textures and targets.
//!
//! - Creation: `VK_KHR_image_format_list` + `MUTABLE_FORMAT` with the cast
//!   family from [`crate::fmt::view_family`] (e.g. `R32_UINT` → `RGB9E5`),
//!   memory from [`crate::mem::ImageArena`].
//! - Linear textures the title writes in place: a linear image over the
//!   home's memory where the card allows it, else a staged copy.
//! - Uploads of title texture memory: staged, detiled on the card
//!   (compute; the console's tiling is decoded by victory-gpu's tables,
//!   given here as a [`Tiling`]) — only the subresources a producer wrote
//!   (victory-mem's write log), never "the whole texture just in case".
//! - Readback of shader-written textures the title's CPU reads (`texback`,
//!   e.g. the boat's ocean maps): bounded, named ranges only.
//!
//! Package: WP-11 (needs WP-01, WP-14).

use ash::vk;

use crate::device::Device;
use crate::error::Result;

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
    /// Title tiling of the source memory (for uploads), if the title
    /// writes the texture's memory.
    pub tiling: Option<Tiling>,
}

/// The console tiling of a texture's memory (victory-gpu's decode).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Tiling {
    pub mode: u32,
    pub pitch: u32,
    pub bank_swizzle: u32,
}

/// A texture.
pub struct Texture {
    pub image: vk::Image,
    pub format: vk::Format,
    pub desc: TextureDesc,
    pub place: crate::mem::ImagePlace,
}

/// Creates a texture (image + memory, no contents).
pub fn create(
    dev: &Device,
    arena: &mut crate::mem::ImageArena,
    desc: &TextureDesc,
) -> Result<Texture> {
    todo!("WP-11")
}

pub fn destroy(
    dev: &Device,
    arena: &mut crate::mem::ImageArena,
    views: &crate::desc::ViewCache,
    t: Texture,
) {
    todo!("WP-11")
}

/// Records an upload of `subresources` of `t` from title memory at
/// `src` (buffer, offset) — detiled on the card if `t.desc.tiling` is set.
pub fn record_upload(
    rec: &mut crate::list::Recorder,
    t: &Texture,
    src: (vk::Buffer, u64),
    subresources: &[u32],
) -> Result<()> {
    todo!("WP-11")
}

/// Records a readback of one subresource into `dst` (a host-visible
/// buffer); the bytes are the title's layout (re-tiled if tiled).
pub fn record_readback(
    rec: &mut crate::list::Recorder,
    t: &Texture,
    subresource: u32,
    dst: (vk::Buffer, u64),
) -> Result<()> {
    todo!("WP-11")
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "WP-11: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_r32_uint_texture_reads_as_rgb9e5() {
        // WP-11: create an R32_UINT texture with its view family, upload known
        // words, sample it through an RGB9E5 view in a compute program: the
        // floats decode the words.
        todo!("WP-11")
    }

    #[test]
    #[ignore = "WP-11: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_upload_and_readback_round_trip_linear_and_tiled() {
        todo!("WP-11")
    }
}
