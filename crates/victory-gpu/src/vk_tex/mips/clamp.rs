//! The cap on streamed mip dimensions for cards with little memory.

use super::*;

// ---- the title's mip calls ---------------------------------------------------

/// Tight-VRAM mip dimension cap (`VICTORY_VK_MIPS_MAX_DIM`, default 1024 on
/// cards with <= 13 GiB effective VRAM, 0 = off on 16 GB+ cards). Multi-mip
/// sampled 2D textures larger than this drop their finest mip(s) so 2K/4K
/// world textures use 75–94% less VRAM and bandwidth; `vkdesc::resident`
/// clamps sampled views to `image.first_level` automatically.
pub(super) static CLAMPED_STREAMED: AtomicU64 = AtomicU64::new(0);
pub(super) static CLAMPED_LOADED: AtomicU64 = AtomicU64::new(0);

pub(super) fn mips_max_dim() -> u32 {
    static ENV: OnceLock<Option<u32>> = OnceLock::new();
    let env = *ENV.get_or_init(|| {
        std::env::var("VICTORY_VK_MIPS_MAX_DIM")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
    });
    env.unwrap_or_else(|| {
        if victory_vk::mem::tight_vram() {
            512
        } else {
            0
        }
    })
}

fn is_bc_dxgi(dxgi: u32) -> bool {
    matches!(dxgi, 70..=84 | 94..=99)
}

/// Returns the effective first resident mip level for `td` when clamping
/// multi-mip sampled 2D textures to at most `max_dim` on each axis (`0`: no
/// clamp). Never clamps non-2D, MSAA, non-residency-eligible (RT/UAV), 1-mip
/// textures, or non-BC textures with < 4 mips (such as UI atlases and LUTs).
pub(super) fn clamped_first(td: &tex::TextureDesc, req_first: u32, max_dim: u32) -> u32 {
    let min_mips = if is_bc_dxgi(td.dxgi) { 2 } else { 4 };
    if max_dim == 0
        || td.image_type != vk::ImageType::TYPE_2D
        || td.samples != vk::SampleCountFlags::TYPE_1
        || td.mips < min_mips
        || !tex::residency_eligible(td.usage)
    {
        return req_first;
    }
    let mut first = req_first.min(td.mips.saturating_sub(1));
    while first + 1 < td.mips {
        let w = (td.extent.width >> first).max(1);
        let h = (td.extent.height >> first).max(1);
        if w <= max_dim && h <= max_dim {
            break;
        }
        first += 1;
    }
    first
}
