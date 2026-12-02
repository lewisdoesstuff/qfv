//! Format table: DXGI (what the frontend and the title's descriptors give,
//! after victory-gpu's console decode) → VkFormat, with block size and the
//! cast list an image must be created with (`VK_KHR_image_format_list` +
//! `MUTABLE_FORMAT`, e.g. `R32_UINT` ↔ `R9G9B9E5`).
//!
//! Package: WP-01 (CPU only, t3-OK).

use ash::vk;

/// One row of the table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FormatInfo {
    pub dxgi: u32,
    pub vk: vk::Format,
    /// Bytes per block (per texel for uncompressed formats).
    pub block_bytes: u32,
    /// Block width and height in texels (1×1 uncompressed, 4×4 BC).
    pub block: (u32, u32),
    pub aspect: vk::ImageAspectFlags,
}

/// The row for a DXGI format; `None` if the backend has no mapping (the
/// caller reports it once per format and skips the view, never guesses).
pub fn from_dxgi(dxgi: u32) -> Option<FormatInfo> {
    todo!("WP-01")
}

/// The VkFormats an image of `dxgi` must list so every view the title may
/// make of it is legal (its typeless family plus the console's casts).
/// Empty: no list needed (one format only).
pub fn view_family(dxgi: u32) -> &'static [vk::Format] {
    todo!("WP-01")
}

/// Bytes of one mip level of a `width`×`height`×`depth` image in `f`
/// (whole blocks).
pub fn level_bytes(f: &FormatInfo, width: u32, height: u32, depth: u32) -> u64 {
    todo!("WP-01")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "WP-01: not built yet"]
    fn vk_cpu_common_formats_map() {
        // DXGI_FORMAT_R8G8B8A8_UNORM = 28, R32_UINT = 42, BC1_UNORM = 71, D32_FLOAT = 40
        assert_eq!(from_dxgi(28).unwrap().vk, vk::Format::R8G8B8A8_UNORM);
        assert_eq!(from_dxgi(42).unwrap().block_bytes, 4);
        let bc1 = from_dxgi(71).unwrap();
        assert_eq!((bc1.block, bc1.block_bytes), ((4, 4), 8));
        assert_eq!(from_dxgi(40).unwrap().aspect, vk::ImageAspectFlags::DEPTH);
        assert_eq!(level_bytes(&bc1, 10, 10, 1), 3 * 3 * 8);
    }

    #[test]
    #[ignore = "WP-01: not built yet"]
    fn vk_cpu_r32_uint_lists_rgb9e5() {
        assert!(view_family(42).contains(&vk::Format::E5B9G9R9_UFLOAT_PACK32));
    }
}
