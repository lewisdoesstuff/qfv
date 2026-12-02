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
///
/// - Typeless formats map to a member of their family (the image is made
///   with [`view_family`]). Depth-stencil typeless formats and the depth or
///   stencil read formats (`R32_FLOAT_X8X24_TYPELESS`,
///   `X24_TYPELESS_G8_UINT`, ...) map to the depth format, with the aspect
///   the view reads.
/// - `block_bytes` is the DXGI size (D32S8 is 8 bytes, as the console lays
///   it out), not the driver's.
/// - Video, planar and legacy formats (`R1_UNORM`, the 4:2:2 packed ones,
///   `XR_BIAS`, 100–114, 130–132, sampler feedback) are `None`.
pub fn from_dxgi(dxgi: u32) -> Option<FormatInfo> {
    use vk::Format as F;
    const C: vk::ImageAspectFlags = vk::ImageAspectFlags::COLOR;
    const D: vk::ImageAspectFlags = vk::ImageAspectFlags::DEPTH;
    const S: vk::ImageAspectFlags = vk::ImageAspectFlags::STENCIL;
    const DS: vk::ImageAspectFlags = vk::ImageAspectFlags::from_raw(D.as_raw() | S.as_raw());
    let (vk, block_bytes, block, aspect) = match dxgi {
        // Typeless and typed colour formats.
        1 | 2 => (F::R32G32B32A32_SFLOAT, 16, (1, 1), C),
        3 => (F::R32G32B32A32_UINT, 16, (1, 1), C),
        4 => (F::R32G32B32A32_SINT, 16, (1, 1), C),
        5 | 6 => (F::R32G32B32_SFLOAT, 12, (1, 1), C),
        7 => (F::R32G32B32_UINT, 12, (1, 1), C),
        8 => (F::R32G32B32_SINT, 12, (1, 1), C),
        9 | 11 => (F::R16G16B16A16_UNORM, 8, (1, 1), C),
        10 => (F::R16G16B16A16_SFLOAT, 8, (1, 1), C),
        12 => (F::R16G16B16A16_UINT, 8, (1, 1), C),
        13 => (F::R16G16B16A16_SNORM, 8, (1, 1), C),
        14 => (F::R16G16B16A16_SINT, 8, (1, 1), C),
        15 | 16 => (F::R32G32_SFLOAT, 8, (1, 1), C),
        17 => (F::R32G32_UINT, 8, (1, 1), C),
        18 => (F::R32G32_SINT, 8, (1, 1), C),
        // Depth-stencil typeless and the depth or stencil reads of R32G8X24.
        19 | 20 => (F::D32_SFLOAT_S8_UINT, 8, (1, 1), DS),
        21 => (F::D32_SFLOAT_S8_UINT, 8, (1, 1), D),
        22 => (F::D32_SFLOAT_S8_UINT, 8, (1, 1), S),
        23 | 24 => (F::A2B10G10R10_UNORM_PACK32, 4, (1, 1), C),
        25 => (F::A2B10G10R10_UINT_PACK32, 4, (1, 1), C),
        26 => (F::B10G11R11_UFLOAT_PACK32, 4, (1, 1), C),
        27 | 28 => (F::R8G8B8A8_UNORM, 4, (1, 1), C),
        29 => (F::R8G8B8A8_SRGB, 4, (1, 1), C),
        30 => (F::R8G8B8A8_UINT, 4, (1, 1), C),
        31 => (F::R8G8B8A8_SNORM, 4, (1, 1), C),
        32 => (F::R8G8B8A8_SINT, 4, (1, 1), C),
        33 | 35 => (F::R16G16_UNORM, 4, (1, 1), C),
        34 => (F::R16G16_SFLOAT, 4, (1, 1), C),
        36 => (F::R16G16_UINT, 4, (1, 1), C),
        37 => (F::R16G16_SNORM, 4, (1, 1), C),
        38 => (F::R16G16_SINT, 4, (1, 1), C),
        39 | 41 => (F::R32_SFLOAT, 4, (1, 1), C),
        40 => (F::D32_SFLOAT, 4, (1, 1), D),
        42 => (F::R32_UINT, 4, (1, 1), C),
        43 => (F::R32_SINT, 4, (1, 1), C),
        // R24G8 typeless and the depth or stencil reads of it.
        44 | 45 => (F::D24_UNORM_S8_UINT, 4, (1, 1), DS),
        46 => (F::D24_UNORM_S8_UINT, 4, (1, 1), D),
        47 => (F::D24_UNORM_S8_UINT, 4, (1, 1), S),
        48 | 49 => (F::R8G8_UNORM, 2, (1, 1), C),
        50 => (F::R8G8_UINT, 2, (1, 1), C),
        51 => (F::R8G8_SNORM, 2, (1, 1), C),
        52 => (F::R8G8_SINT, 2, (1, 1), C),
        53 | 56 => (F::R16_UNORM, 2, (1, 1), C),
        54 => (F::R16_SFLOAT, 2, (1, 1), C),
        55 => (F::D16_UNORM, 2, (1, 1), D),
        57 => (F::R16_UINT, 2, (1, 1), C),
        58 => (F::R16_SNORM, 2, (1, 1), C),
        59 => (F::R16_SINT, 2, (1, 1), C),
        60 | 61 => (F::R8_UNORM, 1, (1, 1), C),
        62 => (F::R8_UINT, 1, (1, 1), C),
        63 => (F::R8_SNORM, 1, (1, 1), C),
        64 => (F::R8_SINT, 1, (1, 1), C),
        65 => (F::A8_UNORM_KHR, 1, (1, 1), C),
        67 => (F::E5B9G9R9_UFLOAT_PACK32, 4, (1, 1), C),
        // Block-compressed formats (the console's byte sizes).
        70 | 71 => (F::BC1_RGBA_UNORM_BLOCK, 8, (4, 4), C),
        72 => (F::BC1_RGBA_SRGB_BLOCK, 8, (4, 4), C),
        73 | 74 => (F::BC2_UNORM_BLOCK, 16, (4, 4), C),
        75 => (F::BC2_SRGB_BLOCK, 16, (4, 4), C),
        76 | 77 => (F::BC3_UNORM_BLOCK, 16, (4, 4), C),
        78 => (F::BC3_SRGB_BLOCK, 16, (4, 4), C),
        79 | 80 => (F::BC4_UNORM_BLOCK, 8, (4, 4), C),
        81 => (F::BC4_SNORM_BLOCK, 8, (4, 4), C),
        82 | 83 => (F::BC5_UNORM_BLOCK, 16, (4, 4), C),
        84 => (F::BC5_SNORM_BLOCK, 16, (4, 4), C),
        85 => (F::R5G6B5_UNORM_PACK16, 2, (1, 1), C),
        86 => (F::A1R5G5B5_UNORM_PACK16, 2, (1, 1), C),
        // B8G8R8X8 reads as B8G8R8A8 (the X byte is ignored by the card).
        87 | 88 | 90 | 92 => (F::B8G8R8A8_UNORM, 4, (1, 1), C),
        91 | 93 => (F::B8G8R8A8_SRGB, 4, (1, 1), C),
        94 | 95 => (F::BC6H_UFLOAT_BLOCK, 16, (4, 4), C),
        96 => (F::BC6H_SFLOAT_BLOCK, 16, (4, 4), C),
        97 | 98 => (F::BC7_UNORM_BLOCK, 16, (4, 4), C),
        99 => (F::BC7_SRGB_BLOCK, 16, (4, 4), C),
        115 => (F::A4R4G4B4_UNORM_PACK16, 2, (1, 1), C),
        _ => return None,
    };
    Some(FormatInfo {
        dxgi,
        vk,
        block_bytes,
        block,
        aspect,
    })
}

/// The VkFormats an image of `dxgi` must list so every view the title may
/// make of it is legal (its typeless family plus the console's casts).
/// Empty: no list needed (one format only).
pub fn view_family(dxgi: u32) -> &'static [vk::Format] {
    use vk::Format as F;
    const R32G32B32A32: &[F] = &[
        F::R32G32B32A32_SFLOAT,
        F::R32G32B32A32_UINT,
        F::R32G32B32A32_SINT,
    ];
    const R32G32B32: &[F] = &[F::R32G32B32_SFLOAT, F::R32G32B32_UINT, F::R32G32B32_SINT];
    const R16G16B16A16: &[F] = &[
        F::R16G16B16A16_SFLOAT,
        F::R16G16B16A16_UNORM,
        F::R16G16B16A16_UINT,
        F::R16G16B16A16_SNORM,
        F::R16G16B16A16_SINT,
    ];
    const R32G32: &[F] = &[F::R32G32_SFLOAT, F::R32G32_UINT, F::R32G32_SINT];
    const A2B10G10R10: &[F] = &[F::A2B10G10R10_UNORM_PACK32, F::A2B10G10R10_UINT_PACK32];
    const R8G8B8A8: &[F] = &[
        F::R8G8B8A8_UNORM,
        F::R8G8B8A8_SRGB,
        F::R8G8B8A8_UINT,
        F::R8G8B8A8_SNORM,
        F::R8G8B8A8_SINT,
    ];
    const R16G16: &[F] = &[
        F::R16G16_SFLOAT,
        F::R16G16_UNORM,
        F::R16G16_UINT,
        F::R16G16_SNORM,
        F::R16G16_SINT,
    ];
    // The console's R32 ↔ R9G9B9E5 cast rides on the 32-bit family.
    const R32_CAST: &[F] = &[
        F::R32_SFLOAT,
        F::R32_UINT,
        F::R32_SINT,
        F::E5B9G9R9_UFLOAT_PACK32,
    ];
    const R8G8: &[F] = &[F::R8G8_UNORM, F::R8G8_UINT, F::R8G8_SNORM, F::R8G8_SINT];
    const R16: &[F] = &[
        F::R16_SFLOAT,
        F::R16_UNORM,
        F::R16_UINT,
        F::R16_SNORM,
        F::R16_SINT,
    ];
    const R8: &[F] = &[F::R8_UNORM, F::R8_UINT, F::R8_SNORM, F::R8_SINT];
    const BC1: &[F] = &[F::BC1_RGBA_UNORM_BLOCK, F::BC1_RGBA_SRGB_BLOCK];
    const BC2: &[F] = &[F::BC2_UNORM_BLOCK, F::BC2_SRGB_BLOCK];
    const BC3: &[F] = &[F::BC3_UNORM_BLOCK, F::BC3_SRGB_BLOCK];
    const BC4: &[F] = &[F::BC4_UNORM_BLOCK, F::BC4_SNORM_BLOCK];
    const BC5: &[F] = &[F::BC5_UNORM_BLOCK, F::BC5_SNORM_BLOCK];
    const B8G8R8A8: &[F] = &[F::B8G8R8A8_UNORM, F::B8G8R8A8_SRGB];
    const BC6H: &[F] = &[F::BC6H_UFLOAT_BLOCK, F::BC6H_SFLOAT_BLOCK];
    const BC7: &[F] = &[F::BC7_UNORM_BLOCK, F::BC7_SRGB_BLOCK];
    match dxgi {
        1..=4 => R32G32B32A32,
        5..=8 => R32G32B32,
        9..=14 => R16G16B16A16,
        15..=18 => R32G32,
        23..=25 => A2B10G10R10,
        27..=32 => R8G8B8A8,
        33..=38 => R16G16,
        39 | 41..=43 | 67 => R32_CAST,
        48..=52 => R8G8,
        // 55 is D16_UNORM: depth formats get no list.
        53 | 54 | 56..=59 => R16,
        60..=64 => R8,
        70..=72 => BC1,
        73..=75 => BC2,
        76..=78 => BC3,
        79..=81 => BC4,
        82..=84 => BC5,
        87..=88 | 90..=93 => B8G8R8A8,
        94..=96 => BC6H,
        97..=99 => BC7,
        _ => &[],
    }
}

/// Bytes of one mip level of a `width`×`height`×`depth` image in `f`
/// (whole blocks).
pub fn level_bytes(f: &FormatInfo, width: u32, height: u32, depth: u32) -> u64 {
    let blocks_w = u64::from(width).div_ceil(u64::from(f.block.0));
    let blocks_h = u64::from(height).div_ceil(u64::from(f.block.1));
    blocks_w * blocks_h * u64::from(depth) * u64::from(f.block_bytes)
}

#[cfg(test)]
mod tests {
    use ash::vk::{self, Format as F, ImageAspectFlags as A};

    use super::*;

    const C: A = A::COLOR;
    const DS: A = A::from_raw(A::DEPTH.as_raw() | A::STENCIL.as_raw());

    /// (DXGI, VkFormat, block bytes, block size, aspect): the typed formats,
    /// pinned.
    const PINNED: &[(u32, F, u32, (u32, u32), A)] = &[
        (2, F::R32G32B32A32_SFLOAT, 16, (1, 1), C),
        (3, F::R32G32B32A32_UINT, 16, (1, 1), C),
        (4, F::R32G32B32A32_SINT, 16, (1, 1), C),
        (6, F::R32G32B32_SFLOAT, 12, (1, 1), C),
        (7, F::R32G32B32_UINT, 12, (1, 1), C),
        (8, F::R32G32B32_SINT, 12, (1, 1), C),
        (10, F::R16G16B16A16_SFLOAT, 8, (1, 1), C),
        (11, F::R16G16B16A16_UNORM, 8, (1, 1), C),
        (12, F::R16G16B16A16_UINT, 8, (1, 1), C),
        (13, F::R16G16B16A16_SNORM, 8, (1, 1), C),
        (14, F::R16G16B16A16_SINT, 8, (1, 1), C),
        (16, F::R32G32_SFLOAT, 8, (1, 1), C),
        (17, F::R32G32_UINT, 8, (1, 1), C),
        (18, F::R32G32_SINT, 8, (1, 1), C),
        (20, F::D32_SFLOAT_S8_UINT, 8, (1, 1), DS),
        (24, F::A2B10G10R10_UNORM_PACK32, 4, (1, 1), C),
        (25, F::A2B10G10R10_UINT_PACK32, 4, (1, 1), C),
        (26, F::B10G11R11_UFLOAT_PACK32, 4, (1, 1), C),
        (28, F::R8G8B8A8_UNORM, 4, (1, 1), C),
        (29, F::R8G8B8A8_SRGB, 4, (1, 1), C),
        (30, F::R8G8B8A8_UINT, 4, (1, 1), C),
        (31, F::R8G8B8A8_SNORM, 4, (1, 1), C),
        (32, F::R8G8B8A8_SINT, 4, (1, 1), C),
        (34, F::R16G16_SFLOAT, 4, (1, 1), C),
        (35, F::R16G16_UNORM, 4, (1, 1), C),
        (36, F::R16G16_UINT, 4, (1, 1), C),
        (37, F::R16G16_SNORM, 4, (1, 1), C),
        (38, F::R16G16_SINT, 4, (1, 1), C),
        (40, F::D32_SFLOAT, 4, (1, 1), A::DEPTH),
        (41, F::R32_SFLOAT, 4, (1, 1), C),
        (42, F::R32_UINT, 4, (1, 1), C),
        (43, F::R32_SINT, 4, (1, 1), C),
        (45, F::D24_UNORM_S8_UINT, 4, (1, 1), DS),
        (49, F::R8G8_UNORM, 2, (1, 1), C),
        (50, F::R8G8_UINT, 2, (1, 1), C),
        (51, F::R8G8_SNORM, 2, (1, 1), C),
        (52, F::R8G8_SINT, 2, (1, 1), C),
        (54, F::R16_SFLOAT, 2, (1, 1), C),
        (55, F::D16_UNORM, 2, (1, 1), A::DEPTH),
        (56, F::R16_UNORM, 2, (1, 1), C),
        (57, F::R16_UINT, 2, (1, 1), C),
        (58, F::R16_SNORM, 2, (1, 1), C),
        (59, F::R16_SINT, 2, (1, 1), C),
        (61, F::R8_UNORM, 1, (1, 1), C),
        (62, F::R8_UINT, 1, (1, 1), C),
        (63, F::R8_SNORM, 1, (1, 1), C),
        (64, F::R8_SINT, 1, (1, 1), C),
        (65, F::A8_UNORM_KHR, 1, (1, 1), C),
        (67, F::E5B9G9R9_UFLOAT_PACK32, 4, (1, 1), C),
        (71, F::BC1_RGBA_UNORM_BLOCK, 8, (4, 4), C),
        (72, F::BC1_RGBA_SRGB_BLOCK, 8, (4, 4), C),
        (74, F::BC2_UNORM_BLOCK, 16, (4, 4), C),
        (75, F::BC2_SRGB_BLOCK, 16, (4, 4), C),
        (77, F::BC3_UNORM_BLOCK, 16, (4, 4), C),
        (78, F::BC3_SRGB_BLOCK, 16, (4, 4), C),
        (80, F::BC4_UNORM_BLOCK, 8, (4, 4), C),
        (81, F::BC4_SNORM_BLOCK, 8, (4, 4), C),
        (83, F::BC5_UNORM_BLOCK, 16, (4, 4), C),
        (84, F::BC5_SNORM_BLOCK, 16, (4, 4), C),
        (85, F::R5G6B5_UNORM_PACK16, 2, (1, 1), C),
        (86, F::A1R5G5B5_UNORM_PACK16, 2, (1, 1), C),
        (87, F::B8G8R8A8_UNORM, 4, (1, 1), C),
        (91, F::B8G8R8A8_SRGB, 4, (1, 1), C),
        (95, F::BC6H_UFLOAT_BLOCK, 16, (4, 4), C),
        (96, F::BC6H_SFLOAT_BLOCK, 16, (4, 4), C),
        (98, F::BC7_UNORM_BLOCK, 16, (4, 4), C),
        (99, F::BC7_SRGB_BLOCK, 16, (4, 4), C),
        (115, F::A4R4G4B4_UNORM_PACK16, 2, (1, 1), C),
    ];

    /// (DXGI, block bytes, block size, aspect): typeless, X-channel and
    /// depth/stencil read formats; the VkFormat is the row's choice.
    const SIZED: &[(u32, u32, (u32, u32), A)] = &[
        (1, 16, (1, 1), C),
        (5, 12, (1, 1), C),
        (9, 8, (1, 1), C),
        (15, 8, (1, 1), C),
        (19, 8, (1, 1), DS),
        (21, 8, (1, 1), A::DEPTH),
        (22, 8, (1, 1), A::STENCIL),
        (23, 4, (1, 1), C),
        (27, 4, (1, 1), C),
        (33, 4, (1, 1), C),
        (39, 4, (1, 1), C),
        (44, 4, (1, 1), DS),
        (46, 4, (1, 1), A::DEPTH),
        (47, 4, (1, 1), A::STENCIL),
        (48, 2, (1, 1), C),
        (53, 2, (1, 1), C),
        (60, 1, (1, 1), C),
        (70, 8, (4, 4), C),
        (73, 16, (4, 4), C),
        (76, 16, (4, 4), C),
        (79, 8, (4, 4), C),
        (82, 16, (4, 4), C),
        (88, 4, (1, 1), C),
        (90, 4, (1, 1), C),
        (92, 4, (1, 1), C),
        (93, 4, (1, 1), C),
        (94, 16, (4, 4), C),
        (97, 16, (4, 4), C),
    ];

    /// May be `None` (and outside 1..=115 everything else must be).
    const UNMAPPED_OK: &[u32] = &[
        66, 68, 69, 89, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114,
        130, 131, 132, 189, 190, 191,
    ];

    /// Typeless (colour) format and the typed members whose formats its list
    /// must hold.
    const FAMILIES: &[(u32, &[u32])] = &[
        (1, &[2, 3, 4]),
        (5, &[6, 7, 8]),
        (9, &[10, 11, 12, 13, 14]),
        (15, &[16, 17, 18]),
        (23, &[24, 25]),
        (27, &[28, 29, 30, 31, 32]),
        (33, &[34, 35, 36, 37, 38]),
        (39, &[41, 42, 43]),
        (48, &[49, 50, 51, 52]),
        (53, &[54, 56, 57, 58, 59]),
        (60, &[61, 62, 63, 64]),
        (70, &[71, 72]),
        (73, &[74, 75]),
        (76, &[77, 78]),
        (79, &[80, 81]),
        (82, &[83, 84]),
        (90, &[87, 91]),
        (94, &[95, 96]),
        (97, &[98, 99]),
    ];

    const DEPTH_FORMATS: [F; 4] = [
        F::D32_SFLOAT,
        F::D16_UNORM,
        F::D24_UNORM_S8_UINT,
        F::D32_SFLOAT_S8_UINT,
    ];

    fn vk_of(dxgi: u32) -> F {
        from_dxgi(dxgi)
            .unwrap_or_else(|| panic!("{dxgi} unmapped"))
            .vk
    }

    #[test]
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
    fn vk_cpu_every_title_format_is_pinned_or_sized() {
        for &(dxgi, vk, bytes, block, aspect) in PINNED {
            let f = from_dxgi(dxgi).unwrap_or_else(|| panic!("{dxgi} unmapped"));
            assert_eq!(f.dxgi, dxgi);
            assert_eq!(
                (f.vk, f.block_bytes, f.block, f.aspect),
                (vk, bytes, block, aspect),
                "DXGI {dxgi}"
            );
        }
        for &(dxgi, bytes, block, aspect) in SIZED {
            let f = from_dxgi(dxgi).unwrap_or_else(|| panic!("{dxgi} unmapped"));
            assert_eq!(f.dxgi, dxgi);
            assert_ne!(f.vk, F::UNDEFINED, "DXGI {dxgi}");
            assert_eq!(
                (f.block_bytes, f.block, f.aspect),
                (bytes, block, aspect),
                "DXGI {dxgi}"
            );
            if aspect.intersects(A::DEPTH | A::STENCIL) {
                assert!(DEPTH_FORMATS.contains(&f.vk), "DXGI {dxgi}: {:?}", f.vk);
            }
        }
        assert!(from_dxgi(0).is_none(), "UNKNOWN never maps");
        for dxgi in 1..=115 {
            let listed = PINNED.iter().any(|p| p.0 == dxgi) || SIZED.iter().any(|p| p.0 == dxgi);
            assert!(
                listed || UNMAPPED_OK.contains(&dxgi),
                "DXGI {dxgi} is in no list"
            );
        }
        for dxgi in 116..=400 {
            if !UNMAPPED_OK.contains(&dxgi) {
                assert!(
                    from_dxgi(dxgi).is_none(),
                    "DXGI {dxgi} is no format: no guessing"
                );
            }
        }
    }

    #[test]
    fn vk_cpu_r32_uint_lists_rgb9e5() {
        assert!(view_family(42).contains(&vk::Format::E5B9G9R9_UFLOAT_PACK32));
        assert!(view_family(42).contains(&vk::Format::R32_UINT));
    }

    #[test]
    fn vk_cpu_typeless_families_hold_every_member_and_one_size() {
        let size_of = |f: F| PINNED.iter().find(|p| p.1 == f).map(|p| (p.2, p.3));
        for &(typeless, members) in FAMILIES {
            let fam = view_family(typeless);
            assert!(
                fam.contains(&vk_of(typeless)),
                "{typeless}: own format not listed"
            );
            for &m in members {
                assert!(fam.contains(&vk_of(m)), "{typeless}: member {m} missing");
            }
            let mine = from_dxgi(typeless).map(|f| (f.block_bytes, f.block));
            for &f in fam {
                if let Some(s) = size_of(f) {
                    assert_eq!(Some(s), mine, "{typeless}: {f:?} has another size");
                }
                assert!(
                    !DEPTH_FORMATS.contains(&f),
                    "{typeless}: a depth format in a colour list"
                );
            }
            let mut uniq = fam.to_vec();
            uniq.sort_by_key(|f| f.as_raw());
            uniq.dedup();
            assert_eq!(uniq.len(), fam.len(), "{typeless}: repeats");
        }
    }

    #[test]
    fn vk_cpu_level_bytes_counts_whole_blocks() {
        let f = |d| from_dxgi(d).unwrap();
        assert_eq!(level_bytes(&f(28), 7, 5, 2), 7 * 5 * 2 * 4);
        assert_eq!(level_bytes(&f(98), 1, 1, 1), 16);
        assert_eq!(level_bytes(&f(98), 5, 9, 1), 2 * 3 * 16);
        assert_eq!(level_bytes(&f(71), 4, 4, 1), 8);
        assert_eq!(level_bytes(&f(71), 4096, 4096, 1), 1024 * 1024 * 8);
        assert_eq!(level_bytes(&f(6), 3, 1, 1), 36);
        assert_eq!(level_bytes(&f(20), 16, 16, 1), 16 * 16 * 8);
        // A large 3D level: no u32 overflow.
        assert_eq!(level_bytes(&f(2), 2048, 2048, 64), 2048 * 2048 * 64 * 16);
    }

    /// vk-lead review 1 (12-02): the X8 sRGB format is sRGB, and an image's
    /// format list always holds the image's own format (a depth image gets no
    /// colour list).
    #[test]
    fn vk_cpu_review_x8_srgb_and_lists_hold_their_own_format() {
        assert_eq!(from_dxgi(88).unwrap().vk, F::B8G8R8A8_UNORM);
        assert_eq!(from_dxgi(93).unwrap().vk, F::B8G8R8A8_SRGB);
        for dxgi in 1..=115 {
            let Some(f) = from_dxgi(dxgi) else { continue };
            let fam = view_family(dxgi);
            assert!(
                fam.is_empty() || fam.contains(&f.vk),
                "DXGI {dxgi}: its list lacks its own {:?}",
                f.vk
            );
        }
    }

    #[test]
    fn vk_gpu_every_mapped_format_is_usable_on_the_card() {
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let d = &k.dev;
        let mut missing = Vec::new();
        for dxgi in 1..=115 {
            let Some(f) = from_dxgi(dxgi) else { continue };
            // SAFETY: plain query.
            let p = unsafe {
                d.instance
                    .get_physical_device_format_properties(d.pdev, f.vk)
            };
            let ok = if f.aspect.intersects(A::DEPTH | A::STENCIL) {
                p.optimal_tiling_features
                    .contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
            } else {
                !(p.optimal_tiling_features | p.buffer_features).is_empty()
            };
            if !ok {
                missing.push((dxgi, f.vk));
            }
        }
        assert!(missing.is_empty(), "not usable on this card: {missing:?}");
        k.vvl_check().unwrap();
    }
}
