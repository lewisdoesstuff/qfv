//! E1: texture layout, footprints and subresources, from the title's
//! resource description ([`Desc`]). Pure: the D3D12 path and the Vulkan path
//! both size and place the console's textures with these.

use victory_formats::texture::{self, Dimension, Swizzle, TextureDesc};

/// Dimension code of a buffer.
pub const BUFFER: u32 = 1;
/// Dimension code of a 3-D texture.
const TEXTURE_3D: u32 = 4;
const TEXTURE_1D: u32 = 2;
const TEXTURE_2D: u32 = 3;
const RENDER_TARGET: u32 = 1;
const DEPTH: u32 = 2;
const KIB_64: u64 = 64 << 10;
const MIB_4: u64 = 4 << 20;
/// Row pitch and subresource alignment of an upload buffer, as on PC.
const PITCH: u64 = 256;

/// The title's resource description, as the plain fields the decoders read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Desc {
    /// Dimension code: [`BUFFER`], 1-D (2), 2-D (3) or [`TEXTURE_3D`].
    pub dimension: u32,
    /// Alignment asked for; 0 for the default.
    pub alignment: u64,
    /// Width in texels (bytes for a buffer).
    pub width: u64,
    /// Height in texels.
    pub height: u32,
    /// Depth of a 3-D texture, else the array slices.
    pub depth_or_array_size: u16,
    /// Mip levels; 0 for the full chain.
    pub mip_levels: u16,
    /// The console's format number (see [`element`]).
    pub format: u32,
    /// Samples per texel (0 counts as 1).
    pub sample_count: u32,
    /// 0 the library's pick, 1 linear, `0x100 | mode` a swizzle mode.
    pub layout: u32,
    /// Bit 1 depth, bit 0 render target (as the console's flags).
    pub flags: u32,
}

/// Bytes per element and the element's width in texels (4 for block
/// compression), by DXGI format number. `None` for 1-bit and video
/// formats. The console adds 116/117 (10-bit float color), 118-120 (16-bit
/// depth with 8-bit stencil, two planes: 3 bytes per texel), 189 (signed
/// 10-bit color), 190 (two 4-bit channels) and 191 (24/8 color).
pub fn element(format: u32) -> Option<(u64, u64)> {
    Some(match format {
        1..=4 => (16, 1),
        5..=8 => (12, 1),
        9..=22 => (8, 1),
        23..=47 | 67 | 87..=93 | 116 | 117 | 189 | 191 => (4, 1),
        118..=120 => (3, 1),
        48..=59 | 68 | 69 | 85 | 86 | 115 => (2, 1),
        60..=65 | 190 => (1, 1),
        70..=72 | 79..=81 => (8, 4),
        73..=78 | 82..=84 | 94..=99 => (16, 4),
        _ => return None,
    })
}

/// A texture's layout in console memory, as the console's layout library
/// gives it (`victory-hle`'s `xg` serves the same): the description's
/// layout field is `0x100 | swizzle mode`, 1 linear, 0 the library's pick.
pub fn layout(desc: &Desc) -> Option<texture::Texture> {
    let dimension = match desc.dimension {
        TEXTURE_1D => Dimension::Tex1d,
        TEXTURE_2D => Dimension::Tex2d,
        TEXTURE_3D => Dimension::Tex3d,
        _ => return None,
    };
    let swizzle = match desc.layout {
        0 if dimension == Dimension::Tex1d => Swizzle::LINEAR,
        0 if desc.flags & DEPTH != 0 => Swizzle::SW_64KB_Z_X,
        0 if desc.flags & RENDER_TARGET != 0 => Swizzle::SW_64KB_R_X,
        0 => Swizzle::SW_4KB_S,
        1 => Swizzle::LINEAR,
        l if l & !0xff == 0x100 => Swizzle(l & 0xff),
        _ => return None,
    };
    texture::Texture::new(&TextureDesc {
        dimension,
        width: u32::try_from(desc.width).ok()?,
        height: desc.height,
        depth_or_array: u32::from(desc.depth_or_array_size),
        mips: u32::from(desc.mip_levels),
        format: desc.format,
        samples: desc.sample_count.max(1),
        swizzle,
    })
    .ok()
}

/// A texture's layout as a Vulkan source of the title's bytes needs it, in
/// plain data (the vk side converts it; this crate has no `ash`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceLayout {
    pub dimension: Dimension,
    /// Texels.
    pub width: u32,
    pub height: u32,
    /// Depth of a 3-D texture, else 1.
    pub depth: u32,
    /// Resolved mip levels, never 0.
    pub mips: u32,
    /// Array slices (1 for a 3-D texture).
    pub layers: u32,
    pub samples: u32,
    /// The swizzle mode the layout uses (`layout.desc.swizzle.0`): the
    /// description's own, or the library's pick.
    pub swizzle: u32,
    /// Whether the layout can be addressed (not the XOR modes, not MSAA).
    pub addressable: bool,
    /// Data planes (2 for depth with a separate stencil plane).
    pub planes: usize,
    /// Depth slabs of a 3-D texture (each holds the whole mip chain, so a
    /// mip is not one byte range once there are two); 1 otherwise.
    pub slabs: u32,
    /// `(offset, size)` of each subresource of plane 0, in `layer * mips +
    /// mip` order. For a 3-D texture: the first slab's mips.
    pub subresources: Vec<(u64, u64)>,
}

/// The layout of a texture's bytes in title memory, for a Vulkan texture that
/// reads them. `None` when [`layout`] has none (never the packed size
/// [`footprint`] falls back to). It does not say whether a source is usable:
/// see `addressable`, `planes` and `slabs`.
///
/// Subresource `layer * mips + mip` starts at `layer * slice_size +
/// mip.offset` and owns the bytes up to the next larger offset in its slice
/// (or to the slice's end): the mips of the tail all start at the tail's
/// offset and own the tail block.
pub fn source_layout(desc: &Desc) -> Option<SourceLayout> {
    let texture = layout(desc)?;
    let plane = &texture.planes.first()?.layout;
    let d = &plane.desc;
    let three_d = d.dimension == Dimension::Tex3d;
    let (layers, depth) = if three_d { (1, d.depth) } else { (d.depth, 1) };
    // The same rule as `tex.rs`'s test helper `subject`: a mip owns the bytes
    // up to the next larger offset in its slice, or to the slice's end. The
    // tail mips share one offset, so each owns the tail block.
    let owned: Vec<(u64, u64)> = plane
        .mips
        .iter()
        .map(|m| {
            let next = plane
                .mips
                .iter()
                .map(|o| o.offset)
                .filter(|&o| o > m.offset)
                .min()
                .unwrap_or(plane.slice_size);
            if three_d && plane.slices > 1 {
                let end = u64::from(plane.slices - 1) * plane.slice_size + next;
                (m.offset, end - m.offset)
            } else {
                (m.offset, next - m.offset)
            }
        })
        .collect();
    let subresources = (0..u64::from(layers))
        .flat_map(|layer| {
            owned
                .iter()
                .map(move |&(offset, size)| (layer * plane.slice_size + offset, size))
        })
        .collect();
    Some(SourceLayout {
        dimension: d.dimension,
        width: d.width,
        height: d.height,
        depth,
        mips: d.mips,
        layers,
        samples: d.samples,
        swizzle: d.swizzle.0,
        addressable: texture.planes.iter().all(|p| p.layout.addressable()),
        planes: texture.planes.len(),
        slabs: if three_d { plane.slices } else { 1 },
        subresources,
    })
}

/// Mip levels, the full chain for 0.
fn mip_count(desc: &Desc) -> u32 {
    let depth = if desc.dimension == TEXTURE_3D {
        u64::from(desc.depth_or_array_size)
    } else {
        1
    };
    match desc.mip_levels {
        0 => {
            64 - desc
                .width
                .max(u64::from(desc.height))
                .max(depth)
                .max(1)
                .leading_zeros()
        }
        n => u32::from(n),
    }
}

/// Bytes and alignment a resource takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Allocation {
    /// Bytes, rounded up to the alignment.
    pub size: u64,
    /// The alignment: 64 KiB, the layout's own, or 4 MiB for multisampled.
    pub alignment: u64,
}

/// Bytes and alignment a resource takes: buffers their width (64 KiB
/// aligned), textures their console layout (formats it does not know:
/// every mip of every array slice and sample, packed, 64 KiB aligned),
/// rounded up to the alignment. `None` for an unknown or zero-sized one.
pub fn footprint(desc: &Desc) -> Option<Allocation> {
    if desc.dimension != BUFFER
        && let Some(t) = layout(desc)
    {
        // As the console: the layout's own alignment unless more is asked
        // (4 KiB for 4 KiB modes, where PC says 64 KiB).
        // The title keeps these sizes in its texture tables, and its streaming
        // asserts when they disagree with the streamed layout.
        let alignment = desc.alignment.max(t.alignment);
        if !alignment.is_power_of_two() {
            return None;
        }
        return Some(Allocation {
            size: t.size.checked_next_multiple_of(alignment)?,
            alignment,
        });
    }
    let bytes = if desc.dimension == BUFFER {
        desc.width
    } else {
        let (element, block) = element(desc.format)?;
        let (depth, slices) = if desc.dimension == TEXTURE_3D {
            (u64::from(desc.depth_or_array_size), 1)
        } else {
            (1, u64::from(desc.depth_or_array_size))
        };
        let height = u64::from(desc.height);
        let mips = mip_count(desc);
        let mut chain = 0u64;
        for mip in 0..mips.min(64) {
            let w = (desc.width >> mip).max(1).div_ceil(block);
            let h = (height >> mip).max(1).div_ceil(block);
            let d = (depth >> mip).max(1);
            chain = chain.checked_add(w.checked_mul(h)?.checked_mul(d)?.checked_mul(element)?)?;
        }
        chain
            .checked_mul(slices)?
            .checked_mul(u64::from(desc.sample_count.max(1)))?
    };
    if bytes == 0 {
        return None;
    }
    let minimum = if desc.sample_count > 1 { MIB_4 } else { KIB_64 };
    let alignment = desc.alignment.max(minimum);
    if !alignment.is_power_of_two() {
        return None;
    }
    Some(Allocation {
        size: bytes.checked_next_multiple_of(KIB_64)?,
        alignment,
    })
}

/// One subresource's footprint in an upload buffer, at offset 0: the caller
/// places it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Footprint {
    /// The console's format number (0 for a buffer).
    pub format: u32,
    /// Width in texels (bytes for a buffer), rounded up to the block size.
    pub width: u32,
    /// Height in texels, rounded up to the block size.
    pub height: u32,
    /// Depth in texels (1 unless a 3-D texture).
    pub depth: u32,
    /// Bytes per row, pitched to 256.
    pub row_pitch: u32,
}

/// One subresource's size in an upload buffer: footprint (offset 0), rows
/// and bytes per row. Planes of depth-stencil formats are not told apart.
/// `None` past the last subresource or for an unknown format.
pub fn subresource(desc: &Desc, index: u32) -> Option<(Footprint, u32, u64)> {
    if desc.dimension == BUFFER {
        let footprint = Footprint {
            format: 0,
            width: u32::try_from(desc.width).ok()?,
            height: 1,
            depth: 1,
            row_pitch: u32::try_from(desc.width.next_multiple_of(PITCH)).ok()?,
        };
        return (index == 0).then_some((footprint, 1, desc.width));
    }
    let mips = mip_count(desc);
    let slices = if desc.dimension == TEXTURE_3D {
        1
    } else {
        u32::from(desc.depth_or_array_size).max(1)
    };
    let (mip, slice) = (index % mips, index / mips);
    if slice >= slices {
        return None;
    }
    let (element, block) = element(desc.format)?;
    let width = (desc.width >> mip).max(1).next_multiple_of(block);
    let height = (u64::from(desc.height) >> mip)
        .max(1)
        .next_multiple_of(block);
    let depth = if desc.dimension == TEXTURE_3D {
        (u32::from(desc.depth_or_array_size) >> mip).max(1)
    } else {
        1
    };
    let row_size = width / block * element;
    let footprint = Footprint {
        format: desc.format,
        width: u32::try_from(width).ok()?,
        height: u32::try_from(height).ok()?,
        depth,
        row_pitch: u32::try_from(row_size.next_multiple_of(PITCH)).ok()?,
    };
    Some((footprint, u32::try_from(height / block).ok()?, row_size))
}

/// The bytes a placed footprint spans in a buffer: every row pitched but the
/// last. `None` for an unknown format.
pub fn placed_bytes(
    format: u32,
    width: u32,
    height: u32,
    depth: u32,
    row_pitch: u32,
) -> Option<u64> {
    let (element, block) = element(format)?;
    let lines = u64::from(height).div_ceil(block) * u64::from(depth);
    let last = u64::from(width).div_ceil(block) * element;
    Some(u64::from(row_pitch) * lines.saturating_sub(1) + last)
}

/// For a read back through a host buffer: the row pitch the host wants
/// (a multiple of 256 bytes), then the bytes that buffer needs, the bytes of
/// a row, the rows, and the title's own pitch. `None` for an unknown format.
pub fn host_rows(
    format: u32,
    width: u32,
    height: u32,
    depth: u32,
    row_pitch: u32,
) -> Option<(u32, [u64; 4])> {
    let (element, block) = element(format)?;
    let lines = (u64::from(height).div_ceil(block) * u64::from(depth)).max(1);
    let row = u64::from(width).div_ceil(block) * element;
    let pitch = row.max(1).next_multiple_of(PITCH);
    Some((
        u32::try_from(pitch).ok()?,
        [pitch * lines, row, lines, u64::from(row_pitch)],
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The title's description with its defaults: a 2-D texture.
    fn tex(width: u64, height: u32, format: u32, mips: u16) -> Desc {
        Desc {
            dimension: 3,
            alignment: 0,
            width,
            height,
            depth_or_array_size: 1,
            mip_levels: mips,
            format,
            sample_count: 1,
            layout: 0,
            flags: 0,
        }
    }

    fn buffer(width: u64) -> Desc {
        Desc {
            dimension: BUFFER,
            alignment: 0,
            width,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            layout: 1,
            flags: 0,
        }
    }

    /// resource.rs test `sizes_cover_every_mip`: sizes and alignments.
    #[test]
    fn vk_cpu_sizes_cover_every_mip() {
        assert_eq!(footprint(&buffer(256)).map(|a| a.size), Some(64 << 10));
        assert_eq!(footprint(&buffer(0)), None, "zero bytes");
        // 512x512 BC7 with 10 mips: 0x56000 bytes, 4 KiB aligned.
        assert_eq!(
            footprint(&tex(512, 512, 98, 10)),
            Some(Allocation {
                size: 0x56000,
                alignment: 0x1000
            })
        );
        // The standard swizzle: the layout's size, rounded to 4 KiB, and at
        // least every mip of RGBA8 256x256.
        let rgba = tex(256, 256, 28, 0);
        let layout_size = layout(&rgba).unwrap().size;
        assert_eq!(
            footprint(&rgba).map(|a| a.size),
            Some(layout_size.next_multiple_of(4096))
        );
        assert!(layout_size >= 4 * (256 * 256 * 4) / 3, "every mip");
        // BC1 is 8 bytes per 4x4 block: 1024x1024, one mip = 512 KiB.
        assert_eq!(
            footprint(&tex(1024, 1024, 71, 1)).map(|a| a.size),
            Some(512 << 10)
        );
        // A 1-bit format and an unknown one have no size.
        assert_eq!(footprint(&tex(16, 16, 66, 1)), None, "1-bit format");
        assert_eq!(footprint(&tex(16, 16, 999, 1)), None, "unknown format");
    }

    /// resource.rs test `sizes_cover_every_mip`: linear and explicit layouts,
    /// and the refused dimensions and fields.
    #[test]
    fn vk_cpu_layout_modes_and_refusals() {
        let linear = Desc {
            layout: 1,
            ..tex(100, 60, 28, 1)
        };
        assert_eq!(layout(&linear).unwrap().planes[0].layout.desc.swizzle.0, 0);
        // 0x10a: the explicit mode 10 (64 KiB display).
        let display = Desc {
            layout: 0x10a,
            ..tex(100, 60, 28, 1)
        };
        assert_eq!(
            layout(&display).unwrap().planes[0].layout.desc.swizzle.0,
            10
        );
        // A layout field that is neither 0, 1 nor 0x100|mode is refused, and so
        // is a buffer (it has no texture layout).
        assert_eq!(
            layout(&Desc {
                layout: 0x200,
                ..tex(100, 60, 28, 1)
            }),
            None
        );
        assert_eq!(layout(&buffer(256)), None);
    }

    /// resource.rs test `sizes_cover_every_mip`: mip chains.
    #[test]
    fn vk_cpu_mip_count_follows_the_larger_side() {
        // The full chain for 0 mips: 256 wide has nine levels (256 .. 1).
        assert_eq!(mip_count(&tex(256, 1, 28, 0)), 9);
        assert_eq!(mip_count(&tex(256, 256, 28, 3)), 3, "an explicit count");
    }

    /// resource.rs test `upload_footprints_follow_the_pc_rules`: rows pitched
    /// to 256 bytes, block rows, and the subresources a texture has.
    #[test]
    fn vk_cpu_subresources_follow_the_pc_rules() {
        // 100x60 RGBA8, 2 mips: 400-byte rows pitched to 512.
        let t = tex(100, 60, 28, 2);
        let (f0, rows0, row0) = subresource(&t, 0).unwrap();
        assert_eq!((f0.row_pitch, rows0, row0), (512, 60, 400));
        // Mip 1 is 50x30 with 200-byte rows, pitched to 256.
        let (f1, rows1, row1) = subresource(&t, 1).unwrap();
        assert_eq!(
            (f1.width, f1.height, f1.row_pitch, rows1, row1),
            (50, 30, 256, 30, 200)
        );
        assert_eq!(subresource(&t, 2), None, "no third subresource");
        // BC1 64x64: 16 block rows of 128 bytes; no second subresource.
        let bc1 = tex(64, 64, 71, 1);
        assert_eq!(
            subresource(&bc1, 0).map(|(_, r, b)| (r, b)),
            Some((16, 128))
        );
        assert_eq!(subresource(&bc1, 1), None);
    }

    /// resource.rs test `sizes_cover_every_mip` and the subresource rules:
    /// the last mip of a chain, and the index past it.
    #[test]
    fn vk_cpu_last_mip_and_out_of_range_index() {
        // 4x4 RGBA8, 3 mips: the last is 1x1 in a 256-byte pitched row.
        let small = tex(4, 4, 28, 3);
        let (f, rows, row) = subresource(&small, 2).unwrap();
        assert_eq!(
            (f.width, f.height, f.row_pitch, rows, row),
            (1, 1, 256, 1, 4)
        );
        assert_eq!(subresource(&small, 3), None, "past the last mip");
        assert_eq!(subresource(&tex(4, 4, 999, 1), 0), None, "unknown format");
    }

    /// resource.rs `PlacedFootprint::{bytes, host_rows}`: a 100x60 RGBA8
    /// footprint at title pitch 512.
    #[test]
    fn vk_cpu_placed_bytes_and_host_rows() {
        // 59 pitched rows and one packed row.
        assert_eq!(placed_bytes(28, 100, 60, 1, 512), Some(512 * 59 + 400));
        // 400-byte rows pitched to 512; 60 rows; the title's pitch.
        assert_eq!(
            host_rows(28, 100, 60, 1, 512),
            Some((512, [512 * 60, 400, 60, 512]))
        );
        assert_eq!(host_rows(999, 1, 1, 1, 0), None, "unknown format");
    }

    /// A 2-D RGBA8 array in an explicit swizzle mode.
    fn array(width: u64, height: u32, layers: u16, mips: u16, mode: u32) -> Desc {
        Desc {
            depth_or_array_size: layers,
            layout: 0x100 | mode,
            ..tex(width, height, 28, mips)
        }
    }

    /// A 3-D RGBA8 texture in an explicit swizzle mode.
    fn volume(side: u32, depth: u16, mips: u16, mode: u32) -> Desc {
        Desc {
            dimension: TEXTURE_3D,
            depth_or_array_size: depth,
            layout: 0x100 | mode,
            ..tex(u64::from(side), side, 28, mips)
        }
    }

    /// The offsets that repeat in a slice's list: the tail mips.
    fn tail_mips(slice: &[(u64, u64)]) -> usize {
        slice.windows(2).filter(|w| w[0].0 == w[1].0).count()
    }

    #[test]
    fn vk_cpu_source_2d_chain_with_tail() {
        // 256x256 RGBA8, the library's 4 KiB pick, the full chain (9 mips).
        let d = tex(256, 256, 28, 0);
        let s = source_layout(&d).unwrap();
        let l = layout(&d).unwrap();
        let p = &l.planes[0].layout;
        assert_eq!(
            (s.dimension, s.width, s.height, s.depth),
            (Dimension::Tex2d, 256, 256, 1)
        );
        assert_eq!((s.mips, s.layers, s.samples, s.slabs), (9, 1, 1, 1));
        assert_eq!((s.swizzle, s.planes, s.addressable), (5, 1, true));
        assert_eq!(s.subresources.len(), 9);
        // Mip 0 is the largest offset and runs to the end of the slice.
        assert_eq!(
            s.subresources[0],
            (p.mips[0].offset, p.slice_size - p.mips[0].offset)
        );
        // The tail: more than one mip at the tail's offset (0), each owning
        // the whole tail block, which ends where the smallest standard mip
        // begins.
        let tail = &s.subresources[p.first_tail_mip as usize..];
        assert!(tail.len() > 1, "256x256 has a mip tail in 4 KiB blocks");
        assert_eq!(tail_mips(&s.subresources), tail.len() - 1);
        let owned = p.mips[p.first_tail_mip as usize - 1].offset;
        assert!(tail.iter().all(|&(o, n)| (o, n) == (0, owned)));
        assert_eq!(owned, 4096, "one 4 KiB block");
        // Standard mips tile the slice after the tail with no gap.
        let mut end = owned;
        for &(o, n) in s.subresources[..p.first_tail_mip as usize].iter().rev() {
            assert_eq!(o, end);
            end += n;
        }
        assert_eq!(end, p.slice_size);
    }

    #[test]
    fn vk_cpu_source_array_layers_follow_slice_size() {
        let d = array(128, 64, 4, 5, 5);
        let s = source_layout(&d).unwrap();
        let slice = layout(&d).unwrap().planes[0].layout.slice_size;
        assert_eq!((s.layers, s.mips, s.subresources.len()), (4, 5, 20));
        for layer in 1..4usize {
            for mip in 0..5usize {
                let (first, this) = (s.subresources[mip], s.subresources[layer * 5 + mip]);
                assert_eq!(
                    this.0,
                    first.0 + layer as u64 * slice,
                    "layer {layer} mip {mip}"
                );
                assert_eq!(this.1, first.1, "sizes do not depend on the layer");
            }
        }
        // The last layer's mip 0 owns the end of the slice: the texture's end.
        let size = layout(&d).unwrap().size;
        assert_eq!(s.subresources[15].0 + s.subresources[15].1, size);
    }

    #[test]
    fn vk_cpu_source_cube_has_six_layers() {
        // A cube: 6 array slices of a square 2-D texture.
        let d = array(64, 64, 6, 0, 10);
        let s = source_layout(&d).unwrap();
        assert_eq!((s.layers, s.mips, s.depth), (6, 7, 1));
        assert_eq!(s.subresources.len(), 6 * 7);
        assert_eq!(s.swizzle, 10);
        let slice = layout(&d).unwrap().planes[0].layout.slice_size;
        for layer in 0..6usize {
            assert_eq!(s.subresources[layer * 7].0, layer as u64 * slice);
        }
    }

    /// The size of a non-tail mip is `pitch * rows * depth_pitch *
    /// element_bytes`, by the layout's own numbers.
    #[test]
    fn vk_cpu_source_sizes_match_the_mip_geometry() {
        let descs = [
            tex(1024, 512, 28, 0),
            array(300, 200, 3, 0, 9),
            array(256, 256, 2, 0, 10),
            Desc {
                layout: 1,
                ..tex(100, 60, 28, 0)
            },
            tex(512, 512, 98, 0),
            tex(256, 256, 71, 0),
            tex(256, 256, 52, 0),
            array(4096, 4096, 1, 1, 5),
        ];
        let mut standard = 0;
        for d in descs {
            let s = source_layout(&d).unwrap();
            let p = &layout(&d).unwrap().planes[0].layout;
            for layer in 0..s.layers as usize {
                for (mip, m) in p.mips.iter().enumerate() {
                    if m.tail.is_some() {
                        continue;
                    }
                    let (_, size) = s.subresources[layer * s.mips as usize + mip];
                    let bytes = u64::from(m.pitch)
                        * u64::from(m.rows)
                        * u64::from(m.depth_pitch)
                        * u64::from(p.desc.element_bytes);
                    assert_eq!(size, bytes, "{d:?} layer {layer} mip {mip}");
                    standard += 1;
                }
            }
        }
        assert!(standard >= 36, "checked {standard} mips");
    }

    #[test]
    fn vk_cpu_source_depth_is_not_addressable() {
        // The library's own pick for depth is an XOR mode.
        let depth = Desc {
            flags: DEPTH,
            ..tex(256, 256, 40, 1)
        };
        let s = source_layout(&depth).unwrap();
        assert_eq!((s.swizzle, s.addressable, s.planes), (24, false, 1));
        // So is a render target's, and so is anything multisampled.
        let target = Desc {
            flags: RENDER_TARGET,
            ..tex(256, 256, 28, 1)
        };
        let s = source_layout(&target).unwrap();
        assert_eq!((s.swizzle, s.addressable), (27, false));
        let msaa = Desc {
            sample_count: 4,
            layout: 0x109,
            ..tex(256, 256, 28, 1)
        };
        let s = source_layout(&msaa).unwrap();
        assert_eq!((s.samples, s.addressable), (4, false));
        // The plain sampled textures are addressable.
        assert!(source_layout(&tex(256, 256, 28, 0)).unwrap().addressable);
        let linear = Desc {
            layout: 1,
            ..tex(100, 60, 28, 1)
        };
        let s = source_layout(&linear).unwrap();
        assert_eq!((s.swizzle, s.addressable), (0, true));
    }

    #[test]
    fn vk_cpu_source_depth_stencil_has_two_planes() {
        // D24S8: the stencil is a plane of its own, here in an addressable
        // mode so only the plane count tells it apart.
        let d = Desc {
            layout: 0x105,
            ..tex(128, 128, 45, 3)
        };
        let s = source_layout(&d).unwrap();
        assert_eq!((s.planes, s.addressable), (2, true));
        // The subresources are plane 0's: inside its slice.
        let l = layout(&d).unwrap();
        assert_eq!(s.subresources.len(), 3);
        let end = s.subresources.iter().map(|&(o, n)| o + n).max().unwrap();
        assert_eq!(end, l.planes[0].layout.slice_size);
        assert!(end <= l.planes[1].offset);
        // As the library's depth pick: two planes, not addressable.
        let z = Desc {
            flags: DEPTH,
            ..tex(128, 128, 45, 1)
        };
        let s = source_layout(&z).unwrap();
        assert_eq!((s.planes, s.addressable), (2, false));
    }

    #[test]
    fn vk_cpu_source_thick_3d_has_slabs() {
        // 64^3 RGBA8 in 64 KiB blocks: thick blocks of 32x32x16, four slabs.
        let d = volume(64, 64, 1, 9);
        let s = source_layout(&d).unwrap();
        assert_eq!(s.dimension, Dimension::Tex3d);
        assert_eq!((s.width, s.height, s.depth, s.layers), (64, 64, 64, 1));
        assert_eq!(s.slabs, 4);
        assert!(s.slabs > 1);
        assert_eq!(s.subresources.len(), 1, "the first slab's mip");
        // One slab: a texture no deeper than its block.
        let one = source_layout(&volume(32, 16, 1, 9)).unwrap();
        assert_eq!(one.slabs, 1);
        let full = source_layout(&volume(32, 16, 0, 9)).unwrap();
        assert_eq!((full.slabs, full.mips), (1, 6));
        assert_eq!(full.subresources.len(), 6);
        // Not 3-D: one.
        assert_eq!(source_layout(&tex(64, 64, 28, 1)).unwrap().slabs, 1);
    }

    #[test]
    fn vk_cpu_source_no_layout_is_none() {
        // 1-bit and unknown formats, a refused layout field, a buffer, a
        // width past u32, zero array size, a mode the dimension cannot use.
        assert_eq!(source_layout(&tex(16, 16, 66, 1)), None);
        assert_eq!(source_layout(&tex(16, 16, 999, 1)), None);
        assert_eq!(
            source_layout(&Desc {
                layout: 0x200,
                ..tex(16, 16, 28, 1)
            }),
            None
        );
        assert_eq!(source_layout(&buffer(256)), None);
        assert_eq!(source_layout(&tex(1 << 33, 16, 28, 1)), None);
        assert_eq!(
            source_layout(&Desc {
                depth_or_array_size: 0,
                ..tex(16, 16, 28, 1)
            }),
            None
        );
        assert_eq!(
            source_layout(&volume(16, 16, 1, 2)),
            None,
            "256 B mode in 3-D"
        );
        // And never `footprint`'s packed size in its place.
        let packed = tex(16, 16, 5, 1);
        assert!(footprint(&packed).is_some());
        assert_eq!(source_layout(&packed), None);
    }

    #[test]
    fn vk_cpu_source_mips_zero_resolves() {
        for (d, mips) in [
            (tex(256, 256, 28, 0), 9),
            (tex(256, 1, 28, 0), 9),
            (tex(1, 1, 28, 0), 1),
            (tex(1000, 30, 28, 0), 10),
            (array(64, 64, 6, 0, 10), 7),
            (volume(4, 64, 0, 9), 7),
            (tex(256, 256, 28, 3), 3),
        ] {
            let s = source_layout(&d).unwrap();
            assert_eq!(s.mips, mips, "{d:?}");
            assert_eq!(s.subresources.len(), (mips * s.layers) as usize);
        }
    }

    /// The pairs as `victory-vk`'s `tex.rs` test helper `subject` makes them,
    /// from the layout alone. This mirrors `subject` line for line (victory-
    /// decode cannot depend on victory-vk): offset = layer * slice_size +
    /// mip.offset; size = the distance to the next larger offset in the
    /// slice, or to the slice's end.
    fn subject_pairs(layout: &texture::Layout, layers: u32) -> Vec<(u64, u64)> {
        let mut subs = Vec::new();
        for layer in 0..layers {
            for m in &layout.mips {
                let next = layout
                    .mips
                    .iter()
                    .map(|o| o.offset)
                    .filter(|&o| o > m.offset)
                    .min()
                    .unwrap_or(layout.slice_size);
                subs.push((
                    u64::from(layer) * layout.slice_size + m.offset,
                    next - m.offset,
                ));
            }
        }
        subs
    }

    /// Cross-crate check: `source_layout` equals what `tex.rs`'s `subject`
    /// builds, for layouts made the way `subject` makes them (the formats
    /// crate directly, RGBA8, an explicit mode), and for tails, arrays, cubes
    /// and linear.
    #[test]
    fn vk_cpu_source_equals_tex_rs_subject() {
        let cases = [
            (Swizzle::SW_4KB_S, 300, 200, 9, 1),
            (Swizzle::SW_64KB_S, 1024, 512, 11, 1),
            (Swizzle::SW_64KB_D, 128, 128, 8, 6),
            (Swizzle::LINEAR, 100, 60, 7, 2),
        ];
        for (sw, width, height, mips, layers) in cases {
            let by_hand = texture::Layout::new(&texture::Desc {
                dimension: Dimension::Tex2d,
                width,
                height,
                depth: layers,
                mips,
                element_bytes: 4,
                block: 1,
                samples: 1,
                swizzle: sw,
            })
            .unwrap();
            let d = array(u64::from(width), height, layers as u16, mips as u16, sw.0);
            let s = source_layout(&d).unwrap();
            assert_eq!(
                s.subresources,
                subject_pairs(&by_hand, layers),
                "swizzle {} {width}x{height} mips {mips} layers {layers}",
                sw.0
            );
            assert_eq!(s.mips, mips);
            assert_eq!(s.swizzle, sw.0);
            assert_eq!(s.addressable, by_hand.addressable());
        }
    }
}
