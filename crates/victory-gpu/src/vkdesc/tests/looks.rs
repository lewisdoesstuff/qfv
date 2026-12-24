//! The view records as shader and unordered views of an image.

use super::*;

// ---- pure helpers (CPU) ----

// vk-lead 12-02 (WP-20b follow-up): a view at a shrunk image (levels from `first` on): mips
// shift down; a view of finer levels starts at the finest held; only-missing levels see the
// finest held alone; an unordered view of a missing level is refused; unshrunk is unchanged.
#[test]
fn vk_cpu_views_of_a_shrunk_texture_start_at_its_first_held_level() {
    let l = |base_mip, mips, storage| Look {
        view_type: vk::ImageViewType::TYPE_2D,
        format: vk::Format::R8G8B8A8_UNORM,
        components: [vk::ComponentSwizzle::IDENTITY; 4],
        base_mip,
        mips,
        base_layer: 0,
        layers: 1,
        aspect: vk::ImageAspectFlags::COLOR,
        storage,
    };
    let at = |base, mips, storage, first| {
        resident(l(base, mips, storage), first).map(|r| (r.base_mip, r.mips))
    };
    // A 10-mip texture.
    assert_eq!(at(0, 10, false, 0), Ok((0, 10)), "not shrunk");
    assert_eq!(at(3, 7, false, 2), Ok((1, 7)), "shifted");
    assert_eq!(at(0, 10, false, 2), Ok((0, 8)), "from the finest held");
    assert_eq!(at(1, 2, false, 4), Ok((0, 1)), "only missing levels");
    assert_eq!(at(4, 1, true, 4), Ok((0, 1)), "unordered at a held level");
    assert!(at(1, 1, true, 4).is_err(), "unordered at a missing level");
}

/// A 2-D resource description of the title's: `format`, `mips` and
/// `flags`.
fn plain_desc(format: u32, mips: u16, flags: u32) -> victory_decode::texture::Desc {
    victory_decode::texture::Desc {
        dimension: 3,
        alignment: 0,
        width: 64,
        height: 64,
        depth_or_array_size: 1,
        mip_levels: mips,
        format,
        sample_count: 1,
        layout: 0,
        flags,
    }
}

// P3b, vk-lead 12-02: a view names its format the way `vk_tex` made the
// image with it (`pc_format`, then `fmt::from_dxgi`), never another way:
// the console's 118-120 are 45-47 in both, and no format is the image's.
#[test]
fn vk_cpu_a_typeless_depth_buffer_is_a_depth_image_read_through_its_depth_plane() {
    // r1w (runs 1148/1149): an R32_TYPELESS / R16_TYPELESS resource with the
    // depth-stencil flag was made as a colour image (R32_SFLOAT / R16_UNORM),
    // so its D32/D16 view and clears named a colour image and the card wrote
    // at address 0. It is a depth image now, and its R32_FLOAT / R16_UNORM
    // shader views read the depth plane.
    for (typeless, depth, read) in [(39u32, 40u32, 41u32), (53, 55, 56)] {
        let (td, _) = crate::vk_tex::texture_desc(&plain_desc(typeless, 1, 2), 0x1000)
            .expect("a depth buffer's description");
        assert_eq!(td.dxgi, depth, "format {typeless}");
        assert!(
            td.usage
                .contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
        );
        let image = fmt::from_dxgi(td.dxgi).unwrap();
        assert!(image.aspect.contains(vk::ImageAspectFlags::DEPTH));
        assert_eq!(
            view_format(td.dxgi, read, false),
            Ok((image.vk, vk::ImageAspectFlags::DEPTH)),
            "format {typeless} read as {read}"
        );
        // Without the flag it stays the colour member of its family.
        let (colour, _) = crate::vk_tex::texture_desc(&plain_desc(typeless, 1, 0), 0x1000).unwrap();
        assert_eq!(colour.dxgi, typeless);
    }
}

#[test]
fn vk_cpu_view_formats_are_the_ones_the_image_was_made_with() {
    for format in [28u32, 29, 40, 45, 53, 67, 86, 98, 115, 118, 119, 120] {
        let Ok((td, _)) = crate::vk_tex::texture_desc(&plain_desc(format, 1, 0), 0x1000) else {
            continue;
        };
        assert_eq!(td.dxgi, view_dxgi(td.dxgi, format), "format {format}");
        assert_eq!(td.dxgi, victory_decode::format::pc_format(format));
        assert_eq!(view_dxgi(td.dxgi, 0), td.dxgi, "no format: the image's own");
        // The image's Vulkan format is the one a view of it names.
        let image = fmt::from_dxgi(td.dxgi).expect("a mapped format").vk;
        let (view, _) = view_format(td.dxgi, format, false).expect("the format's own view");
        assert_eq!(view, image, "format {format}");
    }
    // The console's depth formats stand in as they do for the image.
    assert_eq!([118, 119, 120].map(|f| view_dxgi(45, f)), [45, 46, 47]);
}

/// A colour image of `dxgi`: 2-D, `size` square, `mips` mips, `layers` layers.
fn image_2d(dxgi: u32, size: u32, mips: u32, layers: u32) -> tex::TextureDesc {
    tex::TextureDesc {
        dxgi,
        image_type: vk::ImageType::TYPE_2D,
        extent: vk::Extent3D {
            width: size,
            height: size,
            depth: 1,
        },
        mips,
        layers,
        samples: vk::SampleCountFlags::TYPE_1,
        usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE,
        source: None,
    }
}

/// A shader view's ten words: format, dimension, component mapping, a
/// pad, then the dimension's fields.
pub(super) fn srv_look(format: u32, dimension: u32, mapping: u32, fields: [u32; 6]) -> [u32; 10] {
    let mut w = [0u32; 10];
    w[..4].copy_from_slice(&[format, dimension, mapping, 0]);
    w[4..].copy_from_slice(&fields);
    w
}

/// An unordered view's: format, dimension, then the fields.
pub(super) fn uav_look(format: u32, dimension: u32, fields: [u32; 8]) -> [u32; 10] {
    let mut w = [0u32; 10];
    w[..2].copy_from_slice(&[format, dimension]);
    w[2..].copy_from_slice(&fields);
    w
}

// P3b, vk-lead 12-02: a shader view's record becomes a Vulkan view of the
// image: its type, its mips and layers (-1 for the rest, counts past the
// end cut, 0 and starts past the end refused), its format within the
// image's family and its component mapping.
#[test]
fn vk_cpu_texture_looks_decode_the_view_records() {
    use vk::ImageViewType as V;
    const DEFAULT: u32 = 0x1688;
    let rgba = image_2d(28, 256, 9, 1);
    let l = look(
        Some(&srv_look(28, 4, DEFAULT, [0, ALL, 0, 0, 0, 0])),
        false,
        &rgba,
    )
    .unwrap();
    assert_eq!(
        l,
        Look {
            view_type: V::TYPE_2D,
            format: vk::Format::R8G8B8A8_UNORM,
            components: [vk::ComponentSwizzle::IDENTITY; 4],
            base_mip: 0,
            mips: 9,
            base_layer: 0,
            layers: 1,
            aspect: vk::ImageAspectFlags::COLOR,
            storage: false
        }
    );
    // The view cache's key is the look, over an image.
    let key = l.view_desc(vk::Image::from_raw(7));
    assert_eq!(
        (key.image.as_raw(), key.mips, key.twin, key.ring),
        (7, 9, false, None)
    );
    // Mips: from 2, three of them; past the end cut; none, or none left, refused.
    let mips = |first: u32, count: u32| {
        look(
            Some(&srv_look(28, 4, DEFAULT, [first, count, 0, 0, 0, 0])),
            false,
            &rgba,
        )
        .map(|l| (l.base_mip, l.mips))
    };
    assert_eq!(mips(2, 3), Ok((2, 3)));
    assert_eq!(mips(7, 5), Ok((7, 2)));
    assert!(mips(9, 1).is_err() && mips(0, 0).is_err());
    // A format of the family: sRGB reads the same image; another family does not.
    let srgb = look(
        Some(&srv_look(29, 4, DEFAULT, [0, 1, 0, 0, 0, 0])),
        false,
        &rgba,
    );
    assert_eq!(srgb.unwrap().format, vk::Format::R8G8B8A8_SRGB);
    assert!(
        look(
            Some(&srv_look(91, 4, DEFAULT, [0, 1, 0, 0, 0, 0])),
            false,
            &rgba
        )
        .is_err()
    );
    assert!(
        look(
            Some(&srv_look(56, 4, DEFAULT, [0, 1, 0, 0, 0, 0])),
            false,
            &rgba
        )
        .is_err()
    );
    // Components: the default and none are the identity; a swizzle and
    // the constants are carried.
    let comps = |m: u32| {
        look(Some(&srv_look(28, 4, m, [0, 1, 0, 0, 0, 0])), false, &rgba)
            .unwrap()
            .components
    };
    use vk::ComponentSwizzle as C;
    assert_eq!(comps(0), [C::IDENTITY; 4]);
    assert_eq!(comps(DEFAULT), [C::IDENTITY; 4]);
    assert_eq!(
        comps(0x1000 | 3 | 2 << 3 | 1 << 6 | 3 << 9),
        [C::A, C::B, C::G, C::IDENTITY]
    );
    assert_eq!(
        comps(0x1000 | 1 << 3 | 2 << 6 | 5 << 9),
        [C::IDENTITY, C::IDENTITY, C::IDENTITY, C::ONE]
    );
    // (Component 1 reads source 0, 2 is zero, 3 reads source 0.)
    assert_eq!(comps(0x1000 | 4 << 6), [C::IDENTITY, C::R, C::ZERO, C::R]);
    // Arrays: the faces, -1 for the rest, a start past the end, none.
    let array = image_2d(28, 256, 3, 7);
    let layers = |first: u32, count: u32| {
        look(
            Some(&srv_look(28, 5, DEFAULT, [0, ALL, first, count, 0, 0])),
            false,
            &array,
        )
        .map(|l| (l.view_type, l.base_layer, l.layers))
    };
    assert_eq!(layers(1, 3), Ok((V::TYPE_2D_ARRAY, 1, 3)));
    assert_eq!(layers(2, ALL), Ok((V::TYPE_2D_ARRAY, 2, 5)));
    assert_eq!(layers(5, 9), Ok((V::TYPE_2D_ARRAY, 5, 2)));
    assert!(layers(7, 1).is_err() && layers(0, 0).is_err());
    // A plain 2-D view of an array shows its first layer.
    let one = look(
        Some(&srv_look(28, 4, DEFAULT, [0, ALL, 0, 0, 0, 0])),
        false,
        &array,
    );
    assert_eq!(one.map(|l| (l.view_type, l.layers)), Ok((V::TYPE_2D, 1)));
    // Cubes: six faces of a square image, a cube array in whole cubes.
    let cube = |dimension: u32, fields: [u32; 6], image: &tex::TextureDesc| {
        look(
            Some(&srv_look(28, dimension, DEFAULT, fields)),
            false,
            image,
        )
        .map(|l| (l.view_type, l.base_layer, l.layers))
    };
    assert_eq!(cube(9, [0, ALL, 0, 0, 0, 0], &array), Ok((V::CUBE, 0, 6)));
    assert!(cube(9, [0, ALL, 0, 0, 0, 0], &image_2d(28, 256, 3, 5)).is_err());
    let wide = tex::TextureDesc {
        extent: vk::Extent3D {
            width: 512,
            height: 256,
            depth: 1,
        },
        ..image_2d(28, 256, 3, 12)
    };
    assert!(cube(9, [0, ALL, 0, 0, 0, 0], &wide).is_err(), "not square");
    assert_eq!(
        cube(10, [0, ALL, 0, 1, 0, 0], &image_2d(28, 64, 2, 12)),
        Ok((V::CUBE_ARRAY, 0, 6))
    );
    assert_eq!(
        cube(10, [0, ALL, 0, ALL, 0, 0], &image_2d(28, 64, 2, 14)),
        Ok((V::CUBE_ARRAY, 0, 12))
    );
    // 1-D and 3-D images, and a dimension that is not the image's.
    let line = tex::TextureDesc {
        image_type: vk::ImageType::TYPE_1D,
        extent: vk::Extent3D {
            width: 64,
            height: 1,
            depth: 1,
        },
        layers: 4,
        ..image_2d(28, 64, 7, 4)
    };
    assert_eq!(
        look(
            Some(&srv_look(28, 3, DEFAULT, [0, ALL, 1, 2, 0, 0])),
            false,
            &line
        )
        .map(|l| (l.view_type, l.base_layer, l.layers)),
        Ok((V::TYPE_1D_ARRAY, 1, 2))
    );
    assert!(
        look(
            Some(&srv_look(28, 4, DEFAULT, [0, 1, 0, 0, 0, 0])),
            false,
            &line
        )
        .is_err()
    );
    let volume = tex::TextureDesc {
        image_type: vk::ImageType::TYPE_3D,
        extent: vk::Extent3D {
            width: 32,
            height: 32,
            depth: 32,
        },
        layers: 1,
        ..image_2d(28, 32, 6, 1)
    };
    assert_eq!(
        look(
            Some(&srv_look(28, 8, DEFAULT, [1, ALL, 0, 0, 0, 0])),
            false,
            &volume
        )
        .map(|l| (l.view_type, l.base_mip, l.mips, l.layers)),
        Ok((V::TYPE_3D, 1, 5, 1))
    );
    assert!(
        look(
            Some(&srv_look(28, 4, DEFAULT, [0, 1, 0, 0, 0, 0])),
            false,
            &volume
        )
        .is_err()
    );
    // Multisampled: the multisample dimensions only, and the other way round.
    let ms = tex::TextureDesc {
        samples: vk::SampleCountFlags::TYPE_4,
        ..image_2d(28, 64, 1, 1)
    };
    assert_eq!(
        look(Some(&srv_look(28, 6, DEFAULT, [0; 6])), false, &ms).map(|l| l.view_type),
        Ok(V::TYPE_2D)
    );
    assert!(
        look(
            Some(&srv_look(28, 4, DEFAULT, [0, 1, 0, 0, 0, 0])),
            false,
            &ms
        )
        .is_err()
    );
    assert!(look(Some(&srv_look(28, 6, DEFAULT, [0; 6])), false, &rgba).is_err());
    assert!(look(Some(&uav_look(28, 4, [0; 8])), true, &ms).is_err());
    // No description: the resource's own, every mip and layer.
    assert_eq!(
        look(None, false, &array).map(|l| (l.view_type, l.mips, l.layers)),
        Ok((V::TYPE_2D_ARRAY, 3, 7))
    );
    assert_eq!(
        look(None, false, &rgba).map(|l| (l.view_type, l.mips, l.layers)),
        Ok((V::TYPE_2D, 9, 1))
    );
    // A buffer view (dimension 1) or an acceleration structure is no texture view.
    assert!(look(Some(&srv_look(28, 1, DEFAULT, [0; 6])), false, &rgba).is_err());
    assert!(look(Some(&srv_look(28, 11, DEFAULT, [0; 6])), false, &rgba).is_err());
}

// P3b, vk-lead 12-02: an unordered view is one mip of a texture that
// allows it (a storage format of one sample, whole 3-D slices), with
// the identity mapping; a texture's flags decide which views exist.
#[test]
fn vk_cpu_unordered_texture_looks_are_one_mip_of_a_storage_texture() {
    use vk::ImageViewType as V;
    let rgba = image_2d(28, 256, 9, 1);
    let l = look(
        Some(&uav_look(28, 4, [3, 0, 0, 0, 0, 0, 0, 0])),
        true,
        &rgba,
    )
    .unwrap();
    assert_eq!(
        (l.view_type, l.base_mip, l.mips, l.layers, l.storage),
        (V::TYPE_2D, 3, 1, 1, true)
    );
    assert_eq!(l.components, [vk::ComponentSwizzle::IDENTITY; 4]);
    let array = image_2d(28, 64, 4, 6);
    assert_eq!(
        look(
            Some(&uav_look(28, 5, [1, 2, 3, 0, 0, 0, 0, 0])),
            true,
            &array
        )
        .map(|l| (l.view_type, l.base_mip, l.mips, l.base_layer, l.layers)),
        Ok((V::TYPE_2D_ARRAY, 1, 1, 2, 3))
    );
    // No description: mip 0, every layer.
    assert_eq!(
        look(None, true, &array).map(|l| (l.view_type, l.mips, l.layers)),
        Ok((V::TYPE_2D_ARRAY, 1, 6))
    );
    // The flags: no storage, no unordered view; no sampling, no shader view.
    let sampled_only = tex::TextureDesc {
        usage: vk::ImageUsageFlags::SAMPLED,
        ..rgba.clone()
    };
    assert!(look(Some(&uav_look(28, 4, [0; 8])), true, &sampled_only).is_err());
    assert!(
        look(
            Some(&srv_look(28, 4, 0x1688, [0, 1, 0, 0, 0, 0])),
            false,
            &sampled_only
        )
        .is_ok()
    );
    let storage_only = tex::TextureDesc {
        usage: vk::ImageUsageFlags::STORAGE,
        ..rgba.clone()
    };
    assert!(
        look(
            Some(&srv_look(28, 4, 0x1688, [0, 1, 0, 0, 0, 0])),
            false,
            &storage_only
        )
        .is_err()
    );
    // A 3-D texture: the whole slices only.
    let volume = tex::TextureDesc {
        image_type: vk::ImageType::TYPE_3D,
        extent: vk::Extent3D {
            width: 16,
            height: 16,
            depth: 16,
        },
        layers: 1,
        ..image_2d(28, 16, 5, 1)
    };
    let slices = |mip: u32, first: u32, size: u32| {
        look(
            Some(&uav_look(28, 8, [mip, first, size, 0, 0, 0, 0, 0])),
            true,
            &volume,
        )
        .map(|l| (l.view_type, l.base_mip, l.mips))
    };
    assert_eq!(slices(1, 0, ALL), Ok((V::TYPE_3D, 1, 1)));
    assert_eq!(
        slices(1, 0, 8),
        Ok((V::TYPE_3D, 1, 1)),
        "mip 1 has 8 slices"
    );
    assert!(slices(1, 1, ALL).is_err() && slices(0, 0, 4).is_err());
    // A multisampled dimension, a buffer: not views of ours.
    assert!(look(Some(&uav_look(28, 6, [0; 8])), true, &rgba).is_err());
    assert!(look(Some(&uav_look(28, 1, [0; 8])), true, &rgba).is_err());
}

// P3b, vk-lead 12-02: a depth-stencil image is read as the plane the
// view's format names (R24_X8 and R32_X8X24 the depth, X24_G8 and X32_G8
// the stencil; the console's 119 and 120 after `pc_format`), in the
// image's own Vulkan format; no unordered view, no colour format.
#[test]
fn vk_cpu_depth_stencil_looks_name_their_plane() {
    use vk::ImageAspectFlags as A;
    let depth = |dxgi: u32| tex::TextureDesc {
        usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        ..image_2d(dxgi, 128, 1, 1)
    };
    let plane = |image: u32, view: u32| {
        look(
            Some(&srv_look(view, 4, 0x1688, [0, 1, 0, 0, 0, 0])),
            false,
            &depth(image),
        )
        .map(|l| (l.format, l.aspect))
    };
    let d24s8 = vk::Format::D24_UNORM_S8_UINT;
    assert_eq!(plane(45, 46), Ok((d24s8, A::DEPTH)));
    assert_eq!(plane(45, 47), Ok((d24s8, A::STENCIL)));
    // The console's 16-bit depth with stencil is the 24-bit image.
    assert_eq!(plane(45, 119), Ok((d24s8, A::DEPTH)));
    assert_eq!(plane(45, 120), Ok((d24s8, A::STENCIL)));
    assert_eq!(plane(44, 46), Ok((d24s8, A::DEPTH)));
    let d32s8 = vk::Format::D32_SFLOAT_S8_UINT;
    assert_eq!(plane(20, 21), Ok((d32s8, A::DEPTH)));
    assert_eq!(plane(20, 22), Ok((d32s8, A::STENCIL)));
    assert_eq!(plane(40, 41), Ok((vk::Format::D32_SFLOAT, A::DEPTH)));
    assert_eq!(plane(40, 40), Ok((vk::Format::D32_SFLOAT, A::DEPTH)));
    assert_eq!(plane(55, 56), Ok((vk::Format::D16_UNORM, A::DEPTH)));
    // No format: the image's own, as depth.
    let own = look(None, false, &depth(45)).unwrap();
    assert_eq!((own.format, own.aspect), (d24s8, A::DEPTH));
    // A colour format of a depth image, a depth format of a colour one, a
    // storage view of depth: refused.
    assert!(plane(45, 28).is_err() && plane(40, 46).is_err());
    let colour = image_2d(28, 128, 1, 1);
    assert!(
        look(
            Some(&srv_look(46, 4, 0x1688, [0, 1, 0, 0, 0, 0])),
            false,
            &colour
        )
        .is_err()
    );
    let storage_depth = tex::TextureDesc {
        usage: vk::ImageUsageFlags::STORAGE,
        ..depth(45)
    };
    assert!(look(Some(&uav_look(46, 4, [0; 8])), true, &storage_depth).is_err());
    // The R32 typeless family casts (run 1019): R9G9B9E5 and R32_UINT read an R32 image.
    let r32 = image_2d(39, 16, 1, 1);
    let cast = |view: u32| {
        look(
            Some(&srv_look(view, 4, 0x1688, [0, 1, 0, 0, 0, 0])),
            false,
            &r32,
        )
        .map(|l| l.format)
    };
    assert_eq!(cast(67), Ok(vk::Format::E5B9G9R9_UFLOAT_PACK32));
    assert_eq!(cast(42), Ok(vk::Format::R32_UINT));
    assert!(cast(28).is_err());
}
