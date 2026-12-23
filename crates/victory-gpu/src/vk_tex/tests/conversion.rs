//! The title's descriptions as victory-vk's.

use super::*;

// ---- conversion (D3) ----

#[test]
fn conversion_2d_chain_takes_the_layouts_mips_and_source() {
    // 256x256 RGBA8, the library's 4 KiB pick, mips 0: the full chain.
    let d = plain(256, 256, RGBA8, 0);
    let (td, why) = texture_desc(&d, A).unwrap();
    let s = source_layout(&d).unwrap();
    assert_eq!(why, None);
    assert_eq!(td.dxgi, RGBA8);
    assert_eq!(td.image_type, vk::ImageType::TYPE_2D);
    assert_eq!(
        td.extent,
        vk::Extent3D {
            width: 256,
            height: 256,
            depth: 1
        }
    );
    assert_eq!((td.mips, td.layers), (9, 1), "mips 0 resolves to the chain");
    assert_eq!(td.samples, vk::SampleCountFlags::TYPE_1);
    let src = td.source.expect("a plain sampled texture has a source");
    assert_eq!((src.address, src.tiling), (A, s.swizzle));
    assert_eq!(src.subresources, s.subresources);
    assert_eq!(src.subresources.len(), 9);
    // An explicit count is kept, with that many subresources.
    let (td, _) = texture_desc(&plain(256, 256, RGBA8, 3), A).unwrap();
    assert_eq!(td.mips, 3);
    assert_eq!(td.source.unwrap().subresources.len(), 3);
    // 1-D: height 1 whatever the layout says.
    let one_d = Desc {
        dimension: 2,
        ..plain(128, 1, RGBA8, 1)
    };
    let (td, _) = texture_desc(&one_d, A).unwrap();
    assert_eq!(td.image_type, vk::ImageType::TYPE_1D);
    assert_eq!(
        (td.extent.width, td.extent.height, td.extent.depth),
        (128, 1, 1)
    );
}

#[test]
fn conversion_array_has_layers_times_mips_subresources() {
    let d = array(128, 4, 3, 5);
    let (td, why) = texture_desc(&d, A).unwrap();
    assert_eq!(why, None);
    assert_eq!((td.layers, td.mips, td.extent.depth), (4, 3, 1));
    let src = td.source.unwrap();
    // `layer * mips + mip`, as source_layout lays them out.
    assert_eq!(src.subresources, source_layout(&d).unwrap().subresources);
    assert_eq!(src.subresources.len(), 12);
}

#[test]
fn conversion_cube_is_six_square_layers_of_a_2d_image() {
    let d = array(128, 6, 8, 5);
    let (td, why) = texture_desc(&d, A).unwrap();
    assert_eq!(why, None);
    // What `tex::create` turns into a cube-compatible image.
    assert_eq!(td.image_type, vk::ImageType::TYPE_2D);
    assert_eq!(td.samples, vk::SampleCountFlags::TYPE_1);
    assert_eq!(td.layers, 6);
    assert_eq!(td.extent.width, td.extent.height);
    assert_eq!(td.source.unwrap().subresources.len(), 48);
    // Two cubes: twelve layers.
    let (td, _) = texture_desc(&array(128, 12, 2, 5), A).unwrap();
    assert_eq!(td.layers, 12);
}

#[test]
fn conversion_depth_render_target_and_msaa_have_no_source_not_addressable() {
    // The library's own pick for depth is an XOR mode; so is a render
    // target's, and so is anything multisampled.
    let depth = Desc {
        flags: DEPTH,
        ..plain(256, 256, 40, 1)
    };
    let (td, why) = texture_desc(&depth, A).unwrap();
    assert_eq!(why, Some(NoSource::NotAddressable));
    assert!(td.source.is_none());
    assert!(
        td.usage
            .contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
    );
    let target = Desc {
        flags: RENDER_TARGET,
        ..plain(256, 256, RGBA8, 1)
    };
    let (td, why) = texture_desc(&target, A).unwrap();
    assert_eq!(why, Some(NoSource::NotAddressable));
    assert!(td.source.is_none());
    let msaa = Desc {
        sample_count: 4,
        layout: 0x109,
        ..plain(256, 256, RGBA8, 1)
    };
    let (td, why) = texture_desc(&msaa, A).unwrap();
    assert_eq!(why, Some(NoSource::NotAddressable));
    assert_eq!(td.samples, vk::SampleCountFlags::TYPE_4);
    // A texture still comes out: size, mips and layers are the layout's.
    assert_eq!((td.mips, td.layers), (1, 1));
}

#[test]
fn conversion_depth_stencil_has_no_source_planes() {
    // D24S8 in an addressable mode: only the plane count tells it apart.
    let d = Desc {
        layout: 0x105,
        ..plain(128, 128, 45, 3)
    };
    let (td, why) = texture_desc(&d, A).unwrap();
    assert_eq!(why, Some(NoSource::Planes));
    assert!(td.source.is_none());
    assert_eq!(td.mips, 3);
    // As the library's depth pick it is not addressable either: the first
    // reason that holds (addressable, planes, slabs) is the one counted.
    let z = Desc {
        flags: DEPTH,
        ..plain(128, 128, 45, 1)
    };
    let (_, why) = texture_desc(&z, A).unwrap();
    assert_eq!(why, Some(NoSource::NotAddressable));
}

#[test]
fn conversion_3d_thick_and_single_slab_both_have_sources() {
    // 64^3 RGBA8 in 64 KiB blocks: four slabs; subresource 0 spans all four slabs.
    let (td, why) = texture_desc(&volume(64, 64, 1, 9), A).unwrap();
    assert_eq!(why, None);
    let src = td
        .source
        .expect("multi-slab 3-D texture must have a source");
    assert_eq!(src.subresources.len(), 1);
    assert_eq!(src.subresources[0].0, 0);
    assert!(src.subresources[0].1 >= 64 * 64 * 64 * 4);
    assert_eq!(td.image_type, vk::ImageType::TYPE_3D);
    assert_eq!(td.layers, 1, "a 3-D image has no layers");
    assert_eq!(
        td.extent,
        vk::Extent3D {
            width: 64,
            height: 64,
            depth: 64
        }
    );
    // No deeper than its block: one slab, and it has a source.
    let (td, why) = texture_desc(&volume(32, 16, 0, 9), A).unwrap();
    assert_eq!(why, None);
    assert_eq!((td.mips, td.extent.depth), (6, 16));
    assert_eq!(td.source.unwrap().subresources.len(), 6);
}

#[test]
fn conversion_buffer_and_no_layout_are_the_other_reasons() {
    assert_eq!(texture_desc(&buffer(4096), A), Err(NoSource::Buffer));
    // No layout (format 66 has none) but explicit mips and extents: an image
    // can still be asked for, with no source.
    let (td, why) = texture_desc(&plain(16, 16, 66, 1), A).unwrap();
    assert_eq!(why, Some(NoSource::NoLayout));
    assert!(td.source.is_none());
    assert_eq!((td.dxgi, td.mips, td.layers), (66, 1, 1));
    assert_eq!((td.extent.width, td.extent.height), (16, 16));
    // Nothing to make an image from: mips 0 without a layout, extents that do
    // not fit, no layers.
    assert_eq!(
        texture_desc(&plain(16, 16, 66, 0), A),
        Err(NoSource::NoLayout)
    );
    assert_eq!(
        texture_desc(&plain(1 << 33, 16, RGBA8, 1), A),
        Err(NoSource::NoLayout)
    );
    let none = Desc {
        depth_or_array_size: 0,
        ..plain(16, 16, RGBA8, 1)
    };
    assert_eq!(texture_desc(&none, A), Err(NoSource::NoLayout));
    // And never the packed footprint in its place: a format with a footprint
    // but no layout gets no source.
    assert!(victory_decode::texture::footprint(&plain(16, 16, 5, 1)).is_some());
    let (td, why) = texture_desc(&plain(16, 16, 5, 1), A).unwrap();
    assert_eq!((td.source.is_none(), why), (true, Some(NoSource::NoLayout)));
}

#[test]
fn usage_bits_come_from_the_resource_flags() {
    use vk::ImageUsageFlags as U;
    let table = [
        (0, U::SAMPLED),
        (1, U::SAMPLED | U::COLOR_ATTACHMENT),
        (2, U::SAMPLED | U::DEPTH_STENCIL_ATTACHMENT),
        (4, U::SAMPLED | U::STORAGE),
        (1 | 4, U::SAMPLED | U::COLOR_ATTACHMENT | U::STORAGE),
        // Depth/stencil attachment + unordered access: no STORAGE (WP-M18b).
        (2 | 4, U::SAMPLED | U::DEPTH_STENCIL_ATTACHMENT),
        // Bit 3: deny shader resource.
        (8, U::empty()),
        (1 | 8, U::COLOR_ATTACHMENT),
        (2 | 8, U::DEPTH_STENCIL_ATTACHMENT),
        (4 | 8, U::STORAGE),
        // The flags that run 2 logged: depth + unordered access, with the
        // console's own bits above bit 3.
        (2_150_629_382, U::SAMPLED | U::DEPTH_STENCIL_ATTACHMENT),
        (25_165_830, U::SAMPLED | U::DEPTH_STENCIL_ATTACHMENT),
        (0x8000_0000, U::SAMPLED),
    ];
    // (A colour format; a depth/stencil format also drops STORAGE: below.)
    for (flags, want) in table {
        assert_eq!(usage_of(flags, RGBA8), want, "flags {flags:#x}");
    }
    assert_eq!(usage_of(4, 45), U::SAMPLED, "D24S8 with only the UAV flag");
    assert_eq!(usage_of(4, 20), U::SAMPLED, "D32S8 with only the UAV flag");
    assert!(is_depth_stencil(0, 40) && !is_depth_stencil(0, RGBA8));
    // And through the conversion, for the depth + UAV array run 1000 logged
    // (format 53, 6 layers).
    let logged = Desc {
        depth_or_array_size: 6,
        flags: 2_150_629_382,
        ..plain(128, 128, 53, 1)
    };
    let (td, _) = texture_desc(&logged, A).unwrap();
    assert_eq!(td.usage, U::SAMPLED | U::DEPTH_STENCIL_ATTACHMENT);
    assert_eq!(td.layers, 6);
    assert!(td.source.is_none(), "a depth texture has no source");
}

/// Main 12-13 (run 2242: `id=2121`, a 2560x1440 B4G4R4A4 render target,
/// flags 0xc00001, skipped as unrenderable A4R4G4B4): a 16-bit colour
/// texture the card renders to or writes as unordered access is made in the
/// RGBA8 stand-in, and its views (render target views among them) name it; a
/// sampled-only one keeps its own format. (Default environment: stand-ins on.)
#[test]
fn sixteen_bit_colour_targets_are_made_rgba8() {
    use vk::ImageUsageFlags as U;
    assert_eq!(image_dxgi(1, 115), 28, "B4G4R4A4 render target");
    assert_eq!(image_dxgi(0xc0_0001, 115), 28, "run 2242's id=2121 flags");
    assert_eq!(image_dxgi(1, 86), 28, "B5G5R5A1 render target");
    assert_eq!(
        image_dxgi(4, 86),
        28,
        "B5G5R5A1 unordered access (run 1231)"
    );
    assert_eq!(image_dxgi(1 | 4, 115), 28);
    assert_eq!(image_dxgi(0, 115), 115, "sampled only: stays 16-bit");
    assert_eq!(image_dxgi(0, 86), 86, "sampled only: stays 16-bit");
    assert_eq!(image_dxgi(8, 115), 115, "deny-shader-resource alone");
    // R9G9B9E5 keeps its own format (its R32_UINT views and DLSS).
    assert_eq!(image_dxgi(1, 67), 67);
    assert_eq!(image_dxgi(4, 67), 67);
    // Depth is unchanged.
    assert_eq!(image_dxgi(2, 39), 40);
    assert_eq!(image_dxgi(1, RGBA8), RGBA8);
    // Views of the stand-in (render target views through `target_view`).
    assert_eq!(crate::vkdesc::view_dxgi(28, 115), 28);
    assert_eq!(crate::vkdesc::view_dxgi(28, 86), 28);
    assert_eq!(
        crate::vkdesc::view_dxgi(28, 0),
        28,
        "no format: the image's"
    );
    assert_eq!(crate::vkdesc::view_dxgi(28, 28), 28);
    assert_eq!(crate::vkdesc::view_dxgi(115, 115), 115, "no stand-in");
    // Through the conversion: a colour attachment, nothing uploaded (the
    // title's memory has 2-byte texels, the image 4).
    let rt = Desc {
        flags: 0xc0_0001,
        ..plain(256, 128, 115, 1)
    };
    let (td, why) = texture_desc(&rt, A).unwrap();
    assert_eq!(td.dxgi, 28);
    assert!(td.usage.contains(U::COLOR_ATTACHMENT | U::SAMPLED));
    assert!(!td.usage.contains(U::STORAGE));
    assert!(td.source.is_none(), "a stand-in has no source");
    assert!(why.is_some());
    let sampled = plain(256, 128, 115, 1);
    let (td, _) = texture_desc(&sampled, A).unwrap();
    assert_eq!(td.dxgi, 115);
    assert_eq!(td.usage, U::SAMPLED);
}

/// WP-M18b (H08 gate): the title flags some depth textures for unordered
/// access, but a depth/stencil image can't be a storage image on the card
/// (D24S8 and D32S8 with STORAGE: VK_ERROR_FORMAT_NOT_SUPPORTED, VVL
/// imageCreateMaxMipLevels-02251). vkdesc already refuses UAV views of depth.
/// So a depth/stencil image (the DS flag, or a depth/stencil format) gets no
/// STORAGE; a colour image keeps it.
#[test]
fn depth_stencil_images_get_no_storage_usage_and_colour_keeps_it() {
    use vk::ImageUsageFlags as U;
    let usage = |format: u32, flags: u32| {
        let d = Desc {
            flags,
            ..plain(64, 64, format, 1)
        };
        texture_desc(&d, addr(1)).expect("a description").0.usage
    };
    const DS_UAV: u32 = 2 | 4;
    // Depth + stencil formats with the DS and UAV flags (the logged ones),
    // and with the UAV flag alone: the depth/stencil attachment and sampling
    // stay, STORAGE goes.
    for (name, format) in [
        ("D16S8 (console 118, the PC's D24S8)", 118),
        ("D32S8 (typeless 19)", 19),
        ("D32S8 (20)", 20),
        ("D32 (40)", 40),
    ] {
        let got = usage(format, DS_UAV);
        assert!(!got.contains(U::STORAGE), "{name} with DS|UAV: {got:?}");
        assert!(
            got.contains(U::DEPTH_STENCIL_ATTACHMENT | U::SAMPLED),
            "{name}"
        );
        let got = usage(format, 4);
        assert!(!got.contains(U::STORAGE), "{name} with UAV only: {got:?}");
    }
    // The DS flag alone makes it depth/stencil whatever the format says.
    assert!(!usage(RGBA8, DS_UAV).contains(U::STORAGE), "DS flag");
    // Colour keeps STORAGE.
    assert_eq!(
        usage(RGBA8, 1 | 4),
        U::SAMPLED | U::COLOR_ATTACHMENT | U::STORAGE
    );
    assert_eq!(usage(RGBA8, 4), U::SAMPLED | U::STORAGE);
}

#[test]
fn texture_desc_applies_pc_format() {
    // Console D16 + S8 (118-120) is the PC's D24S8 family (45-47): what
    // `fmt::from_dxgi` takes. Everything else is as it was.
    for (console, pc) in [
        (118, 45),
        (119, 46),
        (120, 47),
        (28, 28),
        (98, 98),
        (66, 66),
    ] {
        let d = Desc {
            layout: 0x105,
            flags: if console >= 118 { DEPTH } else { 0 },
            ..plain(256, 256, console, 1)
        };
        let (td, _) = texture_desc(&d, A).unwrap();
        assert_eq!(td.dxgi, pc, "console {console}");
    }
    // The title's 2560x1440 depth target: no source, depth + stencil.
    let target = Desc {
        flags: DEPTH,
        ..plain(2560, 1440, 118, 1)
    };
    let (td, why) = texture_desc(&target, A).unwrap();
    assert_eq!(td.dxgi, 45);
    assert!(td.source.is_none() && why.is_some());
    assert!(
        td.usage
            .contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
    );
}

/// WP-M18b: each depth/stencil texture made with the UAV flag counts one
/// `storage_dropped_depth`; colour textures and depth ones without the flag
/// don't.
#[test]
fn a_dropped_storage_usage_on_a_depth_texture_is_counted() {
    let (t, _card) = setup();
    let made = |n: u64, format: u32, flags: u32| {
        let d = Desc {
            flags,
            ..plain(64, 64, format, 1)
        };
        t.get_or_create(key(n), &d, addr(n)).expect("made");
    };
    made(1, 118, 2 | 4);
    made(2, 19, 4);
    assert_eq!(t.counters().storage_dropped_depth, 2);
    made(3, RGBA8, 1 | 4);
    made(4, 118, 2);
    made(5, 118, 0);
    assert_eq!(t.counters().storage_dropped_depth, 2, "nothing to drop");
}
