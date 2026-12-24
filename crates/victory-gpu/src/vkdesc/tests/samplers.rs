//! The title's sampler words and static samplers, and the one mapping of both.

use super::*;

// P3, vk-lead 12-02: the 13-word sampler description is D3D12's
// D3D12_SAMPLER_DESC: 0x55 is the anisotropic filter, bit 7 a comparison
// sampler.
#[test]
fn vk_cpu_records_that_name_no_view_say_why() {
    // r1s (run 1137): a title record the mirror leaves unwritten is named by why.
    let tag = crate::descriptor::VIEW_TAG;
    assert_eq!(no_view_why([0; 3]), Some("zero"));
    assert_eq!(no_view_why([0x1234_5678, 1, 2]), Some("not ours"));
    // An entry far past any made, generation 7: gone.
    assert_eq!(no_view_why([tag, 0x0FFF_FFFF, 7]), Some("gone entry"));
    // A placed view (kind 2) with a shape index no view registered.
    assert_eq!(
        no_view_why([tag, 0, (2 << 30) | 0x3FFF_FF00]),
        Some("unknown shape")
    );
    assert_eq!(
        no_view_why([tag, 0, (3 << 30) | 0x3FFF_FF00]),
        Some("other kind")
    );
    // A constant (kind 1) always names a view.
    assert_eq!(no_view_why([tag, 0x1000, (1 << 30) | 0x100]), None);
    let mut r = [0u8; 32];
    r[..4].copy_from_slice(&0x1234_5678u32.to_le_bytes());
    assert_eq!(unwritten_why(5, &r), "not ours");
    assert_eq!(unwritten_why(5, &r[..8]), "short");
}

#[test]
fn vk_cpu_d3d_sampler_words_decode() {
    let mut w = [0u32; 13];
    w[0] = 0x55;
    w[1..4].copy_from_slice(&[1, 3, 4]);
    w[4] = 0.5f32.to_bits();
    w[5] = 40;
    w[6] = 4;
    w[7..11].copy_from_slice(&[0, 0, 0, 1.0f32.to_bits()]);
    w[12] = 1000.0f32.to_bits();
    let s = sampler_of_d3d(&w);
    assert!(s.anisotropic && s.min_linear && s.mag_linear && s.mip_linear);
    assert_eq!(s.reduction, Reduction::Standard);
    assert_eq!(s.address, [1, 3, 4]);
    assert_eq!((s.mip_lod_bias, s.max_anisotropy), (0.5, 16));
    assert_eq!(s.border, [0.0, 0.0, 0.0, 1.0]);
    assert_eq!((s.min_lod, s.max_lod), (0.0, 1000.0));
    // Point min, linear mag, point mip; a comparison (bit 7); not aniso.
    w[0] = 0x84;
    let s = sampler_of_d3d(&w);
    assert!(!s.anisotropic && !s.min_linear && s.mag_linear && !s.mip_linear);
    assert_eq!(s.reduction, Reduction::Comparison);
    assert_eq!(s.max_anisotropy, 1);
    assert_eq!(s.comparison, 4);
    w[0] = 0x100;
    assert_eq!(sampler_of_d3d(&w).reduction, Reduction::Minimum);
    w[0] = 0x180;
    assert_eq!(sampler_of_d3d(&w).reduction, Reduction::Maximum);
}

// P3, vk-lead 12-02: a decoded sampler becomes victory-vk's description:
// address modes numbered as D3D12, comparison function minus one, the
// border color only where an axis uses it.
#[test]
fn vk_cpu_sampler_maps_to_vk() {
    let mut w = [0u32; 13];
    w[0] = 0x85; // a comparison; linear magnification and mips, point min
    w[1..4].copy_from_slice(&[1, 2, 5]);
    w[6] = 2;
    w[11] = 0;
    w[12] = 8.0f32.to_bits();
    w[7..11].copy_from_slice(&[0, 0, 0, 1.0f32.to_bits()]);
    let d = sampler_desc(&sampler_of_d3d(&w));
    assert_eq!(
        d.address,
        [
            vk::SamplerAddressMode::REPEAT,
            vk::SamplerAddressMode::MIRRORED_REPEAT,
            vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE
        ]
    );
    assert_eq!(d.compare, Some(vk::CompareOp::LESS));
    assert_eq!(d.reduction, vk::SamplerReductionMode::WEIGHTED_AVERAGE);
    assert_eq!((d.mag, d.min), (vk::Filter::LINEAR, vk::Filter::NEAREST));
    assert_eq!(d.mip, vk::SamplerMipmapMode::LINEAR);
    assert_eq!(d.max_anisotropy, 1);
    assert_eq!(d.max_lod, 8.0f32.to_bits());
    // No axis at the border: its color is not part of the sampler.
    assert_eq!(d.border, vk::BorderColor::FLOAT_TRANSPARENT_BLACK);
    assert_eq!(d.border_rgba, None);
    // A border axis: opaque black is a fixed color, any other custom.
    w[3] = 4;
    let d = sampler_desc(&sampler_of_d3d(&w));
    assert_eq!(d.border, vk::BorderColor::FLOAT_OPAQUE_BLACK);
    w[7..11].copy_from_slice(&[0.25f32.to_bits(), 0, 0, 1.0f32.to_bits()]);
    let d = sampler_desc(&sampler_of_d3d(&w));
    assert_eq!(d.border, vk::BorderColor::FLOAT_CUSTOM_EXT);
    assert_eq!(
        d.border_rgba,
        Some([0.25f32.to_bits(), 0, 0, 1.0f32.to_bits()])
    );
    // Anisotropy, and the min/max reductions.
    w[5] = 8;
    w[0] = 0x55;
    let d = sampler_desc(&sampler_of_d3d(&w));
    assert_eq!(d.reduction, vk::SamplerReductionMode::WEIGHTED_AVERAGE);
    assert_eq!((d.max_anisotropy, d.compare), (8, None));
    assert_eq!((d.mag, d.min), (vk::Filter::LINEAR, vk::Filter::LINEAR));
    w[0] = 0x100 | 0x15;
    assert_eq!(
        sampler_desc(&sampler_of_d3d(&w)).reduction,
        vk::SamplerReductionMode::MIN
    );
    w[0] = 0x180 | 0x15;
    assert_eq!(
        sampler_desc(&sampler_of_d3d(&w)).reduction,
        vk::SamplerReductionMode::MAX
    );
}

// ---- P3b: samplers, formats, texture views, the reverse map (CPU) ----

/// P4's `vkpipe::sampler_desc` as it was before P3b (its own mapping),
/// kept here as the reference the shared function must equal.
fn p4_static_sampler(s: &StaticSampler) -> Result<SamplerDesc, ()> {
    use vk::SamplerAddressMode as A;
    let address = |v: u32| match v {
        1 => Ok(A::REPEAT),
        2 => Ok(A::MIRRORED_REPEAT),
        3 => Ok(A::CLAMP_TO_EDGE),
        4 => Ok(A::CLAMP_TO_BORDER),
        5 => Ok(A::MIRROR_CLAMP_TO_EDGE),
        _ => Err(()),
    };
    let compare_op = |v: u32| match v {
        1..=8 => Ok(vk::CompareOp::from_raw(v as i32 - 1)),
        _ => Err(()),
    };
    let linear = |bit: u32| {
        if s.filter >> bit & 1 != 0 {
            vk::Filter::LINEAR
        } else {
            vk::Filter::NEAREST
        }
    };
    let reduction = s.filter >> 7 & 3;
    let anisotropic = s.filter & 0x40 != 0;
    Ok(SamplerDesc {
        mag: linear(2),
        min: linear(4),
        mip: if s.filter & 1 != 0 {
            vk::SamplerMipmapMode::LINEAR
        } else {
            vk::SamplerMipmapMode::NEAREST
        },
        address: [
            address(s.address[0])?,
            address(s.address[1])?,
            address(s.address[2])?,
        ],
        mip_bias: s.mip_lod_bias.to_bits(),
        max_anisotropy: if anisotropic {
            s.max_anisotropy.max(1)
        } else {
            1
        },
        compare: if reduction == 1 {
            Some(compare_op(s.comparison)?)
        } else {
            None
        },
        min_lod: s.min_lod.to_bits(),
        max_lod: s.max_lod.to_bits(),
        border: match s.border {
            0 => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
            1 => vk::BorderColor::FLOAT_OPAQUE_BLACK,
            2 => vk::BorderColor::FLOAT_OPAQUE_WHITE,
            3 => vk::BorderColor::INT_OPAQUE_BLACK,
            4 => vk::BorderColor::INT_OPAQUE_WHITE,
            _ => return Err(()),
        },
        border_rgba: None,
        reduction: match reduction {
            2 => vk::SamplerReductionMode::MIN,
            3 => vk::SamplerReductionMode::MAX,
            _ => vk::SamplerReductionMode::WEIGHTED_AVERAGE,
        },
        unnormalized: false,
    })
}

// P3b, vk-lead 12-02: P4's immediate samplers go through the shared
// mapping and give what they gave before, over the filters, address modes,
// comparison functions, border colors and anisotropy counts of D3D12 (and
// refuse what they refused); and a static and a dynamic sampler with the
// same state are the same sampler.
#[test]
fn vk_cpu_static_samplers_share_the_one_mapping() {
    let filters = [
        0x00, 0x01, 0x04, 0x05, 0x10, 0x14, 0x15, 0x55, 0x95, 0x115, 0x195, 0x80, 0x100, 0x180,
    ];
    let addresses = [
        [1, 1, 1],
        [1, 2, 3],
        [4, 4, 4],
        [5, 3, 2],
        [0, 1, 1],
        [1, 6, 1],
        [1, 1, 7],
    ];
    let mut cases = 0;
    for filter in filters {
        for address in addresses {
            for comparison in [0, 1, 4, 8, 9] {
                for border in 0..=5 {
                    for max_anisotropy in [0, 1, 8, 16] {
                        let s = StaticSampler {
                            filter,
                            address,
                            mip_lod_bias: -0.5,
                            max_anisotropy,
                            comparison,
                            border,
                            min_lod: 0.25,
                            max_lod: 9.0,
                        };
                        let shared = static_sampler_desc(&s).map_err(|_| ());
                        assert_eq!(shared, p4_static_sampler(&s), "{s:?}");
                        cases += 1;
                    }
                }
            }
        }
    }
    assert_eq!(cases, 14 * 7 * 5 * 6 * 4);
    // One thing differs, for a filter D3D12 does not define (anisotropic
    // with the linear bits clear): the anisotropic filter's taps are linear.
    let odd = StaticSampler {
        filter: 0x40,
        address: [1, 1, 1],
        mip_lod_bias: 0.0,
        max_anisotropy: 4,
        comparison: 1,
        border: 0,
        min_lod: 0.0,
        max_lod: 1.0,
    };
    let d = static_sampler_desc(&odd).unwrap();
    assert_eq!(
        (d.mag, d.min, d.max_anisotropy),
        (vk::Filter::LINEAR, vk::Filter::LINEAR, 4)
    );
    // The 13-word record of the same state: the same sampler, where the
    // border color is the one the record names or no axis uses it.
    let fixed: [(u32, [f32; 4]); 3] = [
        (0, [0.0, 0.0, 0.0, 0.0]),
        (1, [0.0, 0.0, 0.0, 1.0]),
        (2, [1.0, 1.0, 1.0, 1.0]),
    ];
    for filter in filters {
        for address in [[1, 2, 3], [4, 1, 1], [5, 5, 4]] {
            for (border, rgba) in fixed {
                let s = StaticSampler {
                    filter,
                    address,
                    mip_lod_bias: 0.5,
                    max_anisotropy: 8,
                    comparison: 3,
                    border,
                    min_lod: 0.0,
                    max_lod: 12.0,
                };
                let mut w = [0u32; 13];
                w[0] = filter;
                w[1..4].copy_from_slice(&address);
                w[4] = 0.5f32.to_bits();
                w[5] = 8;
                w[6] = 3;
                for (i, c) in rgba.iter().enumerate() {
                    w[7 + i] = c.to_bits();
                }
                w[12] = 12.0f32.to_bits();
                let mut stat = static_sampler_desc(&s).unwrap();
                let dynamic = sampler_desc(&sampler_of_d3d(&w));
                if !address.contains(&4) {
                    stat.border = vk::BorderColor::FLOAT_TRANSPARENT_BLACK;
                }
                assert_eq!(stat, dynamic, "{s:?}");
            }
        }
    }
}
