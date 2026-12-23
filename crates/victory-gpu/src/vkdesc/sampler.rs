//! The one mapping of the title's samplers (heap records and immediate
//! samplers) to victory-vk's, and the sampler heap's writes.

use super::*;

/// What a `D3D12_FILTER` says (P3b: the one decoding of its bits, for the
/// sampler records and the immediate samplers alike): bit 0 the mip filter,
/// bit 2 magnification, bit 4 minification (linear when set), bit 6
/// anisotropic, bits 7-8 the reduction.
struct FilterBits {
    pub(super) min_linear: bool,
    pub(super) mag_linear: bool,
    pub(super) mip_linear: bool,
    pub(super) anisotropic: bool,
    pub(super) reduction: Reduction,
}

fn filter_bits(filter: u32) -> FilterBits {
    FilterBits {
        min_linear: filter & 0x10 != 0,
        mag_linear: filter & 0x04 != 0,
        mip_linear: filter & 0x01 != 0,
        anisotropic: filter & 0x40 != 0,
        reduction: match (filter >> 7) & 3 {
            1 => Reduction::Comparison,
            2 => Reduction::Minimum,
            3 => Reduction::Maximum,
            _ => Reduction::Standard,
        },
    }
}

/// `D3D12_TEXTURE_ADDRESS_MODE` 1-5 (wrap, mirror, clamp, border, mirror
/// once); `None` for any other number.
fn address_of(mode: u32) -> Option<vk::SamplerAddressMode> {
    Some(match mode {
        1 => vk::SamplerAddressMode::REPEAT,
        2 => vk::SamplerAddressMode::MIRRORED_REPEAT,
        3 => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        4 => vk::SamplerAddressMode::CLAMP_TO_BORDER,
        5 => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        _ => return None,
    })
}

/// `D3D12_COMPARISON_FUNC` 1-8 (never ... always); `None` for any other
/// number.
fn compare_of(function: u32) -> Option<vk::CompareOp> {
    (1..=8)
        .contains(&function)
        .then(|| vk::CompareOp::from_raw(function as i32 - 1))
}

/// The sampler a 13-word description (D3D12's `D3D12_SAMPLER_DESC` layout:
/// filter, three address modes, LOD bias, anisotropy, comparison function,
/// border color, LOD range) describes.
pub(crate) fn sampler_of_d3d(w: &[u32; 13]) -> Sampler {
    let f = |i: usize| f32::from_bits(w[i]);
    let bits = filter_bits(w[0]);
    let anisotropic = bits.anisotropic;
    Sampler {
        min_linear: bits.min_linear,
        mag_linear: bits.mag_linear,
        mip_linear: bits.mip_linear,
        anisotropic,
        reduction: bits.reduction,
        address: [w[1], w[2], w[3]],
        mip_lod_bias: f(4),
        max_anisotropy: if anisotropic { w[5].clamp(1, 16) } else { 1 },
        comparison: w[6].max(1),
        border: [f(7), f(8), f(9), f(10)],
        min_lod: f(11),
        max_lod: f(12),
    }
}

/// The Vulkan border color of `rgba`: one of the three fixed ones, or a
/// custom color (as bits).
fn border_of(rgba: [f32; 4]) -> (vk::BorderColor, Option<[u32; 4]>) {
    match rgba {
        [0.0, 0.0, 0.0, 0.0] => (vk::BorderColor::FLOAT_TRANSPARENT_BLACK, None),
        [0.0, 0.0, 0.0, 1.0] => (vk::BorderColor::FLOAT_OPAQUE_BLACK, None),
        [1.0, 1.0, 1.0, 1.0] => (vk::BorderColor::FLOAT_OPAQUE_WHITE, None),
        _ => (
            vk::BorderColor::FLOAT_CUSTOM_EXT,
            Some(rgba.map(f32::to_bits)),
        ),
    }
}

/// victory-vk's sampler description of `s` (address modes and comparison
/// numbered as D3D12 does).
pub(crate) fn sampler_desc(s: &Sampler) -> SamplerDesc {
    let address = |m: u32| address_of(m).unwrap_or(vk::SamplerAddressMode::CLAMP_TO_EDGE);
    let filter = |linear: bool| {
        if linear || s.anisotropic {
            vk::Filter::LINEAR
        } else {
            vk::Filter::NEAREST
        }
    };
    let addresses = s.address.map(address);
    // The border color only matters to a sampler that uses it; the rest share
    // one object whatever the title left there.
    let border = if addresses.contains(&vk::SamplerAddressMode::CLAMP_TO_BORDER) {
        border_of(s.border)
    } else {
        (vk::BorderColor::FLOAT_TRANSPARENT_BLACK, None)
    };
    SamplerDesc {
        mag: filter(s.mag_linear),
        min: filter(s.min_linear),
        mip: if s.mip_linear {
            vk::SamplerMipmapMode::LINEAR
        } else {
            vk::SamplerMipmapMode::NEAREST
        },
        address: addresses,
        mip_bias: s.mip_lod_bias.to_bits(),
        max_anisotropy: if s.anisotropic {
            s.max_anisotropy.clamp(1, 16)
        } else {
            1
        },
        compare: (s.reduction == Reduction::Comparison)
            .then(|| compare_of(s.comparison.clamp(1, 8)).unwrap_or(vk::CompareOp::NEVER)),
        min_lod: s.min_lod.to_bits(),
        max_lod: s.max_lod.to_bits(),
        border: border.0,
        border_rgba: border.1,
        reduction: match s.reduction {
            Reduction::Minimum => vk::SamplerReductionMode::MIN,
            Reduction::Maximum => vk::SamplerReductionMode::MAX,
            _ => vk::SamplerReductionMode::WEIGHTED_AVERAGE,
        },
        unnormalized: false,
    }
}

/// The Vulkan border color of a `D3D12_STATIC_BORDER_COLOR`: transparent
/// black, opaque black, opaque white, then the two integer ones.
fn static_border(color: u32) -> Option<vk::BorderColor> {
    Some(match color {
        0 => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
        1 => vk::BorderColor::FLOAT_OPAQUE_BLACK,
        2 => vk::BorderColor::FLOAT_OPAQUE_WHITE,
        3 => vk::BorderColor::INT_OPAQUE_BLACK,
        4 => vk::BorderColor::INT_OPAQUE_WHITE,
        _ => return None,
    })
}

/// An immediate sampler (a D3D12 static sampler description) as a Vulkan
/// sampler: P4's `vkpipe::sampler_desc` calls this. It decodes with the same
/// pieces as [`sampler_of_d3d`] and [`sampler_desc`] (the filter's bits, the
/// address modes, the comparison functions) and differs only where a static
/// sampler differs: a number D3D12 does not define is an error (a dynamic
/// record's falls back), the border color is the static enumeration and is
/// kept whether or not an axis uses it, and a comparison function is checked
/// only for a comparison filter.
pub(crate) fn static_sampler_desc(s: &StaticSampler) -> Result<SamplerDesc, String> {
    let unknown = |what: &str, v: u32| Err(format!("{what} {v} has no Vulkan equivalent"));
    for a in s.address {
        if address_of(a).is_none() {
            return unknown("address mode", a);
        }
    }
    let bits = filter_bits(s.filter);
    if bits.reduction == Reduction::Comparison && compare_of(s.comparison).is_none() {
        return unknown("comparison function", s.comparison);
    }
    let Some(border) = static_border(s.border) else {
        return unknown("static border colour", s.border);
    };
    let sampler = Sampler {
        min_linear: bits.min_linear,
        mag_linear: bits.mag_linear,
        mip_linear: bits.mip_linear,
        anisotropic: bits.anisotropic,
        reduction: bits.reduction,
        address: s.address,
        mip_lod_bias: s.mip_lod_bias,
        max_anisotropy: s.max_anisotropy,
        comparison: s.comparison,
        border: [0.0; 4],
        min_lod: s.min_lod,
        max_lod: s.max_lod,
    };
    let mut d = sampler_desc(&sampler);
    d.border = border;
    d.border_rgba = None;
    Ok(d)
}

/// A sampler record of the sampler heap's slot `index`.
pub(super) fn write_sampler(b: &Backend, index: u32, view: Option<View>) {
    let sampler = match view {
        Some(View::Sampler(w)) => sampler_of_d3d(&w),
        Some(View::ConsoleSampler(w)) => victory_decode::view::console_sampler(&w),
        // No record, or a record of nothing: a sampler already there stays
        // (the cache has no null sampler).
        None => return,
        Some(_) => {
            count(UNSUPPORTED, 1);
            return;
        }
    };
    let desc = sampler_desc(&sampler);
    let written = b
        .views
        .sampler(&b.dev, &desc)
        .and_then(|s| b.samplers.write(&b.dev, index, s));
    match written {
        Ok(()) => {
            count(SAMPLER_WRITES, 1);
            #[cfg(test)]
            held()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(index, desc);
        }
        Err(e) => refused(&e),
    }
}

/// The sampler written to slot `index` of the sampler heap (tests).
#[cfg(test)]
pub(crate) fn sampler_at(index: u32) -> Option<SamplerDesc> {
    held()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&index)
        .copied()
}
