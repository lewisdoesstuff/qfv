//! E3: shader views and samplers as the title describes them, decoded to
//! plain data: the [`View`] a descriptor names, the placed-view
//! normalisation, the buffer fields of a view description, and the console's
//! sampler description. Each host builds its own descriptors from these.

use crate::format::pc_format;
use crate::texture::element;

/// A shader view or sampler as the title described it (descriptions in the
/// host's layout, kept as words), for the host to build its own from.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum View {
    /// Constant buffer: GPU address and size.
    Constant(u64, u32),
    /// Shader resource: resource, description (none: the resource's own).
    Shader(usize, Option<[u32; 10]>),
    /// Unordered access: resource, counter resource, description.
    Unordered(usize, usize, Option<[u32; 10]>),
    /// A sampler in the host's 13-word layout.
    Sampler([u32; 13]),
    /// The console's own sampler description: flags, filters per axis,
    /// addressing, LOD and anisotropy settings, border color, then
    /// console-only tuning words.
    ConsoleSampler([u32; 27]),
    /// A view of memory without a resource object: whether it is unordered
    /// access, the resource description, then the view's (the plain one
    /// followed by the memory address and console fields).
    Placed(bool, [u32; 14], [u32; 16]),
}

impl View {
    /// The resource objects the view names (0 where it names none).
    pub fn resources(&self) -> [usize; 2] {
        match *self {
            View::Shader(r, _) => [r, 0],
            View::Unordered(r, counter, _) => [r, counter],
            _ => [0, 0],
        }
    }
}

/// A placed resource description's named fields, its padding zero when
/// `normalize` is set: words 1 (after Dimension, before the 8-byte
/// Alignment) and 13 (after Flags, to 56 bytes) may be left unwritten by the
/// title.
pub fn placed_resource_words(mut words: [u32; 14], normalize: bool) -> [u32; 14] {
    if normalize {
        (words[1], words[13]) = (0, 0);
    }
    words
}

/// A placed view description with the words its kind does not use set to
/// zero when `normalize` is set. Words 0-9 are the PC's view description:
/// for a shader resource view the format, the dimension, the component
/// mapping, a word of padding (the union starts on 8 bytes) and the union's
/// six words; for an unordered access view the format, the dimension and the
/// union's eight words. Each dimension uses only the head of the union
/// (D3D12_BUFFER_SRV, D3D12_TEX2D_SRV and the like). Words 10 on (the
/// address, the console's own) are kept, and so is all of an unknown
/// dimension.
pub fn placed_view_words(mut words: [u32; 16], unordered: bool, normalize: bool) -> [u32; 16] {
    if !normalize {
        return words;
    }
    let (start, used) = if unordered {
        // D3D12_UAV_DIMENSION: buffer, 1D, 1D array, 2D, 2D array, 2D MS,
        // 2D MS array, 3D.
        const USED: [usize; 9] = [0, 7, 1, 3, 2, 4, 0, 2, 3];
        (2, USED.get(words[1] as usize).copied())
    } else {
        // D3D12_SRV_DIMENSION: buffer, 1D, 1D array, 2D, 2D array, 2D MS,
        // 2D MS array, 3D, cube, cube array, acceleration structure.
        const USED: [usize; 12] = [0, 5, 3, 5, 4, 6, 0, 2, 3, 3, 5, 2];
        (4, USED.get(words[1] as usize).copied())
    };
    if let Some(used) = used.filter(|_| words[1] != 0) {
        if !unordered {
            words[3] = 0;
        }
        words[start + used..10].fill(0);
    }
    words
}

/// A shader resource view's ten words in the host's layout: the title's
/// format becomes the PC format.
pub fn srv_words(words: &[u32; 10]) -> [u32; 10] {
    let mut words = *words;
    words[0] = pc_format(words[0]);
    words
}

/// An unordered access view's ten words in the host's layout: the title's
/// format becomes the PC format.
pub fn uav_words(words: &[u32; 10]) -> [u32; 10] {
    srv_words(words)
}

/// The buffer fields of a buffer view description.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferView {
    /// The format, as the host has it.
    pub format: u32,
    /// The first element.
    pub first_element: u64,
    /// The number of elements.
    pub num_elements: u32,
    /// The structure stride in bytes (0: not structured).
    pub stride: u32,
    /// Raw (byte address) view.
    pub raw: bool,
    /// An unordered view's counter offset in bytes (0 for a shader view).
    pub counter_offset: u64,
}

impl BufferView {
    /// Bytes per element: the structure stride, 4 for a raw view, else the
    /// format's element size (`None` for a format with none).
    pub fn element_size(&self) -> Option<u64> {
        if self.stride > 0 {
            Some(u64::from(self.stride))
        } else if self.raw {
            Some(4)
        } else {
            element(self.format).map(|(bytes, _)| bytes)
        }
    }

    /// The memory the view reads from `base`: its address and length in
    /// bytes. `None` for a format without an element size.
    pub fn range(&self, base: u64) -> Option<(u64, u64)> {
        let element = self.element_size()?;
        Some((
            base + self.first_element * element,
            u64::from(self.num_elements) * element,
        ))
    }
}

fn pair(low: u32, high: u32) -> u64 {
    u64::from(low) | u64::from(high) << 32
}

/// The buffer fields of a shader resource view's words (4-5 first element,
/// 6 count, 7 stride, 8 flags; D3D12_BUFFER_SRV after the component
/// mapping and its padding), with the PC format.
pub fn srv_buffer(words: &[u32; 10]) -> BufferView {
    BufferView {
        format: pc_format(words[0]),
        first_element: pair(words[4], words[5]),
        num_elements: words[6],
        stride: words[7],
        raw: words[8] & 1 != 0,
        counter_offset: 0,
    }
}

/// The buffer fields of an unordered access view's words (2-3 first
/// element, 4 count, 5 stride, 6-7 counter offset, 8 flags;
/// D3D12_BUFFER_UAV), with the PC format.
pub fn uav_buffer(words: &[u32; 10]) -> BufferView {
    BufferView {
        format: pc_format(words[0]),
        first_element: pair(words[2], words[3]),
        num_elements: words[4],
        stride: words[5],
        raw: words[8] & 1 != 0,
        counter_offset: pair(words[6], words[7]),
    }
}

/// How a sampler combines its taps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reduction {
    /// Weighted average.
    Standard = 0,
    /// Compared against a reference.
    Comparison = 1,
    /// Minimum of the taps.
    Minimum = 2,
    /// Maximum of the taps.
    Maximum = 3,
}

/// A sampler as the host describes it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sampler {
    /// Linear minification.
    pub min_linear: bool,
    /// Linear magnification.
    pub mag_linear: bool,
    /// Linear mip filter.
    pub mip_linear: bool,
    /// Anisotropic filtering (the filter taps are then all linear).
    pub anisotropic: bool,
    /// How the taps combine.
    pub reduction: Reduction,
    /// Address modes per axis, numbered as D3D12 does (1 wrap, 2 mirror,
    /// 3 clamp, 4 border, 5 mirror once).
    pub address: [u32; 3],
    /// The LOD bias.
    pub mip_lod_bias: f32,
    /// The anisotropy limit (1 when not anisotropic).
    pub max_anisotropy: u32,
    /// The comparison function, numbered as D3D12 does (1 never ... 8
    /// always).
    pub comparison: u32,
    /// The border color.
    pub border: [f32; 4],
    /// The lowest LOD.
    pub min_lod: f32,
    /// The highest LOD.
    pub max_lod: f32,
}

/// The console's sampler description (27 words): flags, magnification,
/// minification, mip and depth filters, filter mode, three address modes,
/// minimum and maximum LOD, LOD bias, secondary bias, anisotropy, its bias
/// and threshold, comparison, border color, then tuning words.
pub fn console_sampler(words: &[u32; 27]) -> Sampler {
    let f = |i: usize| f32::from_bits(words[i]);
    // Magnification and minification: point 0, bilinear 1, anisotropic
    // point 2, anisotropic bilinear 3. Mip: none 0, point 1, linear 2.
    // Mode: plain 0, minimum 1, maximum 2.
    let (mag, min, mip, mode) = (words[1], words[2], words[3], words[5]);
    let linear = |f: u32| f == 1 || f == 3;
    let anisotropic = mag >= 2 || min >= 2;
    // The console compares when the instruction says so, with the sampler's
    // function; the host needs a comparison sampler for that. A sampler
    // given a real test (less ... greater-or-equal) is one; never, always
    // and none are plain samplers.
    const LESS: u32 = 2;
    const GREATER_EQUAL: u32 = 7;
    let compare = words[16];
    let compares = (LESS..=GREATER_EQUAL).contains(&compare);
    let reduction = match mode {
        1 => Reduction::Minimum,
        2 => Reduction::Maximum,
        _ if compares => Reduction::Comparison,
        _ => Reduction::Standard,
    };
    let min_lod = f(9);
    Sampler {
        min_linear: linear(min),
        mag_linear: linear(mag),
        mip_linear: mip == 2,
        anisotropic,
        reduction,
        address: [words[6], words[7], words[8]],
        mip_lod_bias: f(11),
        max_anisotropy: if anisotropic {
            words[13].clamp(1, 16)
        } else {
            1
        },
        comparison: compare.max(1),
        border: [f(17), f(18), f(19), f(20)],
        min_lod,
        // Without a mip filter the console samples mip 0 only.
        max_lod: if mip == 0 { min_lod } else { f(10) },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// descriptor.rs `View::resources`: a shader view names its resource,
    /// an unordered one its resource and counter, the rest none.
    #[test]
    fn vk_cpu_view_names_its_resources() {
        assert_eq!(View::Shader(5, None).resources(), [5, 0]);
        assert_eq!(View::Unordered(5, 7, None).resources(), [5, 7]);
        assert_eq!(View::Constant(0x1000, 256).resources(), [0, 0]);
        assert_eq!(View::Sampler([0; 13]).resources(), [0, 0]);
        assert_eq!(View::Placed(true, [0; 14], [0; 16]).resources(), [0, 0]);
    }

    /// victory-gpu descriptor.rs `placed_views_ignore_unused_view_words`: a
    /// structured buffer view (words 4-5 first element, 6 count, 7 stride, 8
    /// flags; 3 and 9 are not used) drops the noise in 3 and 9; a used word
    /// stays.
    #[test]
    fn vk_cpu_placed_srv_buffer_drops_unused_words() {
        let desc = [
            0, 1, 0x1688, 0, 16, 0, 64, 16, 0, 0, 0x1000, 0x6, 0, 0, 0, 0,
        ];
        let mut noisy = desc;
        noisy[3] = 0xdead_beef;
        noisy[9] = 0xdead_beef;
        assert_eq!(placed_view_words(noisy, false, true), desc);
        assert_eq!(placed_view_words(noisy, false, false), noisy);
        let mut other = desc;
        other[6] += 1;
        assert_ne!(placed_view_words(other, false, true), desc);
        assert_eq!(placed_view_words(other, false, true), other);
    }

    /// victory-gpu descriptor.rs `placed_views_ignore_unused_view_words`: an
    /// unordered buffer view (words 2-3 first element, 4 count, 5 stride, 6-7
    /// counter offset, 8 flags; 9 is not used).
    #[test]
    fn vk_cpu_placed_uav_buffer_drops_unused_words() {
        let desc = [0, 1, 16, 0, 64, 16, 0, 0, 0, 0, 0x1000, 0x6, 0, 0, 0, 0];
        let mut noisy = desc;
        noisy[9] = 0xdead_beef;
        assert_eq!(placed_view_words(noisy, true, true), desc);
        let mut other = desc;
        other[4] += 1;
        assert_eq!(placed_view_words(other, true, true), other);
    }

    /// victory-gpu descriptor.rs `placed_views_ignore_unused_view_words`: a
    /// 2D texture view uses four words of the union (4-7): 3, 8 and 9 go.
    #[test]
    fn vk_cpu_placed_srv_texture_keeps_the_used_union_head() {
        let tex = [
            28, 4, 0x1688, 0x77, 0, 1, 0, 0, 0x55, 0x66, 0x2000, 0x6, 0, 0, 0, 0,
        ];
        let mut want = tex;
        (want[3], want[8], want[9]) = (0, 0, 0);
        assert_eq!(placed_view_words(tex, false, true), want);
        // The address words (10 on) are kept.
        assert_eq!(placed_view_words(tex, false, true)[10], 0x2000);
    }

    /// The dimension edge cases the old code handles: dimension 0 (unknown
    /// head) and an out-of-range dimension are kept whole.
    #[test]
    fn vk_cpu_placed_view_unknown_dimension_is_kept() {
        let mut desc = [0xaau32; 16];
        desc[1] = 0;
        assert_eq!(placed_view_words(desc, false, true), desc);
        desc[1] = 99;
        assert_eq!(placed_view_words(desc, false, true), desc);
        assert_eq!(placed_view_words(desc, true, true), desc);
    }

    /// victory-gpu descriptor.rs `gpu_placed_views_share_resources_across_description_padding`:
    /// words 1 and 13 of the resource description are padding.
    #[test]
    fn vk_cpu_placed_resource_padding_is_zeroed() {
        let expected = [3, 0, 0, 0, 8, 0, 8, 0x10001, 28, 1, 0, 0, 0, 0];
        let mut noisy = expected;
        noisy[1] = 0xaaaa_aaaa;
        noisy[13] = 0xbbbb_bbbb;
        assert_eq!(placed_resource_words(noisy, true), expected);
        assert_eq!(placed_resource_words(noisy, false), noisy);
        let mut other = noisy;
        other[12] = 4;
        assert_ne!(placed_resource_words(other, true), expected);
    }

    /// descriptor/host.rs `srv_desc` / `uav_desc`: only word 0 changes, the
    /// console's 16-bit depth-stencil formats (118-120) become the PC's.
    #[test]
    fn vk_cpu_view_words_map_the_format_only() {
        let mut w = [7u32; 10];
        w[0] = 118;
        let mut want = w;
        want[0] = 45;
        assert_eq!(srv_words(&w), want);
        assert_eq!(uav_words(&w), want);
        w[0] = 28;
        assert_eq!(srv_words(&w), w);
    }

    /// descriptor/host.rs `buffer_range` and `unordered_range`: first
    /// element times element size from the base; the structure stride, a
    /// raw view's 4 bytes and the format's element size, in that order.
    #[test]
    fn vk_cpu_buffer_views_give_their_range() {
        // The structured view of the placed test above: first 16, 64
        // elements of 16 bytes.
        let srv = [0, 1, 0x1688, 0, 16, 0, 64, 16, 0, 0];
        let v = srv_buffer(&srv);
        assert_eq!(v.first_element, 16);
        assert_eq!(v.num_elements, 64);
        assert_eq!(v.stride, 16);
        assert_eq!(v.range(0x1000), Some((0x1000 + 16 * 16, 64 * 16)));
        let uav = [0, 1, 16, 0, 64, 16, 0, 0, 0, 0];
        let v = uav_buffer(&uav);
        assert_eq!((v.first_element, v.num_elements, v.stride), (16, 64, 16));
        assert_eq!(v.range(0), Some((256, 1024)));
        // Raw: 4 bytes an element; a counter offset is read from 6-7.
        let mut raw = uav;
        (raw[5], raw[6], raw[7], raw[8]) = (0, 8, 1, 1);
        let v = uav_buffer(&raw);
        assert!(v.raw);
        assert_eq!(v.counter_offset, 1 << 32 | 8);
        assert_eq!(v.range(0), Some((64, 256)));
        // A format: R32_FLOAT (41) is 4 bytes; an unknown one has no size.
        let fmt = [41, 1, 2, 0, 3, 0, 0, 0, 0, 0];
        assert_eq!(uav_buffer(&fmt).range(0), Some((8, 12)));
        let unknown = [0, 1, 2, 0, 3, 0, 0, 0, 0, 0];
        assert_eq!(uav_buffer(&unknown).range(0), None);
        assert_eq!(uav_buffer(&unknown).element_size(), None);
        // The 64-bit first element.
        let mut wide = srv;
        (wide[4], wide[5]) = (1, 1);
        assert_eq!(srv_buffer(&wide).first_element, 1 << 32 | 1);
    }

    /// victory-gpu sampler.rs `console_descriptions_decode`: bilinear
    /// magnification, point minification, linear mips, clamp, max LOD 1000;
    /// a less-or-equal test makes a comparison sampler, never does not.
    #[test]
    fn vk_cpu_console_sampler_decodes() {
        let mut w = [0u32; 27];
        w[1] = 1;
        w[2] = 0;
        w[3] = 2;
        w[6..9].copy_from_slice(&[3, 3, 3]);
        w[10] = 1000.0f32.to_bits();
        let s = console_sampler(&w);
        assert!(!s.min_linear && s.mag_linear && s.mip_linear && !s.anisotropic);
        assert_eq!(s.reduction, Reduction::Standard);
        assert_eq!(s.address, [3, 3, 3]);
        assert_eq!(s.max_lod, 1000.0);
        assert_eq!(s.max_anisotropy, 1);
        w[16] = 4;
        let s = console_sampler(&w);
        assert_eq!(s.reduction, Reduction::Comparison);
        assert_eq!(s.comparison, 4);
        w[16] = 1;
        let s = console_sampler(&w);
        assert_eq!(s.reduction, Reduction::Standard);
        // No comparison word at all still names function 1 (never).
        w[16] = 0;
        assert_eq!(console_sampler(&w).comparison, 1);
    }

    /// sampler.rs `Fields::host`: anisotropy clamps to 1..=16 and only
    /// applies to anisotropic filters; min/max modes win over a comparison;
    /// no mip filter samples mip 0 only.
    #[test]
    fn vk_cpu_console_sampler_edge_cases() {
        let mut w = [0u32; 27];
        w[1] = 3; // anisotropic bilinear
        w[3] = 0; // no mips
        w[9] = 2.0f32.to_bits();
        w[10] = 9.0f32.to_bits();
        w[13] = 40;
        w[16] = 4;
        w[5] = 1; // minimum
        let s = console_sampler(&w);
        assert!(s.anisotropic && s.mag_linear && !s.min_linear);
        assert_eq!(s.max_anisotropy, 16);
        assert_eq!(s.reduction, Reduction::Minimum);
        assert_eq!((s.min_lod, s.max_lod), (2.0, 2.0));
        w[5] = 2;
        assert_eq!(console_sampler(&w).reduction, Reduction::Maximum);
        w[13] = 0;
        assert_eq!(console_sampler(&w).max_anisotropy, 1);
        w[1] = 1;
        w[13] = 8;
        assert_eq!(console_sampler(&w).max_anisotropy, 1);
        // The border color is words 17-20.
        w[17..21].copy_from_slice(&[1.0f32.to_bits(), 0, 0, 0.5f32.to_bits()]);
        assert_eq!(console_sampler(&w).border, [1.0, 0.0, 0.0, 0.5]);
    }
}
