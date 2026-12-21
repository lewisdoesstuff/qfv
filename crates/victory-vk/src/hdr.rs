//! Native HDR10 output (Wave B): the colour math the flip's HDR10 paths
//! share, on the CPU (the stats overlay's boxes on a PQ swapchain, the
//! `capture=true` PNG of a PQ frame) and in the flip's HDR composite program
//! (`device::composite`, whose GLSL mirrors these functions).
//!
//! - A title told HDR is enabled (`XDisplayTryEnableHdrMode`, victory-hle)
//!   presents its scene as R10G10B10A2 in `DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020`
//!   (SMPTE ST.2084 "PQ" over BT.2020 primaries, 1.0 = 10000 nits) and its
//!   interface plane, if any, in `DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709`
//!   (SDR sRGB, premultiplied alpha).
//! - The swapchain follows the scene plane: HDR10 (`A2B10G10R10` with
//!   `VK_COLOR_SPACE_HDR10_ST2084_EXT`) while the scene is PQ and the
//!   surface has it, SDR (`B8G8R8A8` sRGB) otherwise
//!   (`device::present::pick_format`).
//! - SDR content on a PQ swapchain (the interface plane, the overlay) is
//!   placed at a paper white (`VICTORY_HDR_PAPER_WHITE`, default 150 nits,
//!   80..=500): sRGB decoded to linear BT.709, the BT.709 -> BT.2020 matrix,
//!   scaled by paper white / 10000, PQ-encoded.
//!
//! Constants: ST.2084 (SMPTE 2014) and ITU-R BT.2087 (the BT.709 -> BT.2020
//! matrix, rounded as in BT.2087 table 2 / the DirectX HDR samples).

/// `DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709`: an SDR plane.
pub const COLOR_SPACE_SDR: u32 = 0;
/// `DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020`: an HDR10 (PQ) plane.
pub const COLOR_SPACE_HDR10: u32 = 12;

/// Whether a plane in DXGI colour space `cs` is HDR10 (PQ over BT.2020).
pub fn is_hdr10(cs: u32) -> bool {
    cs == COLOR_SPACE_HDR10
}

/// Nits that PQ's 1.0 stands for.
pub const PQ_MAX_NITS: f32 = 10000.0;

/// The display's levels for an HDR10 swapchain: its luminance (the HDR
/// metadata, `vkSetHdrMetadataEXT`) and the paper white SDR content is
/// placed at.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HdrLevels {
    pub min_nits: f32,
    pub max_nits: f32,
    pub max_full_frame_nits: f32,
    pub paper_white_nits: f32,
    /// Set the swapchain's HDR metadata (`VK_EXT_hdr_metadata`;
    /// `VICTORY_HDR_METADATA=0` off).
    pub metadata: bool,
}

impl Default for HdrLevels {
    fn default() -> Self {
        HdrLevels {
            min_nits: 0.001,
            max_nits: 1000.0,
            max_full_frame_nits: 1000.0,
            paper_white_nits: PAPER_WHITE_DEFAULT,
            metadata: true,
        }
    }
}

/// Paper white's default, nits.
pub const PAPER_WHITE_DEFAULT: f32 = 150.0;
/// Paper white's range, nits.
pub const PAPER_WHITE_RANGE: std::ops::RangeInclusive<f32> = 80.0..=500.0;

/// `VICTORY_HDR_PAPER_WHITE`'s value as nits: unset or not a number gives
/// [`PAPER_WHITE_DEFAULT`]; a number is kept in [`PAPER_WHITE_RANGE`].
pub fn paper_white_from(env: Option<&str>) -> f32 {
    match env.and_then(|v| v.trim().parse::<f32>().ok()) {
        Some(n) if n.is_finite() => n.clamp(*PAPER_WHITE_RANGE.start(), *PAPER_WHITE_RANGE.end()),
        _ => PAPER_WHITE_DEFAULT,
    }
}

/// [`paper_white_from`] of `VICTORY_HDR_PAPER_WHITE`, read once and
/// overridable live by [`set_paper_white`].
static PAPER_WHITE_BITS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);

pub fn paper_white() -> f32 {
    use std::sync::atomic::Ordering::Relaxed;
    let bits = PAPER_WHITE_BITS.load(Relaxed);
    if bits != u32::MAX {
        return f32::from_bits(bits);
    }
    let init = paper_white_from(std::env::var("VICTORY_HDR_PAPER_WHITE").ok().as_deref());
    let init_bits = init.to_bits();
    match PAPER_WHITE_BITS.compare_exchange(u32::MAX, init_bits, Relaxed, Relaxed) {
        Ok(_) => init,
        Err(now) => f32::from_bits(now),
    }
}

/// Overrides the HDR paper white level live (clamped to [`PAPER_WHITE_RANGE`]).
pub fn set_paper_white(nits: f32) {
    if !nits.is_finite() {
        return;
    }
    let clamped = nits.clamp(*PAPER_WHITE_RANGE.start(), *PAPER_WHITE_RANGE.end());
    PAPER_WHITE_BITS.store(clamped.to_bits(), std::sync::atomic::Ordering::Relaxed);
}

/// The swapchain's HDR metadata is set (`VICTORY_HDR_METADATA`, on; `=0`
/// off). Read once.
pub fn metadata_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("VICTORY_HDR_METADATA").is_ok_and(|v| v.trim() == "0"))
}

const M1: f32 = 2610.0 / 16384.0;
const M2: f32 = 2523.0 / 4096.0 * 128.0;
const C1: f32 = 3424.0 / 4096.0;
const C2: f32 = 2413.0 / 4096.0 * 32.0;
const C3: f32 = 2392.0 / 4096.0 * 32.0;

/// ST.2084 inverse EOTF: linear light (1.0 = 10000 nits; clamped to
/// `[0, 1]`) to its PQ code value in `[0, 1]`.
pub fn pq_encode(linear: f32) -> f32 {
    let l = if linear.is_nan() {
        0.0
    } else {
        linear.clamp(0.0, 1.0)
    };
    let lp = l.powf(M1);
    ((C1 + C2 * lp) / (1.0 + C3 * lp)).powf(M2)
}

/// ST.2084 EOTF: a PQ code value (clamped to `[0, 1]`) to linear light
/// (1.0 = 10000 nits).
pub fn pq_decode(code: f32) -> f32 {
    let e = if code.is_nan() {
        0.0
    } else {
        code.clamp(0.0, 1.0)
    };
    let ep = e.powf(1.0 / M2);
    ((ep - C1).max(0.0) / (C2 - C3 * ep)).powf(1.0 / M1)
}

/// The sRGB transfer function's decode (IEC 61966-2-1), `[0, 1]` to linear.
pub fn srgb_decode(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// The sRGB transfer function's encode, linear `[0, 1]` to sRGB.
pub fn srgb_encode(l: f32) -> f32 {
    let l = if l.is_nan() { 0.0 } else { l.clamp(0.0, 1.0) };
    if l <= 0.003_130_8 {
        l * 12.92
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    }
}

/// Linear BT.709 RGB to linear BT.2020 RGB (rows: R, G, B out).
pub const BT709_TO_BT2020: [[f32; 3]; 3] = [
    [0.627_404, 0.329_282, 0.043_314],
    [0.069_097, 0.919_540, 0.011_361],
    [0.016_392, 0.088_013, 0.895_595],
];

/// Linear BT.2020 RGB to linear BT.709 RGB (the inverse of
/// [`BT709_TO_BT2020`]).
#[allow(clippy::excessive_precision)]
pub const BT2020_TO_BT709: [[f32; 3]; 3] = [
    [1.660_491, -0.587_641, -0.072_850],
    [-0.124_550, 1.132_900, -0.008_349],
    [-0.018_151, -0.100_579, 1.118_730],
];

/// `m * v`.
pub fn mul(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// Where the tone curve stops being the identity ([`shoulder`]).
pub const SHOULDER_KNEE: f32 = 0.75;

/// A simple shoulder for showing HDR light on SDR (in units of paper
/// white, 1.0 = SDR white): the identity up to [`SHOULDER_KNEE`], then an
/// exponential approach to 1.0 with the same slope at the knee (so it is
/// smooth there and never clips). Negative and NaN are 0.
pub fn shoulder(x: f32) -> f32 {
    if x.is_nan() || x <= 0.0 {
        return 0.0;
    }
    if x <= SHOULDER_KNEE {
        return x;
    }
    let span = 1.0 - SHOULDER_KNEE;
    SHOULDER_KNEE + span * (1.0 - (-(x - SHOULDER_KNEE) / span).exp())
}

/// A code value in `[0, 1]` as 10 bits, rounded.
fn ten(v: f32) -> u32 {
    (v.clamp(0.0, 1.0) * 1023.0 + 0.5) as u32
}

/// Packs PQ code values `rgb` (each `[0, 1]`) and 2-bit alpha `a2` as one
/// `A2B10G10R10_UNORM_PACK32` texel (R in the low bits), or with `a2r` as
/// `A2R10G10B10_UNORM_PACK32` (B in the low bits).
pub fn pack10(rgb: [f32; 3], a2: u32, a2r: bool) -> u32 {
    let [r, g, b] = rgb.map(ten);
    let (lo, hi) = if a2r { (b, r) } else { (r, b) };
    lo | (g << 10) | (hi << 20) | ((a2 & 3) << 30)
}

/// The code values of a packed texel (the inverse of [`pack10`]), `[r, g,
/// b]` in `[0, 1]` and the 2-bit alpha.
pub fn unpack10(texel: u32, a2r: bool) -> ([f32; 3], u32) {
    let lo = (texel & 0x3ff) as f32 / 1023.0;
    let g = ((texel >> 10) & 0x3ff) as f32 / 1023.0;
    let hi = ((texel >> 20) & 0x3ff) as f32 / 1023.0;
    let rgb = if a2r { [hi, g, lo] } else { [lo, g, hi] };
    (rgb, texel >> 30)
}

/// One SDR sRGB colour (`[r, g, b]` encoded, `[0, 1]`) as PQ code values
/// at `paper_nits`: sRGB to linear BT.709, to BT.2020, scaled by paper
/// white, PQ-encoded.
pub fn sdr_to_pq(rgb: [f32; 3], paper_nits: f32) -> [f32; 3] {
    let lin = mul(&BT709_TO_BT2020, rgb.map(srgb_decode));
    lin.map(|c| pq_encode(c.max(0.0) * paper_nits / PQ_MAX_NITS))
}

/// Whether `format` is one of the 10-bit formats an HDR10 swapchain has
/// (`A2B10G10R10` or `A2R10G10B10`, UNORM).
pub fn ten_bit(format: ash::vk::Format) -> bool {
    matches!(
        format,
        ash::vk::Format::A2B10G10R10_UNORM_PACK32 | ash::vk::Format::A2R10G10B10_UNORM_PACK32
    )
}

/// The stats overlay's boxes (B8G8R8A8 sRGB texels, drawn on the CPU) as
/// texels of an HDR10 swapchain: each colour placed at paper white
/// ([`sdr_to_pq`]), alpha 255 as 3. The overlay draws few colours, so the
/// conversions are cached by texel (direct-mapped).
pub struct OverlayPq {
    paper_nits: f32,
    a2r: bool,
    /// `(BGRA8 texel, converted texel)`; a key of `u64::MAX` is empty.
    cache: Vec<(u64, u32)>,
}

/// Cached texels of [`OverlayPq`] (a power of two).
const OVERLAY_CACHE: usize = 1024;

impl OverlayPq {
    /// For a swapchain of `format`: `None` unless it is a 10-bit one.
    pub fn new(format: ash::vk::Format, paper_nits: f32) -> Option<OverlayPq> {
        let a2r = match format {
            ash::vk::Format::A2B10G10R10_UNORM_PACK32 => false,
            ash::vk::Format::A2R10G10B10_UNORM_PACK32 => true,
            _ => return None,
        };
        Some(OverlayPq {
            paper_nits,
            a2r,
            cache: vec![(u64::MAX, 0); OVERLAY_CACHE],
        })
    }

    /// The swapchain texel for one BGRA8 overlay texel.
    pub fn texel(&mut self, bgra: [u8; 4]) -> u32 {
        let key = u32::from_le_bytes(bgra);
        let slot = (key.wrapping_mul(0x9e37_79b1) >> 22) as usize & (OVERLAY_CACHE - 1);
        let (k, v) = self.cache[slot];
        if k == u64::from(key) {
            return v;
        }
        let rgb = [bgra[2], bgra[1], bgra[0]].map(|c| f32::from(c) / 255.0);
        let a2 = (u32::from(bgra[3]) * 3 + 127) / 255;
        let v = pack10(sdr_to_pq(rgb, self.paper_nits), a2, self.a2r);
        self.cache[slot] = (u64::from(key), v);
        v
    }

    /// [`OverlayPq::convert`] in place: each BGRA8 texel of the box
    /// replaced by its swapchain texel.
    pub fn convert_in_place(&mut self, bytes: &mut [u8], pitch: usize, width: usize, rows: usize) {
        for row in 0..rows {
            let at = row * pitch;
            let end = at + width * 4;
            if end > bytes.len() {
                break;
            }
            for t in bytes[at..end].chunks_exact_mut(4) {
                let v = self.texel([t[0], t[1], t[2], t[3]]);
                t.copy_from_slice(&v.to_le_bytes());
            }
        }
    }

    /// The swapchain format this converts for.
    pub fn format(&self) -> ash::vk::Format {
        if self.a2r {
            ash::vk::Format::A2R10G10B10_UNORM_PACK32
        } else {
            ash::vk::Format::A2B10G10R10_UNORM_PACK32
        }
    }

    /// Paper white, nits.
    pub fn paper_nits(&self) -> f32 {
        self.paper_nits
    }

    /// Converts `rows` rows of `width` texels, `pitch` bytes apart, from
    /// `src` (BGRA8) into `dst` (the swapchain's 10-bit texels, same layout).
    /// Rows or texels past either slice's end are left out.
    pub fn convert(&mut self, src: &[u8], dst: &mut [u8], pitch: usize, width: usize, rows: usize) {
        for row in 0..rows {
            let at = row * pitch;
            let end = at + width * 4;
            if end > src.len() || end > dst.len() {
                break;
            }
            for (s, d) in src[at..end]
                .chunks_exact(4)
                .zip(dst[at..end].chunks_exact_mut(4))
            {
                let v = self.texel([s[0], s[1], s[2], s[3]]);
                d.copy_from_slice(&v.to_le_bytes());
            }
        }
    }
}

/// PQ HDR10 texels as SDR sRGB for a PNG (`capture=true` of a PQ frame):
/// PQ decoded to nits, BT.2020 to BT.709, in units of paper white,
/// [`shoulder`], sRGB-encoded. One decode per 10-bit code (a table).
pub struct PqToSdr {
    /// Linear light per 10-bit code, in units of paper white.
    decode: Vec<f32>,
    a2r: bool,
}

impl PqToSdr {
    /// For texels of `format`: `None` unless it is a 10-bit one.
    pub fn new(format: ash::vk::Format, paper_nits: f32) -> Option<PqToSdr> {
        let a2r = match format {
            ash::vk::Format::A2B10G10R10_UNORM_PACK32 => false,
            ash::vk::Format::A2R10G10B10_UNORM_PACK32 => true,
            _ => return None,
        };
        let scale = PQ_MAX_NITS / paper_nits.max(1.0);
        Some(PqToSdr {
            decode: (0..1024)
                .map(|c| pq_decode(c as f32 / 1023.0) * scale)
                .collect(),
            a2r,
        })
    }

    /// One packed texel as `[r, g, b, 255]` sRGB.
    pub fn texel(&self, texel: u32) -> [u8; 4] {
        let lo = self.decode[(texel & 0x3ff) as usize];
        let g = self.decode[((texel >> 10) & 0x3ff) as usize];
        let hi = self.decode[((texel >> 20) & 0x3ff) as usize];
        let rgb2020 = if self.a2r { [hi, g, lo] } else { [lo, g, hi] };
        let rgb = mul(&BT2020_TO_BT709, rgb2020);
        let byte = |c: f32| (srgb_encode(shoulder(c)) * 255.0 + 0.5) as u8;
        [byte(rgb[0]), byte(rgb[1]), byte(rgb[2]), 255]
    }

    /// Tight little-endian texels as RGBA8 rows.
    pub fn convert(&self, bytes: &[u8]) -> Vec<u8> {
        bytes
            .chunks_exact(4)
            .flat_map(|t| self.texel(u32::from_le_bytes([t[0], t[1], t[2], t[3]])))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk;

    fn close(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol
    }

    /// ST.2084's anchors, and encode/decode round trips over 1e-5..10000
    /// nits to well under a 10-bit step (and to 0.1 % in light).
    #[test]
    fn vk_cpu_pq_encode_decode_round_trip() {
        assert_eq!(pq_encode(0.0), C1.powf(M2));
        assert!(pq_encode(0.0) < 1e-6);
        assert!(close(pq_encode(1.0), 1.0, 1e-6));
        // Published anchors: 100 nits ~ 0.5081, 1000 nits ~ 0.7518, 203
        // nits (BT.2408 reference white) ~ 0.5807.
        assert!(close(pq_encode(100.0 / PQ_MAX_NITS), 0.5081, 5e-4));
        assert!(close(pq_encode(1000.0 / PQ_MAX_NITS), 0.7518, 5e-4));
        assert!(close(pq_encode(203.0 / PQ_MAX_NITS), 0.5807, 5e-4));
        let mut nits = 1e-5f32;
        while nits <= PQ_MAX_NITS {
            let l = nits / PQ_MAX_NITS;
            let e = pq_encode(l);
            let back = pq_decode(e);
            assert!(
                (back - l).abs() <= l * 1e-3 + 1e-9,
                "{nits} nits: {e} -> {}",
                back * PQ_MAX_NITS
            );
            // A 10-bit code of `e` decodes within one code of `e`.
            let code = (e * 1023.0).round() / 1023.0;
            assert!((pq_encode(pq_decode(code)) - code).abs() < 0.5 / 1023.0);
            nits *= 1.37;
        }
        // Monotonic over every 10-bit code.
        let mut last = -1.0;
        for c in 0..1024 {
            let l = pq_decode(c as f32 / 1023.0);
            assert!(l > last || (c == 0 && l == 0.0), "code {c}");
            last = l;
        }
        // Out of range and NaN are clamped.
        assert_eq!(pq_encode(f32::NAN), pq_encode(0.0));
        assert_eq!(pq_encode(2.0), pq_encode(1.0));
        assert_eq!(pq_decode(-1.0), 0.0);
    }

    /// The two matrices are inverses; white stays white (each row of the
    /// forward matrix sums to 1); pure BT.709 primaries land inside BT.2020.
    #[test]
    fn vk_cpu_bt709_to_bt2020_is_exact_enough() {
        for (i, row) in BT709_TO_BT2020.iter().enumerate() {
            assert!(close(row.iter().sum::<f32>(), 1.0, 2e-5), "row {i}");
        }
        for i in 0..3 {
            let mut e = [0.0; 3];
            e[i] = 1.0;
            let there = mul(&BT709_TO_BT2020, e);
            assert!(there.iter().all(|&c| (0.0..=1.0).contains(&c)));
            let back = mul(&BT2020_TO_BT709, there);
            for (j, &c) in back.iter().enumerate() {
                assert!(close(c, e[j], 2e-4), "{i}: {back:?}");
            }
        }
        let grey = mul(&BT709_TO_BT2020, [0.5; 3]);
        assert!(grey.iter().all(|&c| close(c, 0.5, 1e-5)));
    }

    /// SDR white lands at paper white, black at PQ's zero, and the round
    /// trip through PQ and the inverse matrix gives the SDR colour back.
    #[test]
    fn vk_cpu_sdr_colours_land_at_paper_white() {
        let white = sdr_to_pq([1.0; 3], 150.0);
        let want = pq_encode(150.0 / PQ_MAX_NITS);
        assert!(white.iter().all(|&c| close(c, want, 1e-5)), "{white:?}");
        let black = sdr_to_pq([0.0; 3], 150.0);
        assert!(black.iter().all(|&c| c < 1e-6));
        for rgb in [[0.25, 0.5, 0.75], [1.0, 0.0, 0.0], [0.1, 0.9, 0.3]] {
            let pq = sdr_to_pq(rgb, 203.0);
            let lin2020 = pq.map(|c| pq_decode(c) * PQ_MAX_NITS / 203.0);
            let lin709 = mul(&BT2020_TO_BT709, lin2020);
            for (i, &c) in lin709.iter().enumerate() {
                assert!(close(srgb_encode(c), rgb[i], 2e-3), "{rgb:?}: {lin709:?}");
            }
        }
        assert_eq!(paper_white_from(None), 150.0);
        assert_eq!(paper_white_from(Some(" 203 ")), 203.0);
        assert_eq!(paper_white_from(Some("10")), 80.0);
        assert_eq!(paper_white_from(Some("9000")), 500.0);
        assert_eq!(paper_white_from(Some("nan")), 150.0);
        assert_eq!(paper_white_from(Some("bright")), 150.0);
    }

    #[test]
    fn vk_cpu_pack10_both_orders() {
        let t = pack10([1.0, 0.5, 0.0], 3, false);
        assert_eq!(t & 0x3ff, 1023);
        assert_eq!((t >> 10) & 0x3ff, 512);
        assert_eq!((t >> 20) & 0x3ff, 0);
        assert_eq!(t >> 30, 3);
        let t2 = pack10([1.0, 0.5, 0.0], 3, true);
        assert_eq!(t2 & 0x3ff, 0);
        assert_eq!((t2 >> 20) & 0x3ff, 1023);
        for a2r in [false, true] {
            let (rgb, a) = unpack10(pack10([0.25, 0.5, 0.75], 2, a2r), a2r);
            assert_eq!(a, 2);
            for (got, want) in rgb.iter().zip([0.25, 0.5, 0.75]) {
                assert!(close(*got, want, 0.5 / 1023.0));
            }
        }
    }

    /// The overlay's BGRA8 boxes on a PQ swapchain: white at paper white,
    /// the cache gives what a fresh conversion gives, rows past the end left
    /// alone; only 10-bit formats convert.
    #[test]
    fn vk_cpu_overlay_boxes_convert_to_pq() {
        assert!(OverlayPq::new(vk::Format::B8G8R8A8_UNORM, 150.0).is_none());
        let mut c = OverlayPq::new(vk::Format::A2B10G10R10_UNORM_PACK32, 150.0).unwrap();
        let white = c.texel([255, 255, 255, 255]);
        let code = ten(pq_encode(150.0 / PQ_MAX_NITS));
        assert_eq!(white, code | (code << 10) | (code << 20) | (3 << 30));
        assert_eq!(c.texel([0, 0, 0, 255]) & 0x3fff_ffff, 0);
        // Blue in BGRA order is the B channel: high bits in A2B10G10R10.
        let blue = c.texel([255, 0, 0, 255]);
        assert!((blue >> 20) & 0x3ff > (blue & 0x3ff));
        let mut fresh = OverlayPq::new(vk::Format::A2B10G10R10_UNORM_PACK32, 150.0).unwrap();
        for i in 0..4000u32 {
            let px = (i.wrapping_mul(2_654_435_761)).to_le_bytes();
            let first = c.texel(px);
            assert_eq!(first, c.texel(px));
            assert_eq!(first, fresh.texel(px));
        }
        // Two rows of 2 texels, pitch 12 (a 4-byte gap each row).
        let src: Vec<u8> = [255u8, 255, 255, 255].repeat(6);
        let mut dst = vec![0xaau8; 24];
        c.convert(&src, &mut dst, 12, 2, 3);
        // In place: the same texels, the gaps untouched.
        let mut same = src.clone();
        same[8..12].copy_from_slice(&[0xaa; 4]);
        same[20..24].copy_from_slice(&[0xaa; 4]);
        c.convert_in_place(&mut same, 12, 2, 3);
        assert_eq!(same, dst);
        assert_eq!(c.format(), vk::Format::A2B10G10R10_UNORM_PACK32);
        for row in 0..2 {
            for x in 0..2 {
                let at = row * 12 + x * 4;
                assert_eq!(
                    u32::from_le_bytes([dst[at], dst[at + 1], dst[at + 2], dst[at + 3]]),
                    white
                );
            }
            assert_eq!(&dst[row * 12 + 8..row * 12 + 12], &[0xaa; 4], "the gap");
        }
    }

    /// A PQ frame's capture: paper white near SDR white (the shoulder at 1),
    /// black black, and brighter than paper white never clips past 255 nor
    /// darkens; SDR greys under the knee come back as they went in.
    #[test]
    fn vk_cpu_pq_capture_tonemaps_to_srgb() {
        assert!(PqToSdr::new(vk::Format::R8G8B8A8_UNORM, 150.0).is_none());
        let t = PqToSdr::new(vk::Format::A2B10G10R10_UNORM_PACK32, 150.0).unwrap();
        let px = |nits: f32| {
            let c = pq_encode(nits / PQ_MAX_NITS);
            t.texel(pack10([c; 3], 3, false))
        };
        assert_eq!(px(0.0), [0, 0, 0, 255]);
        let white = px(150.0);
        let want = (srgb_encode(shoulder(1.0)) * 255.0 + 0.5) as u8;
        assert!(
            white[..3].iter().all(|&c| c.abs_diff(want) <= 2),
            "{white:?}"
        );
        let mut last = 0;
        for nits in [
            1.0, 10.0, 50.0, 100.0, 150.0, 400.0, 1000.0, 4000.0, 10000.0,
        ] {
            let p = px(nits);
            assert!(p[0] >= last, "{nits}: {p:?}");
            last = p[0];
        }
        // An SDR grey under the knee, through paper white, comes back.
        let grey = sdr_to_pq([0.5; 3], 150.0);
        let back = t.texel(pack10(grey, 3, false));
        assert!(back[..3].iter().all(|&c| c.abs_diff(128) <= 2), "{back:?}");
        assert_eq!(t.convert(&pack10(grey, 3, false).to_le_bytes()).len(), 4);
        // The shoulder: continuous, increasing, below 1.
        assert_eq!(shoulder(0.5), 0.5);
        assert!(close(
            shoulder(SHOULDER_KNEE + 1e-4),
            SHOULDER_KNEE + 1e-4,
            1e-6
        ));
        assert!(shoulder(100.0) <= 1.0 && shoulder(100.0) > 0.99);
        assert_eq!(shoulder(f32::NAN), 0.0);
    }
}
