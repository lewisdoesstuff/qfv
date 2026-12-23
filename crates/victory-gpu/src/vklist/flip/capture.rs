//! Captures: textures read back once the card has passed their work, as RGBA8
//! and raw.

use super::*;

// ---- the capture ------------------------------------------------------

/// Bytes a texel of `format` takes in a read-back, for the formats the
/// capture converts: R8G8B8A8, B8G8R8A8 (UNORM and sRGB), R10G10B10A2 and
/// R16G16B16A16_FLOAT. Any other is not saved.
pub(in crate::vklist) fn texel_bytes(format: vk::Format) -> Option<u32> {
    use vk::Format as F;
    match format {
        F::R8G8B8A8_UNORM
        | F::R8G8B8A8_SRGB
        | F::B8G8R8A8_UNORM
        | F::B8G8R8A8_SRGB
        | F::A2B10G10R10_UNORM_PACK32
        | F::B10G11R11_UFLOAT_PACK32
        | F::R16G16_SFLOAT
        | F::R32_SFLOAT
        | F::R32_UINT => Some(4),
        F::R8_UINT | F::R8_UNORM => Some(1),
        F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT => Some(4),
        F::R16_SFLOAT => Some(2),
        F::R16G16B16A16_SFLOAT | F::R32G32_UINT => Some(8),
        _ => None,
    }
}

/// A half float as a float.
pub(super) fn half_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((h >> 10) & 0x1f);
    let mantissa = f32::from(h & 0x3ff);
    match exponent {
        0 => sign * mantissa * 2f32.powi(-24),
        0x1f if mantissa == 0.0 => sign * f32::INFINITY,
        0x1f => f32::NAN,
        e => sign * (1.0 + mantissa / 1024.0) * 2f32.powi(e - 15),
    }
}

/// A float in `[0, 1]` as 8 bits (rounded; anything else clamped, NaN 0).
pub(super) fn unorm8(v: f32) -> u8 {
    if v.is_nan() {
        0
    } else {
        (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
    }
}

/// The tight rows `bytes` of texels of `format` as RGBA8 (R8G8B8A8) rows; `None` for a format
/// the capture does not convert.
pub(in crate::vklist) fn to_rgba8(format: vk::Format, bytes: &[u8]) -> Option<Vec<u8>> {
    use vk::Format as F;
    let texel = texel_bytes(format)? as usize;
    let texels = bytes.chunks_exact(texel);
    Some(match format {
        F::R8G8B8A8_UNORM | F::R8G8B8A8_SRGB => bytes[..texels.len() * 4].to_vec(),
        F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB => {
            texels.flat_map(|t| [t[2], t[1], t[0], t[3]]).collect()
        }
        F::A2B10G10R10_UNORM_PACK32 => texels
            .flat_map(|t| {
                let v = u32::from_le_bytes([t[0], t[1], t[2], t[3]]);
                let ten = |shift: u32| (((v >> shift) & 0x3ff) * 255 + 511) / 1023;
                [
                    ten(0) as u8,
                    ten(10) as u8,
                    ten(20) as u8,
                    ((v >> 30) * 85) as u8,
                ]
            })
            .collect(),
        // Main 12-03 (run 1222: the lighting's half-res buffers are B10G11R11).
        F::B10G11R11_UFLOAT_PACK32 => texels
            .flat_map(|t| {
                let v = u32::from_le_bytes([t[0], t[1], t[2], t[3]]);
                // An unsigned small float: `bits` of mantissa, 5 of exponent.
                let small = |x: u32, bits: u32| {
                    let (e, m) = ((x >> bits) & 31, (x & ((1 << bits) - 1)) as f32);
                    let one = (1u32 << bits) as f32;
                    let f = match e {
                        0 => m / one * 2f32.powi(-14),
                        31 => f32::INFINITY,
                        e => (1.0 + m / one) * 2f32.powi(e as i32 - 15),
                    };
                    unorm8(f)
                };
                [
                    small(v & 0x7ff, 6),
                    small((v >> 11) & 0x7ff, 6),
                    small(v >> 22, 5),
                    255,
                ]
            })
            .collect(),
        // Main 12-03 (run 1226): the sky LUTs are R32_UINT the title writes
        // packed R9G9B9E5 and reads cast; shown as that.
        F::R32_UINT => texels
            .flat_map(|t| {
                let v = u32::from_le_bytes([t[0], t[1], t[2], t[3]]);
                let scale = 2f32.powi((v >> 27) as i32 - 15 - 9);
                let c = |shift: u32| unorm8(((v >> shift) & 0x1ff) as f32 * scale);
                [c(0), c(9), c(18), 255]
            })
            .collect(),
        // Main 12-04 (run 1272): depth (the DEPTH aspect, reversed Z), stretched.
        F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT => texels
            .flat_map(|t| {
                let d = f32::from_le_bytes([t[0], t[1], t[2], t[3]]);
                let c = unorm8(d.max(0.0).powf(0.25));
                [c, c, c, 255]
            })
            .collect(),
        // Main 12-04 (run 1272): the water tile mask that gates GI is R8_UINT;
        // any nonzero texel shows white.
        F::R8_UINT => texels
            .flat_map(|t| {
                let c = if t[0] != 0 { 255 } else { 0 };
                [c, c, c, 255]
            })
            .collect(),
        // `VICTORY_VK_CAPTURE_TARGET_IDS`: a grayscale byte as itself.
        F::R8_UNORM => texels.flat_map(|t| [t[0], t[0], t[0], 255]).collect(),
        // `VICTORY_VK_CAPTURE_TARGET_IDS`: a `[lo, hi]` pair of words (the
        // visibility buffer); R and G the top two bytes of `hi`, B any bit
        // set. The exact words go to a `.bin` beside it ([`save_raw`]).
        F::R32G32_UINT => texels
            .flat_map(|t| {
                let lo = u32::from_le_bytes([t[0], t[1], t[2], t[3]]);
                let hi = u32::from_le_bytes([t[4], t[5], t[6], t[7]]);
                let any = if lo != 0 || hi != 0 { 255 } else { 0 };
                [
                    ((hi >> 24) & 0xff) as u8,
                    ((hi >> 16) & 0xff) as u8,
                    any,
                    255,
                ]
            })
            .collect(),
        F::R16_SFLOAT => texels
            .flat_map(|t| {
                let c = unorm8(half_to_f32(u16::from_le_bytes([t[0], t[1]])));
                [c, c, c, 255]
            })
            .collect(),
        F::R16G16_SFLOAT => texels
            .flat_map(|t| {
                let c =
                    |i: usize| unorm8(half_to_f32(u16::from_le_bytes([t[2 * i], t[2 * i + 1]])));
                [c(0), c(1), 0, 255]
            })
            .collect(),
        F::R32_SFLOAT => texels
            .flat_map(|t| {
                let c = unorm8(f32::from_le_bytes([t[0], t[1], t[2], t[3]]));
                [c, c, c, 255]
            })
            .collect(),
        F::R16G16B16A16_SFLOAT => texels
            .flat_map(|t| {
                let c =
                    |i: usize| unorm8(half_to_f32(u16::from_le_bytes([t[2 * i], t[2 * i + 1]])));
                [c(0), c(1), c(2), c(3)]
            })
            .collect(),
        _ => return None,
    })
}

/// Reads `t` back once `after` has passed and saves it as the D3D12 path
/// saves a frame (`frame-<frame>.png`).
pub(super) fn capture(b: &Backend, t: &VkTexture, after: GpuEpoch, frame: u64, color_space: u32) {
    // Wave B: a PQ (HDR10) frame's raw code values would look washed out
    // in a PNG: decoded to light, tone-mapped and sRGB-encoded instead
    // (`victory_vk::hdr::PqToSdr`, paper white as SDR white).
    let format = t.texture().format;
    let rgba = if victory_vk::hdr::is_hdr10(color_space) && victory_vk::hdr::ten_bit(format) {
        let paper = b
            .hdr
            .map_or_else(crate::hdr::paper_white, |l| l.paper_white_nits);
        read_rgba_raw(b, t, after, frame).and_then(|(_, raw)| {
            victory_vk::hdr::PqToSdr::new(format, paper).map(|c| c.convert(&raw))
        })
    } else {
        read_rgba(b, t, after, frame)
    };
    let Some(rgba) = rgba else {
        return;
    };
    let extent = extent_of(t);
    let (width, height) = (extent.width, extent.height);
    say_texels(&format!("frame-{frame}"), &rgba);
    crate::capture::save(frame, width, height, width as usize * 4, false, &rgba);
    SAVED.fetch_add(1, Relaxed);
    #[cfg(test)]
    tests::keep(frame, width, height, rgba);
}

/// `t`'s first level as RGBA8 once `after` has passed, or `None` (said
/// once per reason).
fn read_rgba(b: &Backend, t: &VkTexture, after: GpuEpoch, frame: u64) -> Option<Vec<u8>> {
    read_rgba_raw(b, t, after, frame).map(|e| e.0)
}

/// [`read_rgba`], and the read-back's exact bytes too.
fn read_rgba_raw(
    b: &Backend,
    t: &VkTexture,
    after: GpuEpoch,
    frame: u64,
) -> Option<(Vec<u8>, Vec<u8>)> {
    let tex = t.texture();
    let extent = extent_of(t);
    let (width, height) = (extent.width, extent.height);
    if !flat(t) || width == 0 || height == 0 {
        not_saved("the source is not a flat single-sample image");
        return None;
    }
    let Some(texel) = texel_bytes(tex.format) else {
        not_saved("the source's format is not converted");
        return None;
    };
    let bytes = match b.read_back_aspect(tex.image, extent, texel, after, aspect_of(tex.format)) {
        Ok(bytes) => bytes,
        Err(e) => {
            tracing::warn!(error = %e, frame, "vk: the frame could not be read back");
            not_saved("the read-back failed");
            return None;
        }
    };
    // The raw texels with any bit set (an HDR value too small for 8 bits
    // still counts), per mille.
    let raw_nonzero = bytes
        .chunks_exact(texel as usize)
        .filter(|t| t.iter().any(|b| *b != 0))
        .count() as u64
        * 1000
        / (bytes.len() as u64 / u64::from(texel)).max(1);
    tracing::info!(
        frame,
        raw_nonzero_per_mille = raw_nonzero,
        format = tex.format.as_raw(),
        width,
        height,
        "vk: a read-back's raw texels"
    );
    let Some(rgba) = to_rgba8(tex.format, &bytes) else {
        not_saved("the source's format is not converted");
        return None;
    };
    if rgba.len() != width as usize * height as usize * 4 {
        not_saved("the read-back is short");
        return None;
    }
    Some((rgba, bytes))
}

/// `VICTORY_VK_CAPTURE_TARGET_IDS=a,b,..` (comma-separated decimal texture
/// ids): these textures are read back on every capture frame, also when
/// no draw wrote them (a depth buffer, a UAV). Unset: empty.
pub(crate) fn capture_target_ids() -> &'static [u32] {
    static IDS: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
    IDS.get_or_init(|| {
        std::env::var("VICTORY_VK_CAPTURE_TARGET_IDS")
            .map(|v| v.split(',').filter_map(|s| s.trim().parse().ok()).collect())
            .unwrap_or_default()
    })
}

/// Of a target picked by id, its exact texels beside the picture, no
/// quantisation: `<name>-r32g32u.bin` (`[lo, hi]` words of an R32G32_UINT,
/// little endian) or `<name>-d32f.bin` (`f32` depth), full size, tight rows.
fn save_raw(format: vk::Format, name: &str, bytes: &[u8]) {
    let ext = match format {
        vk::Format::R32G32_UINT => "r32g32u",
        vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT => "d32f",
        _ => return,
    };
    let Some(folder) = crate::capture::folder() else {
        return;
    };
    let path = folder.join(format!("{name}-{ext}.bin"));
    if let Err(e) = std::fs::write(&path, bytes) {
        tracing::warn!(error = %e, path = %path.display(), "vk: the raw texels were not saved");
    }
}

/// Of RGBA8 texels: how many in a thousand have some colour, and how many
/// some alpha.
pub(super) fn texel_share(rgba: &[u8]) -> (u64, u64) {
    let n = (rgba.len() / 4) as u64;
    if n == 0 {
        return (0, 0);
    }
    let (mut colour, mut alpha) = (0u64, 0u64);
    for p in rgba.chunks_exact(4) {
        colour += u64::from(p[0] | p[1] | p[2] != 0);
        alpha += u64::from(p[3] != 0);
    }
    (colour * 1000 / n, alpha * 1000 / n)
}

/// Logs what a read-back holds (run 1117: the presented texture read all
/// zeros, alpha too).
pub(in crate::vklist) fn say_texels(name: &str, rgba: &[u8]) {
    let (colour, alpha) = texel_share(rgba);
    tracing::info!(
        name,
        colour_per_mille = colour,
        alpha_per_mille = alpha,
        "vk: a read-back's texels"
    );
}

/// Run 1117: the presented texture reads zero though drawn into every frame.
/// The three targets drawn most (other than it) are read back beside it as
/// `frame-<n>-t<id>.png`, to tell a black scene from a pass that lost it.
/// Looked up by engine id: a target released since is not read.
pub(super) fn capture_targets(b: &Backend, after: GpuEpoch, frame: u64, me: u64) {
    if crate::capture::in_burst(frame) {
        return;
    }
    let picks: Vec<u64> = {
        let w = writes();
        let Some(m) = w.as_ref() else {
            return;
        };
        // `VICTORY_VK_CAPTURE_TARGETS=n` (main 12-03, run 1217: the G-buffer
        // is whole but the picture dark): the n most-drawn targets this frame
        // drew into (default 3, any frame), each listed in the log.
        static N: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        let n = *N.get_or_init(|| {
            std::env::var("VICTORY_VK_CAPTURE_TARGETS")
                .ok()
                .and_then(|v| v.trim().parse().ok())
        });
        let mut v: Vec<(u64, u64)> = m
            .iter()
            .filter(|(id, e)| **id != me && e.0.is_some())
            .filter(|(_, e)| n.is_none() || e.2[0] + 1 >= frame || e.2[1] + 1 >= frame)
            .map(|(id, e)| (*id, e.1[0]))
            .collect();
        v.sort_by_key(|e| std::cmp::Reverse(e.1));
        if n.is_some() {
            for (id, draws) in &v {
                let e = &m[id];
                let t = e.0.as_ref().expect("filtered on a target");
                tracing::info!(
                    frame,
                    id,
                    draws,
                    clears = e.1[1],
                    copies = e.1[2],
                    dxgi = t.dxgi,
                    width = t.extent.0,
                    height = t.extent.1,
                    "vk: a target this frame drew into"
                );
            }
        }
        let mut picks: Vec<u64> = v.into_iter().take(n.unwrap_or(3)).map(|e| e.0).collect();
        drop(w);
        if uav_targets_on() {
            let (named, rest) = uav_picks(frame);
            for id in named
                .into_iter()
                .chain(rest.into_iter().take(n.unwrap_or(3)))
            {
                if !picks.contains(&id) {
                    picks.push(id);
                }
            }
        }
        picks
    };
    let bakes: Vec<u64> = BAKE_TARGETS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .take(8)
        .copied()
        .collect();
    let ids = capture_target_ids();
    let tagged = picks
        .into_iter()
        .map(|id| (id, "t"))
        .chain(ids.iter().map(|id| u64::from(*id)).map(|id| (id, "t")))
        .chain(bakes.into_iter().map(|id| (id, "bake")));
    let mut done: Vec<u64> = Vec::new();
    for (id, tag) in tagged {
        let Ok(tid) = u32::try_from(id) else {
            continue;
        };
        // An id both picked and named is read once.
        let named = tag == "t" && ids.contains(&tid);
        if named {
            if done.contains(&id) {
                continue;
            }
            done.push(id);
        }
        let Some(t) = crate::vk_tex::global().by_id(victory_mem::TextureId(tid)) else {
            tracing::info!(frame, id, "vk: a drawn target is gone; not read back");
            continue;
        };
        let Some((rgba, bytes)) = read_rgba_raw(b, &t, after, frame) else {
            continue;
        };
        // The title resource object, as the D3D12 dump names its files
        // (`VICTORY_DUMP_TARGETS`: frame-<n>-<i>-0x<object>-...), so the two
        // backends' targets pair up by name.
        let e = extent_of(&t);
        let name = match t.key() {
            crate::vk_tex::TexKey::Resource(o) => format!(
                "frame-{frame}-{tag}{id}-{:#x}-{}x{}-v{}",
                o,
                e.width,
                e.height,
                t.texture().format.as_raw()
            ),
            crate::vk_tex::TexKey::Placed { address, .. }
            | crate::vk_tex::TexKey::Handle(address) => {
                format!(
                    "frame-{frame}-{tag}{id}-p{address:#x}-{}x{}",
                    e.width, e.height
                )
            }
        };
        say_texels(&name, &rgba);
        crate::capture::save_as(&name, e.width, e.height, e.width as usize * 4, false, &rgba);
        if named {
            let raw_name = format!("frame-{frame}-t{id}-{}x{}", e.width, e.height);
            save_raw(t.texture().format, &raw_name, &bytes);
            save_stencil(b, &t, after, frame, &raw_name);
        }
    }
}

/// Mirror hunt (12-19): of a named depth target with stencil, its stencil
/// plane too: `<name>-s8.bin` (one byte a texel, tight rows) and a line of
/// how many texels hold each value.
fn save_stencil(b: &Backend, t: &VkTexture, after: GpuEpoch, frame: u64, name: &str) {
    let tex = t.texture();
    if !matches!(
        tex.format,
        vk::Format::D32_SFLOAT_S8_UINT | vk::Format::D24_UNORM_S8_UINT
    ) || !flat(t)
    {
        return;
    }
    let extent = extent_of(t);
    let bytes = match b.read_back_aspect(tex.image, extent, 1, after, vk::ImageAspectFlags::STENCIL)
    {
        Ok(bytes) => bytes,
        Err(e) => {
            tracing::warn!(error = %e, frame, "vk: a stencil plane could not be read back");
            return;
        }
    };
    let mut counts = [0u64; 256];
    for &v in &bytes {
        counts[usize::from(v)] += 1;
    }
    let values: Vec<(usize, u64)> = (0..256)
        .filter(|&v| counts[v] != 0)
        .map(|v| (v, counts[v]))
        .collect();
    tracing::info!(
        frame,
        name,
        ?values,
        "vk: a stencil plane's values (value, texels)"
    );
    if let Some(folder) = crate::capture::folder() {
        let path = folder.join(format!("{name}-s8.bin"));
        if let Err(e) = std::fs::write(&path, &bytes) {
            tracing::warn!(error = %e, path = %path.display(), "vk: the stencil plane was not saved");
        }
    }
}
