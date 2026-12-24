//! The small textures a logged draw reads, read back and said in floats.

use super::*;

/// r1n: small textures (at most 64x64, one level read) the logged calls
/// named this capture frame, read back at the present and their values said
/// (run 1128: an exposure-like 33x33 texture a dispatch writes every frame).
static SMALL: Mutex<Vec<Arc<VkTexture>>> = Mutex::new(Vec::new());

pub(crate) fn note_small(t: &Arc<VkTexture>) {
    let e = extent_of(t);
    if e.width == 0 || e.height == 0 || e.width > 64 || e.height > 64 {
        return;
    }
    let mut g = SMALL.lock().unwrap_or_else(|e| e.into_inner());
    if g.len() < 16 && !g.iter().any(|s| s.id() == t.id()) {
        g.push(t.clone());
    }
}

/// `VICTORY_DLSS_PROBE=1` (main 12-12, the brightness flicker): at each
/// captured frame, the values of the title's tiny float textures (at most
/// 4x4: its exposure), found again at the first frame of each run of
/// captured frames.
pub(super) fn say_tiny_floats(b: &Backend, after: GpuEpoch, frame: u64) {
    if !crate::streamline::record::probe_on() {
        return;
    }
    static FOUND: Mutex<(u64, Vec<Arc<VkTexture>>)> = Mutex::new((0, Vec::new()));
    let picks = {
        let mut g = FOUND.lock().unwrap_or_else(|e| e.into_inner());
        if g.0 + 1 != frame {
            g.1 = crate::vk_tex::global().tiny_float();
            g.1.sort_by_key(|t| t.id());
            g.1.truncate(48);
            tracing::info!(frame, found = g.1.len(), "DLSS probe: tiny float textures");
        }
        g.0 = frame;
        g.1.clone()
    };
    let mut line = String::new();
    for t in &picks {
        let tex = t.texture();
        let Some(texel) = small_texel(tex.format) else {
            continue;
        };
        let e = extent_of(t);
        let Ok(bytes) = b.read_back_aspect(tex.image, e, texel, after, aspect_of(tex.format))
        else {
            continue;
        };
        let Some(f) = small_floats(tex.format, &bytes) else {
            continue;
        };
        let first: Vec<String> = f.iter().take(8).map(|v| format!("{v:.5}")).collect();
        let _ = std::fmt::Write::write_fmt(
            &mut line,
            format_args!(
                " t{}:{}x{}=[{}]",
                t.id(),
                e.width,
                e.height,
                first.join(",")
            ),
        );
    }
    tracing::info!(frame, "DLSS probe: tiny floats{line}");
    // Their writers, at the first frame of a run of captured frames: UAV
    // dispatches (`VICTORY_VK_UAV_TARGETS=1`) and draws/clears/copies (the
    // alias watch).
    static SAID: Mutex<u64> = Mutex::new(0);
    {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        let next = *said + 1 == frame;
        *said = frame;
        if next {
            return;
        }
    }
    for t in &picks {
        let uav = UAVS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .and_then(|u| u.by_id.get(&t.id()).cloned());
        let rt = writes_detail(t.id());
        tracing::info!(
            frame,
            id = t.id(),
            format = ?t.texture().format,
            uav_dispatches = uav.as_ref().map_or(0, |u| u.0),
            uav_last_frame = uav.as_ref().map_or(0, |u| u.1),
            uav_writers = uav.as_ref().map_or("", |u| u.2.as_str()),
            draws_clears_copies = ?rt.map(|r| r.1),
            last_frames = ?rt.map(|r| r.2),
            "DLSS probe: a tiny float texture's writers"
        );
    }
}

/// Bytes per texel of the formats [`say_small`] decodes.
pub(super) fn small_texel(format: vk::Format) -> Option<u32> {
    use vk::Format as F;
    match format {
        F::R16G16B16A16_SFLOAT | F::R32G32_SFLOAT => Some(8),
        F::R32G32B32A32_SFLOAT => Some(16),
        F::R32_SFLOAT | F::R16G16_SFLOAT | F::R32_UINT | F::B10G11R11_UFLOAT_PACK32 => Some(4),
        F::R16_SFLOAT => Some(2),
        // Capture-only formats (`VICTORY_VK_CAPTURE_TARGET_IDS`): not for the probe.
        F::R32G32_UINT | F::R8_UNORM => None,
        _ => texel_bytes(format),
    }
}

/// The components of `bytes` in `format` as floats (`None`: shown raw).
pub(super) fn small_floats(format: vk::Format, bytes: &[u8]) -> Option<Vec<f32>> {
    use vk::Format as F;
    let halves = || {
        bytes
            .chunks_exact(2)
            .map(|c| half_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()
    };
    let floats = || {
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    match format {
        F::R16G16B16A16_SFLOAT | F::R16G16_SFLOAT | F::R16_SFLOAT => Some(halves()),
        F::R32G32B32A32_SFLOAT | F::R32G32_SFLOAT | F::R32_SFLOAT => Some(floats()),
        _ => None,
    }
}

/// The aspect a read-back copies: depth of a depth image, else colour.
pub(super) fn aspect_of(format: vk::Format) -> vk::ImageAspectFlags {
    match format {
        vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT => vk::ImageAspectFlags::DEPTH,
        _ => vk::ImageAspectFlags::COLOR,
    }
}

/// Reads back and says the small textures noted this frame.
pub(super) fn say_small(b: &Backend, after: GpuEpoch, frame: u64) {
    let picks = std::mem::take(&mut *SMALL.lock().unwrap_or_else(|e| e.into_inner()));
    for t in picks {
        let tex = t.texture();
        let extent = extent_of(&t);
        let Some(texel) = small_texel(tex.format).filter(|_| flat(&t)) else {
            tracing::info!(frame, id = t.id(), format = ?tex.format, "vk: a small texture not read (format or shape)");
            continue;
        };
        let bytes = match b.read_back_aspect(tex.image, extent, texel, after, aspect_of(tex.format))
        {
            Ok(bytes) => bytes,
            Err(e) => {
                tracing::info!(frame, id = t.id(), error = %e, "vk: a small texture's read-back failed");
                continue;
            }
        };
        let per = texel as usize;
        match small_floats(tex.format, &bytes) {
            Some(f) => {
                let comps = f.len() / (bytes.len() / per).max(1);
                let (nan, inf, zero) = (
                    f.iter().filter(|v| v.is_nan()).count(),
                    f.iter().filter(|v| v.is_infinite()).count(),
                    f.iter().filter(|v| **v == 0.0).count(),
                );
                let finite: Vec<f32> = f.iter().copied().filter(|v| v.is_finite()).collect();
                let (lo, hi) = finite
                    .iter()
                    .fold((f32::MAX, f32::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
                let first: Vec<f32> = f.iter().take(comps * 4).copied().collect();
                tracing::info!(
                    frame,
                    id = t.id(),
                    format = ?tex.format,
                    size = format_args!("{}x{}", extent.width, extent.height),
                    values = f.len(),
                    nan,
                    inf,
                    zero,
                    min = lo,
                    max = hi,
                    first = ?first,
                    "vk: a small texture's values (r1n)"
                );
            }
            None => {
                let first: Vec<String> = bytes
                    .chunks(per)
                    .take(4)
                    .map(|c| c.iter().map(|x| format!("{x:02x}")).collect())
                    .collect();
                let zero = bytes.iter().all(|&x| x == 0);
                tracing::info!(
                    frame,
                    id = t.id(),
                    format = ?tex.format,
                    size = format_args!("{}x{}", extent.width, extent.height),
                    all_zero = zero,
                    first = ?first,
                    "vk: a small texture's bytes (r1n)"
                );
            }
        }
    }
}
