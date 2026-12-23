//! The texture a view record names, and what the log says of it.

use super::*;

// ---- texture views -------------------------------------------------------

/// Placed R9G9B9E5 shader views resolved to the texture the title writes
/// in their memory ([`texture_source`]), since launch.
pub(crate) static ALIAS_READS: AtomicU64 = AtomicU64::new(0);

/// The texture a view record names: its key, description and title address.
pub(super) struct Source {
    pub(super) key: TexKey,
    pub(super) desc: victory_decode::texture::Desc,
    pub(super) address: u64,
}

/// The ten words of a texture view's description (none: the resource's own).
pub(super) fn view_words(view: &View) -> Option<[u32; 10]> {
    match view {
        View::Shader(_, d) | View::Unordered(_, _, d) => *d,
        View::Placed(_, _, d) => d[..10].try_into().ok(),
        _ => None,
    }
}

/// The resource `view` is of and how `vk_tex` keys it (the resource, as the
/// recorder will: [`vk_tex::TexKey::Resource`](crate::vk_tex)). A placed view
/// names its memory and description: the resource made for that memory
/// (`resource::texture_at`, made on first use as the D3D12 host does).
pub(super) fn texture_source(view: &View) -> Option<Source> {
    let resource = match view {
        View::Shader(r, _) | View::Unordered(r, _, _) if *r != 0 => *r,
        View::Placed(unordered, resource, desc) if resource[0] != 1 => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            // A view at a handle of the engine hooks names the handle's
            // texture (`vk_tex::mips`), never memory at the handle.
            if crate::vk_tex::mips::is_handle(address) {
                return Some(Source {
                    key: TexKey::Handle(address),
                    desc: crate::vk_tex::mips::plain_of(resource),
                    address,
                });
            }
            let placed = crate::resource::texture_at(address, resource)?;
            // Run 1227: a shader view placed as R9G9B9E5 over a texture the
            // title writes (the packed sky and probe light) reads that
            // texture's image, cast by the view (`look`), not an image of
            // its own that nothing writes. `VICTORY_ALIAS_CAST=0`: off.
            match (!unordered)
                .then(|| crate::resource::rgb9e5_alias(placed))
                .flatten()
            {
                Some(held) => {
                    ALIAS_READS.fetch_add(1, Relaxed);
                    held.get() as usize
                }
                None => placed as usize,
            }
        }
        _ => return None,
    };
    let (data, description) = crate::resource::texture_memory(resource as This)?;
    let at = data as u64;
    Some(Source {
        key: if crate::vk_tex::mips::is_handle(at) {
            TexKey::Handle(at)
        } else {
            TexKey::Resource(resource)
        },
        desc: description.plain(),
        address: data as u64,
    })
}

/// The vk texture a texture view names, if it has been made.
/// The PC format number a view names (0: none, or a view without words).
pub(crate) fn view_format_of(view: &View) -> u32 {
    view_words(view).map_or(0, |w| victory_decode::format::pc_format(w[0]))
}

pub(crate) fn texture_of(view: &View) -> Option<std::sync::Arc<crate::vk_tex::VkTexture>> {
    let s = texture_source(view)?;
    crate::vk_tex::global().lookup(&s.key)
}

/// Logs the first few views a texture cannot show.
pub(super) fn say_unsupported(why: &str) {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    if SEEN.fetch_add(1, Relaxed) < 16 {
        tracing::warn!(
            why,
            "vk: a texture view the texture cannot show (logged for the first 16)"
        );
    }
}

/// Main 12-04 (runs 1272-1275: 16 views refused, TemporalResolve takes its
/// depth-0 early-out): each distinct refused view (reason, texture format,
/// usage, kind, view words), with a texture id, the first 64.
pub(super) fn say_unsupported_of(
    why: &str,
    t: &VkTexture,
    desc: &tex::TextureDesc,
    unordered: bool,
    view: &View,
) {
    static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let words = view_words(view);
    let key = format!(
        "{why} {} {:?} {unordered} {:?}",
        desc.dxgi,
        desc.usage,
        words.map(|w| w[0])
    );
    let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if g.len() >= 64 || g.contains(&key) {
        return;
    }
    g.push(key);
    drop(g);
    tracing::warn!(
        why,
        id = t.id(),
        dxgi = desc.dxgi,
        usage = ?desc.usage,
        extent = ?desc.extent,
        unordered,
        words = ?words,
        "vk: a refused view (distinct, first 64)"
    );
}

/// A null of `kind` into `slot`, which names no image now.
pub(super) fn null_slot(b: &Backend, slot: u32, kind: NullKind, old: &mut Option<Range>) {
    match b.heap.write_null(slot, kind) {
        Ok(o) => *old = o,
        Err(e) => refused(&e),
    }
    b.views.slot_cleared(slot);
}

/// Run 1120: the intro movie (Bink 2) came out a solid YUV green, its planes
/// all zero. Video planes are one- or two-channel 8-bit textures (R8, R8G8);
/// the first 32 such textures written into a slot are logged with their
/// title memory, so the memory class they sit in is known (vk-mem WP-M20).
pub(super) fn say_plane(slot: u32, t: &VkTexture, texture: &victory_vk::tex::Texture) {
    use std::sync::atomic::AtomicU32;
    let plane = matches!(
        texture.format,
        vk::Format::R8_UNORM | vk::Format::R8G8_UNORM | vk::Format::R8_UINT | vk::Format::R8G8_UINT
    );
    if !plane || texture.desc.extent.width < 64 {
        return;
    }
    // From frame `VICTORY_VK_PLANE_LOG_FROM_FRAME` (default 65: run 1121's 32
    // lines all came before the movie, which starts after frame 64).
    static FROM: OnceLock<u64> = OnceLock::new();
    let from = *FROM.get_or_init(|| {
        std::env::var("VICTORY_VK_PLANE_LOG_FROM_FRAME")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(65)
    });
    let frame = crate::frame::current();
    if frame < from {
        return;
    }
    static SAID: AtomicU32 = AtomicU32::new(0);
    if SAID.fetch_add(1, Relaxed) >= 32 {
        return;
    }
    let e = texture.desc.extent;
    let [draws, clears, copies] = crate::vklist::flip::writes_of(u64::from(t.texture_id().0));
    tracing::info!(
        frame,
        slot,
        id = t.texture_id().0,
        usage = ?texture.desc.usage,
        draws,
        clears,
        copies,
        key = ?t.key(),
        format = ?texture.format,
        size = format_args!("{}x{}", e.width, e.height),
        mips = texture.desc.mips,
        source = format_args!("{:#x}", texture.desc.source.as_ref().map_or(0, |s| s.address)),
        tiling = texture.desc.source.as_ref().map_or(0, |s| s.tiling),
        "vk: a video-plane-like texture in a slot (first 32)"
    );
}

/// One texture in words (the r1l picture log): id, format, size, mips,
/// source and its class, and the draws, clears and copies into it.
pub(crate) fn texture_text(t: &VkTexture) -> String {
    let ti = t.texture();
    let e = ti.desc.extent;
    let id = u64::from(t.texture_id().0);
    let [d, c, cp] = crate::vklist::flip::writes_of(id);
    format!(
        "texture {id} {:?} {}x{} mips {} source {:#x} {:?} draws/clears/copies {d}/{c}/{cp}",
        ti.format,
        e.width,
        e.height,
        ti.desc.mips,
        ti.desc.source.as_ref().map_or(0, |s| s.address),
        t.source_class(),
    )
}

/// What view-heap slot `slot` holds, in words (the r1l picture log), the
/// source address of its texture (0: none) and the texture if it lives.
pub(crate) fn slot_text(slot: u32) -> (String, u64, Option<std::sync::Arc<VkTexture>>) {
    let named = rev_slot(slot)
        .by_slot
        .get(&slot)
        .map(|n| (n.key, n.texture_id, n.unordered, n.image));
    let Some((key, id, unordered, slot_image)) = named else {
        return match kind_at(slot) {
            Some(k) => (format!("{slot}: {k:?}"), 0, None),
            None => (format!("{slot}: never written"), 0, None),
        };
    };
    let rw = if unordered { "UAV" } else { "SRV" };
    let null = if slot_image.is_some() {
        ""
    } else {
        " (slot holds a null)"
    };
    let t = u32::try_from(id)
        .ok()
        .filter(|&i| i != 0)
        .and_then(|i| crate::vk_tex::global().by_id(victory_mem::TextureId(i)));
    match t {
        Some(t) => {
            let at = t.texture().desc.source.as_ref().map_or(0, |s| s.address);
            // r1p (run 1133: t1703 holds the picture, the composite that
            // samples it gives black): the image the slot's descriptor names
            // against the texture's image now.
            let now = t.texture().image;
            let image = match slot_image {
                Some(i) if i == now => format!(" image {:#x}", vk::Handle::as_raw(i)),
                Some(i) => format!(
                    " image {:#x} NOT the texture's image now {:#x}",
                    vk::Handle::as_raw(i),
                    vk::Handle::as_raw(now)
                ),
                None => String::new(),
            };
            (
                format!("{slot}: {rw} {}{image}{null}", texture_text(&t)),
                at,
                Some(t),
            )
        }
        None => (
            format!("{slot}: {rw} key {key:?} texture {id} (not live){null}"),
            0,
            None,
        ),
    }
}
