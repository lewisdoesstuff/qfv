//! Handles of textures loaded whole, and readers of their memory.

use super::*;

// ---- loaded handles ------------------------------------------------------------

/// A handle for loaded texture `l`: its image made now, its source the
/// placement memory, every subresource pending for the next release hook.
/// Never 0.
pub fn hand_out_loaded(l: &Loaded) -> u64 {
    let _t = timed(Spot::hand_out_loaded);
    HANDED_LOADED.fetch_add(1, Relaxed);
    let key = desc_key(&l.desc);
    let bytes: &[u8] = if l.memory == 0 || l.size == 0 {
        &[]
    } else {
        // SAFETY: the title's storage read filled the range before the place.
        unsafe { std::slice::from_raw_parts(l.memory as *const u8, l.size as usize) }
    };
    let prefix = l.row_prefix_len.min(bytes.len());
    let row_prefix = (prefix != 0).then(|| Arc::from(&bytes[..prefix]));
    let range = Range {
        kind: Kind::Whole,
        texinfo: l.texture,
        class: 0,
        desc: l.desc,
        first: 0,
        view_from: u32::MAX,
        size: l.size,
        cpu_read: false,
        shifted: false,
        content: None,
    };
    let shape = shared_shape(&key, None);
    // The image, made outside the handles' lock.
    let made = shape.as_ref().and_then(|s| {
        let card = super::super::global().card.get()?;
        let mut td = s.td.clone();
        let src = td.source.as_mut()?;
        let extent = src.subresources.iter().map(|&(o, n)| o + n).max().unwrap_or(0);
        if bytes.is_empty() || extent > l.size {
            let texture = l.texture;
            premise(Premise::Place, || {
                format!(
                    "loaded texture {texture:#x}: its {:#x} bytes do not hold its levels ({extent:#x}): not uploaded",
                    l.size
                )
            });
            return None;
        }
        src.address = l.memory as u64;
        // `row_prefix` and `level_image` read from CPU placement memory, not
        // the Vulkan image, so loaded textures can safely clamp `first_level`.
        let first = clamped_first(&td, 0, loaded_mips_max_dim());
        if first > 0 {
            CLAMPED_LOADED.fetch_add(1, Relaxed);
        }
        let id = TextureId(next_id());
        match card.handle_image(id, &td, first, true) {
            Ok(t) => Some(t),
            Err(e) => {
                premise(Premise::Card, || format!("no image for a loaded texture: {e}"));
                None
            }
        }
    });
    if shape.is_none() {
        let texture = l.texture;
        premise(Premise::Place, || {
            format!(
                "no host description of loaded texture {texture:#x}'s {key:x?}: it is not uploaded"
            )
        });
    }
    let loaded_first = made.as_ref().map_or(0, |t| t.first_level);
    let image = made.map(|t| {
        let image = TexImage::new(t, super::super::global().dead.clone());
        image.replace_later();
        image
    });
    let rec = Record {
        range,
        key,
        shape,
        shown: image.as_ref().map(|i| Shown {
            first: loaded_first,
            image: i.clone(),
            name: None,
            whole: true,
        }),
        vk: None,
        target: loaded_first,
        changes: VecDeque::new(),
        next_change: 0,
        ready: VecDeque::new(),
        busy: false,
        begun: false,
        cpu_image: None,
        loaded: Some(Box::new(Loading {
            field: false,
            told: false,
            objects: 0,
            memory: l.memory,
            size: l.size,
            row_prefix,
        })),
        successor: 0,
        predecessor: 0,
    };
    // Its texture enters the table and its subresources are pending: under
    // the records' lock as run 2002, or (with [`split`] on) after it: no one
    // knows the handle before it is returned, so no release can come first.
    let enter = |handle: u64, vk: &Arc<VkTexture>, n: u32, mips: u32, first: u32| {
        let t = super::super::global();
        t.handle_insert(TexKey::Handle(handle), vk);
        if n > 0 {
            let mut table = super::super::lock(&t.table);
            table
                .pending
                .entry(vk.texture_id())
                .or_default()
                .extend((0..n).filter(|&sub| mips == 0 || sub % mips >= first));
        }
    };
    let split = split();
    let (handle, later) = with_mips(|m| {
        let handle = insert(m, rec);
        if handle == HANDLE {
            return (handle, None);
        }
        let mut later = None;
        if let (Ok(r), Some(image)) = (record(m, handle), image) {
            let n = image
                .desc
                .source
                .as_ref()
                .map_or(0, |s| s.subresources.len() as u32);
            let mips = image.desc.mips;
            let first = image.first_level;
            let vk = handle_texture(TexKey::Handle(handle), image);
            if split {
                later = Some((vk.clone(), n, mips, first));
            } else {
                enter(handle, &vk, n, mips, first);
            }
            r.vk = Some(vk);
        }
        (handle, later)
    });
    if let Some((vk, n, mips, first)) = later {
        enter(handle, &vk, n, mips, first);
    }
    handle
}

/// Whether `handle` is a loaded handle that lives.
pub fn is_loaded(handle: u64) -> bool {
    is_handle(handle) && with_mips_ref(|m| record_ref(m, handle).is_ok_and(|r| r.loaded.is_some()))
}

/// Whether the texture's memory field names loaded handle `handle` (LARP's
/// `field_names`): released when neither the field nor an object names it.
pub fn field_names(handle: u64, names: bool) {
    let freed = with_mips(|m| {
        let r = record(m, handle).ok()?;
        let l = r.loaded.as_mut()?;
        l.told = true;
        l.field = names;
        if l.field || l.objects > 0 {
            return None;
        }
        RELEASED.fetch_add(1, Relaxed);
        free(m, handle)
    });
    if let Some(r) = freed {
        unlist(handle, &r);
        let_go(handle, r);
    }
}

/// The plain image of level 0 kept for a handle handed out with
/// [`Range::cpu_read`]; none while level 0 has not landed.
pub fn cpu_image(handle: u64) -> Option<CpuImage> {
    with_mips_ref(|m| match mip_record_ref(m, handle) {
        Ok(r) => r.cpu_image.clone(),
        Err(kind) => {
            premise(kind, || format!("cpu_image({handle:#x})"));
            None
        }
    })
}

/// Reads back title mip `level` from `cur`'s uploaded `VkImage` into a plain
/// [`CpuImage`] matching `image_of(layout, _, level)`.
pub(crate) fn readback_level_from_card(
    card: &dyn super::super::TexCard,
    cur: &tex::Texture,
    layout: &victory_formats::texture::Layout,
    level: u32,
) -> Option<CpuImage> {
    if level < cur.first_level || level >= cur.desc.mips {
        return None;
    }
    let m = layout.mips.get(level as usize)?;
    let eb = layout.desc.element_bytes as usize;
    let row = m.width as usize * eb;
    let three_d = layout.desc.dimension == victory_formats::texture::Dimension::Tex3d;
    let depth = if three_d {
        m.depth.max(1)
    } else {
        layout.slices.max(1)
    };
    let slice_bytes = row.checked_mul(m.height as usize)?;
    let total_bytes = slice_bytes.checked_mul(depth as usize)?;
    let bytes = card.read_image_level(cur, level, total_bytes)?;
    if bytes.len() < total_bytes {
        return None;
    }
    Some(CpuImage {
        bytes: bytes[..total_bytes].into(),
        width: (layout.desc.width >> level).max(1),
        height: (layout.desc.height >> level).max(1),
        depth,
        row_bytes: row as u32,
        rows: m.height,
    })
}

/// A reader's plain image of title level `level` of loaded handle
/// `handle`'s texture, detiled from its placement memory (the title read
/// its texels there), or read back from its uploaded `VkImage` if host
/// placement memory was post-upload `MEM_DECOMMIT`ed.
pub fn level_image(handle: u64, level: u32) -> Option<CpuImage> {
    let got = with_mips_ref(|m| {
        let r = match record_ref(m, handle) {
            Ok(r) => r,
            Err(kind) => {
                premise(kind, || format!("level_image({handle:#x}, {level})"));
                return None;
            }
        };
        let Some(l) = r.loaded.as_ref() else {
            premise(Premise::OtherKind, || {
                format!("level_image({handle:#x}, {level}) of a mip handle")
            });
            return None;
        };
        let decommitted_img = r.vk.as_ref().and_then(|vk| {
            vk.host_decommitted
                .load(std::sync::atomic::Ordering::Acquire)
                .then(|| vk.texture())
        });
        let layout = r.shape.as_ref().and_then(|s| s.layout.clone());
        Some((layout, l.memory, l.size, decommitted_img))
    })?;
    let (Some(layout), memory, size, decommitted_img) = got else {
        premise(Premise::NotRead, || {
            format!("level {level} of loaded handle {handle:#x}: no console layout")
        });
        return None;
    };
    if let Some(cur) = decommitted_img {
        let image = super::super::global()
            .card
            .get()
            .and_then(|card| readback_level_from_card(&**card, &cur, &layout, level));
        if image.is_none() {
            premise(Premise::NotRead, || {
                format!(
                    "level {level} of decommitted loaded handle {handle:#x}: GPU readback failed"
                )
            });
        } else {
            LEVEL_IMAGES.fetch_add(1, Relaxed);
        }
        return image;
    }
    if memory == 0 || size < layout.size {
        premise(Premise::NotRead, || {
            format!(
                "level {level} of loaded handle {handle:#x}: its {size:#x} bytes are not its layout's"
            )
        });
        return None;
    }
    // SAFETY: the placement memory, alive while the texture is (the reader's
    // texture).
    let bytes = unsafe { std::slice::from_raw_parts(memory as *const u8, layout.size as usize) };
    let image = image_of(&layout, bytes, level);
    if image.is_none() {
        premise(Premise::NotRead, || {
            format!("level {level} of loaded handle {handle:#x} not detiled")
        });
    } else {
        LEVEL_IMAGES.fetch_add(1, Relaxed);
    }
    image
}

/// The original row prefix, if it covers the request (or the whole
/// placement, for a short texture).
pub fn placed_row_prefix(handle: u64, len: usize) -> Option<Arc<[u8]>> {
    with_mips_ref(|m| {
        let r = record_ref(m, handle).ok()?;
        let l = r.loaded.as_ref()?;
        let bytes = l.row_prefix.as_ref()?;
        (bytes.len() >= len.min(l.size as usize)).then(|| bytes.clone())
    })
}

/// The first `len` bytes of loaded handle `handle`'s memory as the title
/// placed them (fewer where the texture is smaller): the placement memory
/// itself, for a texture whose layout is known.
pub fn memory_start(handle: u64, len: usize) -> Option<Vec<u8>> {
    let got = with_mips_ref(|m| {
        let r = record_ref(m, handle).ok()?;
        let l = r.loaded.as_ref()?;
        if r.vk.as_ref().is_some_and(|vk| {
            vk.host_decommitted
                .load(std::sync::atomic::Ordering::Acquire)
        }) {
            return None;
        }
        let known = r.shape.as_ref().is_some_and(|s| s.layout.is_some());
        known.then_some((l.memory, l.size))
    });
    let Some((memory, size)) = got.filter(|&(m, _)| m != 0) else {
        premise(Premise::NotRead, || {
            format!("the memory of loaded handle {handle:#x} asked for: no layout")
        });
        return None;
    };
    let len = len.min(size as usize);
    // SAFETY: the placement memory, alive while the texture is.
    Some(unsafe { std::slice::from_raw_parts(memory as *const u8, len) }.to_vec())
}
