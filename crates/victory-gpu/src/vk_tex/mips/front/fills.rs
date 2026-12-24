//! The texels the title's CPU readers are given.

use super::*;

/// The plain images given to the views, kept for the process's life (as
/// the title keeps the address it put in a view; a fill after the title's
/// teardown cleared a view adds one).
static VIEW_IMAGES: Mutex<Vec<Box<[u8]>>> = Mutex::new(Vec::new());

/// The fill of view `index` (`larp_game::mips::Mips::fills`), the
/// title's lines: once (the view's address 0 until then), the texture
/// found as the fill finds it, then the layout (+24), the size (+16) and the
/// texels' address (+8, last). A texture whose address is a loaded handle
/// gets a plain image of the level the title's layout names and a layout
/// object of the layer's for it; another (the title's fallback textures)
/// the title's layout and its memory's address.
pub(super) fn fill(index: usize) {
    let _t = layer::timed(layer::Spot::fill);
    use game::{ViewLayout, ViewTexture};
    let t = at();
    let f = &t.m.fills[index];
    let view = t.g(f.view);
    let function = 0x1_4000_0000 + f.function.rva as u64;
    // SAFETY: the title's view, globals, getters and texture.
    unsafe {
        if get::<u64>(view + 8) != 0 {
            return;
        }
        let (texture, swizzle_of) = match f.texture {
            ViewTexture::Global(at) => {
                let texture = get::<usize>(t.g(at));
                if texture == 0 {
                    return;
                }
                (texture, texture)
            }
            ViewTexture::Getter { call, thrice: true } => {
                if t.call0(call) == 0 {
                    return;
                }
                let texture = t.call0(call) as usize;
                let other = t.call0(call) as usize;
                if texture == 0 {
                    return;
                }
                (texture, other)
            }
            ViewTexture::Getter {
                call,
                thrice: false,
            } => {
                let texture = t.call0(call) as usize;
                if texture == 0 {
                    return;
                }
                (texture, texture)
            }
        };
        // The layout's entry: 10 more for swizzle mode 9 (+0x40).
        let swizzled = usize::from(get::<u8>(swizzle_of + 0x40) == 9);
        let (width, height) = (get::<u16>(texture + 0x38), get::<u16>(texture + 0x3A));
        let (entry, high) = match f.layout {
            ViewLayout::Fixed(entry) => (entry, height),
            ViewLayout::ByHeight {
                height: h,
                at,
                otherwise,
            } => {
                if height == h {
                    (at, h)
                } else {
                    (otherwise, height)
                }
            }
        };
        let title_layout =
            get::<usize>(t.g(t.m.globals.view_layouts) + 8 * (entry + 10 * swizzled));
        let size = u64::from(high) << 32 | u64::from(width);
        let (layout, texels) = match loaded_handle(texture) {
            Some(handle) => loaded_view(texture, handle, title_layout, function),
            None => (
                title_layout,
                t.call2(
                    t.m.calls.cpu_address_of,
                    get(texture + 0x18),
                    get(texture + 0x20),
                ),
            ),
        };
        put::<usize>(view + 24, layout);
        put::<u64>(view + 16, size);
        put::<u64>(view + 8, texels);
    }
}

/// A view's layout object and texels for a loaded texture: the level the
/// title's layout names (+20; the title makes them all for level 0), the
/// layer's layout of the texture's own description at that level, and the
/// level's plain image laid out by it.
///
/// # Safety
/// The title's texture and its layout object (or 0).
unsafe fn loaded_view(
    texture: usize,
    handle: u64,
    title_layout: usize,
    function: u64,
) -> (usize, u64) {
    // SAFETY: by the caller.
    unsafe {
        let level = if title_layout != 0 {
            get::<u32>(title_layout + 20)
        } else {
            warn(Warn::ViewLayout, || {
                format!(
                    "the view filled at {function:#x} has no layout of the title's: level 0 is read"
                )
            });
            0
        };
        // The description block as `xmem_readback_item_alloc_dest_q` makes
        // one: 14 bytes of the description, the CPU kind, level, slice 0,
        // the bind.
        let mut block = Block::<32>::new();
        block.0[..14].copy_from_slice(&get::<[u8; 14]>(texture + 0x38));
        block.0[14] = (get::<u16>(texture + 0x10) & 3) as u8;
        block.u32(16, level);
        block.u32(24, u32::from(get::<u16>(texture + 0xE)));
        let layout = plain_layout(block.at());
        let l = &*(layout as *const PlainLayout);
        let (title_row, title_rows) = if title_layout != 0 {
            (get::<u32>(title_layout + 32), get::<u32>(title_layout + 40))
        } else {
            (l.row, l.rows)
        };
        if (title_row, title_rows) != (l.row, l.rows) {
            let (row, rows) = (l.row, l.rows);
            warn(Warn::ViewLayout, || {
                format!(
                    "the view filled at {function:#x}: the title's layout is for rows of {title_row} bytes, {title_rows} \
                     rows; its texture's level {level} has {row}, {rows}"
                )
            });
        }
        let Some(image) = layer::level_image(handle, level) else {
            unreached(
                function,
                "a CPU sampler view's texture has no plain image (the layer's premise line says why)",
            );
        };
        let mut plain = vec![0u8; l.size as usize].into_boxed_slice();
        lay_out(
            &image,
            l.measures(),
            plain.as_mut_ptr(),
            plain.len(),
            "a CPU sampler view",
        );
        let texels = plain.as_ptr() as u64;
        VIEW_IMAGES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(plain);
        (layout, texels)
    }
}

/// The colour ramp's plain images, by handle, from the first sample of a
/// texture to its release ([`release`]).
pub(super) static RAMP_IMAGES: LazyLock<std::sync::RwLock<HashMap<u64, Box<[u8]>>>> =
    LazyLock::new(Default::default);

/// The format the colour ramp reads (it leaves any other alone,
/// 0x14077A770): four bytes a texel.
const RAMP_FORMAT: u64 = 0x1C;

/// At the call of `tex_cpu_address_of_q(memory, resource)` in
/// `tex_colour_ramp_sample_cpu_q` (0x14077A75D), every sample: the address
/// the ramp adds its layout's offsets to. For a loaded handle, level 0's
/// plain image at the title's row pitch for the format the ramp reads, kept
/// until the texture's release; 0 (the ramp skips the sample, 0x14077A76A)
/// when the layer has none. The ramp's layout objects are all
/// [`ramp_layout`]'s, kept by the texture's size, so a texture with no
/// handle, read at its memory through one of them, is said.
pub(super) extern "system" fn ramp_address(memory: u64, resource: u64) -> u64 {
    let _t = layer::timed(layer::Spot::ramp_address);
    let t = at();
    let handle = if resource != 0 {
        // SAFETY: the title's resource object; its address method (vt+0x58).
        unsafe {
            let address: extern "system" fn(u64) -> u64 =
                std::mem::transmute(get::<usize>(get::<usize>(resource as usize) + 0x58));
            address(resource)
        }
    } else {
        memory
    };
    if !layer::is_loaded(handle) {
        warn(Warn::RampTexture, || {
            format!(
                "the colour ramp's texture (memory {memory:#x}, resource {resource:#x}) has no loaded handle: read at its memory through a plain layout"
            )
        });
        // SAFETY: `tex_cpu_address_of_q(memory, resource)`.
        return unsafe { t.call2(t.m.calls.cpu_address_of, memory, resource) };
    }
    if let Some(image) = RAMP_IMAGES
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(&handle)
    {
        return image.as_ptr() as u64;
    }
    let Some(image) = layer::level_image(handle, 0) else {
        warn(Warn::RampTexture, || {
            format!(
                "the colour ramp's texture at handle {handle:#x} has no plain image: not sampled"
            )
        });
        return 0;
    };
    // SAFETY: `tex_level_row_pitch_q(width, format, level)`.
    let row =
        unsafe { t.call3(t.m.calls.row_pitch, u64::from(image.width), RAMP_FORMAT, 0) as u32 };
    let m = Measures {
        row,
        slice: row.wrapping_mul(image.rows),
        rows: image.rows,
        depth: 1,
    };
    let mut plain = vec![0u8; m.slice as usize].into_boxed_slice();
    // SAFETY: `plain`'s bytes.
    unsafe {
        lay_out(
            &image,
            m,
            plain.as_mut_ptr(),
            plain.len(),
            "the colour ramp",
        )
    };
    let mut images = RAMP_IMAGES.write().unwrap_or_else(|e| e.into_inner());
    images.entry(handle).or_insert(plain).as_ptr() as u64
}

/// At the call of `tex_xg_layout_create_q(description block)` in
/// `tex_colour_ramp_sample_cpu_q` (0x14077A876), once per texture size: a
/// layout object for a plain image.
pub(super) extern "system" fn ramp_layout(block: u64) -> u64 {
    let _t = layer::timed(layer::Spot::ramp_layout);
    // SAFETY: the ramp's description block (0x14077A7FE to 0x14077A873).
    unsafe { plain_layout(block as usize) as u64 }
}

extern "system" fn fill0() -> u64 {
    fill(0);
    0
}
extern "system" fn fill1() -> u64 {
    fill(1);
    0
}
extern "system" fn fill2() -> u64 {
    fill(2);
    0
}
extern "system" fn fill3() -> u64 {
    fill(3);
    0
}
extern "system" fn fill4() -> u64 {
    fill(4);
    0
}
extern "system" fn fill5() -> u64 {
    fill(5);
    0
}
extern "system" fn fill6() -> u64 {
    fill(6);
    0
}
extern "system" fn fill7() -> u64 {
    fill(7);
    0
}

/// The fills in the table's order, and the title's names for them.
pub(super) const FILLS: [(&str, extern "system" fn() -> u64); 8] = [
    ("tex_cpu_view_fill_rgba8_256x128_q", fill0),
    ("tex_cpu_view_fill_heightmap_bc7_q", fill1),
    ("tex_cpu_view_fill_watersystemheightmap_q", fill2),
    ("tex_cpu_view_fill_efc05bbf_q", fill3),
    ("tex_cpu_view_fill_9eaefcc6_q", fill4),
    ("tex_cpu_view_fill_98d5b7cd_q", fill5),
    ("tex_cpu_view_fill_f8abfe2d_q", fill6),
    ("tex_cpu_view_fill_230beef4_q", fill7),
];
