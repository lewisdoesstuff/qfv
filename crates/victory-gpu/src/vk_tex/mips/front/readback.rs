//! In place of the title's read-backs of texture levels.

use super::*;

/// Calls of the reader that found no plain image of its texture yet.
static NO_IMAGE: AtomicU64 = AtomicU64::new(0);

/// The calling thread's static TLS block exists: as the title tests it
/// (byte +8 of the block) before it uses a readback item, and makes it.
fn tls_ready(t: &At) {
    // SAFETY: the title's block of the calling thread; its init function
    // of no argument.
    unsafe {
        let block = title_tls_block(t);
        if get::<u8>(block + 8) == 0 {
            t.call0(t.m.calls.tls_init);
        }
    }
}

/// The calling thread's static TLS block of the title, as LARP's
/// `hooks::title_tls_block` takes it: the slot the loader gave the
/// title's image (`victory_loader::title_tls_index`). The title's code
/// reads slot 0 of the TLS array (it was built as the process's
/// executable) and the loader redirects those loads; the title's own
/// `_tls_index` (`globals.tls_index`) is 0 by then, and slot 0 is our
/// executable's block: run 1996 read a context pointer of -1 at its
/// +0x12A8 and wrote byte +0x121A4 through it.
fn title_tls_block(t: &At) -> usize {
    let array: usize;
    // SAFETY: reads the TEB's pointer to the calling thread's TLS array.
    unsafe {
        std::arch::asm!("mov {}, gs:[0x58]", out(reg) array, options(nostack, readonly, preserves_flags))
    };
    // SAFETY: the array has a slot for every TLS index of the process.
    unsafe { get::<usize>(array + 8 * t.tls_index as usize) }
}

/// In place of `tex_hashed_texture_readback_once_q()` 0x140123730: the one
/// mip texture the title's CPU reads, read once into the title's table of
/// 16-byte texels. The title copied the texture's memory to the readback
/// item's buffer on the card and read it three frames later; the layer
/// keeps a plain image of the texture's finest level when it detiles it,
/// and the item is pointed at that image in its plain-image mode (+0x4A),
/// which the title's own texel reader (`tex_readback_item_texel_address_q`)
/// reads in rows. While the layer has no image the reader returns and the
/// title calls it again (counted).
pub(super) extern "system" fn readback_once() -> u64 {
    let _t = layer::timed(layer::Spot::readback_once);
    let t = at();
    let g = &t.m.globals;
    // SAFETY: the title's globals, dictionary, texture and readback item;
    // the table of texels is the title's (16 bytes each).
    unsafe {
        if get::<u8>(t.g(g.readback_done)) != 0 {
            return 0;
        }
        let dictionary = u64::from(get::<u32>(t.g(g.readback_dict)));
        // 0x14012389D
        if t.call1(t.m.calls.dict_ready, dictionary) as u8 == 0 {
            return 0;
        }
        let texture = t.call2(t.m.calls.texture_by_hash, dictionary, g.readback_hash);
        put::<u64>(t.g(g.readback_texture), texture);
        if texture == 0 {
            // (Not there before its first residency: the title asks again.)
            return 0;
        }
        let handle = memory(texture);
        if !layer::is_handle(handle) {
            warn(Warn::Reader, || {
                format!("the CPU reader's texture's memory is no handle ({handle:#x})")
            });
            return 0;
        }
        if !CPU_READ
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&handle)
        {
            warn(Warn::Reader, || {
                format!("the CPU reader's texture's handle {handle:#x} was not handed out for it")
            });
        }
        let Some(image) = layer::cpu_image(handle) else {
            if NO_IMAGE.fetch_add(1, Ordering::Relaxed) == 0 {
                tracing::debug!(
                    "mips: the CPU reader's texture has no plain image yet; it is asked again at the next call"
                );
            }
            return 0;
        };
        // 0x1401238D4
        let item = t.call1(t.m.calls.readback_item, texture) as usize;
        put::<u64>(t.g(g.readback_item), item as u64);
        if item == 0 {
            return 0;
        }
        tls_ready(t);
        let (width, height) = (
            u32::from(get::<u16>(item + 8)),
            u32::from(get::<u16>(item + 0xA)),
        );
        let depth = if get::<u8>(item + 0xE) == 3 {
            u32::from(get::<u16>(item + 0xC)).max(1)
        } else {
            1
        };
        let format = get::<u8>(item + 0xF);
        let blocks = format.wrapping_sub(70) < 15
            || format.wrapping_sub(94) < 6
            || format.wrapping_sub(121) < 4;
        // The image as the item's plain-image mode reads it: rows (of 4x4
        // blocks for a block-compressed format) at a pitch, slices at a pitch.
        let layout: Option<(u32, u32, u64, u64)> = if blocks {
            let block =
                (2 * t.call1(t.m.calls.bits_per_element, u64::from(format)) as u32) & 0x1FFF_FFFE;
            let (wide, high) = (((width + 3) & !3) >> 2, ((height + 3) & !3) >> 2);
            let row = block.wrapping_mul(wide);
            Some((row, high, u64::from(row), u64::from(row) * u64::from(high)))
        } else {
            let object = get::<usize>(item + 0x38);
            if object != 0
                && get::<usize>(get::<usize>(object) + 24) == t.f(t.m.calls.linear_offset)
            {
                let row = get::<u32>(object + 48).wrapping_mul(width);
                Some((
                    row,
                    height,
                    u64::from(get::<u32>(object + 32)),
                    u64::from(get::<u32>(object + 36)),
                ))
            } else {
                None
            }
        };
        let fits = image.width == width && image.height == height && image.depth == depth;
        let Some((row, rows, pitch, slice)) = layout.filter(|_| fits) else {
            warn(Warn::ReaderImage, || {
                format!(
                    "the CPU reader's image ({}x{}x{}) does not fit its item ({width}x{height}x{depth}, format {format}), \
                     or the item's layout is not the title's plain one: its table is left empty",
                    image.width, image.height, image.depth
                )
            });
            finish_readback(t, item);
            return 0;
        };
        if image.row_bytes != row || image.rows != rows || pitch < u64::from(row) {
            warn(Warn::ReaderImage, || {
                format!(
                    "the CPU reader's image has rows of {} bytes, {} a slice; its item reads {row}, {rows} at a pitch of {pitch}",
                    image.row_bytes, image.rows
                )
            });
        }
        let copy = u64::from(image.row_bytes.min(row));
        let length =
            slice * u64::from(depth - 1) + pitch * u64::from(rows.max(1) - 1) + u64::from(row);
        let mut plain = vec![0u8; length as usize];
        for z in 0..u64::from(depth) {
            for y in 0..u64::from(rows.min(image.rows)) {
                let from = ((z * u64::from(image.rows) + y) * u64::from(image.row_bytes)) as usize;
                let to = (slice * z + pitch * y) as usize;
                if let Some(bytes) = image.bytes.get(from..from + copy as usize) {
                    plain[to..to + copy as usize].copy_from_slice(bytes);
                }
            }
        }
        put::<u64>(item + 0x18, plain.as_ptr() as u64);
        put::<u8>(item + 0x4A, 1);
        // 0x1401237C5: byte +0x121A4 of the context at +0x12A8 of the
        // thread's block of the title's := 1, as the title writes it
        // before its reads.
        put::<u8>(get::<usize>(title_tls_block(t) + 0x12A8) + 0x121A4, 1);
        // 0x1401237E6: every texel through the item's reader (vt+0).
        let texel: extern "system" fn(usize, usize, u64, u64, u64, u64, u64, u64, u64) -> u64 =
            std::mem::transmute(get::<usize>(get::<usize>(item)));
        let table = t.g(g.readback_table);
        let mut out = Block::<16>::new();
        let mut row_start = 0i32;
        for x in 0..width {
            for y in 0..height {
                texel(
                    item,
                    out.at_mut(),
                    u64::from(x),
                    u64::from(y),
                    0,
                    0,
                    0,
                    2,
                    0,
                );
                let index = row_start.wrapping_add(y as i32) as i64;
                put::<[u8; 16]>((table as i64 + 16 * index) as usize, out.0);
            }
            row_start = row_start.wrapping_add(height as i32);
        }
        drop(plain);
        finish_readback(t, item);
        tracing::debug!(
            "mips: the CPU reader's texture read ({width}x{height}) after {} calls with no image",
            NO_IMAGE.load(Ordering::Relaxed)
        );
    }
    0
}

/// The reader's item freed (its copy destination +0x50, then the item) and
/// the done flag set: 0x140123876.
fn finish_readback(t: &At, item: usize) {
    let g = &t.m.globals;
    tls_ready(t);
    // SAFETY: the title's item and globals.
    unsafe {
        t.call1(t.m.calls.item_free_dest, item as u64);
        t.call1(t.m.calls.item_free, item as u64);
        put::<u64>(t.g(g.readback_item), 0);
        put::<u8>(t.g(g.readback_done), 1);
    }
}

/// `gctx_texture_readback_sync_level_q(texture, level, copy out) -> item`:
/// the item made, the card's work submitted and waited for.
fn readback_item(t: &At, texture: u64, level: u32, copy_out: bool) -> usize {
    // SAFETY: the title's function of these arguments.
    unsafe {
        t.call3(
            t.m.calls.readback_sync_level,
            texture,
            u64::from(level),
            u64::from(copy_out),
        ) as usize
    }
}

/// What the title's copy out (`tex_readback_item_copy_out_q` 0x1456E1930,
/// `tex_readback_item_copy_to_q` 0x140979D80) leaves in `item`, with the
/// layer's plain image of the item's level (+0x40) of loaded `handle` in
/// place of the title's detile of the texture's memory: the image in the
/// title's allocation laid out by the item's layout object (its row and
/// slice pitches, as `tex_cpu_detile_copy_q` writes them), +0x18 the image,
/// +0x24 its size, +0x4A (plain image) and +0x49 (copied out: the item
/// frees the image with itself) set. `site` names the reader.
///
/// # Safety
/// `item` is a readback item the title made for the texture of `handle`.
unsafe fn give_image(t: &At, item: usize, handle: u64, site: u64) {
    let c = &t.m.calls;
    // SAFETY: by the caller; the title's layout object and functions.
    unsafe {
        if get::<u64>(item + 0x50) != 0 {
            warn(Warn::LoadedCopy, || {
                format!(
                    "readback item {item:#x} of loaded handle {handle:#x} has a GPU copy destination"
                )
            });
        }
        let layout = get::<usize>(item + 0x38);
        if layout == 0 || get::<usize>(layout) != t.g(t.m.globals.layout_vtable) {
            unreached(
                site,
                "a loaded texture's readback item has no layout object of the title's",
            );
        }
        // 0x1456E1941: the plain image's size, layout vt+56.
        let plain_size: extern "system" fn(usize) -> u32 =
            std::mem::transmute(get::<usize>(get::<usize>(layout) + 56));
        let size = plain_size(layout);
        put::<u32>(item + 0x24, size);
        // 0x1456E195A
        let to = t.call1(c.new16, u64::from(size)) as usize;
        if to == 0 {
            unreached(
                site,
                "xmem_new16 gave no memory for a readback item's image",
            );
        }
        // 0x140979D80: in place of the layout's detile (vt+40), the layer's
        // image of the level.
        let level = get::<u32>(item + 0x40);
        let Some(image) = layer::level_image(handle, level) else {
            unreached(
                site,
                "a wind readback's texture has no plain image (the layer's premise line says why)",
            );
        };
        let measures = Measures {
            row: get::<u32>(layout + 32),
            slice: get::<u32>(layout + 36),
            rows: get::<u32>(layout + 40),
            depth: get::<u32>(layout + 44),
        };
        lay_out(
            &image,
            measures,
            to as *mut u8,
            size as usize,
            "a wind readback item",
        );
        // 0x140979DB7
        t.call1(c.item_free_source, item as u64);
        put::<u64>(item + 0x18, to as u64);
        let mut bytes = get::<u32>(item + 0x24);
        if bytes == 0 {
            // 0x140979DE0
            bytes = t.call1(c.plain_size, (item + 8) as u64) as u32;
        }
        put::<u32>(item + 0x24, bytes);
        put::<u8>(item + 0x4A, 1);
        // 0x1456E1966
        put::<u8>(item + 0x49, 1);
    }
}

/// In place of `tex_bc_readback_sync_level0_q(texture) -> cache`
/// 0x1456E1990: the wind's block cache over level 0 of a block-format
/// texture. A loaded texture's item is made with no copy out and given the
/// layer's image of level 0 ([`give_image`]); another's as the title makes
/// it, copied out.
pub(super) extern "system" fn bc_level0(texture: u64) -> u64 {
    let _t = layer::timed(layer::Spot::bc_level0);
    let t = at();
    let tex = texture as usize;
    // SAFETY: the title's texture and its allocation of the cache.
    unsafe {
        // 0x1456E199E
        let cache = t.call1(t.m.calls.new16, 0x4508) as usize;
        let handle = loaded_handle(tex);
        // 0x1456E19AE
        let item = readback_item(t, texture, 0, handle.is_none());
        if let Some(handle) = handle
            && item != 0
        {
            give_image(t, item, handle, 0x1_456E_19AE);
        }
        put::<u64>(cache, item as u64);
        // 0x1456E19B6
        if !block_format(get::<u8>(tex + 0x3F)) {
            unreached(
                0x1_456E_1A3C,
                "the wind's level 0 readback of a texture of no block format",
            );
        }
        // 0x1456E19DE: the tags, then the locks.
        std::ptr::write_bytes((cache + 0x4008) as *mut u8, 0xFF, 0x400);
        std::ptr::write_bytes((cache + 0x4408) as *mut u8, 0, 0x100);
        cache as u64
    }
}

/// In place of `tex_wind_entry_level_readbacks_create_q(entry)`
/// 0x1409782F0: an entry's level caches (every level for entry +0xB9 == 1,
/// else level 0), each with its readback item. A loaded texture's items are
/// made with no copy out and given the layer's image of their level
/// ([`give_image`]), where the title's read the texture's memory in place;
/// another's as the title makes them.
pub(super) extern "system" fn wind_levels(entry: u64) -> u64 {
    let _t = layer::timed(layer::Spot::wind_levels);
    let t = at();
    let c = &t.m.calls;
    let e = entry as usize;
    // SAFETY: the title's entry, its array {+0xD8 capacity, +0xDC count,
    // +0xE0 items} and texture.
    unsafe {
        let texture = get::<u64>(e + 0xD0);
        if texture == 0 || get::<u32>(e + 0xDC) != 0 {
            return texture;
        }
        // 0x14097831C
        let mut levels = 1u32;
        if get::<u8>(e + 0xB9) == 1 {
            // 0x1409783FB
            levels = u32::from(get::<u8>(texture as usize + 0x42));
            if levels == 0 {
                put::<u32>(e + 0xDC, 0);
                return texture;
            }
        }
        // 0x140978331
        let count = if get::<u32>(e + 0xD8) >= levels {
            0
        } else {
            // 0x140978342
            t.call2(c.array_reserve, (e + 0xD8) as u64, u64::from(levels));
            get::<u32>(e + 0xDC)
        };
        if count != levels {
            // 0x140978371
            let items = get::<usize>(e + 0xE0);
            std::ptr::write_bytes(
                (items + 8 * count as usize) as *mut u8,
                0,
                8 * levels.wrapping_sub(count) as usize,
            );
        }
        put::<u32>(e + 0xDC, levels);
        let handle = loaded_handle(texture as usize);
        for level in 0..levels {
            // 0x140978391
            let cache = t.call1(c.new16, 0x1010) as usize;
            if cache != 0 {
                // 0x1409783AA
                let item = readback_item(t, get::<u64>(e + 0xD0), level, false);
                if let Some(handle) = handle
                    && item != 0
                {
                    give_image(t, item, handle, 0x1_4097_83AA);
                }
                // 0x1409783B1: 256 tags {-1, 0xDEADBEEFDEADBEEF, 0}.
                for i in (0..0x1000).step_by(16) {
                    put::<u32>(cache + i, u32::MAX);
                    put::<u16>(cache + i + 12, 0);
                    put::<u64>(cache + i + 4, 0xDEAD_BEEF_DEAD_BEEF);
                }
                put::<u64>(cache + 0x1008, item as u64);
                put::<u32>(cache + 0x1000, 0x100);
            }
            // 0x1409783E9
            put::<usize>(get::<usize>(e + 0xE0) + 8 * level as usize, cache);
        }
        get::<u64>(e + 0xE0)
    }
}
