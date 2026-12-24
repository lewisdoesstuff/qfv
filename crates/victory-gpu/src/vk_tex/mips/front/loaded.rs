//! In place of the title's load and release of whole textures.

use super::*;

/// In place of `tex_init_loaded_q(texture, &map) -> texture` 0x140325090: a
/// loaded texture's place, the title's lines in the title's order; where
/// the title passed the texture's memory to `tex_create_d3d_resource`, a
/// loaded handle for the description as it then stands, with the bytes at
/// that memory (whole there: a resource's chunks are read before its place).
/// What `tex_create_d3d_resource` does with the handle is the title's own;
/// once it has returned the layer is told whether the memory field names
/// the handle (a handle nothing names is released there by the layer).
pub(super) extern "system" fn init_loaded(texture: u64, map: u64) -> u64 {
    let _t = layer::timed(layer::Spot::init_loaded);
    let t = at();
    let c = &t.m.calls;
    let tex = texture as usize;
    // SAFETY: the title's texture, being placed, and its map; the title's
    // functions of these arguments; the blocks live through each call.
    unsafe {
        // 0x14032509B: the resource base fixes +0x18, +0x28 and +0x30.
        t.call2(c.place_base, texture, map);
        // 0x1403250AB
        put::<usize>(tex, t.g(t.m.globals.loaded_vtable));
        let bind = get::<u16>(tex + 0xE);
        // 0x1403250B4
        if t.call1(c.needs_state_track, u64::from(bind)) as u8 != 0 {
            // 0x1403250D5: slices 1 for a volume, else the array size.
            let slices = if get::<u8>(tex + 0x3E) != 3 {
                u32::from(get::<u16>(tex + 0x3C))
            } else {
                1
            };
            // 0x1403250D9
            t.call4(
                c.alloc_state_track,
                texture,
                u64::from(get::<u8>(tex + 0x42)),
                u64::from(slices),
                u64::from(bind),
            );
        }
        // 0x1403250EB: count * stride, the texture's bytes.
        let size = (u32::from(get::<u16>(tex + 0xC)) & 0xFFF).wrapping_mul(get::<u32>(tex + 8));
        let plain = || t.call1(c.plain_size, (tex + 0x38) as u64) as u32;
        // 0x1403250F6: the level count cut, one at a time and not below 1,
        // while the bytes are under the description's.
        if size < plain() {
            let mut levels = get::<u8>(tex + 0x42).wrapping_sub(1);
            loop {
                put::<u8>(tex + 0x42, levels);
                if levels < 2 {
                    break;
                }
                let bytes = plain();
                levels = levels.wrapping_sub(1);
                if size >= bytes {
                    break;
                }
            }
        }
        // 0x140325118
        let memory = get::<u64>(tex + 0x18);
        let handle = if memory == 0 || layer::is_handle(memory) {
            warn(Warn::LoadedMemory, || {
                format!(
                    "loaded texture {tex:#x} placed with memory {memory:#x}: no handle is handed out for it"
                )
            });
            None
        } else {
            let mut desc = Block::<56>::new();
            t.d3d_desc(&mut desc, tex + 0x38, bind);
            let (rows, words) = row_dimensions(get::<u16>(tex + 0x38));
            Some(layer::hand_out_loaded(&layer::Loaded {
                texture: tex,
                desc: std::array::from_fn(|i| desc.get32(4 * i)),
                memory: memory as usize,
                size: u64::from(size),
                row_prefix_len: (rows * words * 4) as usize,
            }))
        };
        // placement {0, 0, memory, count * stride}, dword +32 and byte +36 0.
        let mut placement = Block::<48>::new();
        placement.u64(0x10, handle.unwrap_or(memory));
        placement.u64(0x18, u64::from(size));
        // 0x140325141
        let created = t.call4(c.create_resource, texture, placement.at() as u64, 0, 0) as u8 != 0;
        if let Some(handle) = handle {
            layer::field_names(handle, get::<u64>(tex + 0x18) == handle);
        }
        if !created {
            unreached(
                0x1_4032_522D,
                "tex_create_d3d_resource failed for a loaded texture",
            );
        }
        // 0x140325152
        t.call1(c.view_init, get::<u64>(tex + 0x28));
        let srv = get::<usize>(tex + 0x28);
        // 0x14032515B: the view's kind by dimension.
        let (array, flags13) = (get::<u16>(tex + 0x3C), get::<i8>(tex + 0x45));
        let (dimension, kind) = match get::<u8>(tex + 0x3E) {
            // 0x1403251EF
            0 => (
                0u8,
                if array <= 1 && flags13 >= 0 {
                    0x20u8
                } else {
                    0x30
                },
            ),
            // 0x140325244
            1 if get::<u8>(tex + 0x41) != 0 => (
                1,
                if array <= 1 && flags13 >= 0 {
                    0x50
                } else {
                    0x70
                },
            ),
            // 0x140325179
            1 => (
                1,
                if array <= 1 && flags13 >= 0 {
                    0x40
                } else {
                    0x60
                },
            ),
            // 0x14032520D
            2 => (
                2,
                if array <= 6 && flags13 >= 0 {
                    0x80
                } else {
                    0x90
                },
            ),
            // 0x14032523B
            3 => (3, 0xA0),
            // 0x140325262
            _ => (4, 0x10),
        };
        // 0x140325199
        put::<usize>(srv + 8, tex);
        put::<u8>(srv + 0x10, kind | dimension);
        put::<u32>(srv + 0x12, u32::MAX);
        put::<u16>(srv + 0x16, u16::MAX);
        // 0x1403251B8: the parameters: +0 the texture's word +0x4C, +4 every
        // level and slice (the title's 16 bytes), +0x14 0.
        let mut params = Block::<32>::new();
        params.copy16(4, t.g(t.m.globals.view_params_all));
        params.u64(0x14, 0);
        params.u32(0, u32::from(get::<u16>(tex + 0x4C)));
        let mut packed = Block::<16>::new();
        // 0x1403251CB
        t.call3(
            c.view_params_clamp,
            texture,
            packed.at_mut() as u64,
            params.at_mut() as u64,
        );
        // 0x1403251DA: the view writer, replaced above.
        if write_view(srv as u64, texture, params.at() as u64) as u8 == 0 {
            unreached(
                0x1_4032_5233,
                "desc_write_texture_srv failed for a loaded texture",
            );
        }
    }
    texture
}

/// In place of `tex_release(texture)` 0x144FB0460, for every texture: its
/// resource object and owned memory given up now, the title's lines; and
/// the layer told that the memory field no longer names a loaded handle
/// (+0x18 is left as the title leaves it).
pub(super) extern "system" fn release(texture: u64) -> u64 {
    let _t = layer::timed(layer::Spot::release);
    let t = at();
    let c = &t.m.calls;
    let tex = texture as usize;
    // SAFETY: the title's texture, its attribute list and functions; the
    // parts block lives through the call.
    unsafe {
        let memory = get::<u64>(tex + 0x18);
        // 0x144FB0465
        if get::<u8>(tex + 0x44) & 0x40 != 0 && memory != 0 {
            unreached(
                0x1_44FB_0508,
                "tex_release of a texture with description flag 0x40 and memory",
            );
        }
        // 0x144FB0479: the parts {+0 the object, +8 the owned memory's
        // address, +0x10 dword +0x14, +0x14 mem & 3, +0x15 mem & 0x40}.
        let mut parts = Block::<32>::new();
        parts.u64(0, get::<u64>(tex + 0x20));
        let mut flags = get::<u16>(tex + 0x10);
        let address = if flags & 4 != 0 {
            // 0x144FB04D2
            let address = gpu_address(texture);
            flags = get::<u16>(tex + 0x10);
            address
        } else {
            0
        };
        parts.u64(8, address);
        parts.u32(0x10, get::<u32>(tex + 0x14));
        parts.0[0x14] = (flags & 3) as u8;
        parts.0[0x15] = ((flags >> 6) & 1) as u8;
        if get::<u8>(tex + 0xE) & 0x40 != 0 {
            // 0x144FB04DD: a depth texture. Not owned: its attribute of kind
            // 2 decides (0xFF at +0x11, or none: a private reservation).
            let private = flags & 4 != 0 || {
                // 0x144FB050E
                let mut node = get::<u64>(tex + 0x30);
                let mut private = true;
                while node != 0 {
                    let word = get::<u64>(node as usize);
                    if word & 7 == 2 {
                        private = get::<u8>(node as usize + 0x11) == 0xFF;
                        break;
                    }
                    node = word & !7;
                }
                private
            };
            // 0x144FB04E2
            if private && get::<u8>(tex + 0x45) & 4 != 0 {
                // 0x144FB04F0, 0x144FB0500: VirtualFree(address, 0,
                // MEM_RELEASE) through the title's import.
                let at = t.call2(c.cpu_address_of, memory, get::<u64>(tex + 0x20));
                let free: extern "system" fn(u64, u64, u32) -> i32 =
                    std::mem::transmute(get::<usize>(t.g(t.m.globals.virtual_free)));
                free(at, 0, 0x8000);
            }
        }
        // 0x144FB04BC
        t.call1(c.release_parts, parts.at() as u64);
        put::<u64>(tex + 0x20, 0);
        if layer::is_loaded(memory) {
            layer::field_names(memory, false);
            RAMP_IMAGES
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&memory);
            ROWS_MEMORY
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&memory);
        }
    }
    0
}

/// The texture's loaded handle: its address ([`texture_address`]) when
/// that is one.
pub(super) fn loaded_handle(texture: usize) -> Option<u64> {
    if texture == 0 {
        return None;
    }
    let address = texture_address(texture);
    layer::is_loaded(address).then_some(address)
}

/// The block formats, as the title tests a format byte (70..84, 94..99,
/// 121..124).
pub(super) fn block_format(format: u8) -> bool {
    format.wrapping_sub(70) < 15 || format.wrapping_sub(94) < 6 || format.wrapping_sub(121) < 4
}
