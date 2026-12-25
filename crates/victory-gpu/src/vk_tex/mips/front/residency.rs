//! In place of the title's residency functions: levels requested, committed,
//! dropped, released and swapped in.

use std::time::Instant;

use super::*;

/// When the title's jobs asked for more levels of a texture, by its texinfo,
/// until they are swapped in ([`layer::latency`]).
static ASKED: Mutex<Option<HashMap<usize, Instant>>> = Mutex::new(None);

/// A job asks for more levels of `texinfo` than it has.
fn asked(texinfo: usize) {
    if layer::latency::on() {
        ASKED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_default()
            .insert(texinfo, Instant::now());
    }
}

/// `texinfo`'s job is swapped in.
fn swapped(texinfo: usize) {
    let at = ASKED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
        .and_then(|m| m.remove(&texinfo));
    if let Some(at) = at {
        layer::latency::swapped(at);
    }
}

/// In place of `tex_mip_residency_update_q(job) -> issued seq` 0x140122CE0,
/// with `tex_mip_drop_levels_q`, `tex_mip_commit_levels_q` and
/// `tex_mip_create_texture_fresh_range_q`, which only it calls: the job's
/// drops, then its loads, then the count and the job moved to the reading
/// list, stamped with the reader's issued sequence.
pub(super) extern "system" fn residency_update(job: u64) -> u64 {
    let _t = layer::timed(layer::Spot::residency_update);
    let t = at();
    let job = job as usize;
    let mut counter: i32 = 0;
    // SAFETY: the title's job, its ring and entries, its lists; under the
    // title's lock.
    unsafe {
        let (read_at, write_at) = (get::<u32>(job + 0x68), get::<u32>(job + 0x6C));
        if write_at != read_at {
            let ring = get::<usize>(job + 0x60);
            let (capacity, entries) = (get::<u32>(ring + 0x10), get::<usize>(ring));
            let mut i = read_at;
            loop {
                let entry = Entry(entries + 16 * i as usize);
                let levels = entry.levels();
                // 0x140122D5C: drops (cur > w) to none, or of an in-place set.
                if (levels & 7) as u8 > (levels >> 61) as u8 {
                    let texinfo = entry.texinfo();
                    if levels < 1 << 61 || u64::from(t.class(texinfo).n()) < levels >> 61 {
                        drop_levels(t, texinfo, entry, &mut counter);
                    }
                }
                i += 1;
                if i == capacity {
                    i = 0;
                }
                if write_at == i {
                    break;
                }
            }
        }
        let out = get::<i32>(job + 0x7C);
        if out < 0 {
            // 0x140122DBB
            t.pool_release(out.wrapping_mul(-65536) as i64 as u64);
        }
        let mut i = get::<u32>(job + 0x68);
        let write_at = get::<u32>(job + 0x6C);
        if write_at != i {
            let ring = get::<usize>(job + 0x60);
            let (capacity, entries) = (get::<u32>(ring + 0x10), get::<usize>(ring));
            loop {
                let entry = Entry(entries + 16 * i as usize);
                let texinfo = entry.texinfo();
                let class = t.class(texinfo);
                let (cur, w, n) = (entry.cur(), entry.wanted(), class.n());
                if cur >= w {
                    // 0x140122E98: a drop to a coarser whole set (or the
                    // same): one read of the set into a new whole range.
                    if w >= 1 && n >= w {
                        let first = class.first(w);
                        let bytes = u32::from(class.pages(first)) << 12;
                        let size = t.round_size(bytes);
                        let handle = hand_out_whole(
                            t,
                            texinfo,
                            class,
                            first,
                            size,
                            t.name_hash(texinfo),
                            &mut counter,
                        );
                        entry.set_memory(handle);
                        // 0x140122F1B (none for a set the layer has on
                        // the card)
                        t.read_for(
                            handle,
                            layer::wants_reads(handle),
                            texinfo,
                            first,
                            0,
                            0,
                            bytes,
                        );
                        layer::issued(handle);
                        t.slot(texinfo).set_requested(entry.wanted());
                    }
                } else {
                    if cur == 0 {
                        let texture = if n >= w {
                            // 0x140123043: the first residency, whole.
                            let size = t.round_size(u32::from(class.pages(class.first(w))) << 12);
                            fresh_range(
                                t,
                                texinfo,
                                class.first(w),
                                size,
                                class.size(),
                                &mut counter,
                            )
                        } else {
                            // 0x140122F52: the first residency, in place. The
                            // title placed the texture at its range plus
                            // class+48; nothing is added to a handle.
                            let hash = t.name_hash(texinfo);
                            let handle = hand_out(
                                t,
                                Kind::InPlace,
                                texinfo,
                                class,
                                class.first(w),
                                class.size(),
                                hash,
                            );
                            let view =
                                u64::from(class.size().wrapping_sub(u32::from(class.base())));
                            // 0x140122FF3
                            t.create_texture(hash, class, handle, view)
                        };
                        if texture == 0 {
                            unreached(0x1_4012_3060, "tex_create gave no texture for a mip slot");
                        }
                        entry.set_memory(texture);
                    } else if n >= w {
                        // 0x140123015: whole -> whole.
                        let size = t.round_size(u32::from(class.pages(class.first(w))) << 12);
                        let handle = hand_out_whole(
                            t,
                            texinfo,
                            class,
                            class.first(w),
                            size,
                            t.name_hash(texinfo),
                            &mut counter,
                        );
                        entry.set_memory(handle);
                    } else if n >= cur {
                        // 0x140122E62: whole -> in place.
                        let hash = t.name_hash(texinfo);
                        let handle = hand_out(
                            t,
                            Kind::InPlace,
                            texinfo,
                            class,
                            class.first(w),
                            class.size(),
                            hash,
                        );
                        entry.set_memory(handle);
                    }
                    asked(texinfo);
                    // 0x14012306D (in place -> in place: the memory as it is).
                    commit_levels(t, entry.texinfo(), entry);
                }
                i += 1;
                if i == capacity {
                    i = 0;
                }
                if write_at == i {
                    break;
                }
            }
        }
        // 0x14012308B
        let pages_in = get::<i32>(job + 0x78);
        t.pool_release(
            (i64::from(pages_in.wrapping_shl(16))).wrapping_sub(i64::from(counter)) as u64,
        );
        put::<u64>(job + 0x58, u64::MAX);
        let pending = t.g(t.m.globals.jobs_pending);
        put::<usize>(pending, get::<usize>(get::<usize>(pending)));
        put::<usize>(job, 0);
        let reading = t.g(t.m.globals.jobs_reading);
        let tail = t.g(t.m.globals.jobs_reading_tail);
        let last = if get::<usize>(reading) != 0 {
            get::<usize>(tail)
        } else {
            reading
        };
        put::<usize>(last, job);
        put::<usize>(tail, job);
        let seq = t.call0(t.m.calls.issued_seq);
        put::<u64>(job + 0x58, seq);
        seq
    }
}

/// `tex_mip_create_texture_fresh_range_q(texinfo, size, view size,
/// &counter)` 0x145204D60: a whole handle of `size` bytes holding the levels
/// from entry `first` (the residency update's wanted count; the title's
/// function had no use for it), and the texture placed at it with a view of
/// `view` bytes (`size` when 0). The title's allocation could fail and give
/// no texture; a handle is never 0.
fn fresh_range(t: &At, texinfo: usize, first: u32, size: u32, view: u32, counter: &mut i32) -> u64 {
    let class = t.class(texinfo);
    let hash = t.name_hash(texinfo);
    let handle = hand_out_whole(t, texinfo, class, first, size, hash, counter);
    let view = if view != 0 { view } else { size };
    // 0x145204E12
    t.create_texture(hash, class, handle, u64::from(view))
}

/// The slot takes the job's new texture (the residency update's, at
/// `memory`): its storage moves into the slot's texture if it has one,
/// else it becomes the slot's texture.
fn slot_takes(t: &At, slot: Slot, memory: u64) {
    if slot.texture() != 0 {
        t.take_storage(slot.texture(), memory);
    } else {
        slot.set_texture(memory);
        slot.set_resident(0);
    }
}

/// `tex_mip_commit_levels_q(texinfo, entry)` 0x1443C4850: the reads of the
/// job's new levels. A whole set: one read of it into the whole handle. In
/// place: per new level entry (one read of them all for a single slice).
/// The title's mapping of the new levels' pages (pager op 2, per slice) is
/// the handle's level set: set at its hand-out, or here for a growth of the
/// slot texture's handle. Every read asked, the change is issued. A change
/// the layer answered from a texture on the card (`layer::wants_reads`)
/// makes none of the reads; the rest is as the title's (the job's stamp,
/// lists and the pool's count are the residency update's, unchanged).
fn commit_levels(t: &At, texinfo: usize, entry: Entry) {
    let slot = t.slot(texinfo);
    let (cur, w) = (entry.cur(), entry.wanted());
    if cur == 0 && w == 0 {
        // 0x1443C48CF
        slot.set_texture(entry.memory());
        slot.set_resident(0);
        return;
    }
    let class = t.class(texinfo);
    let n = class.n();
    if n >= w {
        // 0x1443C48DF: the whole set into the whole handle.
        let memory = entry.memory();
        let handle = if memory == 0 {
            // 0x1443C490B
            super::memory(slot.texture())
        } else if cur != 0 {
            memory
        } else {
            // The first residency: the handle is the new texture's memory.
            let handle = super::memory(memory);
            slot_takes(t, slot, memory);
            handle
        };
        let first = class.first(entry.wanted());
        let bytes = u32::from(class.pages(first)) << 12;
        // 0x1443C4BD8
        t.read_for(
            handle,
            layer::wants_reads(handle),
            texinfo,
            first,
            0,
            0,
            bytes,
        );
        layer::issued(handle);
        return;
    }
    let (handle, held) = if cur == 0 {
        // 0x1443C48F5: the first residency, in place.
        slot_takes(t, slot, entry.memory());
        (super::memory(slot.texture()), 0)
    } else if n < cur {
        // 0x1443C4945: in place -> in place, the slot texture's handle grows.
        let handle = super::memory(slot.texture());
        set_levels(handle, class.first(w));
        (handle, cur)
    } else {
        // 0x1443C48C1: whole -> in place, every level into the new handle.
        (entry.memory(), 0)
    };
    // The layer may have the new level set on the card: then no read.
    let wants = layer::wants_reads(handle);
    // 0x1443C4962
    let next = class.first(held + 1);
    let start = if held == 0 { 0 } else { class.offset(next) };
    let slices = class.slices();
    if slices != 0 {
        let to = u32::from(class.offset(next)) << 12;
        let last = class.first(w);
        let bytes = u32::from(
            class
                .pages(last)
                .wrapping_add(class.offset(last))
                .wrapping_sub(start),
        ) << 12;
        if slices == 1 {
            // 0x1443C4A7F: the new levels in one read.
            t.read_for(handle, wants, texinfo, next, 0, to, bytes);
            layer::issued(handle);
            return;
        }
    }
    if (held as u8) < (w as u8) {
        let mut k = held;
        loop {
            k += 1;
            let at = class.first(k);
            // SAFETY: the title's texinfo; `tex_mip_class_level_bytes(its
            // first dword, level entry)`.
            let level = unsafe {
                t.call2(
                    t.m.calls.level_bytes,
                    u64::from(get::<u32>(texinfo)),
                    u64::from(at),
                )
            } as u32;
            if slices != 0 {
                let part = level & 0xFFF_0000;
                let mut from = 0u32;
                for slice in 0..u32::from(slices) {
                    let to = u32::from(class.offset(at))
                        .wrapping_add(slice.wrapping_mul(u32::from(class.stride())))
                        << 12;
                    // 0x1443C4B41
                    t.read_for(handle, wants, texinfo, at, from, to, part);
                    from = from.wrapping_add(part);
                }
            }
            if k == w {
                break;
            }
        }
    }
    layer::issued(handle);
}

/// `tex_mip_drop_levels_q(texinfo, entry, &counter)` 0x1443C4D90: a drop
/// to no level gives the slot texture's handle back and releases or empties
/// the texture; a drop in place shrinks the handle's level set (the title
/// unmapped the dropped levels' pages, pager op 5 per slice).
fn drop_levels(t: &At, texinfo: usize, entry: Entry, counter: &mut i32) {
    let slot = t.slot(texinfo);
    let (cur, w) = (entry.cur(), entry.wanted());
    if cur == 0 && w == 0 {
        // 0x1443C4F03
        if slot.dword8() == 0 && slot.texture() != 0 {
            t.release_ref(slot.texture());
            slot.set_texture(0);
            slot.set_resident(0);
        }
        return;
    }
    let class = t.class(texinfo);
    let n = class.n();
    let keep = if n >= cur {
        // 0x1443C4F1E: a whole set dropped. The residency update calls the
        // drop only for w == 0 or n < w, so with n >= cur > w, w is 0.
        if w != 0 {
            unreached(0x1_443C_4F4E, "a whole set dropped to some levels");
        }
        let size = t.round_size(u32::from(class.pages(class.first(cur))) << 12);
        // 0x1443C4F49: `tex_mip_free_fresh_range_q`.
        let texture = slot.texture();
        if let Some(bytes) = release_whole(super::memory(texture), size) {
            *counter = counter.wrapping_sub(bytes as i32);
        }
        set_memory(texture, 0);
        entry.memory() != 0 || slot.dword8() != 0
    } else if w == 0 {
        // 0x1443C4EC9: in place, to none.
        let (dword8, memory) = (slot.dword8(), entry.memory());
        free_texture_va(slot.texture());
        memory != 0 || dword8 != 0
    } else {
        // 0x1443C4F6D: in place, to fewer.
        let handle = super::memory(slot.texture());
        set_levels(handle, class.first(w));
        layer::issued(handle);
        if u32::from(slot.resident()) > w {
            slot.set_resident(w);
        }
        return;
    };
    if keep {
        // 0x1443C4F88
        t.take_storage(slot.texture(), 0);
        t.set_min_mip(slot.texture(), 0);
    } else {
        // 0x1443C4F5F
        t.release_ref(slot.texture());
        slot.set_texture(0);
    }
    slot.set_resident(0);
}

/// `tex_mip_free_texture_va_q(texture)` 0x14041DB90: an in-place texture's
/// handle released and its memory field cleared (the title gave the range's
/// address space back), with no count.
fn free_texture_va(texture: u64) {
    let handle = memory(texture);
    if handle != 0 {
        release_in_place(handle);
        set_memory(texture, 0);
    }
}

/// In place of `tex_mip_release_levels_q(texinfo, entry)` 0x140121C70: a
/// job whose memory changed gives the old memory back (entry +8) after its
/// swap-in; the slot's counters and view as the title's.
pub(super) extern "system" fn release_levels(texinfo: u64, entry: u64) -> u64 {
    let _t = layer::timed(layer::Spot::release_levels);
    let t = at();
    let (texinfo, entry) = (texinfo as usize, Entry(entry as usize));
    let cur = entry.cur();
    if cur == 0 {
        return 0;
    }
    let w = entry.wanted();
    let slot = t.slot(texinfo);
    let class = t.class(texinfo);
    let n = class.n();
    if n >= cur {
        // 0x140121D40: the old whole range.
        slot.set_requested(w);
        slot.pending().fetch_sub(1, Ordering::SeqCst);
        if slot.pending().load(Ordering::SeqCst) == 0 {
            slot.set_resident(entry.wanted());
            let first = slot.shown(class);
            if class.late_view() {
                // 0x140121E9A
                t.set_min_mip(slot.texture(), first);
            } else {
                // 0x140121E82
                t.slot_set_min_mip(texinfo, first);
            }
        }
        let size = t.round_size(u32::from(class.pages(class.first(entry.cur()))) << 12);
        // 0x140121EE7: `xmem_mip_free_gpu_only`; 0x140121F02 the count.
        if let Some(bytes) = release_whole(entry.memory(), size).or((!small(size)).then_some(size))
        {
            if bytes != 0 {
                t.pool_release(u64::from(bytes));
            }
        }
    } else if n >= w {
        // 0x140121CD4: the old in-place memory (in place -> whole).
        slot.set_requested(w);
        slot.pending().fetch_sub(1, Ordering::SeqCst);
        if slot.pending().load(Ordering::SeqCst) == 0 {
            slot.set_resident(entry.wanted());
            // 0x140121DF5
            t.slot_set_min_mip(texinfo, slot.shown(class));
        }
        let at = class.first(entry.cur());
        let bytes = ((u32::from(class.offset(at)) + u32::from(class.pages(at))) << 12)
            .wrapping_add(0xFFFF)
            & 0x3FFF_0000;
        // 0x140121E56, 0x140121E62: the unmap and the address space's free.
        release_in_place(entry.memory());
        // 0x140121E73
        t.pool_release(u64::from(bytes));
    }
    0
}

/// In place of `tex_mip_release_ready_q(class key, levels, old memory)`
/// 0x144FD2620: whether the old memory of a releasing job has no read
/// still to land (the title asked whether its pages were I/O-pinned).
pub(super) extern "system" fn release_ready(key: u64, levels: u64, old: u64) -> u64 {
    let _t = layer::timed(layer::Spot::release_ready);
    let t = at();
    let cur = (levels & 7) as u32;
    if cur == 0 {
        return 1;
    }
    let class = Class(t.g(t.m.globals.classes) + 56 * (key as usize & 0xFFF));
    let n = class.n();
    if n < cur && u64::from(n) < levels >> 61 {
        return 1;
    }
    // 0x144FD2697
    if !layer::is_handle(old) {
        warn(Warn::NotHandle, || {
            format!("a releasing job's old memory is no handle ({old:#x})")
        });
        return 1;
    }
    u64::from(!layer::reads_pending(old))
}

/// In place of `tex_mip_drop_ready_q(texinfo, levels)` 0x144FD26E0:
/// whether the slot texture's handle has no read still to land (the title
/// asked whether the dropped levels' pages were I/O-pinned).
pub(super) extern "system" fn drop_ready(texinfo: u64, levels: u64) -> u64 {
    let _t = layer::timed(layer::Spot::drop_ready);
    let t = at();
    let texinfo = texinfo as usize;
    let (cur, w) = ((levels & 7) as u32, (levels >> 61) as u32);
    if cur == 0 && w == 0 {
        return 1;
    }
    let class = t.class(texinfo);
    if class.n() < cur {
        // 0x144FD2783
        if class.slices() == 0 {
            return 1;
        }
    } else if w != 0 {
        // 0x144FD272C
        return 1;
    }
    // 0x144FD2818, 0x144FD2762
    let handle = memory(t.slot(texinfo).texture());
    if !layer::is_handle(handle) {
        warn(Warn::NotHandle, || {
            format!("a dropping texture's memory is no handle ({handle:#x})")
        });
        return 1;
    }
    u64::from(!layer::reads_pending(handle))
}

/// In place of `tex_mip_swap_in_levels(texinfo, entry)` 0x1443C4BF0: the
/// slot texture takes the job's levels. A whole set or a switch to a whole
/// set: the texture's memory becomes the job's handle and the job keeps the
/// old one for its release (the title rounded an old in-place address down
/// to 64 KiB; a handle is kept as it is). The view as the title's.
pub(super) extern "system" fn swap_in(texinfo: u64, entry: u64) -> u64 {
    let _t = layer::timed(layer::Spot::swap_in);
    let (texinfo, entry) = (texinfo as usize, Entry(entry as usize));
    swap_levels(at(), texinfo, entry);
    swapped(texinfo);
    0
}

/// The body of `tex_mip_swap_in_levels`.
fn swap_levels(t: &At, texinfo: usize, entry: Entry) {
    let slot = t.slot(texinfo);
    let texture = slot.texture();
    if texture == 0 {
        return;
    }
    let (cur, w) = (entry.cur(), entry.wanted());
    let class = t.class(texinfo);
    let n = class.n();
    if cur != 0 && (n >= cur || n >= w) {
        let old = memory(texture);
        let pitch = if n >= cur {
            // 0x1443C4C78
            let bytes = if n >= w {
                u32::from(class.pages(class.first(w))) << 12
            } else {
                class.size().wrapping_sub(u32::from(class.base()))
            };
            bytes >> 10
        } else {
            // 0x1443C4C9C
            4 * u32::from(class.pages(class.first(w)))
        };
        // The new handle shows the old one's image until its own is shown:
        // the view the title rewrites below (`set_min_mip`) names it.
        layer::succeed(old, entry.memory());
        set_memory(texture, entry.memory());
        // SAFETY: the title's texture: the word +0xC and the dword +8.
        unsafe {
            let at = texture as usize;
            put::<u16>(at + 0xC, get::<u16>(at + 0xC) & 0xF000 | 0x400);
            put::<u32>(at + 8, pitch);
        }
        entry.set_memory(old);
        slot.pending().fetch_add(1, Ordering::SeqCst);
    } else {
        // 0x1443C4C52: the first residency, or in place -> in place.
        if slot.pending().load(Ordering::SeqCst) == 0 {
            slot.set_resident(entry.wanted());
        }
        entry.set_memory(0);
        slot.set_requested(entry.wanted());
    }
    // 0x1443C4D1E
    if !class.late_view() || entry.memory() == 0 {
        layer::note_swap_unshown(memory(slot.texture()));
        // 0x1443C4D8B
        t.set_min_mip(slot.texture(), slot.shown(class));
    }
}

/// In place of `tex_mip_slot_free_memory_q(texinfo, &slot.texture) ->
/// texture` 0x14516B5D0, with `tex_mip_free_fresh_range_q`: the slot
/// texture's handle released and the count given back (a small range at
/// its size), the slot returned to the free list.
pub(super) extern "system" fn slot_free_memory(texinfo: u64, at_texture: u64) -> u64 {
    let _t = layer::timed(layer::Spot::slot_free_memory);
    let t = at();
    let texinfo = texinfo as usize;
    // SAFETY: the title's slot field.
    let texture = unsafe { get::<u64>(at_texture as usize) };
    if memory(texture) != 0 {
        let class = t.class(texinfo);
        // SAFETY: the title's texinfo.
        let index = unsafe { get::<u16>(texinfo + 6) };
        let slot = t.slot(texinfo);
        let requested = u32::from(slot.requested());
        let in_place = if requested != 0 {
            class.n() < requested
        } else {
            class.n() == 0
        };
        if in_place {
            // 0x14516B649
            free_texture_va(texture);
        } else {
            // SAFETY: the title's texinfo; `tex_mip_slot_requested_bytes_q(its
            // first dword, slot index)`.
            let bytes = unsafe {
                t.call2(
                    t.m.calls.requested_bytes,
                    u64::from(get::<u32>(texinfo)),
                    u64::from(index),
                )
            } as u32;
            let size = t.round_size(bytes);
            // 0x14516B682: `tex_mip_free_fresh_range_q`, of the slot's texture.
            let owner = slot.texture();
            let given = release_whole(memory(owner), size).or((!small(size)).then_some(size));
            set_memory(owner, 0);
            if let Some(bytes) = given {
                if bytes != 0 {
                    // 0x14516B69D
                    t.pool_release(u64::from(bytes));
                }
            }
        }
    }
    // SAFETY: as above; `tex_mip_slot_push_free_q(texinfo)`.
    unsafe {
        put::<u64>(at_texture as usize, 0);
        t.call1(t.m.calls.push_free, texinfo as u64);
    }
    texture
}
