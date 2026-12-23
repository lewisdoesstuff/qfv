//! The full path of one view record: decode, resolve, write, and tell the
//! caller whether the outcome can be kept as a translation.

use super::*;

// ---- Stage 4A Phase 2: records on the card ------------------------------

/// A view record `view` (none: the record names no live view) of the view
/// heap's slot `index`.
/// Returns bucket index for `VIEW_SPLIT`: 0=cbv, 1=buf, 2=tex, 3=null/other.
pub(super) fn write_view(
    b: &Backend,
    index: u32,
    view: Option<View>,
    snap: Option<&mut std::sync::Arc<victory_vk::addr::AddrTable>>,
) -> usize {
    write_view_out(b, index, view, snap, None, None)
}

/// [`write_view`], telling `out` the slot's whole outcome when it is a plain
/// buffer one ([`Xlat`]: a buffer descriptor, no pin, texel, BDA record or
/// acceleration structure), for the sync's translated-record cache, and
/// `tex_out` the same of a texture view ([`TexXlat`]).
pub(super) fn write_view_out(
    b: &Backend,
    index: u32,
    view: Option<View>,
    snap: Option<&mut std::sync::Arc<victory_vk::addr::AddrTable>>,
    out: Option<&mut Option<Xlat>>,
    tex_out: Option<&mut Option<TexXlat>>,
) -> usize {
    let mut ts = st_now();
    let mut tex_kept: Option<TexXlat> = None;
    // The descriptor written, when no title range was pinned for it (or,
    // with the wide apply, when one was).
    let mut plain_desc: Option<BufferDesc> = None;
    let keep_pinned = out.is_some() && xlat_wide_now();
    // Wave 11B: a typed view's storage and texel descriptors are kept too.
    let keep_texel = out.is_some() && xlat2_texel_on();
    let t = table(false);
    // `kinds` covers the title's slots only, so the null slot past them
    // (r1u) is never written here.
    let (Some(meta), true) = (t.slots.get(index as usize), index < b.heap.slots) else {
        count(REFUSED, 1);
        return 3;
    };
    let kind_cell = &meta.kind;
    let before_raw = kind_cell.load(std::sync::atomic::Ordering::Acquire);
    let before = kind_from(before_raw);
    let had_texel = before_raw & HAS_TEXEL != 0;
    let had_title = before_raw & HAS_TITLE != 0;
    let had_stride = before_raw & HAS_STRIDE != 0;
    let had_accel = before_raw & HAS_ACCEL != 0;
    let was_image = before.is_some_and(is_image_kind);
    // vk-xlat2-1200cyc: this slot's own image null (a buffer, a constant
    // or a null over an image) through the batch; dropped before a texture
    // view's or an acceleration structure's write (`texture_view_fast`
    // takes its own around the slot's store only: its fill, adopt and
    // repoint store at once). Only needed when `was_image` is true.
    let mut defer = if was_image { image_defer() } else { None };
    // r1v: binding 1 (the texel array) follows every write of the slot: a
    // typed view's texel descriptor, else a texel null.
    let texel_array = b.heap.has_texel_array();
    let mut texel: Option<BufferDesc> = None;
    let Some(view) = view else {
        // Not a view of ours (never written, or a view that went): the slot
        // reads a null of the kind it held; one that held nothing is left.
        if let Some(kind) = before {
            leave_image(b, index, before);
            ts = st(S_NL_LEAVE, ts);
            if had_accel {
                crate::vkrt::forget_slot(index);
            }
            if let Ok(old) = b.heap.write_null_fast(index, kind, was_image, had_title) {
                if let Some(old) = old {
                    slot_unpin(b, old);
                }
                count(NULLS, 1);
            }
            st(S_NL_WRITE, ts);
            if had_stride {
                b.strides.clear(index);
            }
            if texel_array && had_texel {
                let _ = b.heap.write_texel(&b.dev, index, None);
            }
            // Wave 8: mark slot cleared so subsequent non-view writes don't
            // re-run `leave_image` (sharded `rev` + `ViewCache::index` locks)
            // and `put_null` over and over.
            kind_cell.store(0, std::sync::atomic::Ordering::Release);
        }
        return 3;
    };
    let buffer_base =
        |r: usize| crate::resource::buffer_bytes(r as This).map(|(base, _)| base as u64);
    let planned = plan(&view, buffer_base);
    // The title address the descriptor translates (XLAT-2's span start).
    let title = match planned {
        Plan::Cbv { address, .. } | Plan::Buffer { address, .. } => address,
        _ => 0,
    };
    let bucket = match planned {
        Plan::Cbv { .. } => 0,
        Plan::Buffer { .. } => 1,
        Plan::Texture { .. } => 2,
        _ => 3,
    };
    // A slot that named an image and is to name something else lets go of
    // the image first (P3b), before the new descriptor is stored.
    if !matches!(planned, Plan::Texture { .. } | Plan::Sampler) {
        leave_image(b, index, before);
    }
    if had_accel && !matches!(planned, Plan::Accel(_)) {
        crate::vkrt::forget_slot(index);
    }
    ts = st(S_WV_PLAN, ts);
    // The kind the slot holds afterwards, its strides entry if it is a
    // buffer view, and whether it pinned a Class B title range.
    let mut has_accel = false;
    let (now, strides, now_has_title) = match planned {
        Plan::Cbv { address, size } => {
            let len = u64::from(size);
            let mut pinned = false;
            let wrote = len > 0
                && resolve_with(b, snap, address, len).is_some_and(|(card_addr, class)| {
                    let desc = BufferDesc::Cbv {
                        address: card_addr,
                        len,
                    };
                    let pin =
                        (class == victory_mem::Class::Section).then_some(Range::new(address, len));
                    pinned = pin.is_some();
                    let ok = put_buffer_fast(b, index, &desc, pin, was_image, had_title);
                    // vk-desc-micro-opt: a pinned one is kept for the
                    // wide apply (its kind byte says it pins).
                    if ok && (!pinned || keep_pinned) {
                        plain_desc = Some(desc);
                    }
                    ok
                });
            if !wrote {
                pinned = false;
                put_null(b, index, NullKind::Uniform);
            }
            (NullKind::Uniform, None, pinned)
        }
        Plan::Buffer {
            address,
            len,
            shape,
            writable,
            stride,
        } => {
            // r1v: with the texel array a typed view is a storage descriptor
            // here (raw reads) and a texel one in binding 1 (typed reads).
            let both = texel_array && matches!(shape, Shape::Texel(_));
            let kind = if both {
                NullKind::Storage
            } else {
                buffer_kind(shape, writable)
            };
            let mut pinned = false;
            let wrote = len > 0
                && resolve_with(b, snap, address, len).is_some_and(|(card_addr, class)| {
                    let desc = match shape {
                        Shape::Texel(format) if both => {
                            texel = Some(BufferDesc::Texel {
                                address: card_addr,
                                len,
                                format,
                                writable,
                            });
                            BufferDesc::Storage {
                                address: card_addr,
                                len,
                                writable,
                            }
                        }
                        Shape::Storage => BufferDesc::Storage {
                            address: card_addr,
                            len,
                            writable,
                        },
                        Shape::Texel(format) => BufferDesc::Texel {
                            address: card_addr,
                            len,
                            format,
                            writable,
                        },
                    };
                    let pin =
                        (class == victory_mem::Class::Section).then_some(Range::new(address, len));
                    pinned = pin.is_some();
                    let ok = put_buffer_fast(b, index, &desc, pin, was_image, had_title);
                    // vk-desc-micro-opt: a pinned one is kept for the
                    // wide apply (its kind byte says it pins).
                    if ok && (!pinned || keep_pinned) {
                        plain_desc = Some(desc);
                    }
                    ok
                });
            if !wrote {
                pinned = false;
                texel = None;
                put_null(b, index, kind);
            }
            (kind, Some((stride, address)), pinned)
        }
        Plan::Texture { unordered } => {
            defer = None;
            // The image descriptor, or a null of the kind (counted).
            texture_view_fast(
                b,
                index,
                &view,
                unordered,
                had_title,
                tex_out.is_some().then_some(&mut tex_kept),
            );
            (image_kind(unordered), None, false)
        }
        Plan::Sampler => {
            // A sampler in the view heap: nothing a shader reads there.
            count(UNSUPPORTED, 1);
            return 3;
        }
        Plan::Null(kind) => {
            if let Ok(old) = b.heap.write_null_fast(index, kind, was_image, had_title) {
                if let Some(old) = old {
                    slot_unpin(b, old);
                }
                count(NULLS, 1);
            }
            (kind, None, false)
        }
        Plan::Accel(console_va) => {
            defer = None;
            // `VICTORY_VK_HW_RT=1`: the host structure built for the console
            // one (the empty one until it is; 0 with the manager off, a null
            // structure as before). The slot is written again at each build.
            let host_va = if crate::vkrt::requested() {
                has_accel = console_va != 0;
                crate::vkrt::tlas_for_slot(console_va, index)
            } else {
                0
            };
            let tag = if has_accel {
                crate::vkrt::accel_tag(console_va)
            } else {
                0
            };
            if let Ok(old) = b.heap.write_accel(&b.dev, index, host_va, tag) {
                if let Some(old) = old {
                    slot_unpin(b, old);
                }
                if ACCEL_VIEWS[0].fetch_add(1, Relaxed).is_power_of_two() {
                    tracing::info!(
                        written = ACCEL_VIEWS[0].load(Relaxed),
                        failed = ACCEL_VIEWS[1].load(Relaxed),
                        "vk: acceleration-structure views written as null ones (VICTORY_VK_NULL_ACCEL)"
                    );
                }
            } else {
                if has_accel {
                    crate::vkrt::forget_slot(index);
                    has_accel = false;
                }
                ACCEL_VIEWS[1].fetch_add(1, Relaxed);
                put_null(b, index, NullKind::SampledImage);
            }
            (NullKind::SampledImage, None, false)
        }
    };
    ts = st(S_WV_PUT, ts);
    drop(defer);
    let _tail = StEnd(S_WV_TAIL, ts);
    let has_texel = if texel_array && (texel.is_some() || had_texel) {
        let wrote = b.heap.write_texel(&b.dev, index, texel.as_ref()).is_ok();
        if wrote && texel.is_some() {
            count(TEXELS, 1);
            true
        } else {
            false
        }
    } else {
        false
    };
    let has_stride = match strides {
        Some((stride, address)) if is_buffer_view(now) => {
            b.strides.set(index, stride, address);
            true
        }
        _ => {
            if had_stride {
                b.strides.clear(index);
            }
            false
        }
    };
    let flags = (if has_texel { HAS_TEXEL } else { 0 })
        | (if now_has_title { HAS_TITLE } else { 0 })
        | (if has_stride { HAS_STRIDE } else { 0 })
        | (if has_accel { HAS_ACCEL } else { 0 });
    kind_cell.store(code(now) | flags, std::sync::atomic::Ordering::Release);
    // T2.1b: a texture view's outcome is whole when nothing but its image
    // descriptor is left in the slot (no texel, record, strides or title).
    if let (Some(tex_out), Some(x), 0) = (tex_out, tex_kept, flags)
        && bucket == 2
    {
        *tex_out = Some(x);
    }
    let pin_flag = if keep_pinned { HAS_TITLE } else { 0 };
    let kept = match (plain_desc, texel) {
        (Some(desc), None) if flags & !HAS_STRIDE == 0 => Some((desc, None)),
        (Some(desc), None) if keep_pinned && flags & !(HAS_STRIDE | HAS_TITLE) == 0 => {
            Some((desc, None))
        }
        // Wave 11B: a typed view whose texel descriptor went in, over the
        // storage one's range with its access ([`Xlat::texel_desc`]).
        (
            Some(
                desc @ BufferDesc::Storage {
                    address,
                    len,
                    writable,
                },
            ),
            Some(BufferDesc::Texel {
                address: ta,
                len: tl,
                format,
                writable: tw,
            }),
        ) if keep_texel
            && has_texel
            && (ta, tl, tw) == (address, len, writable)
            && flags & !(HAS_STRIDE | HAS_TEXEL | pin_flag) == 0 =>
        {
            Some((desc, Some(format)))
        }
        _ => None,
    };
    if let (Some(out), Some((desc, texel))) = (out, kept)
        && bucket <= 1
    {
        let (stride, address) = match strides {
            Some(s) if has_stride => s,
            _ => (0, 0),
        };
        *out = Some(Xlat {
            desc,
            raw: code(now) | flags,
            stride,
            address,
            title,
            texel,
        });
    }
    bucket
}
