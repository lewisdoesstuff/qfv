//! Texture views written into slots: the resident view of the image that is
//! there now, or a null of the slot's kind until there is one.

use super::*;

/// What writing a texture slot came to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fill {
    /// The image's descriptor.
    Image(vk::Image),
    /// No texture could be made: a null.
    Pending,
    /// The texture cannot show the record: a null.
    Unsupported,
}

/// The slot `slot` of the view heap shows `view` of texture `t` (none: no
/// texture): its image descriptor, noted in the view cache's index first, or
/// a null of the view's kind. `old` gets the title range the slot named
/// before (a buffer's: the caller unpins it). The caller holds the reverse
/// map and the texture alive.
pub(super) fn fill(
    b: &Backend,
    slot: u32,
    view: &View,
    unordered: bool,
    t: Option<&VkTexture>,
    old: &mut Option<Range>,
) -> Fill {
    fill_young(b, slot, view, unordered, t, old, Young::Write, &mut false)
}

/// Texture writes with no texture ([`Fill::Pending`]) over a slot that
/// showed an image, since the last 10 s line ([`take_live_to_null`]).
static LIVE_TO_NULL: AtomicU64 = AtomicU64::new(0);

/// [`LIVE_TO_NULL`] taken (and zeroed), for the 10 s line.
pub(crate) fn take_live_to_null() -> u64 {
    LIVE_TO_NULL.swap(0, Relaxed)
}

/// W40-1: [`LIVE_TO_NULL`] of the title's writes, by what the slot named:
/// the same mip handle (its texture went), another handle or none (a slot
/// reused, or a handle's first write), or no mip handle at all.
static LIVE_TO_NULL_SPLIT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
const LTN_SAME_TEX: usize = 0;
const LTN_REUSE_OR_FIRST: usize = 1;
const LTN_NON_MIP: usize = 2;

/// [`LIVE_TO_NULL_SPLIT`] taken (and zeroed): same_tex, reuse_or_first,
/// non_mip.
pub(crate) fn take_live_to_null_split() -> [u64; 3] {
    std::array::from_fn(|i| LIVE_TO_NULL_SPLIT[i].swap(0, Relaxed))
}

/// [`fill`]; vk-w20a: `young` says what to do when the view to write is
/// young ([`Young`]); `deferred` is set when it was not written (the caller
/// queues the key's adopt).
#[allow(clippy::too_many_arguments)]
pub(super) fn fill_young(
    b: &Backend,
    slot: u32,
    view: &View,
    unordered: bool,
    t: Option<&VkTexture>,
    old: &mut Option<Range>,
    young: Young,
    deferred: &mut bool,
) -> Fill {
    let kind = image_kind(unordered);
    let Some(t) = t else {
        // A slot that showed an image becomes a null (a mip handle with no
        // texture yet was the one-frame black of promotions: `mips::succeed`).
        if b.views.slot_image(slot).is_some() {
            LIVE_TO_NULL.fetch_add(1, Relaxed);
        }
        null_slot(b, slot, kind, old);
        return Fill::Pending;
    };
    // WP-M17: a texture a slot names is about to be used (the pressure
    // eviction's last-use stamp; lock-free, nothing with residency off).
    crate::vk_tex::note_use(t.texture_id(), crate::frame::current() as u32);
    let mut texture = t.texture();
    // Main 12-04: an unordered view of a depth texture names its colour
    // twin (`vk_tex::twin`).
    if unordered && let Some(tw) = t.twin() {
        let format = view_words(view).map_or(0, |w| victory_decode::format::pc_format(w[0]));
        match tw.for_view(format) {
            Some((img, _)) => texture = img.clone(),
            None => {
                crate::vk_tex::twin::TWIN_COUNTS[3].fetch_add(1, Relaxed);
            }
        }
    }
    say_plane(slot, t, &texture);
    let looked = match look(view_words(view).as_ref(), unordered, &texture.desc)
        .and_then(|l| resident(l, texture.first_level))
    {
        Ok(l) => l,
        Err(why) => {
            say_unsupported(why);
            say_unsupported_of(why, t, &texture.desc, unordered, view);
            null_slot(b, slot, kind, old);
            return Fill::Unsupported;
        }
    };
    // (The frame stamp only ages ring views out; an image's is not one.)
    let want = looked.view_desc(texture.image);
    let born = match b.views.get_born(&b.dev, &want, 0) {
        Ok(born) => born,
        Err(e) => {
            refused(&e);
            null_slot(b, slot, kind, old);
            return Fill::Unsupported;
        }
    };
    let mut bytes = born.bytes;
    // vk-w20a: a young view is not written where a list in flight may read
    // it ([`Young`]).
    if young != Young::Write && b.views.is_young(born.serial) {
        let shown = b.views.slot_image(slot).filter(|&(_, k)| k == kind);
        match young {
            Young::TitleLive => {
                if let Some((img, _)) = shown {
                    *deferred = true;
                    w20a_count(W20A_FILL_TITLE_DEFERRED);
                    return Fill::Image(img);
                }
            }
            Young::Repoint => {
                *deferred = true;
                match b.views.safe_alternative(&want) {
                    // The image's newest safe view of this shape: written
                    // below as the view (another level range for a frame).
                    Some((_, alt)) => {
                        w20a_count(W20A_FILL_ALT);
                        bytes = alt;
                    }
                    None => {
                        w20a_count(W20A_FILL_KEPT);
                        return match shown {
                            Some((img, _)) => Fill::Image(img),
                            // Whatever it holds is no live view (a null).
                            None => Fill::Pending,
                        };
                    }
                }
            }
            Young::Write => {}
        }
    }
    // The index first: a slot that named another image moves, so that image's
    // forget cannot null what is stored next.
    b.views.note_slot(texture.image, slot, kind);
    match b.heap.write_image(slot, &bytes) {
        Ok(o) => {
            *old = o;
            Fill::Image(texture.image)
        }
        Err(e) => {
            refused(&e);
            null_slot(b, slot, kind, old);
            Fill::Unsupported
        }
    }
}

/// Whether `prev` and `cur` name the same live title texture for `w20a`
/// young-view deferral (including `Handle(old) -> Handle(new)` mip promotions
/// linked by `mips::succeed`, where the title rewrites a live descriptor slot
/// in flight from `old` to `new`).
#[inline]
fn same_texture_key(prev: TexKey, cur: TexKey) -> bool {
    prev == cur
        || matches!(
            (prev, cur),
            (TexKey::Handle(old), TexKey::Handle(new))
                if crate::vk_tex::mips::is_predecessor(old, new)
        )
}

/// Writes the image descriptor of the texture `view` names (a shader view, or
/// an unordered one if `unordered`) into `slot` and notes the slot with
/// `ViewCache::note_slot`; the reverse map keeps the slot under the texture's
/// key. True if it wrote the descriptor. Otherwise it left a null of the
/// slot's kind: counted as pending when no texture could be made (the map
/// keeps the slot, and the next [`repoint`] of the key fills it), as
/// unsupported when the texture cannot show the record. `out` gets what was
/// written when XLAT-2 can keep it ([`TexXlat`]: an image descriptor of a
/// resource's texture, made on the pre-resolved path, no twin).
pub(super) fn texture_view_fast(
    b: &Backend,
    slot: u32,
    view: &View,
    unordered: bool,
    had_title: bool,
    out: Option<&mut Option<TexXlat>>,
) -> bool {
    slot_audit::start();
    let mut ts = st_now();
    let w20a = w20a_on();
    let source = texture_source(view);
    ts = st(S_TV_SOURCE, ts);
    // The texture, made on first use, with no lock of ours held.
    let texture = source.as_ref().and_then(|s| {
        crate::vk_tex::register();
        let table = crate::vk_tex::global();
        table
            .lookup(&s.key)
            .or_else(|| table.get_or_create(s.key, &s.desc, s.address).ok())
    });
    ts = st(S_TV_TEXTURE, ts);
    // T2.1b: the texture's swap count, read before its image (a swap in
    // between keeps an old count with the new image: never a hit).
    let swaps = texture.as_deref().map_or(0, |t| t.swap_gen());
    let mut twinned = false;
    // Wave 8: pre-resolve the image view + descriptor bytes (sharded RwLock
    // read in `b.views.get`) and stamp `note_use` BEFORE acquiring the global
    // `rev()` mutex. Under `rev()`, we verify `t.texture().image == pre_image`
    // (99.999% hit) and only fall back to `fill()` if a concurrent residency
    // swap replaced the image in between.
    let pre = texture.as_deref().map(|t| {
        crate::vk_tex::note_use(t.texture_id(), crate::frame::current() as u32);
        let mut tex = t.texture();
        let base_img = tex.image;
        if unordered && let Some(tw) = t.twin() {
            twinned = true;
            let format = view_words(view).map_or(0, |w| victory_decode::format::pc_format(w[0]));
            match tw.for_view(format) {
                Some((img, _)) => tex = img.clone(),
                None => {
                    crate::vk_tex::twin::TWIN_COUNTS[3].fetch_add(1, Relaxed);
                }
            }
        }
        say_plane(slot, t, &tex);
        let res = match look(view_words(view).as_ref(), unordered, &tex.desc)
            .and_then(|l| resident(l, tex.first_level))
        {
            Ok(l) => match b.views.get_born(&b.dev, &l.view_desc(tex.image), 0) {
                // vk-w20a: young, not only made by this call (a view another
                // writer made a moment ago comes back as a hit).
                Ok(born) => Ok((
                    tex.image,
                    born.bytes,
                    born.made,
                    born.made || (w20a && b.views.is_young(born.serial)),
                    born.serial,
                )),
                Err(e) => {
                    refused(&e);
                    Err(())
                }
            },
            Err(why) => {
                say_unsupported(why);
                say_unsupported_of(why, t, &tex.desc, unordered, view);
                Err(())
            }
        };
        (base_img, res)
    });
    ts = st(S_TV_PRE, ts);
    let mut old = None;
    // The image, descriptor and birth serial written on the pre-resolved path.
    let mut wrote: Option<(vk::Image, victory_vk::desc::DescBytes, u64)> = None;
    // vk-w16b: the write was left for a gated re-point (see below).
    let mut deferred = false;
    let (filled, slot_named, prev_tex_id) = {
        let mut rev = rev_slot(slot);
        let prev_tex_id = rev
            .by_slot
            .get(&slot)
            .map(|n| n.texture_id)
            .filter(|&id| id != 0);
        // vk-repoint-res-cut: the key's bucket is held in this shard before
        // the texture's image is read below ([`KEY_SHARDS`]).
        let held = match (&texture, &source) {
            (Some(_), Some(s)) => rev.hold(&s.key),
            _ => None,
        };
        let filled = match (&texture, &pre) {
            // vk-fix-slot-audit: the swap count too, not only the handle: two
            // swaps between the pre-resolve and here can bring back the old
            // image's handle on a new image (the old one destroyed), and the
            // pre-resolved bytes are then a destroyed view's descriptor.
            (Some(t), Some((base_img, res)))
                if t.swap_gen() == swaps && t.current_image() == *base_img =>
            {
                let kind = image_kind(unordered);
                // vk-w20a: the slot's reverse-map entry names this key (and
                // kind), and the live view the slot shows (the view index).
                // (Only for a young view: the common write pays nothing.)
                let shown = match res {
                    Ok((_, _, _, true, _))
                        if w20a
                            && source.as_ref().is_some_and(|s| {
                                rev.by_slot.get(&slot).is_some_and(|n| {
                                    same_texture_key(n.key, s.key) && n.unordered == unordered
                                })
                            }) =>
                    {
                        b.views.slot_image(slot).filter(|&(_, k)| k == kind)
                    }
                    _ => None,
                };
                match res {
                    // vk-w20a: a young view (made now or a moment ago, by
                    // anyone) over a slot that shows a live view of this key
                    // (this image, or another image of it): the slot keeps
                    // the view it shows, the key's adopt writes the new one
                    // once the lists in flight now are done.
                    Ok((img, _, made, true, _)) if w20a && shown.is_some() => {
                        let shown_img = shown.map_or(*img, |(i, _)| i);
                        deferred = true;
                        SYNC_FRESH_DEFERRED.fetch_add(1, Relaxed);
                        if !*made {
                            w20a_count(W20A_TITLE_DEFERRED);
                        }
                        if shown_img != *img {
                            w20a_count(W20A_TITLE_OTHER_IMAGE);
                        }
                        Fill::Image(shown_img)
                    }
                    // vk-w16b (run 2066: ~250 a second, after the mips
                    // worker's re-points were gated): the title rewrote a slot
                    // that shows a view of this same image (the same key and
                    // kind: a streamed texture's mip range, `rewrite_view`)
                    // with a view made just now. Lists in flight may read the
                    // slot, and a view made after they were submitted can be
                    // read through its texture-header index's previous header
                    // ([`prepare_views`]). The slot keeps the view it shows
                    // (alive while the image is: the same image, noted under
                    // it), the reverse map takes the new record, and the key
                    // is re-pointed once the lists in flight are done
                    // (`vk_tex::queue_adopt`): a lag of a frame or so, of a
                    // view of the same image.
                    Ok((img, _, true, _, _))
                        if crate::vk_tex::swap_views_first_on()
                            && source.as_ref().is_some_and(|s| {
                                rev.by_slot.get(&slot).is_some_and(|n| {
                                    n.key == s.key
                                        && n.unordered == unordered
                                        && n.image == Some(*img)
                                })
                            })
                            // The view index still lists the slot under the
                            // image: no retire has taken it (the map keeps a
                            // retired image's entry, and a later image can
                            // have its handle), so the slot holds a live view
                            // of it, not a retire's null.
                            && b.views.slot_image(slot) == Some((*img, kind)) =>
                    {
                        deferred = true;
                        SYNC_FRESH_DEFERRED.fetch_add(1, Relaxed);
                        Fill::Image(*img)
                    }
                    Ok((img, bytes, made, young, serial)) => {
                        // vk-w20a: a young view into a slot that shows no live
                        // view of this key (a null, another key's view): the
                        // title's own order (no list in flight reads a slot
                        // the title gives another texture). Counted.
                        if w20a && *young {
                            w20a_count(W20A_TITLE_WRITTEN);
                        }
                        // vk-w16b: the title rewrote a slot that showed this
                        // key's texture (another image of it) with a view made
                        // just now: counted, not gated.
                        if *made
                            && let Some(s) = &source
                            && rev
                                .by_slot
                                .get(&slot)
                                .is_some_and(|n| n.key == s.key && n.image.is_some())
                        {
                            SYNC_FRESH_LIVE.fetch_add(1, Relaxed);
                        }
                        // Wave H6c: skip redundant `ViewCache::note_slot` lock
                        // when this slot already holds the same live base image.
                        let already_noted = !twinned
                            && source.as_ref().is_some_and(|s| {
                                rev.by_slot.get(&slot).is_some_and(|n| {
                                    n.key == s.key
                                        && n.image == Some(*img)
                                        && n.unordered == unordered
                                        && n.texture_id == t.id()
                                })
                            })
                            && b.views.is_occupied(slot);
                        if !already_noted {
                            b.views.note_slot(*img, slot, kind);
                        } else {
                            debug_assert_eq!(b.views.slot_image(slot), Some((*img, kind)));
                        }
                        let written = {
                            let _defer = image_defer();
                            b.heap.write_image_fast(slot, bytes, had_title)
                        };
                        match written {
                            Ok(o) => {
                                old = o;
                                wrote = Some((*img, *bytes, *serial));
                                Fill::Image(*img)
                            }
                            Err(e) => {
                                refused(&e);
                                null_slot(b, slot, kind, &mut old);
                                Fill::Unsupported
                            }
                        }
                    }
                    Err(()) => {
                        null_slot(b, slot, kind, &mut old);
                        Fill::Unsupported
                    }
                }
            }
            // A swap between the pre-resolve and here (or no texture): the
            // current image, as before. vk-w20a: a young view over a live
            // view of this key waits for the adopt, as above.
            _ => {
                let same_key = w20a
                    && source.as_ref().is_some_and(|s| {
                        rev.by_slot.get(&slot).is_some_and(|n| {
                            same_texture_key(n.key, s.key) && n.unordered == unordered
                        })
                    });
                let young = if same_key {
                    Young::TitleLive
                } else {
                    Young::Write
                };
                // W40-1: a slot that showed an image becomes a null
                // ([`LIVE_TO_NULL`]): split by what it named before.
                if texture.is_none() && b.views.slot_image(slot).is_some() {
                    let key = source.as_ref().map(|s| s.key);
                    let class = match key {
                        Some(k @ TexKey::Handle(_)) => {
                            if rev.by_slot.get(&slot).is_some_and(|n| n.key == k) {
                                LTN_SAME_TEX
                            } else {
                                LTN_REUSE_OR_FIRST
                            }
                        }
                        _ => LTN_NON_MIP,
                    };
                    LIVE_TO_NULL_SPLIT[class].fetch_add(1, Relaxed);
                }
                fill_young(
                    b,
                    slot,
                    view,
                    unordered,
                    texture.as_deref(),
                    &mut old,
                    young,
                    &mut deferred,
                )
            }
        };
        let texture_id = texture.as_ref().map_or(0, |t| t.id());
        let slot_named = name_texture_slot(
            &mut rev,
            slot,
            source.as_ref().map(|s| s.key),
            view,
            unordered,
            texture_id,
            filled,
        );
        rev.unhold(held);
        (filled, slot_named, prev_tex_id)
    };
    ts = st(S_TV_LOCKED, ts);
    finish_texture_slot(
        b,
        slot,
        source.as_ref().map(|s| s.key),
        texture.as_ref(),
        filled,
        slot_named,
        old,
    );
    // vk-w16b: the deferred write lands with the key's gated re-point.
    // Hold the previously shown `TexImage` alive until `adopt_step` completes
    // `repoint` so `retire_image` cannot null the slot in between.
    if deferred && let (Some(s), Some(t)) = (source.as_ref(), texture.as_ref()) {
        let keep = prev_tex_id
            .and_then(|id| u32::try_from(id).ok())
            .and_then(|id| crate::vk_tex::global().by_id(victory_mem::TextureId(id)))
            .map(|old_t| old_t.texture());
        if !crate::vk_tex::queue_adopt_keep(s.key, t, keep) {
            repoint(s.key, t);
        }
    }
    st(S_TV_FINISH, ts);
    // vk-w20a: a young view is not kept for XLAT-2 (its hits write without
    // this function's checks); the next write of the record after the view
    // is safe keeps it.
    let wrote = match wrote {
        Some((_, _, serial)) if w20a && b.views.is_young(serial) => {
            w20a_count(W20A_XLAT_REFUSED);
            None
        }
        w => w,
    };
    if let (Some(out), Some((image, bytes, _)), Some(t), Some(s), false) =
        (out, wrote, texture.as_deref(), source.as_ref(), twinned)
    {
        let is_placed = matches!(view, View::Placed(..));
        if is_placed || matches!(view, View::Shader(..) | View::Unordered(..)) {
            if let Some((resource, is_handle)) = match s.key {
                TexKey::Resource(r) => Some((r, false)),
                TexKey::Handle(a) => Some((a as usize, true)),
                _ => None,
            } {
                *out = Some(TexXlat {
                    resource,
                    texture_id: t.id(),
                    swaps,
                    image,
                    bytes,
                    unordered,
                    is_handle,
                    is_placed,
                });
            }
        }
    }
    matches!(filled, Fill::Image(_))
}

/// What [`name_texture_slot`] leaves for after the reverse map's lock: the
/// key and texture a slot named first (WP-M28's `on_named`), whether slots
/// waiting for the texture are filled now, and whether the shard is pruned.
pub(super) struct SlotNamed {
    pub(super) named: Option<(TexKey, u64)>,
    adopt: bool,
    need_prune: bool,
}

/// The reverse map's side of a texture view written into `slot` (`filled`,
/// against texture `texture_id`, 0: none) for `view` of `key` (none: the view
/// names no texture), under the slot's shard `rev`: the slot is kept under
/// the key, and the slot's kind published while the lock is held (so a
/// concurrent non-image `write_view` of this slot cannot see
/// `was_image == false` and leave a live descriptor in binding 2,
/// `heap.image`). The full path and XLAT-2's texture hits both come here.
pub(super) fn name_texture_slot(
    rev: &mut Rev,
    slot: u32,
    key: Option<TexKey>,
    view: &View,
    unordered: bool,
    texture_id: u64,
    filled: Fill,
) -> SlotNamed {
    let mut named = None;
    match key {
        Some(key) => {
            if rev.set(
                slot,
                Named::new(
                    key,
                    view.clone(),
                    unordered,
                    texture_id,
                    match filled {
                        Fill::Image(i) => Some(i),
                        _ => None,
                    },
                ),
            ) {
                named = Some((key, texture_id));
            }
        }
        None => {
            rev.remove(slot);
        }
    }
    if let Some(meta) = table(false).slots.get(slot as usize) {
        meta.kind.store(
            code(image_kind(unordered)),
            std::sync::atomic::Ordering::Release,
        );
    }
    // Slots of this texture that waited for it are filled now.
    let adopt = matches!(filled, Fill::Image(_)) && key.is_some_and(|k| rev.has_pending(&k));
    if rev.prune_at == 0 {
        rev.prune_at = 512;
    }
    let need_prune = rev.by_slot.len() >= rev.prune_at;
    SlotNamed {
        named,
        adopt,
        need_prune,
    }
}

/// A texture view's write, after the reverse map's lock is let go: the
/// first naming (WP-M28: the texture may be stale, no slot named it until
/// this write), the unpin of the title range the slot held, the counts, the
/// slots that waited for the texture, the shard's prune.
pub(super) fn finish_texture_slot(
    b: &Backend,
    slot: u32,
    key: Option<TexKey>,
    texture: Option<&std::sync::Arc<VkTexture>>,
    filled: Fill,
    s: SlotNamed,
    old: Option<Range>,
) {
    if let Some((key, id)) = s.named {
        crate::vk_tex::on_named(key, id);
    }
    if let Some(o) = old {
        slot_unpin(b, o);
    }
    match filled {
        Fill::Image(_) => count_tex(T_VIEWS, 1),
        Fill::Pending => count(TEXTURES_PENDING, 1),
        Fill::Unsupported => count_tex(T_UNSUPPORTED, 1),
    }
    // T3.1: view-table entries that waited for this texture.
    if bindless::on()
        && matches!(filled, Fill::Image(_))
        && let (Some(k), Some(t)) = (key, texture)
    {
        bindless::texture_filled(k, t);
    }
    // vk-fix-slot-audit: queued and re-pointed once lists in flight that
    // read the waiting slots are done (`vk_tex::queue_adopt`); at once when
    // that is off.
    if s.adopt
        && let (Some(k), Some(t)) = (key, texture)
        && !crate::vk_tex::queue_adopt(k, t)
    {
        repoint(k, t);
    }
    if s.need_prune {
        prune_shard(rev_shard_of(slot));
    }
}
