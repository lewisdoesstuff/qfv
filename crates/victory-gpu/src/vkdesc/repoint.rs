//! A texture key's slots move to another image, or are let go of when the
//! texture or its handle is gone.

use super::*;

/// The texture of `key` is now `t` (WP-20b's grow and shrink: the same
/// texture on another image; also a texture made after slots named it): every
/// slot that names the key is decoded again against `t.texture()`. For each,
/// the view cache's index moves to the new image first, so that
/// `forget_image` of the old one finds none of them, and then the new
/// descriptor is stored. A no-op for a key no slot names. The caller keeps `t`
/// alive; it takes no lock but the reverse map's.
pub(crate) fn repoint(key: TexKey, t: &VkTexture) {
    let Some(b) = active() else { return };
    // V4: the card's image entries of the key, before the reverse map.
    arch_a::img::repoint(key, t);
    // T3.1: the view table's entries of the key go to their other bank
    // (none of them is in the reverse map), before the caller retires the
    // old image.
    if bindless::on() {
        bindless::repoint(key, t);
    }
    let mut old = Vec::new();
    let mut rewritten = 0u64;
    let mut moved = false;
    let w20a = w20a_on();
    let mut requeue = false;
    // Hold every reverse-map shard that may name the key at once, in
    // canonical order, so a concurrent `copy_slots(to, from)` cannot copy an
    // old descriptor from a higher shard into a lower shard that `repoint`
    // already visited (runs 1319/1320/1323/1463 `VK_ERROR_DEVICE_LOST` on
    // freed ImageArena blocks). vk-repoint-res-cut: only the shards of the
    // key's bucket ([`KEY_SHARDS`]: the swap's new image is stored, so the
    // fence there orders it before the read); was all 64.
    let Some(mut all_shards) = lock_key_shards(key_ref_bucket(&key)) else {
        return;
    };
    for rev in all_shards.iter_mut().flatten() {
        let slots = rev.slots_of(&key);
        if slots.is_empty() {
            continue;
        }
        if let Some(ent) = rev.by_key.get_mut(&key) {
            if ent.id != t.id() {
                moved = true;
            }
            ent.id = t.id();
        }
        for slot in slots {
            let Some(n) = rev.by_slot.named(&slot) else {
                continue;
            };
            let mut o = None;
            // vk-w20a: never a young view ([`Young::Repoint`]).
            let mut kept = false;
            let filled = fill_young(
                b,
                slot,
                &n.view,
                n.unordered,
                Some(t),
                &mut o,
                if w20a { Young::Repoint } else { Young::Write },
                &mut kept,
            );
            requeue |= kept;
            old.extend(o);
            rev.set(
                slot,
                n.showing(
                    t.id(),
                    match filled {
                        Fill::Image(i) => Some(i),
                        _ => None,
                    },
                ),
            );
            match filled {
                Fill::Image(_) => count_tex(T_VIEWS, 1),
                _ => count_tex(T_UNSUPPORTED, 1),
            }
            rewritten += 1;
        }
    }
    drop(all_shards);
    // vk-w20a: a slot that waits for a young view: the key's adopt writes it
    // once a gate read after the view is reached (the texture of the key,
    // if it is still `t`).
    if requeue {
        w20a_count(W20A_REPOINT_REQUEUED);
        if let Some(arc) = crate::vk_tex::global()
            .lookup(&key)
            .filter(|a| a.id() == t.id())
        {
            crate::vk_tex::queue_adopt(key, &arc);
        }
    }
    if rewritten == 0 {
        return;
    }
    // WP-M28: after the reverse map's lock.
    if moved {
        crate::vk_tex::on_named(key, t.id());
    }
    for o in old {
        slot_unpin(b, o);
    }
    count_tex(T_REPOINTS, 1);
    count_tex(T_REPOINTED, rewritten);
    arch_a::count_repoints(rewritten);
}

/// WP-M25 (read only; the card-budget audit's question "does any heap slot
/// still name this texture?"): for each `(key, texture id)`, the number of
/// slots that name it now (0: none). One lock per shard for the whole slice.
pub(crate) fn slots_naming(keys: &[(TexKey, u64)]) -> Vec<u32> {
    let mut totals = vec![0u32; keys.len()];
    // T3.1: entries of the view table name textures too (no slot does).
    if bindless::on() {
        bindless::naming(keys, &mut totals);
    }
    // V4: the card's image entries name textures too.
    arch_a::img::naming(keys, &mut totals);
    // A key in no bucket of `KEY_REFS` is in no shard: 0 without a lookup.
    let asked: Vec<usize> = (0..keys.len())
        .filter(|&i| {
            KEY_REFS[key_ref_bucket(&keys[i].0)].load(std::sync::atomic::Ordering::Acquire) != 0
        })
        .collect();
    if asked.is_empty() {
        return totals;
    }
    // Many keys (the audit asks about every superseded texture: ~200k in run
    // 1624, which was 64 shards x 200k lookups): each shard's `by_key` is
    // copied once under its lock and matched against the keys outside it.
    if asked.len() > SLOTS_NAMING_SNAPSHOT_MIN {
        let mut want: victory_mem::fxhash::FxHashMap<TexKey, Vec<usize>> = Default::default();
        want.reserve(asked.len());
        for &i in &asked {
            want.entry(keys[i].0).or_default().push(i);
        }
        let mut snap: Vec<(TexKey, u64, u32)> = Vec::new();
        for s in rev_shards() {
            snap.clear();
            {
                let rev = s.read().unwrap_or_else(|e| e.into_inner());
                snap.extend(
                    rev.by_key
                        .iter()
                        .map(|(k, e)| (*k, e.id, e.slots.len() as u32)),
                );
            }
            for &(k, eid, n) in &snap {
                if let Some(at) = want.get(&k) {
                    for &i in at {
                        if eid == 0 || eid == keys[i].1 {
                            totals[i] += n;
                        }
                    }
                }
            }
        }
        return totals;
    }
    for s in rev_shards() {
        let rev = s.read().unwrap_or_else(|e| e.into_inner());
        for &i in &asked {
            let (key, id) = &keys[i];
            totals[i] += rev
                .by_key
                .get(key)
                .filter(|e| e.id == 0 || e.id == *id)
                .map_or(0, |e| e.slots.len() as u32);
        }
    }
    totals
}

/// [`slots_naming`] snapshots each shard's key map above this many keys.
const SLOTS_NAMING_SNAPSHOT_MIN: usize = 2048;

/// The texture of `key` was released (`Drop for Resource`, step 3 of
/// [`crate::vk_tex::Textures::release`]): its slots leave the reverse map at
/// once, so a texture made later under the same key (the resource object's
/// address is reused) never adopts them, and a swap's `repoint` of the key
/// finds nothing. Every dropped slot is ALSO nulled in `b.heap` and removed
/// from `b.views`'s index while holding all reverse-map shards so a concurrent
/// `copy_views` cannot copy a dying image's descriptor into another slot
/// between `forget_key` and `tex::retire` (runs 1463-1465 `DEVICE_LOST`).
pub(crate) fn forget_key(key: TexKey) {
    // V4: the card's image entries of the key die first.
    arch_a::img::forget_key(key);
    // vk-repoint-res-cut: the shards of the key's bucket ([`KEY_SHARDS`]),
    // all held at once as before (was all 64).
    let Some(mut all_shards) = lock_key_shards(key_ref_bucket(&key)) else {
        return;
    };
    let b = active();
    let mut dropped = 0usize;
    let mut unpin = Vec::new();
    for rev in all_shards.iter_mut().flatten() {
        let slots = rev.drop_key_slots(&key);
        dropped += slots.len();
        if let Some(b) = b {
            for (slot, unordered) in slots {
                if let Ok(Some(old)) = b.heap.write_null(slot, image_kind(unordered)) {
                    unpin.push(old);
                }
                b.views.slot_cleared(slot);
            }
        }
    }
    drop(all_shards);
    if let Some(b) = b {
        for r in unpin {
            slot_unpin(b, r);
        }
    }
    count_tex(T_PRUNED, dropped as u64);
}

/// W40-1: [`forget_key`] of `old`, a mip handle the title's texture moved
/// away from to `new` (`mips::succeed`), whose texture is `t`: each slot
/// that still names `old` is written against `t` and kept under `new`
/// instead of nulled. A `late_view` class moves its view only at the
/// release (`front::swap_levels`), so the title's slots can still name the
/// old handle when it goes (run 2340: the one-frame nulls of
/// `live_to_null`). As [`repoint()`] for each slot (no young view written,
/// the key's adopt queued for one that waits), under the shards of `old`'s
/// bucket; `new`'s bucket is held in each before its texture is looked at
/// ([`KEY_SHARDS`]). If `new` no longer has `t` (released meanwhile: its own
/// `forget_key` may have run), the slots are nulled as `forget_key` does.
/// Returns the slots handed on and the slots nulled.
pub(crate) fn forget_key_to(old: TexKey, new: TexKey, t: &std::sync::Arc<VkTexture>) -> (u64, u64) {
    // V4: the card's image entries of `old` first.
    arch_a::img::forget_key_to(old, new, t);
    let Some(mut all_shards) = lock_key_shards(key_ref_bucket(&old)) else {
        return (0, 0);
    };
    let b = active();
    let w20a = w20a_on();
    let table = crate::vk_tex::global();
    let (mut handed, mut nulled) = (0u64, 0u64);
    let (mut requeue, mut first) = (false, false);
    let mut unpin = Vec::new();
    for rev in all_shards.iter_mut().flatten() {
        let slots = rev.slots_of(&old);
        if slots.is_empty() {
            continue;
        }
        let named: Vec<(u32, Named)> = slots
            .iter()
            .filter_map(|&s| rev.by_slot.named(&s).map(|n| (s, n)))
            .collect();
        rev.drop_key_slots(&old);
        let held = rev.hold(&new);
        let live = table.lookup(&new).is_some_and(|a| a.id() == t.id());
        for (slot, n) in named {
            let Some(b) = b else {
                nulled += 1;
                continue;
            };
            if !live {
                if let Ok(Some(o)) = b.heap.write_null(slot, image_kind(n.unordered)) {
                    unpin.push(o);
                }
                b.views.slot_cleared(slot);
                nulled += 1;
                continue;
            }
            let mut o = None;
            let mut kept = false;
            let filled = fill_young(
                b,
                slot,
                &n.view,
                n.unordered,
                Some(t),
                &mut o,
                if w20a { Young::Repoint } else { Young::Write },
                &mut kept,
            );
            requeue |= kept;
            unpin.extend(o);
            first |= rev.set(
                slot,
                Named::new(
                    new,
                    n.view.clone(),
                    n.unordered,
                    t.id(),
                    match filled {
                        Fill::Image(i) => Some(i),
                        _ => None,
                    },
                ),
            );
            match filled {
                Fill::Image(_) => count_tex(T_VIEWS, 1),
                _ => count_tex(T_UNSUPPORTED, 1),
            }
            handed += 1;
        }
        rev.unhold(held);
    }
    drop(all_shards);
    if requeue {
        w20a_count(W20A_REPOINT_REQUEUED);
        if let Some(arc) = table.lookup(&new).filter(|a| a.id() == t.id()) {
            crate::vk_tex::queue_adopt(new, &arc);
        }
    }
    // WP-M28: after the reverse map's lock.
    if first {
        crate::vk_tex::on_named(new, t.id());
    }
    if let Some(b) = b {
        for r in unpin {
            slot_unpin(b, r);
        }
    }
    count_tex(T_PRUNED, nulled);
    (handed, nulled)
}

/// Sweeps one shard of the reverse map of slots of released textures.
pub(super) fn prune_shard(shard: usize) {
    let s = &rev_shards()[shard];
    let keys: Vec<(TexKey, u64)> = s
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .by_key
        .iter()
        .filter(|(_, e)| e.id != 0)
        .map(|(k, e)| (*k, e.id))
        .collect();
    let table = crate::vk_tex::global();
    let dead: Vec<(TexKey, u64)> = keys
        .into_iter()
        .filter(|(k, id)| table.lookup(k).is_none_or(|t| t.id() != *id))
        .collect();
    let b = active();
    let mut unpin = Vec::new();
    let mut rev = s.write().unwrap_or_else(|e| e.into_inner());
    let mut dropped = 0;
    for (k, id) in dead {
        if rev.by_key.get(&k).is_some_and(|e| e.id == id) {
            let slots = rev.drop_key_slots(&k);
            dropped += slots.len();
            if let Some(b) = b {
                for (slot, unordered) in slots {
                    if let Ok(Some(old)) = b.heap.write_null(slot, image_kind(unordered)) {
                        unpin.push(old);
                    }
                    b.views.slot_cleared(slot);
                }
            }
        }
    }
    rev.prune_at = (rev.by_slot.len() * 2).max(512);
    drop(rev);
    if let Some(b) = b {
        for r in unpin {
            slot_unpin(b, r);
        }
    }
    count_tex(T_PRUNED, dropped as u64);
}
