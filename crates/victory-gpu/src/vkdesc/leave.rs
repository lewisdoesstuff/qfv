//! A slot that held an image is about to hold something else: the view index
//! and the reverse map let go of it first.

use super::*;

pub(super) fn image_kind(unordered: bool) -> NullKind {
    if unordered {
        NullKind::StorageImage
    } else {
        NullKind::SampledImage
    }
}

pub(super) fn is_image_kind(k: NullKind) -> bool {
    matches!(k, NullKind::SampledImage | NullKind::StorageImage)
}

/// vk-fix-slot-audit's fixes, each switched off by a test that shows the bug
/// it fixes (the old behaviour first, then the fixed one, in one process:
/// the vk tests run one at a time in their child).
#[cfg(test)]
pub(super) static UNFIXED: [AtomicBool; 2] = [const { AtomicBool::new(false) }; 2];
/// [`copy_views`]: checked notes and the retire check after the stores.
pub(super) const FIX_COPY: usize = 0;
/// [`leave_image`]: the index let go of under the shard lock, entry or not.
pub(super) const FIX_LEAVE: usize = 1;

#[inline(always)]
pub(super) fn fixed(which: usize) -> bool {
    #[cfg(test)]
    if UNFIXED[which].load(Relaxed) {
        return false;
    }
    let _ = which;
    true
}

/// A slot that held an image is written with something that is not one:
/// the reverse map and the view cache's index let go of it. Before the new
/// descriptor is stored (a repoint cannot write an image over it after), and
/// only for a slot whose kind says it held one.
pub(super) fn leave_image(b: &Backend, slot: u32, before: Option<NullKind>) {
    // vk-desc-sync-opt (uProf 1737: `Rev::remove` IPC 0.48): a slot of an
    // image kind with no reverse-map entry and no view-index entry (a null
    // image view, an acceleration structure, a view naming no texture)
    // takes no shard lock and no probe. The caller read `before` with
    // `Acquire` from the kind `name_texture_slot` published after its
    // `Rev::set`, so an entry made by that write has its bit seen here.
    if !before.is_some_and(is_image_kind) {
        return;
    }
    if !fixed(FIX_LEAVE) {
        // Before vk-fix-slot-audit (tests only).
        if rev_maybe_present(slot) {
            let removed = rev_slot(slot).remove(slot);
            if removed.is_some_and(|n| n.image.is_some()) {
                b.views.slot_cleared(slot);
            }
        }
        return;
    }
    // vk-fix-slot-audit: the view index is let go of whether or not the
    // reverse map has an entry (`Rev::set` drops the slots of a key's other
    // texture from the map only, so such a slot stayed in the index, and the
    // image's retire later nulled whatever the slot held then: a buffer's
    // descriptor in binding 0, and its pin). `maybe_noted` is the index's
    // own lock-free filter. Both bits are cleared after the null that a
    // release or a retire writes ([`Rev::let_key_go`],
    // `ViewCache::forget_images_held`): both clear, none is still to come.
    if !rev_maybe_present(slot) && !b.views.maybe_noted(slot) {
        return;
    }
    // vk-fix-slot-audit: both under the slot's shard lock. An image writer
    // (`texture_view_fast`, `tex_xlat_apply`, `repoint`, `copy_views`) notes
    // and stores under that lock; a clear outside it could land between its
    // note and its store and leave the slot holding the image with no index
    // entry, which the image's retire then never nulls (DEVICE_LOST on the
    // destroyed image, run playtest-house-20261209). Ours runs whole before
    // or after the writer's; the null our caller stores next clears binding 2
    // (`was_image`) or loses to the writer's store, which is in the index.
    let mut t = st_now();
    let mut rev = rev_slot(slot);
    t = st(S_LV_LOCK, t);
    rev.remove(slot);
    t = st(S_LV_REMOVE, t);
    b.views.slot_cleared(slot);
    st(S_LV_CLEARED, t);
}

/// [`leave_image`] of `slots` (V3, true Architecture A's pre-pass: each
/// held a plain image; in slot order): as one `leave_image` a slot, but each
/// reverse-map shard's lock is taken once for its run of slots (a page is one
/// shard: `REV_PAGE_SHIFT`), and the view index let go of under it in one
/// hold of each index shard ([`victory_vk::desc::ViewCache::slots_cleared`]).
pub(super) fn leave_images(b: &Backend, slots: &[u32]) {
    if !fixed(FIX_LEAVE) {
        for &s in slots {
            leave_image(b, s, Some(NullKind::SampledImage));
        }
        return;
    }
    let mut at = 0usize;
    let mut run: Vec<u32> = Vec::new();
    while at < slots.len() {
        let shard = rev_shard_of(slots[at]);
        let mut end = at + 1;
        while end < slots.len() && rev_shard_of(slots[end]) == shard {
            end += 1;
        }
        // `leave_image`'s lock-free filter, slot by slot.
        run.clear();
        run.extend(
            slots[at..end]
                .iter()
                .copied()
                .filter(|&s| rev_maybe_present(s) || b.views.maybe_noted(s)),
        );
        at = end;
        let Some(&first) = run.first() else { continue };
        let mut rev = rev_slot(first);
        for &s in &run {
            rev.remove(s);
        }
        b.views.slots_cleared(&run);
        drop(rev);
    }
}
