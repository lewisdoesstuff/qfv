//! One handle taking another's place: the image lent until its own shows, and
//! a released handle's slots handed to its successor.

use super::*;

/// `VICTORY_VK_MIPS_SUCCEED` (on; `=0`: a new handle shows nothing until
/// the worker shows its own first image, as before).
fn succeed_on() -> bool {
    crate::toggled!("VICTORY_VK_MIPS_SUCCEED", on)
}

/// The title's texture moves from handle `old` to handle `new` (the swap-in
/// of a job's levels, before its memory field names `new`). Until the
/// worker shows `new`'s own first image, `new` shows `old`'s: the view the
/// title writes next names `new`, and with no texture at `new` its slot was
/// a null for the ~16 ms until `finish` re-pointed it (the one-frame black
/// textures of mip promotion).
///
/// Only between handles of one description (same key and texinfo): both
/// images are of the same full texture (`Shape::td`), so the worker's copy
/// of kept levels from the shown image into `new`'s next one (residency
/// `record_batch` uses the old image's extents for both) stays in range,
/// and a view's levels clamp to what the lent image holds
/// (`vkdesc::resident`). The lent image is shown under no store name, so
/// `new` never releases a store hold it did not take; `finish` replaces it
/// as any shown image (the swap branch: `new` has a texture).
pub fn succeed(old: u64, new: u64) {
    succeed_with(succeed_on(), handoff_on(), old, new);
}

/// `VICTORY_VK_MIPS_FORGET_HANDOFF` (on; `=0`: a released handle's slots
/// are nulled even when its successor has a texture, as before; the
/// successors are still counted).
fn handoff_on() -> bool {
    crate::toggled!("VICTORY_VK_MIPS_FORGET_HANDOFF", on)
}

/// W40-1: why [`succeed_with`] lent nothing (totals): `old` or `new` is no
/// live mip record, `old` shows no image, `new` has a texture or an image,
/// another key, another texinfo.
pub(super) static INHERIT_NO: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
pub(super) const INHERIT_STALE: usize = 0;
pub(super) const INHERIT_OLD_UNSHOWN: usize = 1;
pub(super) const INHERIT_NEW_HAS_VK: usize = 2;
pub(super) const INHERIT_KEY_MISMATCH: usize = 3;
pub(super) const INHERIT_TEXINFO_MISMATCH: usize = 4;

/// [`INHERIT_NO`], for the 10 s line.
pub(super) fn inherit_refusals() -> String {
    let n: [u64; 5] = std::array::from_fn(|i| INHERIT_NO[i].load(Relaxed));
    format!(
        "stale:{},old_unshown:{},new_has_vk:{},key_mismatch:{},texinfo_mismatch:{}",
        n[INHERIT_STALE],
        n[INHERIT_OLD_UNSHOWN],
        n[INHERIT_NEW_HAS_VK],
        n[INHERIT_KEY_MISMATCH],
        n[INHERIT_TEXINFO_MISMATCH]
    )
}

/// W40-1 totals of [`release`]'s hand-off: releases of a handle with a
/// successor; of those, successors live with a texture; hand-offs done;
/// slots handed on; slots nulled (the successor went meanwhile).
static FORGET_SUCCESSOR: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

pub(super) fn forget_successor_line() -> String {
    let n: [u64; 5] = std::array::from_fn(|i| FORGET_SUCCESSOR[i].load(Relaxed));
    format!(
        "with:{},heir_vk:{},handed:{},slots:{},nulled:{}",
        n[0], n[1], n[2], n[3], n[4]
    )
}

/// [`succeed`] with its switch given; whether `new` took `old`'s image.
#[cfg(test)]
pub(super) fn inherit_if(on: bool, old: u64, new: u64) -> bool {
    succeed_with(on, false, old, new)
}

/// [`succeed()`] with its switches given: with `lend`, `new` takes `old`'s
/// image if it can (whether it did is returned; why not is counted in
/// [`INHERIT_NO`]); with `link`, `old` names `new` as its successor (same
/// key and texinfo only) for [`release`]'s hand-off.
pub(super) fn succeed_with(lend: bool, link: bool, old: u64, new: u64) -> bool {
    if !(lend || link) || old == 0 || new == 0 || old == new {
        return false;
    }
    // Lock order as `finish`'s first image: the records, then the table.
    let took = with_mips(|m| {
        let (key, texinfo, shown) = {
            let Ok(o) = mip_record_ref(m, old) else {
                INHERIT_NO[INHERIT_STALE].fetch_add(1, Relaxed);
                return false;
            };
            (
                o.key,
                o.range.texinfo,
                o.shown.as_ref().map(|s| (s.first, s.image.clone())),
            )
        };
        let Ok(n) = mip_record(m, new) else {
            INHERIT_NO[INHERIT_STALE].fetch_add(1, Relaxed);
            return false;
        };
        let has_vk = n.vk.is_some() || n.shown.is_some();
        let (same_key, same_texinfo) = (n.key == key, n.range.texinfo == texinfo);
        // The old order of the checks: the first that fails is counted.
        let refused = if shown.is_none() {
            Some(INHERIT_OLD_UNSHOWN)
        } else if has_vk {
            Some(INHERIT_NEW_HAS_VK)
        } else if !same_key {
            Some(INHERIT_KEY_MISMATCH)
        } else if !same_texinfo {
            Some(INHERIT_TEXINFO_MISMATCH)
        } else {
            None
        };
        let took = match (lend, refused, shown) {
            (true, None, Some((first, image))) => {
                let vk = handle_texture(TexKey::Handle(new), image.clone());
                super::super::global().handle_insert(TexKey::Handle(new), &vk);
                n.vk = Some(vk);
                n.shown = Some(Shown {
                    first,
                    image,
                    name: None,
                    whole: false,
                });
                true
            }
            (true, Some(why), _) => {
                INHERIT_NO[why].fetch_add(1, Relaxed);
                false
            }
            _ => false,
        };
        if link && same_key && same_texinfo {
            n.predecessor = old;
            if let Ok(o) = mip_record(m, old) {
                o.successor = new;
            }
        }
        took
    });
    if took {
        INHERITED.fetch_add(1, Relaxed);
    }
    took
}

/// Whether `old` is a mip-promotion predecessor of `new` (up to 2 hops),
/// checked by `vkdesc`'s w20a guard on young views so replacing `Handle(old)`
/// with `Handle(new)` on a live slot defers the young view instead of
/// overwriting a slot in-flight command buffers are sampling.
pub(crate) fn is_predecessor(old: u64, new: u64) -> bool {
    if old == 0 || new == 0 || old == new {
        return false;
    }
    with_mips_ref(|m| {
        let Ok(n) = mip_record_ref(m, new) else {
            return false;
        };
        let p = n.predecessor;
        if p == old {
            return true;
        }
        p != 0 && mip_record_ref(m, p).is_ok_and(|r| r.predecessor == old)
    })
}

/// Counts `swap_levels` calls whose handle still has no shown `VkTexture`.
pub(crate) fn note_swap_unshown(handle: u64) {
    if handle == 0 || !is_handle(handle) {
        return;
    }
    if super::super::global()
        .lookup(&TexKey::Handle(handle))
        .is_none()
    {
        SWAP_UNSHOWN.fetch_add(1, Relaxed);
    }
}

/// The successor [`release`] hands `handle`'s slots to: its handle and
/// texture, if it is a live mip record with one (or if `old` has a shown
/// image that can be lent to `next` right before `old` leaves).
pub(super) fn heir(m: &mut Mips, handle: u64) -> Option<(u64, Arc<VkTexture>)> {
    let (next, key, texinfo, shown) = {
        let o = mip_record_ref(m, handle).ok()?;
        (
            o.successor,
            o.key,
            o.range.texinfo,
            o.shown.as_ref().map(|s| (s.first, s.image.clone())),
        )
    };
    if next == 0 {
        return None;
    }
    FORGET_SUCCESSOR[0].fetch_add(1, Relaxed);
    let n = mip_record(m, next).ok()?;
    if let Some(vk) = n.vk.clone() {
        FORGET_SUCCESSOR[1].fetch_add(1, Relaxed);
        return Some((next, vk));
    }
    if succeed_on()
        && n.shown.is_none()
        && n.key == key
        && n.range.texinfo == texinfo
        && let Some((first, image)) = shown
    {
        let vk = handle_texture(TexKey::Handle(next), image.clone());
        super::super::global().handle_insert(TexKey::Handle(next), &vk);
        n.vk = Some(vk.clone());
        n.shown = Some(Shown {
            first,
            image,
            name: None,
            whole: false,
        });
        INHERITED.fetch_add(1, Relaxed);
        FORGET_SUCCESSOR[1].fetch_add(1, Relaxed);
        return Some((next, vk));
    }
    None
}

/// The handle is the title's no longer: its record goes, its texture leaves
/// the table and its slots are nulled; its images retire once no list or
/// store holds them. Regions with reads to land stay until they land.
pub fn release(handle: u64) {
    let freed = with_mips(|m| {
        match mip_record(m, handle) {
            Ok(r) => {
                if r.changes.iter().any(|c| c.open > 0) {
                    premise(Premise::Unlanded, || {
                        format!(
                            "handle {handle:#x} released with reads still to land (dropped as they land)"
                        )
                    });
                }
            }
            Err(kind) => {
                premise(kind, || format!("release({handle:#x})"));
                return None;
            }
        }
        RELEASED.fetch_add(1, Relaxed);
        let heir = heir(m, handle);
        let r = free(m, handle)?;
        unlist(handle, &r);
        Some((r, heir))
    });
    if let Some((r, heir)) = freed {
        match heir {
            Some((next, vk)) if handoff_on() => let_go_to(handle, r, next, &vk),
            _ => let_go(handle, r),
        }
    }
}

/// [`let_go`], but the slots naming `handle` are handed to its successor
/// `next` (of texture `vk`) instead of nulled ([`crate::vkdesc::forget_key_to`]).
fn let_go_to(handle: u64, r: Record, next: u64, vk: &Arc<VkTexture>) {
    let _t = timed(Spot::let_go);
    let (handed, nulled) =
        crate::vkdesc::forget_key_to(TexKey::Handle(handle), TexKey::Handle(next), vk);
    FORGET_SUCCESSOR[2].fetch_add(1, Relaxed);
    FORGET_SUCCESSOR[3].fetch_add(handed, Relaxed);
    FORGET_SUCCESSOR[4].fetch_add(nulled, Relaxed);
    crate::descriptor::handle_gone(handle);
    drop(r);
    super::super::global().drain_dead();
}
