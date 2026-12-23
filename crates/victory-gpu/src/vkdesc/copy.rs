//! `CopyDescriptorsSimple`: host descriptors, reverse map, index and pins
//! follow a copy of title records.
//!
//! Invariant: every shard of the source and destination ranges is held from the
//! first read of an entry to the last write, so a re-point of a copied key sees
//! the slot either before the copy or after it, never between.

use super::*;

/// [`copy_views`]' working lists, kept by each thread between copies
/// (vk-desc-sync-fast: six allocations a copy, `mi_malloc_aligned` was #10
/// of the process in uProf 1884).
pub(super) struct CopyScratch {
    /// Wave H9a: sparse `(offset, Named)` pairs (only present source slots,
    /// avoiding zero-filling `count * sizeof(Option<Named>)` for empty slots).
    pub(super) sources: Vec<(u32, Named)>,
    pub(super) effects: Vec<IndexOp>,
    pub(super) named: Vec<(TexKey, u64)>,
    pub(super) noted: Vec<Option<vk::Image>>,
    saved: Vec<(u8, u64)>,
    pub(super) pins: Vec<Range>,
    pub(super) unpins: Vec<Range>,
}

impl CopyScratch {
    pub(super) const fn new() -> Self {
        Self {
            sources: Vec::new(),
            effects: Vec::new(),
            named: Vec::new(),
            noted: Vec::new(),
            saved: Vec::new(),
            pins: Vec::new(),
            unpins: Vec::new(),
        }
    }

    /// Empty lists, at most this many entries' room kept (a huge copy's
    /// lists are let go).
    fn reset(&mut self) {
        const KEEP: usize = 4096;
        fn clear<T>(v: &mut Vec<T>) {
            v.clear();
            if v.capacity() > KEEP {
                *v = Vec::new();
            }
        }
        clear(&mut self.sources);
        clear(&mut self.effects);
        clear(&mut self.named);
        clear(&mut self.noted);
        clear(&mut self.saved);
        clear(&mut self.pins);
        clear(&mut self.unpins);
    }
}

/// Takes out of both lists every range found in each (as a multiset: one
/// pin cancels one unpin of the same range). What is left pins and unpins
/// to the same page counts as the whole lists did; the remaining order is
/// sorted, which no caller relies on.
pub(super) fn cancel_pin_pairs(pins: &mut Vec<Range>, unpins: &mut Vec<Range>) {
    if pins.is_empty() || unpins.is_empty() {
        return;
    }
    pins.sort_unstable();
    unpins.sort_unstable();
    let (mut i, mut j) = (0, 0);
    let (mut pk, mut uk) = (0, 0);
    while i < pins.len() && j < unpins.len() {
        match pins[i].cmp(&unpins[j]) {
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => {
                pins[pk] = pins[i];
                pk += 1;
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                unpins[uk] = unpins[j];
                uk += 1;
                j += 1;
            }
        }
    }
    while i < pins.len() {
        pins[pk] = pins[i];
        pk += 1;
        i += 1;
    }
    while j < unpins.len() {
        unpins[uk] = unpins[j];
        uk += 1;
        j += 1;
    }
    pins.truncate(pk);
    unpins.truncate(uk);
}

std::thread_local! {
    static COPY_SCRATCH: std::cell::Cell<CopyScratch> =
        const { std::cell::Cell::new(CopyScratch::new()) };
}

/// This thread's [`CopyScratch`], given back (emptied) when dropped.
struct ScratchGuard(CopyScratch);

impl ScratchGuard {
    pub(super) fn take() -> Self {
        let mut s = COPY_SCRATCH
            .try_with(|c| c.replace(CopyScratch::new()))
            .unwrap_or_else(|_| CopyScratch::new());
        s.reset();
        ScratchGuard(s)
    }
}

impl Drop for ScratchGuard {
    fn drop(&mut self) {
        let mut s = std::mem::replace(&mut self.0, CopyScratch::new());
        s.reset();
        let _ = COPY_SCRATCH.try_with(|c| c.set(s));
    }
}

/// The reverse map follows a copy of `count` slots `from` → `to` (both
/// runs' shards held): `s.effects` gets the view cache index's ops, in slot
/// order, and `s.named` the textures named for the first time.
pub(super) fn copy_sharded_into(
    shards: &mut [Option<RevGuard>; REV_SHARDS],
    to: u32,
    from: u32,
    count: u32,
    s: &mut CopyScratch,
) {
    s.sources.clear();
    for i in 0..count {
        let src = from + i;
        if !rev_maybe_present(src) {
            continue;
        }
        if let Some(n) = shards[rev_shard_of(src)]
            .as_deref()
            .expect("source shard locked")
            .by_slot
            .named(&src)
        {
            s.sources.push((i, n));
        }
    }
    let mut next_src = s.sources.drain(..).peekable();
    for i in 0..count {
        let dst = to + i;
        if next_src.peek().is_some_and(|&(si, _)| si == i) {
            let (_, n) = next_src.next().unwrap();
            let sh = shards[rev_shard_of(dst)]
                .as_deref_mut()
                .expect("dest shard locked");
            s.effects.push(match n.image {
                Some(image) => IndexOp::Note(image, dst, image_kind(n.unordered)),
                None => IndexOp::Clear(dst),
            });
            let (key, id) = (n.key, n.texture_id);
            if sh.set(dst, n) {
                s.named.push((key, id));
            }
        } else if rev_maybe_present(dst) {
            let sh = shards[rev_shard_of(dst)]
                .as_deref_mut()
                .expect("dest shard locked");
            if sh.remove(dst).is_some() {
                s.effects.push(IndexOp::Clear(dst));
            }
        }
    }
}

/// The two ends of one descriptor copy in the shader-visible heaps, looked
/// up once for every step of the call.
///
/// The title may not release a heap while it copies in it, so what was found
/// at the call's start holds to its end.
#[derive(Clone, Copy)]
pub(crate) struct CopyEnds<'a> {
    /// The destination's heap and slot (`None`: no shader-visible heap).
    pub(crate) to: Option<(&'a Heap, u32)>,
    /// The source's, asked for only when a slot copy could take the call: a
    /// copy of views into a view heap. `None` otherwise.
    pub(crate) from: Option<(&'a Heap, u32)>,
}

impl CopyEnds<'_> {
    /// Looks up both ends of a copy of descriptors of `kind`.
    #[inline]
    pub(crate) fn find(kind: u32, dst: u64, src: u64) -> Self {
        let to = crate::descriptor::shader_slot(dst);
        let views = kind == 0 && to.is_some_and(|(heap, _)| !heap.samplers());
        CopyEnds {
            to,
            from: views.then(|| crate::descriptor::shader_slot(src)).flatten(),
        }
    }
}

/// `CopyDescriptorsSimple` of `count` descriptors of `kind` between `ends`,
/// to `dst` (the title's bytes are copied already). True if this took the
/// whole call: nothing to do (the destination is no shader-visible heap), or
/// victory-vk's view heap copied slot to slot. False: the caller mirrors each
/// destination slot, which decodes its record again (samplers, and copies out
/// of a heap that is not shader-visible).
pub(crate) fn copy_views(ends: &CopyEnds<'_>, kind: u32, dst: u64, count_: u32) -> bool {
    if !selected() {
        return false;
    }
    if count_ == 0 {
        return true;
    }
    let Some((dst_heap, to)) = ends.to else {
        return true;
    };
    if kind != 0 || dst_heap.samplers() {
        return false;
    }
    let Some((src_heap, from)) = ends.from else {
        return false;
    };
    let at = dst_heap as *const Heap as usize;
    if at != src_heap as *const Heap as usize || !claimed(at, false) {
        return false;
    }
    let Some(b) = active() else { return true };
    // The runs are inside the heap (what `copy_slots` checks, and the tables'
    // size) or this is not ours to copy.
    // The title's slots only: the host heap's last slot is the null view
    // indices clamp to (r1u), never written.
    let slots = u64::from(b.heap.slots.min(TITLE_SLOTS));
    if u64::from(to) + u64::from(count_) > slots || u64::from(from) + u64::from(count_) > slots {
        return false;
    }
    // True Architecture A: a copy out of or into slots the card owns: the
    // destinations' records are staged as a page's are.
    if arch_a::on(b).is_some()
        && (b.heap.gpu_owned_any(from, count_) || b.heap.gpu_owned_any(to, count_))
        && arch_a::copy(b, dst_heap, to, dst, count_)
    {
        return true;
    }
    // B4: a source slot the card wrote has no CPU copy of its descriptor
    // (the shadow is stale): each destination decodes its record instead.
    // Before anything follows the copy (reverse map, records, kinds).
    if b.heap.gpu_owned_any(from, count_) {
        gpu::count_copy_fallback(count_);
        return false;
    }
    // P3b: when a slot of either run names an image, the reverse map and the
    // view cache's index follow the copy, and a repoint must not interleave
    // with it: only the touched shards are held across the copy (Wave 26).
    let t = table(false);
    let (n, first, second) = (count_ as usize, from as usize, to as usize);
    // Always lock the reverse-map shards covering `from` and `to` so a
    // concurrent `write_view` or `repoint` cannot race on `t.slots[..].kind`
    // and leave an untracked image descriptor in `to`.
    // vk-record-wave3 (`VICTORY_VK_REV_RW`): the shards that hold only
    // source slots are read here and nowhere written (`copy_sharded_into`
    // reads the sources' entries; every write below is to a destination
    // slot), so they are held for reading: every writer of a shard (a
    // `write_view`, a `repoint`, another copy into it) still waits for this
    // copy and this copy for it, while copies out of the same title table
    // no longer wait for each other. Off: every shard for writing, as before.
    let src_mask = rev_range_mask(first, n);
    let dst_mask = rev_range_mask(second, n);
    let shard_mask = src_mask | dst_mask;
    let (w_mask, r_mask) = if rev_rw_on() {
        (dst_mask, src_mask & !dst_mask)
    } else {
        (shard_mask, 0)
    };
    let mut texture_map = (shard_mask != 0).then(|| rev_masked_rw(w_mask, r_mask, dst_mask));
    // Update the reverse map and ViewCache index BEFORE copying descriptor
    // bytes in `b.heap`, so a concurrent `forget_image` cannot miss `to`
    // while `to` already holds the copied image descriptor.
    let mut scratch = ScratchGuard::take();
    let sc = &mut scratch.0;
    // Wave H1b: snapshot source `(kind, seen)` and scan source+dest flags once
    // under `texture_map` so `copy_slots_skip_fast_into` skips touching the 16–20 MiB
    // `titles`, `texel_shadow`, `image_shadow`, `accel_tags`, and `strides`
    // arrays whenever neither run carries that kind.
    let mut flags_or = 0u8;
    let mut any_image = false;
    sc.saved.reserve(n);
    for s in &t.slots[first..first + n] {
        let k = s.kind.load(std::sync::atomic::Ordering::Acquire);
        flags_or |= k;
        any_image |= matches!(k & 0x07, 1 | 2);
        sc.saved.push((k, s.seen.load(Relaxed)));
    }
    for s in &t.slots[second..second + n] {
        let k = s.kind.load(std::sync::atomic::Ordering::Acquire);
        flags_or |= k;
        any_image |= matches!(k & 0x07, 1 | 2);
    }
    // vk-w20a: destinations left as they are (a young view's descriptor over
    // a live view of the same image), and the keys whose adopts write them.
    let mut skip: Vec<u32> = Vec::new();
    let mut adopt_keys: Vec<TexKey> = Vec::new();
    let mut gen0 = 0u64;
    let mut had_effects = false;
    let mut any_noted_image = false;
    // Wave H7c: every entry in `rev.by_slot` publishes `kind & 0x07` as 1 or 2
    // under its shard lock, so when `!any_image` neither run has any image slot
    // in `rev` and we can skip `sc.noted.resize`, `take_gen`, `any_young`, and
    // `copy_sharded_into` completely.
    if any_image && let Some(shards) = texture_map.as_mut() {
        sc.noted.resize(n, None);
        // vk-fix-slot-audit: a retire running beside the copy ([`copy_retire_check`]).
        gen0 = b.views.take_gen();
        let w20a = w20a_on() && b.views.any_young();
        copy_sharded_into(shards, to, from, count_, sc);
        if !sc.effects.is_empty() {
            had_effects = true;
            any_image = true;
            let noted_image = &mut sc.noted;
            b.views.apply_copy_ops(
                fixed(FIX_COPY),
                w20a,
                &sc.effects,
                |slot, _image, _kind| {
                    if slot >= to && (slot - to) < count_ && copy_young(b, from + (slot - to), slot)
                    {
                        // The destination shows a live view of this image: it
                        // keeps it (its index entry is this image already), and
                        // the key's adopt writes the copied record's view once
                        // the lists in flight now are done (the reverse map took
                        // the record).
                        skip.push(slot - to);
                        if let Some(n) = shards[rev_shard_of(slot)]
                            .as_deref()
                            .and_then(|r| r.by_slot.get(&slot))
                        {
                            adopt_keys.push(n.key);
                        }
                        w20a_count(W20A_COPY_DEFERRED);
                        true
                    } else {
                        false
                    }
                },
                |slot, image, noted| {
                    if noted {
                        if slot >= to && (slot - to) < count_ {
                            noted_image[(slot - to) as usize] = Some(image);
                            any_noted_image = true;
                        }
                    } else {
                        copy_dying(slot, image);
                    }
                },
            );
            sc.effects.clear();
        }
    }
    if skip.len() > 1 {
        skip.sort_unstable();
    }
    let any_title = flags_or & HAS_TITLE != 0;
    let any_texel = flags_or & HAS_TEXEL != 0;
    let any_accel = flags_or & HAS_ACCEL != 0;
    let any_stride = flags_or & HAS_STRIDE != 0;
    let copy_flags = CopyFlags {
        any_title,
        any_texel,
        any_image,
        any_accel,
    };
    let wc = (count_ >= 4).then(|| b.heap.wc_batch_with(any_stride.then_some(&b.strides)));
    if b.heap
        .copy_slots_skip_fast_into(
            to,
            from,
            count_,
            &skip,
            copy_flags,
            false,
            &mut sc.pins,
            &mut sc.unpins,
        )
        .is_err()
    {
        return false;
    }
    let noted_image = &mut sc.noted;
    // Ensure no untracked image descriptor is ever propagated in binding 2
    // (`heap.image`): any destination slot that did not copy a live image
    // tracked in `rev` must hold the image null in binding 2.
    if any_image {
        for (i, img) in noted_image.iter().enumerate() {
            if img.is_none() {
                b.heap.clear_image_slot(to + i as u32);
            }
        }
    }
    if any_stride {
        b.strides.copy_slots(to, from, count_);
    }
    // Settle WC stores before `copy_retire_check` and before dropping
    // `texture_map` shards.
    drop(wc);
    if fixed(FIX_COPY) && any_noted_image {
        copy_retire_check(b, to, gen0, noted_image);
    }
    // The destinations whose image is gone (refused or dying) name none in
    // the reverse map either (it would note the image again on a copy).
    if had_effects && let Some(shards) = texture_map.as_mut() {
        drop_dead_images(shards, to, noted_image);
    }
    // Update the slots' kinds and last seen records while still holding the
    // reverse-map shards so a concurrent `write_view` cannot see a stale
    // `was_image == false` after `b.heap.copy_slots` wrote an image into `to`.
    let saved = &sc.saved;
    let mut touch_accel = any_accel;
    for (i, &(k, s)) in saved.iter().enumerate() {
        let slot_meta = &t.slots[second + i];
        let prev = slot_meta.kind.load(std::sync::atomic::Ordering::Acquire);
        if prev != k {
            slot_meta
                .kind
                .store(k, std::sync::atomic::Ordering::Release);
            if (k | prev) & HAS_ACCEL != 0 {
                touch_accel = true;
            }
        }
        slot_meta.seen.store(s, Relaxed);
    }
    drop(texture_map);
    // vk-w20a: the destinations left for their keys' adopts.
    if !adopt_keys.is_empty() {
        adopt_keys.sort_unstable_by_key(|k| {
            use std::hash::{Hash, Hasher};
            let mut h = victory_mem::fxhash::FxHasher::default();
            k.hash(&mut h);
            h.finish()
        });
        adopt_keys.dedup();
        let table = crate::vk_tex::global();
        for key in adopt_keys {
            if let Some(tex) = table.lookup(&key) {
                crate::vk_tex::queue_adopt(key, &tex);
            }
        }
    }
    if touch_accel {
        crate::vkrt::copy_slots(to, from, count_);
    }
    crate::vk_tex::sparse_dup::copy_stamps(to, from, count_);
    // The copies name their ranges again; what they replaced is let go of.
    // Wave H7b: `copy_slots_skip_fast_into` already skipped unchanged slots
    // and populated `sc.pins` / `sc.unpins` directly with zero allocations.
    // Arch A Step 2 (`VICTORY_VK_CREATE_TIME_PIN`): the views' creates hold
    // the pins; the copy's ranges are only counted (and with the verifier
    // asked whether they are pinned), with no pair cancelling.
    if crate::create_pin::on() {
        let n = sc.pins.len() + sc.unpins.len();
        if n != 0 {
            crate::create_pin::skipped(n as u32);
            if crate::create_pin::verify_on() {
                for &r in sc.pins.iter() {
                    crate::create_pin::verify(b, r);
                }
            }
        }
    } else if !sc.pins.is_empty() || !sc.unpins.is_empty() {
        cancel_pin_pairs(&mut sc.pins, &mut sc.unpins);
        for &r in sc.pins.iter() {
            b.engine.pin(r);
        }
        for &r in sc.unpins.iter() {
            b.engine.unpin(r);
        }
    }
    // WP-M28: the copy named these textures for the first time (the map's
    // lock is let go).
    for (key, id) in sc.named.drain(..) {
        crate::vk_tex::on_named(key, id);
    }
    count(COPIED_SLOTS, u64::from(count_));
    true
}

/// vk-w20a: whether the copy's source slot `src` holds a young view's
/// descriptor that differs from what `dst` holds (the same bytes are no
/// change).
fn copy_young(b: &Backend, src: u32, dst: u32) -> bool {
    let Some(s) = b.heap.slot_bytes(src) else {
        return false;
    };
    // (`slot_eq`: the full slot on a wide heap, not its first 16 bytes.)
    b.views.young_bytes(&s) && !b.heap.slot_eq(src, dst)
}

/// vk-fix-slot-audit: copies whose destination's image was being retired
/// (its note refused, or its slots taken while the copy ran): the
/// destination got the image null.
pub(crate) static COPY_DYING: AtomicU64 = AtomicU64::new(0);

/// Counts (and logs the first few of) the copies [`COPY_DYING`] counts.
pub(super) fn copy_dying(slot: u32, image: vk::Image) {
    let n = COPY_DYING.fetch_add(1, Relaxed);
    if n < 8 {
        tracing::info!(
            slot,
            image = format_args!("{:#x}", vk::Handle::as_raw(image)),
            "vk: a slot copy named an image being retired: the destination gets the image null (vk-fix-slot-audit)"
        );
    }
}

/// [`copy_views`]'s check after its stores, for the destinations it noted
/// (`noted[i]`: the image `to + i` was noted under): when a retire took its
/// slots since `gen0` (`ViewCache::take_gen`), a destination whose image is
/// dying in its shard may have been nulled by that retire before the copy
/// stored the image's descriptor there; it gets the image null and leaves
/// the index (`noted[i]` becomes `None`). Unchanged generation: nothing to do
/// (a retire bumps it between its takes and its nulls, so its nulls cannot
/// have landed before the stores).
pub(super) fn copy_retire_check(b: &Backend, to: u32, gen0: u64, noted: &mut [Option<vk::Image>]) {
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    if b.views.take_gen() == gen0 {
        return;
    }
    for (i, img) in noted.iter_mut().enumerate() {
        let Some(image) = *img else { continue };
        let dst = to + i as u32;
        if b.views.slot_dying(dst, image) {
            b.heap.clear_image_slot(dst);
            b.views.slot_cleared(dst);
            *img = None;
            copy_dying(dst, image);
        }
    }
}

/// After [`copy_retire_check`]: a destination of the run `to..` the copy
/// gave an image in the reverse map but not in the heap (`noted[i]` is
/// `None`) keeps its entry (the key, for a later repoint) with no image.
fn drop_dead_images(
    shards: &mut [Option<RevGuard>; REV_SHARDS],
    to: u32,
    noted: &[Option<vk::Image>],
) {
    for (i, img) in noted.iter().enumerate() {
        if img.is_some() {
            continue;
        }
        let dst = to + i as u32;
        let Some(rev) = shards[rev_shard_of(dst)].as_deref_mut() else {
            continue;
        };
        if let Some(n) = rev.by_slot.named(&dst).filter(|n| n.image.is_some()) {
            let id = n.texture_id;
            rev.set(dst, n.showing(id, None));
        }
    }
}
