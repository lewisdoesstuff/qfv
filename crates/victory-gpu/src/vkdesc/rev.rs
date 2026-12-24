//! The reverse map's one shard: texture key to slots and slot to entry, kept
//! in step, with the per-bucket counts and shard bits that [`repoint()`] and
//! [`forget_key`] use to lock only the shards that may hold a key.

use super::*;

/// TexKey → the slots whose records name it, and each slot's entry. Slots
/// that name no texture (buffers, nulls without a key) are in neither map.
#[derive(Default)]
pub(super) struct Rev {
    pub(super) by_slot: SlotMap,
    pub(super) by_key: victory_mem::fxhash::FxHashMap<TexKey, KeySlots>,
    /// The size at which the next sweep of released textures runs.
    pub(super) prune_at: usize,
    /// vk-repoint-res-cut: which of the global shards this map is (`None`:
    /// a test's own map, which leaves [`KEY_SHARDS`] alone).
    pub(super) shard: Option<u8>,
    /// Per key bucket ([`key_ref_bucket`]): the keys of the bucket in
    /// `by_key`, plus the writers' holds in flight ([`Rev::hold`]). The
    /// shard's bit in `KEY_SHARDS[bucket]` is set while this is above 0.
    /// Empty unless `shard` is set.
    pub(super) bucket_refs: Box<[u32]>,
}

impl Rev {
    pub(super) fn sharded() -> Self {
        Self {
            by_slot: SlotMap::tracked(REV_SHARDS.trailing_zeros() as u8),
            by_key: Default::default(),
            prune_at: 0,
            shard: None,
            bucket_refs: Box::default(),
        }
    }

    /// Global shard `shard`: [`Self::sharded`], and its keys' buckets are
    /// mirrored in [`KEY_SHARDS`].
    pub(super) fn of_shard(shard: usize) -> Self {
        Self {
            shard: Some(shard as u8),
            bucket_refs: vec![0u32; KEY_REF_BUCKETS].into_boxed_slice(),
            ..Self::sharded()
        }
    }

    /// One more reference to `bucket` in this shard: the first sets the
    /// shard's bit (`SeqCst`: see [`KEY_SHARDS`]). Under the shard's lock.
    #[inline]
    fn bucket_up(&mut self, bucket: usize) {
        if let Some(s) = self.shard {
            let c = &mut self.bucket_refs[bucket];
            *c += 1;
            if *c == 1 {
                KEY_SHARDS[bucket].fetch_or(1u64 << s, std::sync::atomic::Ordering::SeqCst);
            }
        }
    }

    /// One reference to `bucket` fewer: the last clears the shard's bit.
    /// Under the shard's lock.
    #[inline]
    fn bucket_down(&mut self, bucket: usize) {
        if let Some(s) = self.shard {
            let c = &mut self.bucket_refs[bucket];
            debug_assert!(*c > 0, "bucket {bucket} of shard {s} let go more than held");
            *c = c.saturating_sub(1);
            if *c == 0 {
                KEY_SHARDS[bucket].fetch_and(!(1u64 << s), std::sync::atomic::Ordering::SeqCst);
            }
        }
    }

    /// `key` enters `by_key`.
    #[inline]
    fn key_in(&mut self, key: &TexKey) {
        let b = key_ref_bucket(key);
        KEY_REFS[b].fetch_add(1, std::sync::atomic::Ordering::Release);
        self.bucket_up(b);
    }

    /// `key` leaves `by_key`.
    #[inline]
    fn key_out(&mut self, key: &TexKey) {
        let b = key_ref_bucket(key);
        KEY_REFS[b].fetch_sub(1, std::sync::atomic::Ordering::Release);
        self.bucket_down(b);
    }

    /// vk-repoint-res-cut: a writer that is about to read a texture's
    /// current image and name it in a slot of this shard holds the key's
    /// bucket first (under the shard's lock, until [`Self::unhold`] in the
    /// same lock): the shard's bit is set, and seen set with `SeqCst`,
    /// before the image is read (`VkTexture::current_image`, `SeqCst`).
    /// That is one side of the pair [`lock_key_shards`] relies on (see
    /// [`KEY_SHARDS`]). `None` for a test's own map.
    #[inline]
    pub(super) fn hold(&mut self, key: &TexKey) -> Option<usize> {
        let s = self.shard?;
        let b = key_ref_bucket(key);
        self.bucket_up(b);
        let seen = KEY_SHARDS[b].load(std::sync::atomic::Ordering::SeqCst);
        debug_assert!(seen & (1u64 << s) != 0);
        let _ = seen;
        Some(b)
    }

    /// Ends a [`Self::hold`] (still under the shard's lock): the entry the
    /// writer made, if any, keeps the bucket referenced.
    #[inline]
    pub(super) fn unhold(&mut self, held: Option<usize>) {
        if let Some(b) = held {
            self.bucket_down(b);
        }
    }

    /// The map is let go whole (`release_slots`, under its shard's lock):
    /// its buckets' bits are cleared.
    pub(super) fn clear_key_shards(&self) {
        if let Some(s) = self.shard {
            for (b, &c) in self.bucket_refs.iter().enumerate() {
                if c != 0 {
                    KEY_SHARDS[b].fetch_and(!(1u64 << s), std::sync::atomic::Ordering::SeqCst);
                }
            }
        }
    }

    /// `slot` holds `n` now. True when that gives a texture its **first**
    /// name (WP-M28): `n` names a texture (`texture_id` not 0) that no slot
    /// named before (`counts` was 0: a first slot of the key, or another
    /// texture of the key than the slots held). The caller tells
    /// `vk_tex::on_named` once its lock is let go.
    pub(super) fn set(&mut self, slot: u32, n: Named) -> bool {
        // Wave 23 + Wave 49: direct-indexed fast path; if `slot` already holds
        // the exact same texture key/id/pending status, update in-place with
        // one array load and zero `by_key` lookups.
        let prev = if let Some(i) = self.by_slot.find(slot) {
            let cur = self.by_slot.hot_at(i);
            if cur.key == n.key
                && cur.texture_id == n.texture_id
                && cur.image.is_some() == n.image.is_some()
            {
                self.by_slot.stats[0] += 1;
                self.by_slot.put_at(i, n);
                return false;
            }
            Some((cur.key, cur.image.is_none()))
        } else {
            None
        };
        // Detach the slot's previous key (if any) before attaching `n.key`.
        // Keep exact `first` semantics when `old_key == n.key`: `slot` already
        // belonged to `n.key` before this write, so update `by_key[n.key]` in
        // place without removing and re-inserting `slot` or the key.
        if let Some((old_key, old_pending)) = prev {
            if old_key == n.key {
                let ent = self.by_key.entry(n.key).or_default();
                let first = n.texture_id != 0
                    && !((ent.id == 0 || ent.id == n.texture_id) && !ent.slots.is_empty());
                ent.pending = ent.pending.saturating_sub(u32::from(old_pending));
                if n.texture_id != 0 {
                    if ent.id != 0 && ent.id != n.texture_id {
                        std::mem::take(&mut ent.slots).for_each(|s| {
                            if s != slot {
                                self.by_slot.remove(&s);
                                slot_tex(s, 0);
                            }
                        });
                        ent.pending = 0;
                        ent.slots.insert(slot);
                    }
                    ent.id = n.texture_id;
                }
                ent.pending += u32::from(n.image.is_none());
                slot_tex(slot, n.texture_id);
                self.by_slot.insert(slot, n);
                return first;
            }
            if let Some(ent) = self.by_key.get_mut(&old_key) {
                ent.slots.remove(slot);
                ent.pending = ent.pending.saturating_sub(u32::from(old_pending));
                if ent.slots.is_empty() {
                    self.by_key.remove(&old_key);
                    // vk-repoint-res-cut: the key's count goes too (it was
                    // left behind here, so `KEY_REFS` only grew).
                    self.key_out(&old_key);
                }
            }
        }
        // Wave 49: single `by_key.entry(n.key)` lookup for both `first` check
        // and insertion (eliminates hashing the 72-byte `TexKey` twice).
        let ent = self.by_key.entry(n.key).or_default();
        let was_absent = ent.slots.is_empty();
        let first = n.texture_id != 0 && !((ent.id == 0 || ent.id == n.texture_id) && !was_absent);
        if n.texture_id != 0 {
            if ent.id != 0 && ent.id != n.texture_id {
                // Another texture of this key: the slots of the one that went
                // were nulled when it retired.
                std::mem::take(&mut ent.slots).for_each(|s| {
                    self.by_slot.remove(&s);
                    slot_tex(s, 0);
                });
                ent.pending = 0;
            }
            ent.id = n.texture_id;
        }
        ent.slots.insert(slot);
        ent.pending += u32::from(n.image.is_none());
        if was_absent {
            self.key_in(&n.key);
        }
        slot_tex(slot, n.texture_id);
        self.by_slot.insert(slot, n);
        first
    }

    /// `slot` names no texture any more.
    pub(super) fn remove(&mut self, slot: u32) -> Option<Hot> {
        let n = self.by_slot.remove(&slot)?;
        slot_tex(slot, 0);
        if let Some(ent) = self.by_key.get_mut(&n.key) {
            ent.slots.remove(slot);
            ent.pending = ent.pending.saturating_sub(u32::from(n.image.is_none()));
            if ent.slots.is_empty() {
                self.by_key.remove(&n.key);
                self.key_out(&n.key);
            }
        }
        Some(n)
    }

    /// The slots that name `key`, ascending.
    pub(super) fn slots_of(&self, key: &TexKey) -> Vec<u32> {
        self.by_key
            .get(key)
            .map(|e| e.slots.to_sorted_vec())
            .unwrap_or_default()
    }

    pub(super) fn has_pending(&self, key: &TexKey) -> bool {
        self.by_key.get(key).is_some_and(|e| e.pending > 0)
    }

    /// WP-M25 (read only): per `(key, texture id)`, how many slots name that
    /// texture now. A key whose slots were written against another texture
    /// (`KeySlots::id` differs) does not count; one whose slots wait for a
    /// texture (`id` 0) does.
    #[allow(dead_code)]
    pub(super) fn counts(&self, keys: &[(TexKey, u64)]) -> Vec<u32> {
        keys.iter()
            .map(|(key, id)| {
                self.by_key
                    .get(key)
                    .filter(|e| e.id == 0 || e.id == *id)
                    .map_or(0, |e| e.slots.len() as u32)
            })
            .collect()
    }

    /// What a copy of `count` slots from `from` to `to` does to the map:
    /// the entries of the sources are copied, the destinations that had one
    /// and whose source has none lose it. Returns, per destination slot, what
    /// the view cache's index must do, and the textures (key, id) the copy
    /// named for the first time (WP-M28: `set`'s answer for each new entry;
    /// a texture is listed once however many slots it got). A plain copy
    /// reports none: its sources name their textures already. Only an
    /// overlapping run that overwrites a texture's only slot before copying
    /// it on can report one.
    #[allow(dead_code)]
    pub(super) fn copy(
        &mut self,
        to: u32,
        from: u32,
        count: u32,
    ) -> (Vec<IndexOp>, Vec<(TexKey, u64)>) {
        // Sources first: the runs may overlap.
        let sources: Vec<Option<Named>> = (0..count)
            .map(|i| self.by_slot.named(&(from + i)))
            .collect();
        let mut effects = Vec::new();
        let mut named = Vec::new();
        for (i, source) in sources.into_iter().enumerate() {
            let dst = to + i as u32;
            match source {
                Some(n) => {
                    effects.push(match n.image {
                        Some(image) => IndexOp::Note(image, dst, image_kind(n.unordered)),
                        None => IndexOp::Clear(dst),
                    });
                    let (key, id) = (n.key, n.texture_id);
                    if self.set(dst, n) {
                        named.push((key, id));
                    }
                }
                None => {
                    if self.remove(dst).is_some() {
                        effects.push(IndexOp::Clear(dst));
                    }
                }
            }
        }
        (effects, named)
    }

    /// `null(slot, unordered)` for every slot that names `key`, and then the
    /// entries go. Returns how many.
    ///
    /// The nulls come first: an entry's presence bit ([`rev_maybe_present`])
    /// is what makes a writer of the slot wait for this shard's lock, and for
    /// a slot whose texture was still pending (its image is not in the view
    /// index) it is the only thing. Entries dropped first let a buffer into
    /// the slot, and the null then landed on the buffer's descriptor.
    pub(super) fn let_key_go(&mut self, key: &TexKey, mut null: impl FnMut(u32, bool)) -> usize {
        for s in self.slots_of(key) {
            if let Some(n) = self.by_slot.get(&s) {
                null(s, n.unordered);
            }
        }
        self.drop_key_slots(key).len()
    }

    /// Drops every entry of `key`, returning `(slot, unordered)` for each.
    /// What the slots hold is the caller's to null **before** this
    /// ([`Self::let_key_go`]).
    pub(super) fn drop_key_slots(&mut self, key: &TexKey) -> Vec<(u32, bool)> {
        let Some(ent) = self.by_key.remove(key) else {
            return Vec::new();
        };
        self.key_out(key);
        let mut out = Vec::with_capacity(ent.slots.len());
        ent.slots.for_each(|s| {
            if let Some(n) = self.by_slot.remove(&s) {
                out.push((s, n.unordered));
            }
            slot_tex(s, 0);
        });
        out
    }

    /// Drops every entry of `key`.
    #[allow(dead_code)]
    pub(super) fn drop_key(&mut self, key: &TexKey) -> usize {
        self.drop_key_slots(key).len()
    }
}

/// Lock-free per-key-bucket count of shards whose `by_key` currently holds a
/// key hashing to that bucket. Lets `repoint` and `forget_key` skip locking all
/// 64 reverse-map shards for the 95%+ of shrunk/superseded textures that have
/// zero descriptor heap slots naming them.
///
/// vk-repoint-res-cut: 65,536 buckets (was 4,096), picked by the hash's top
/// bits ([`key_ref_bucket`]). Run 1794 locked 61.6 of 64 shards a call with
/// 4,096 buckets of the low bits: FxHash's low bits follow the key's low
/// bits only, and resource addresses are aligned, so a few hundred buckets
/// held every key and every shard referenced all of them.
const KEY_REF_BITS: u32 = 16;
const KEY_REF_BUCKETS: usize = 1 << KEY_REF_BITS;
pub(super) static KEY_REFS: [std::sync::atomic::AtomicU32; KEY_REF_BUCKETS] =
    [const { std::sync::atomic::AtomicU32::new(0) }; KEY_REF_BUCKETS];

/// vk-repoint-res-cut: per key bucket, a bit for each reverse-map shard
/// whose `by_key` holds a key of the bucket, or in which a writer holds the
/// bucket ([`Rev::hold`]). A shard's bit is set and cleared only under that
/// shard's lock, always by a `SeqCst` read-modify-write of the one word, so
/// the word's modification order is the order of every shard's changes.
/// [`repoint()`] and [`forget_key`] lock only the shards of the key's bucket
/// ([`lock_key_shards`]); they used to lock all 64 for each of the
/// 2,600-9,000 swaps a 10 s window (run 1792: `repoint` 115-214 ms a
/// window on the title's threads).
///
/// **Why no stale image is missed.** A swap stores the new image
/// (`VkTexture::swap_image`, `cur_image` `SeqCst`), and `repoint` then runs a
/// `SeqCst` fence and reads this word (`SeqCst`). A writer, under its slot's
/// shard lock, holds the bucket (its bit set by its own `SeqCst` RMW, or
/// seen set by a `SeqCst` load of a set made under the same lock earlier)
/// and only then reads the image (`SeqCst`). In the single total order of
/// `SeqCst` operations either the writer's image read comes after the
/// fence, and it sees the new image, or it comes before, and then the bit's
/// set precedes the fence and `repoint`'s read of the word sees it (or a
/// later value: every later change is an RMW, and the bit is cleared only
/// once the shard holds no key of the bucket). Seen, `repoint` locks the
/// shard and waits for the writer, then re-points what it wrote.
///
/// **Copies.** `copy_views` moves entries between shards under both shards'
/// locks, setting the destination's bit there. `lock_key_shards` reads the
/// word again once it holds its shards, and starts over with the union
/// when a bit was added: a copy out of a held shard that ran before the lock
/// set its bit before the lock was let go (so the second read sees it), and
/// one after waits for the shards `repoint` holds; a shard whose bit was
/// never seen held no stale entry to copy (the same argument, one copy at a
/// time: a copy's destination bit is set before its source's is cleared, in
/// the one word's order).
pub(super) static KEY_SHARDS: [std::sync::atomic::AtomicU64; KEY_REF_BUCKETS] =
    [const { std::sync::atomic::AtomicU64::new(0) }; KEY_REF_BUCKETS];

/// `VICTORY_VK_REPOINT_MASK` (default on; `0`: `repoint` and `forget_key`
/// lock all 64 shards, as before). The bits are kept either way.
pub(super) fn repoint_mask_on() -> bool {
    crate::toggled!("VICTORY_VK_REPOINT_MASK", on)
}

/// [`repoint_mask_on`], for the 10 s line.
pub(crate) fn repoint_mask_enabled() -> bool {
    repoint_mask_on()
}

/// vk-repoint-res-cut: 10 s totals of [`lock_key_shards`]: calls, shards
/// locked, retries (a bit added between the two reads), calls that locked
/// none.
static KEY_SHARD_LOCKS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Wave 27A: the reverse-map shards' [`SlotMap::stats`] summed (and
/// zeroed), and the entries they hold now. One lock of each shard.
pub(crate) fn take_w27a_rev_stats() -> ([u64; W27A_REV_STATS], u64) {
    let mut out = [0u64; W27A_REV_STATS];
    let mut held = 0u64;
    for s in rev_shards() {
        let mut g = s.write().unwrap_or_else(|e| e.into_inner());
        for (o, v) in out.iter_mut().zip(g.by_slot.stats.iter_mut()) {
            *o += std::mem::take(v);
        }
        held += g.by_slot.len() as u64;
    }
    (out, held)
}

/// [`KEY_SHARD_LOCKS`] taken (and zeroed): (calls, shards locked, retries,
/// calls with no shard).
pub(crate) fn take_key_shard_locks() -> [u64; 4] {
    std::array::from_fn(|i| KEY_SHARD_LOCKS[i].swap(0, Relaxed))
}

/// The guards of the shards that may hold a key of `bucket` (every shard
/// with `VICTORY_VK_REPOINT_MASK=0`), locked in ascending order; `None`
/// when no shard can (nothing to do). The caller has already made the
/// change the shards' writers must see (the swap's new image, the release's
/// lookups): the fence orders it before the read of the word ([`KEY_SHARDS`]).
pub(super) fn lock_key_shards(bucket: usize) -> Option<[Option<RevGuard>; REV_SHARDS]> {
    use std::sync::atomic::Ordering::SeqCst;
    if !repoint_mask_on() {
        if KEY_REFS[bucket].load(std::sync::atomic::Ordering::Acquire) == 0 {
            return None;
        }
        return Some(rev_masked(u64::MAX));
    }
    std::sync::atomic::fence(SeqCst);
    let mut mask = KEY_SHARDS[bucket].load(SeqCst);
    KEY_SHARD_LOCKS[0].fetch_add(1, Relaxed);
    loop {
        if mask == 0 {
            KEY_SHARD_LOCKS[3].fetch_add(1, Relaxed);
            return None;
        }
        let held = rev_masked(mask);
        let now = KEY_SHARDS[bucket].load(SeqCst);
        if now & !mask == 0 {
            KEY_SHARD_LOCKS[1].fetch_add(u64::from(mask.count_ones()), Relaxed);
            return Some(held);
        }
        drop(held);
        KEY_SHARD_LOCKS[2].fetch_add(1, Relaxed);
        mask |= now;
    }
}

#[inline]
pub(super) fn key_ref_bucket(key: &TexKey) -> usize {
    use std::hash::{Hash, Hasher};
    let mut h = victory_mem::fxhash::FxHasher::default();
    key.hash(&mut h);
    // The top bits: a product's low bits depend on its inputs' low bits only.
    (h.finish() >> (64 - KEY_REF_BITS)) as usize
}
