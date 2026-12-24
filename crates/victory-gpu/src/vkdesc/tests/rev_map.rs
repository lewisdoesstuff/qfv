//! The reverse map from a texture to the slots that name it, against a plain
//! map, its presence and shard bits, and its races with writers and copies.

use super::*;

/// A reverse-map entry for the tests: texture `key`, written at `id`,
/// showing image `image` (none: a null).
fn named(key: usize, id: u64, image: Option<u64>, unordered: bool) -> Named {
    Named::new(
        TexKey::Resource(key),
        View::Shader(key, None),
        unordered,
        id,
        image.map(vk::Image::from_raw),
    )
}

// Wave 27A: the reverse map with its entries split (hot parts and views
// apart) answers exactly as with whole entries, through any mix of
// writes, same-key rewrites, removes, copies (overlapping runs too),
// re-points (another texture, another image), retires (image gone, key
// kept) and key drops.
#[test]
fn vk_cpu_w27a_split_rev_matches_whole_entries() {
    let mut whole = Rev {
        by_slot: SlotMap::with_mode(0, false),
        ..Rev::default()
    };
    let mut split = Rev {
        by_slot: SlotMap::with_mode(0, true),
        ..Rev::default()
    };
    const SLOTS: u32 = 300;
    let keys: Vec<TexKey> = (0..10usize)
        .map(TexKey::Resource)
        .chain((0..4u64).map(|a| TexKey::Handle(0x1000 * (a + 1))))
        .collect();
    let mut x = 0x0bad_5eed_1234_5678u64;
    let mut next = |n: u64| {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (x >> 33) % n
    };
    for step in 0..30_000u32 {
        let key = keys[next(keys.len() as u64) as usize];
        match next(12) {
            0..=5 => {
                let slot = next(u64::from(SLOTS)) as u32;
                let v = next(3) as u32;
                let view = View::Shader(next(4) as usize, Some([v; 10]));
                let id = next(4);
                let image = (next(3) != 0).then(|| vk::Image::from_raw(1 + next(6)));
                let n = Named::new(key, view, next(2) == 0, id, image);
                assert_eq!(
                    whole.set(slot, n.clone()),
                    split.set(slot, n),
                    "set at {step}"
                );
            }
            6 | 7 => {
                let slot = next(u64::from(SLOTS)) as u32;
                assert_eq!(whole.remove(slot), split.remove(slot), "remove at {step}");
            }
            8 => {
                let count = 1 + next(8) as u32;
                let from = next(u64::from(SLOTS - count)) as u32;
                let to = next(u64::from(SLOTS - count)) as u32;
                assert_eq!(
                    whole.copy(to, from, count),
                    split.copy(to, from, count),
                    "copy at {step}"
                );
            }
            9 => {
                // A re-point: every slot of the key onto another
                // texture's image (the record decoded again).
                let (id, image) = (5 + next(3), Some(vk::Image::from_raw(10 + next(3))));
                // As `repoint`: the key's texture first, then its slots.
                for rev in [&mut whole, &mut split] {
                    if let Some(ent) = rev.by_key.get_mut(&key) {
                        ent.id = id;
                    }
                    for slot in rev.slots_of(&key) {
                        let n = rev.by_slot.named(&slot).expect("slot of the key");
                        rev.set(slot, n.showing(id, image));
                    }
                }
            }
            10 => {
                // A retire: the slots showing an image show none.
                for rev in [&mut whole, &mut split] {
                    for slot in rev.slots_of(&key) {
                        if let Some(n) = rev.by_slot.named(&slot).filter(|n| n.image.is_some()) {
                            let id = n.texture_id;
                            rev.set(slot, n.showing(id, None));
                        }
                    }
                }
            }
            _ => {
                let mut a = whole.drop_key_slots(&key);
                let mut b = split.drop_key_slots(&key);
                a.sort_unstable();
                b.sort_unstable();
                assert_eq!(a, b, "drop at {step}");
            }
        }
        assert_eq!(whole.by_slot.len(), split.by_slot.len(), "len at {step}");
        if step % 50 == 0 {
            for s in 0..SLOTS {
                assert_eq!(
                    whole.by_slot.named(&s),
                    split.by_slot.named(&s),
                    "slot {s} at {step}"
                );
                assert_eq!(whole.by_slot.get(&s), split.by_slot.get(&s));
            }
            for k in &keys {
                assert_eq!(whole.slots_of(k), split.slots_of(k), "{k:?} at {step}");
                assert_eq!(whole.has_pending(k), split.has_pending(k));
            }
            let ids: Vec<(TexKey, u64)> = keys.iter().map(|&k| (k, 0)).collect();
            assert_eq!(whole.counts(&ids), split.counts(&ids));
        }
    }
    assert!(split.by_slot.stats[3] > 0, "same views were kept in place");
    // Leave the process's key counts as they were.
    for k in &keys {
        whole.drop_key(k);
        split.drop_key(k);
    }
}

// vk-desc-micro-opt: the free-list `SlotMap` holds what a map would
// through any mix of inserts, overwrites and removes (holes reused, its
// length the live entries, iteration and `into_iter` every live entry
// once), with and without the page-aligned key.
#[test]
fn vk_cpu_slot_map_matches_a_map() {
    let paged = REV_SHARDS.trailing_zeros() as u8;
    for (shift, split) in [(0u8, false), (0, true), (paged, false), (paged, true)] {
        let mut m = SlotMap::with_mode(shift, split);
        let mut model: HashMap<u32, u64> = HashMap::new();
        let mut x = 0x1234_5678u64;
        for step in 0..20_000u64 {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            // Slots of a few pages of one shard (a shard's map holds its
            // own pages only: the key drops the shard bits), so holes
            // are reused.
            let slot = if shift == 0 {
                ((x >> 33) % 512) as u32
            } else {
                ((x >> 33) % 4) as u32 * (REV_SHARDS << REV_PAGE_SHIFT) as u32
                    + ((x >> 40) % (1 << REV_PAGE_SHIFT)) as u32
            };
            if (x >> 20) % 3 == 0 {
                let got = m.remove(&slot).map(|n| n.texture_id);
                assert_eq!(got, model.remove(&slot), "remove {slot} at {step}");
            } else {
                let got = m.get(&slot).map(|n| n.texture_id);
                m.insert(slot, named(slot as usize, step, None, false));
                assert_eq!(got, model.insert(slot, step), "insert {slot} at {step}");
            }
            assert_eq!(m.len(), model.len());
        }
        for (&slot, &id) in &model {
            assert_eq!(m.get(&slot).map(|n| n.texture_id), Some(id));
            assert_eq!(m[&slot].texture_id, id);
        }
        let mut seen: Vec<(u32, u64)> = m.iter().map(|(s, n)| (s, n.texture_id)).collect();
        seen.sort_unstable();
        let mut want: Vec<(u32, u64)> = model.iter().map(|(&s, &i)| (s, i)).collect();
        want.sort_unstable();
        assert_eq!(seen, want);
        let mut owned: Vec<(u32, u64)> = m.hots().map(|(s, n)| (s, n.texture_id)).collect();
        owned.sort_unstable();
        assert_eq!(owned, want);
    }
}

// P3b, vk-lead 12-02: the reverse map (key -> slots) follows every write
// of a texture view, the writes that take a slot away, and copies (which
// also tell the view cache's index what to note and clear); a key no slot
// names has no slots, which is all `repoint` looks at.
#[test]
fn vk_cpu_reverse_map_follows_writes_nulls_and_copies() {
    let (a, b) = (TexKey::Resource(0xa0), TexKey::Resource(0xb0));
    let mut rev = Rev::default();
    // Writes: slots of two keys, kept in order; a slot moves keys when rewritten.
    rev.set(12, named(0xa0, 1, Some(5), false));
    rev.set(10, named(0xa0, 1, Some(5), true));
    rev.set(11, named(0xb0, 2, Some(6), false));
    assert_eq!(rev.slots_of(&a), vec![10, 12]);
    assert_eq!(rev.slots_of(&b), vec![11]);
    rev.set(10, named(0xb0, 2, Some(6), false));
    assert_eq!(rev.slots_of(&a), vec![12]);
    assert_eq!(rev.slots_of(&b), vec![10, 11]);
    // Nulls and buffers take slots away; the last one takes the key.
    assert!(rev.remove(12).is_some() && rev.remove(12).is_none());
    assert!(rev.slots_of(&a).is_empty() && !rev.by_key.contains_key(&a));
    // A key nothing names has no slots (`repoint` of it does nothing).
    assert!(rev.slots_of(&TexKey::Resource(0xdead)).is_empty());
    // A null written for want of a texture keeps the slot, pending, until
    // the texture's image is written there.
    rev.set(20, named(0xa0, 0, None, false));
    assert!(rev.has_pending(&a) && !rev.has_pending(&b));
    rev.set(20, named(0xa0, 1, Some(5), false));
    assert!(!rev.has_pending(&a));
    // Another texture of the key: the slots of the one that went are not
    // the new one's.
    rev.set(21, named(0xa0, 1, Some(5), false));
    assert_eq!(rev.slots_of(&a), vec![20, 21]);
    rev.set(22, named(0xa0, 9, Some(7), false));
    assert_eq!(rev.slots_of(&a), vec![22]);
    assert_eq!(rev.by_slot.len(), 3, "slots 10, 11 of b and 22 of a");

    // Copies: sources first, so the runs may overlap; each copied image
    // slot is noted for the view cache, a source with no image clears.
    let mut rev = Rev::default();
    rev.set(10, named(0xa0, 1, Some(5), false));
    rev.set(11, named(0xb0, 2, Some(6), true));
    let ops = rev.copy(20, 10, 2).0;
    assert_eq!(
        ops,
        vec![
            IndexOp::Note(vk::Image::from_raw(5), 20, NullKind::SampledImage),
            IndexOp::Note(vk::Image::from_raw(6), 21, NullKind::StorageImage)
        ]
    );
    assert_eq!(rev.slots_of(&a), vec![10, 20]);
    assert_eq!(rev.slots_of(&b), vec![11, 21]);
    // Overlapping, the destination above the source: 10, 11 go to 11, 12.
    rev.copy(11, 10, 2);
    assert_eq!(rev.slots_of(&a), vec![10, 11, 20]);
    assert_eq!(rev.slots_of(&b), vec![12, 21]);
    // A destination that held a texture and whose source holds none is let go of.
    let ops = rev.copy(20, 40, 2).0;
    assert_eq!(ops, vec![IndexOp::Clear(20), IndexOp::Clear(21)]);
    assert_eq!(rev.slots_of(&a), vec![10, 11]);
    assert_eq!(rev.slots_of(&b), vec![12]);
    // Copying nothing from nothing does nothing.
    assert!(rev.copy(100, 200, 5).0.is_empty());
    // A pending source copies as pending: its destination clears the index.
    rev.set(30, named(0xa0, 0, None, false));
    assert_eq!(rev.copy(31, 30, 1).0, vec![IndexOp::Clear(31)]);
    assert!(rev.has_pending(&a));
    // A released key's slots all go at once.
    assert_eq!(rev.drop_key(&a), 4);
    assert!(rev.slots_of(&a).is_empty());
    assert_eq!(rev.by_slot.len(), 1);
}

/// The presence bit of every slot of `slots` is whether `rev` has an
/// entry for it (`rev` a tracked shard map holding these slots alone).
fn assert_presence(rev: &Rev, slots: impl IntoIterator<Item = u32>, what: &str) {
    for s in slots {
        assert_eq!(
            rev_maybe_present(s),
            rev.by_slot.get(&s).is_some(),
            "slot {s}: {what}"
        );
    }
}

/// vk-desc-sync-opt: a shard map's entries are mirrored in
/// `REV_PRESENT` through every change (set, a set that moves the slot's
/// key, one that drops another texture's slots, remove, copy, a dropped
/// key, a re-insert), and the map let go whole clears them; a map of the
/// tests' own (`Rev::default`) leaves them alone. Slots of two pages of
/// one shard near the table's end, which no other test uses.
#[test]
fn vk_cpu_rev_presence_bits_follow_the_entries() {
    let page = 1_199_872u32; // 128-aligned, shard (page >> 7) & 63
    let other = page + (REV_SHARDS as u32) * 128; // the same shard
    assert_eq!(rev_shard_of(page), rev_shard_of(other));
    assert!(other + 128 <= TITLE_SLOTS);
    let all = || (page..page + 128).chain(other..other + 128);
    let mut rev = Rev::sharded();
    assert_presence(&rev, all(), "empty");
    rev.set(page + 3, named(0x1a0, 1, Some(5), false));
    rev.set(page + 64, named(0x1a0, 1, Some(5), true));
    rev.set(other + 1, named(0x1b0, 2, None, false));
    assert_presence(&rev, all(), "three sets");
    // Rewritten with another key, then the key's other texture takes
    // the slots of the one that went.
    rev.set(page + 3, named(0x1b0, 2, Some(6), false));
    rev.set(page + 4, named(0x1a0, 9, Some(7), false));
    assert!(rev.by_slot.get(&(page + 64)).is_none());
    assert_presence(&rev, all(), "moved keys");
    assert!(rev.remove(page + 3).is_some() && rev.remove(page + 3).is_none());
    assert_presence(&rev, all(), "removed");
    rev.set(page + 3, named(0x1b0, 2, Some(6), false));
    assert_presence(&rev, all(), "re-inserted");
    // A copy within the page and one over slots of nothing.
    rev.copy(page + 10, page + 3, 2);
    rev.copy(other + 1, page + 100, 1);
    assert_presence(&rev, all(), "copies");
    rev.drop_key(&TexKey::Resource(0x1b0));
    assert_presence(&rev, all(), "dropped key");
    assert!(rev.by_slot.len() > 0);
    // Let go whole (as `release_slots`, under the lock).
    let gone = std::mem::replace(&mut rev, Rev::sharded());
    gone.by_slot.untrack_all();
    assert!(all().all(|s| !rev_maybe_present(s)), "let go whole");
    // A test's own map: no bits.
    let mut own = Rev::default();
    own.set(page + 5, named(0x1a0, 1, Some(5), false));
    assert!(!rev_maybe_present(page + 5));
    own.remove(page + 5);
    // Past the table: always maybe (the lock is taken).
    assert!(rev_maybe_present(TITLE_SLOTS + 7));
}

/// vk-desc-sync-opt: writers of the global shards on several threads,
/// each on its own slots of one presence word (one shard): under the
/// shard's lock every bit of the word is exactly its slot's entry (no
/// RMW lost to a neighbour's), and without the lock a writer always sees
/// its own last insert (`Acquire` after its `Release`) and never a bit
/// of a slot it removed.
#[test]
fn vk_cpu_rev_presence_bits_hold_under_concurrent_writers() {
    let word = 1_199_488u32; // 64-aligned; no other test uses it
    assert_eq!(word % 64, 0);
    const THREADS: u32 = 8;
    std::thread::scope(|s| {
        for t in 0..THREADS {
            s.spawn(move || {
                let mine: Vec<u32> = (0..64 / THREADS).map(|k| word + t * 8 + k).collect();
                let mut held = [false; 8];
                let mut x = 0x9E37_79B9u32 ^ t;
                for round in 0..4000u32 {
                    x ^= x << 13;
                    x ^= x >> 17;
                    x ^= x << 5;
                    let k = (x % 8) as usize;
                    let slot = mine[k];
                    {
                        let mut rev = rev_slot(slot);
                        if x & 0x100 != 0 {
                            rev.set(slot, named(0x2000 + slot as usize, 1, Some(9), false));
                            held[k] = true;
                        } else {
                            rev.remove(slot);
                            held[k] = false;
                        }
                        if round % 64 == 0 {
                            for s in word..word + 64 {
                                assert_eq!(
                                    rev_maybe_present(s),
                                    rev.by_slot.get(&s).is_some(),
                                    "slot {s} under its shard's lock"
                                );
                            }
                        }
                    }
                    // Only this thread writes its slots (a `release_slots`
                    // of another test may clear them: never set them).
                    if !held[k] {
                        assert!(!rev_maybe_present(slot), "slot {slot} removed");
                    } else if !rev_maybe_present(slot) {
                        assert!(rev_slot(slot).by_slot.get(&slot).is_none());
                    }
                }
                for &slot in &mine {
                    rev_slot(slot).remove(slot);
                    assert!(!rev_maybe_present(slot));
                }
            });
        }
    });
}

/// A buffer is written over a slot whose texture was still pending (a null in
/// the heap, no entry in the view index) while the texture is released. The
/// slot's presence bit is all that makes the writer wait. `late`: the entries
/// went before the nulls, as they once did, and the null landed on the
/// buffer. On a page that no other test uses.
#[test]
fn vk_cpu_a_released_keys_nulls_come_before_what_its_slots_get_next() {
    use std::sync::mpsc::channel;
    use std::time::Duration;
    const NULL: u32 = 2;
    const BUFFER: u32 = 3;
    let slot = 9300 * 128 + 5;
    let key = TexKey::Resource(0x1c0);
    for late in [true, false] {
        rev_slot(slot).set(slot, named(0x1c0, 0, None, false));
        let heap = AtomicU32::new(NULL);
        let (go, wait) = channel::<()>();
        let (written, seen) = channel::<()>();
        std::thread::scope(|s| {
            let heap = &heap;
            s.spawn(move || {
                wait.recv().unwrap();
                // As `leave_image`, then the buffer's descriptor.
                if rev_maybe_present(slot) {
                    rev_slot(slot).remove(slot);
                }
                heap.store(BUFFER, Relaxed);
                written.send(()).unwrap();
            });
            let mut rev = rev_slot(slot);
            if late {
                assert_eq!(rev.drop_key_slots(&key), vec![(slot, false)]);
                go.send(()).unwrap();
                seen.recv().unwrap();
                heap.store(NULL, Relaxed);
            } else {
                let gone = rev.let_key_go(&key, |s, unordered| {
                    assert_eq!((s, unordered), (slot, false));
                    go.send(()).unwrap();
                    // The writer cannot be done before this returns.
                    assert!(seen.recv_timeout(Duration::from_millis(50)).is_err());
                    heap.store(NULL, Relaxed);
                });
                assert_eq!(gone, 1);
                drop(rev);
                seen.recv().unwrap();
            }
        });
        let want = if late { NULL } else { BUFFER };
        assert_eq!(heap.load(Relaxed), want, "late: {late}");
        assert!(!rev_maybe_present(slot));
        assert!(rev_slot(slot).slots_of(&key).is_empty());
    }
}

/// vk-repoint-res-cut: under a shard's lock, its bit in each bucket's
/// `KEY_SHARDS` word is exactly "the shard references the bucket", and
/// every key of the bucket in the shard's `by_key` is a reference.
fn assert_key_shards(rev: &Rev, keys: &[TexKey], what: &str) {
    let s = rev.shard.expect("a global shard") as usize;
    for k in keys {
        let b = key_ref_bucket(k);
        let bit = KEY_SHARDS[b].load(std::sync::atomic::Ordering::SeqCst) >> s & 1;
        let refs = rev.bucket_refs[b];
        assert_eq!(
            bit,
            u64::from(refs > 0),
            "{what}: shard {s} bucket {b} refs {refs}"
        );
        let mine = keys
            .iter()
            .filter(|o| key_ref_bucket(o) == b && rev.by_key.contains_key(o))
            .count();
        assert!(
            refs as usize >= mine,
            "{what}: shard {s} bucket {b} refs {refs} < {mine}"
        );
    }
}

/// vk-repoint-res-cut: keys of aligned resource addresses (as the
/// title's objects are) spread over the buckets; the low bits of FxHash
/// put 4,096 of them, 4 KiB apart, in one bucket (run 1794).
#[test]
fn vk_cpu_aligned_keys_spread_over_the_buckets() {
    for step in [0x10usize, 0x40, 0x1000, 0x10000] {
        let buckets: std::collections::HashSet<usize> = (0..4096usize)
            .map(|i| key_ref_bucket(&TexKey::Resource(0x7ff6_1000_0000 + i * step)))
            .collect();
        // 4,096 keys into 65,536 buckets: ~3,970 distinct when random.
        assert!(
            buckets.len() > 3800,
            "step {step:#x}: {} buckets",
            buckets.len()
        );
    }
}

/// Three 128-slot pages, each its own shard (pages 9000-9002: shards
/// 40-42), that no other test uses.
const KS_PAGE: u32 = 9000 * 128;

/// vk-repoint-res-cut: the shard bits follow every change of the global
/// shards' keys (set, a set that moves the slot's key, one that drops
/// another texture's slots, remove, copy, a dropped key, a writer's hold
/// with and without an entry after it), and a map let go whole clears
/// its bits.
#[test]
fn vk_cpu_key_shard_bits_follow_the_keys() {
    let (p0, p1) = (KS_PAGE, KS_PAGE + 128);
    assert_ne!(rev_shard_of(p0), rev_shard_of(p1));
    let ka = 0x5ee0_0a00usize;
    let kb = 0x5ee0_0b00usize;
    let keys = [TexKey::Resource(ka), TexKey::Resource(kb)];
    let check = |slot: u32, what: &str| assert_key_shards(&rev_slot(slot), &keys, what);
    rev_slot(p0).set(p0 + 1, named(ka, 1, Some(5), false));
    rev_slot(p0).set(p0 + 2, named(ka, 1, Some(5), false));
    rev_slot(p1).set(p1 + 1, named(kb, 2, None, false));
    check(p0, "set p0");
    check(p1, "set p1");
    assert!(KEY_SHARDS[key_ref_bucket(&keys[0])].load(Relaxed) >> rev_shard_of(p0) & 1 == 1);
    // Moved to the other key, then back with another texture of `ka`.
    rev_slot(p0).set(p0 + 1, named(kb, 2, Some(6), false));
    check(p0, "moved key");
    rev_slot(p0).set(p0 + 3, named(ka, 9, Some(7), false));
    check(p0, "another texture of the key");
    // A writer's hold over a slot it then names, and one it does not.
    {
        let mut rev = rev_slot(p1);
        let h = rev.hold(&keys[0]);
        assert!(h.is_some());
        assert_key_shards(&rev, &keys, "held");
        let b = key_ref_bucket(&keys[0]);
        assert_eq!(
            KEY_SHARDS[b].load(Relaxed) >> rev_shard_of(p1) & 1,
            1,
            "held: bit set"
        );
        rev.set(p1 + 2, named(ka, 9, Some(7), false));
        rev.unhold(h);
        assert_key_shards(&rev, &keys, "held and named");
        let h = rev.hold(&keys[1]);
        rev.unhold(h);
        assert_key_shards(&rev, &keys, "held, nothing named");
    }
    // A copy across the two shards.
    {
        let mut shards = rev_masked(1 << rev_shard_of(p0) | 1 << rev_shard_of(p1));
        copy_sharded(&mut shards, p1 + 10, p0 + 1, 3);
        assert_key_shards(
            shards[rev_shard_of(p0)].as_deref().unwrap(),
            &keys,
            "copy p0",
        );
        assert_key_shards(
            shards[rev_shard_of(p1)].as_deref().unwrap(),
            &keys,
            "copy p1",
        );
    }
    // Removes and a dropped key (`p0 + 2` went when `ka`'s other
    // texture took the key; `p0 + 3` holds it now).
    assert!(rev_slot(p0).remove(p0 + 2).is_none());
    assert!(rev_slot(p0).remove(p0 + 3).is_some());
    check(p0, "removed");
    rev_slot(p1).drop_key(&keys[1]);
    check(p1, "dropped key");
    for s in [p0, p1] {
        let mut rev = rev_slot(s);
        for k in &keys {
            rev.drop_key(k);
        }
        assert_key_shards(&rev, &keys, "all gone");
        assert!(keys.iter().all(|k| rev.slots_of(k).is_empty()));
    }
    // A test's own map never touches the words.
    let mut own = Rev::sharded();
    assert!(own.hold(&keys[0]).is_none());
    own.set(p0 + 5, named(ka, 1, Some(5), false));
    own.remove(p0 + 5);
    own.by_slot.untrack_all();
}

/// vk-repoint-res-cut: `lock_key_shards` holds the shards that name the
/// key (and only shards whose bit is set), and none for a bucket no
/// shard references.
#[test]
fn vk_cpu_lock_key_shards_takes_only_the_keys_shards() {
    if !repoint_mask_on() {
        return;
    }
    let (p0, p1) = (KS_PAGE + 2 * 128, KS_PAGE + 2 * 128 + 5 * 128);
    let (s0, s1) = (rev_shard_of(p0), rev_shard_of(p1));
    assert_ne!(s0, s1);
    let k = 0x5ee0_1c00usize;
    let key = TexKey::Resource(k);
    let b = key_ref_bucket(&key);
    rev_slot(p0).set(p0, named(k, 1, Some(5), false));
    rev_slot(p1).set(p1, named(k, 1, Some(5), false));
    {
        let held = lock_key_shards(b).expect("two shards name the key");
        assert!(held[s0].is_some() && held[s1].is_some());
        let word = KEY_SHARDS[b].load(std::sync::atomic::Ordering::SeqCst);
        for (i, g) in held.iter().enumerate() {
            if let Some(g) = g {
                // Held: its bit cannot clear while held, and was set
                // when the shards were picked (unless it references
                // nothing now, which only a writer's hold could undo).
                assert!(word >> i & 1 == 1 || g.bucket_refs[b] == 0, "shard {i}");
            }
        }
    }
    rev_slot(p0).remove(p0);
    rev_slot(p1).remove(p1);
    assert_key_shards(&rev_slot(p0), &[key], "removed p0");
    assert_key_shards(&rev_slot(p1), &[key], "removed p1");
}

/// vk-repoint-res-cut: the pair `repoint` relies on ([`KEY_SHARDS`]).
/// Writers on four shards name a key's current image the way
/// `texture_view_fast` does (shard lock, hold, `SeqCst` image read,
/// entry, unhold; sometimes the entry goes again), copiers copy their
/// slots into a fifth and sixth shard the way `copy_views` does, and a
/// swapper stores a new image (`SeqCst`) and re-points the key under
/// `lock_key_shards` the way `repoint` does. After every re-point, no
/// slot in any shard names an image older than the one it re-pointed
/// to: a writer that read the old image was always seen and waited for,
/// a copied stale entry always found.
#[test]
fn vk_cpu_repoint_never_misses_a_racing_writer_or_copy() {
    repoint_race(false);
}

/// vk-record-wave3 (`VICTORY_VK_REV_RW`): the same race with each copy's
/// source shard held for reading, as `copy_views` holds it, so the four
/// copiers read the writers' shards beside each other.
#[test]
fn vk_cpu_repoint_never_misses_a_racing_writer_or_copy_with_read_sources() {
    repoint_race(true);
}

/// vk-record-wave3: [`rev_masked_rw`] writes the destination shards and
/// reads the source-only ones (a shard of both is written); two readers
/// share a shard, a writer waits for them, and the waits are counted.
/// `serial_`: it asserts on whole global shards and the global counters.
#[test]
fn serial_rev_masked_rw_reads_only_source_shards() {
    let (a, b, c) = (3usize, 4usize, 5usize);
    let held = rev_masked_rw(1 << b | 1 << c, 1 << a | 1 << b, 1 << b | 1 << c);
    for (i, g) in held.iter().enumerate() {
        match i {
            _ if i == a => assert!(matches!(g, Some(RevGuard::R(_))), "source-only shard {i}"),
            _ if i == b || i == c => assert!(matches!(g, Some(RevGuard::W(_))), "shard {i}"),
            _ => assert!(g.is_none(), "shard {i}"),
        }
    }
    // A second reader of `a` gets in; a writer of `a` does not.
    assert!(rev_shards()[a].try_read().is_ok());
    assert!(rev_shards()[a].try_write().is_err());
    assert!(rev_shards()[b].try_read().is_err());
    drop(held);
    assert!(rev_shards()[a].try_write().is_ok());
    // A take that waits is counted (for the 10 s line), by its role.
    let _ = take_copy_locks();
    let reader = rev_read(a);
    std::thread::scope(|s| {
        s.spawn(|| {
            for _ in 0..COPY_LOCK_FLUSH {
                drop(rev_masked_rw(1 << c, 0, 1 << c));
            }
            // `a` as a destination: it waits for the reader.
            drop(rev_masked_rw(1 << a, 0, 1 << a));
            for _ in 1..COPY_LOCK_FLUSH {
                drop(rev_masked_rw(1 << c, 0, 1 << c));
            }
        });
        std::thread::sleep(std::time::Duration::from_millis(50));
        drop(reader);
    });
    let st = take_copy_locks();
    assert_eq!(st[CL_CALLS], 2 * u64::from(COPY_LOCK_FLUSH), "{st:?}");
    assert!(st[CL_W_WAITED] >= 1 && st[CL_DST_WAITED] >= 1, "{st:?}");
    assert!(st[CL_WAIT_NS] >= 10_000_000, "{st:?}");
}

fn repoint_race(read_sources: bool) {
    use std::sync::atomic::Ordering::SeqCst;
    if !repoint_mask_on() {
        return;
    }
    // Pages 9008-9015: shards 48-55 (writers 48-51, copies 52-55); the
    // read-source run on pages 9016-9023 (shards 56-63) with its own key,
    // so the two runs can run at once.
    let base = if read_sources { 9016 } else { 9008 };
    let page = |i: u32| (base + i) * 128;
    let writers: Vec<u32> = (0..4).map(|i| page(i) + 7).collect();
    let copies: Vec<u32> = (4..8).map(|i| page(i) + 9).collect();
    let shards: std::collections::BTreeSet<usize> = writers
        .iter()
        .chain(&copies)
        .map(|&s| rev_shard_of(s))
        .collect();
    assert_eq!(shards.len(), 8);
    let k = if read_sources {
        0x5ee0_d100usize
    } else {
        0x5ee0_d000usize
    };
    let key = TexKey::Resource(k);
    let bucket = key_ref_bucket(&key);
    let cur = AtomicU64::new(1);
    let stop = std::sync::atomic::AtomicBool::new(false);
    const ROUNDS: u64 = 4000;
    std::thread::scope(|s| {
        for (w, &slot) in writers.iter().enumerate() {
            let (cur, stop) = (&cur, &stop);
            s.spawn(move || {
                let mut x = 0x2545_F491u32 ^ w as u32;
                while !stop.load(Relaxed) {
                    x ^= x << 13;
                    x ^= x >> 17;
                    x ^= x << 5;
                    let mut rev = rev_slot(slot);
                    if x % 8 == 0 {
                        rev.remove(slot);
                        continue;
                    }
                    let held = rev.hold(&key);
                    let img = cur.load(SeqCst);
                    rev.set(slot, named(k, 1, Some(img), false));
                    rev.unhold(held);
                }
            });
        }
        for (c, &dst) in copies.iter().enumerate() {
            let (stop, writers) = (&stop, &writers);
            s.spawn(move || {
                let mut i = c;
                while !stop.load(Relaxed) {
                    i = (i + 1) % writers.len();
                    let src = writers[i];
                    let (sm, dm) = (1u64 << rev_shard_of(src), 1u64 << rev_shard_of(dst));
                    let mut held = if read_sources {
                        rev_masked_rw(dm, sm, dm)
                    } else {
                        rev_masked(sm | dm)
                    };
                    copy_sharded(&mut held, dst, src, 1);
                }
            });
        }
        // A failed assert below stops the other threads (the scope
        // joins them before the panic goes on).
        struct StopOnDrop<'a>(&'a std::sync::atomic::AtomicBool);
        impl Drop for StopOnDrop<'_> {
            fn drop(&mut self) {
                self.0.store(true, Relaxed);
            }
        }
        let _stop = StopOnDrop(&stop);
        let mut checked = 0;
        for round in 2..ROUNDS + 2 {
            cur.store(round, SeqCst);
            if let Some(mut held) = lock_key_shards(bucket) {
                for rev in held.iter_mut().flatten() {
                    for slot in rev.slots_of(&key) {
                        let Some(n) = rev.by_slot.named(&slot) else {
                            continue;
                        };
                        let id = n.texture_id;
                        rev.set(slot, n.showing(id, Some(vk::Image::from_raw(round))));
                    }
                }
            }
            // Every slot of the test, each under its shard's lock.
            for &slot in writers.iter().chain(&copies) {
                let rev = rev_slot(slot);
                if let Some(n) = rev.by_slot.get(&slot) {
                    let img = n.image.map_or(0, |i| i.as_raw());
                    assert!(
                        img >= round,
                        "round {round}: slot {slot} (shard {}) names stale image {img}",
                        rev_shard_of(slot)
                    );
                }
            }
            checked += 1;
        }
        stop.store(true, Relaxed);
        assert_eq!(checked, ROUNDS);
    });
    for &slot in writers.iter().chain(&copies) {
        rev_slot(slot).remove(slot);
    }
}

/// WP-M25: how many slots name a texture (the audit's read-only question).
#[test]
fn vk_cpu_rev_counts_the_slots_that_name_a_texture() {
    let (a, b) = (TexKey::Resource(0xa0), TexKey::Resource(0xb0));
    let mut rev = Rev::default();
    rev.set(10, named(0xa0, 1, Some(5), false));
    rev.set(11, named(0xa0, 1, Some(5), true));
    rev.set(12, named(0xb0, 2, Some(6), false));
    // A slot that waits for a texture (a null; the key's texture is not
    // known yet) is a name too.
    rev.set(30, named(0xc0, 0, None, false));
    let c = TexKey::Resource(0xc0);
    assert_eq!(
        rev.counts(&[(a, 1), (b, 2), (c, 77), (TexKey::Resource(0xdead), 3)]),
        vec![2, 1, 1, 0]
    );
    // The slots were written against texture 1: another texture of the
    // key (a re-creation under the same key) is not named by them.
    assert_eq!(rev.counts(&[(a, 9), (b, 2)]), vec![0, 1]);
    // A slot rewritten with something else stops naming it.
    rev.remove(10);
    rev.remove(11);
    assert_eq!(rev.counts(&[(a, 1)]), vec![0]);
    assert!(rev.counts(&[]).is_empty());
}

/// WP-M28: `set` says when a write gives a texture its first name (the
/// caller then tells `vk_tex::on_named`, outside the map's lock).
#[test]
fn vk_cpu_rev_set_reports_the_first_name_of_a_texture() {
    let mut rev = Rev::default();
    // A first slot names the texture; a second slot of it, and a rewrite
    // of a slot with the same texture, do not.
    assert!(rev.set(10, named(0xa0, 1, Some(5), false)));
    assert!(!rev.set(11, named(0xa0, 1, Some(5), true)));
    assert!(!rev.set(10, named(0xa0, 1, Some(5), false)));
    // Another key is its own.
    assert!(rev.set(12, named(0xb0, 2, Some(6), false)));
    assert!(!rev.set(12, named(0xb0, 2, Some(6), false)));
    // A slot that waits for a texture (id 0) names none.
    assert!(!rev.set(20, named(0xc0, 0, None, false)));
    // Another texture of a key (a re-creation under the same key) is
    // named by its first slot, and the slots of the one that went are gone.
    assert!(rev.set(13, named(0xa0, 9, Some(7), false)));
    assert_eq!(rev.slots_of(&TexKey::Resource(0xa0)), vec![13]);
    assert!(!rev.set(14, named(0xa0, 9, Some(7), false)));
    // A texture whose last slot was taken away (a null written over it)
    // is named again by the next write.
    rev.remove(13);
    rev.remove(14);
    assert!(rev.set(15, named(0xa0, 9, Some(7), false)));
    // A slot taken from one texture by another (12 was b's only slot): a
    // already has a name, so it is not new; b has none left and is named
    // again by its next write.
    assert!(!rev.set(12, named(0xa0, 9, Some(7), false)));
    assert!(rev.set(16, named(0xb0, 2, Some(6), false)));
    // The same texture of a key the map knows as waiting (id 0): its
    // slots are counted as names, so the texture's own write is not new.
    assert!(!rev.set(21, named(0xc0, 5, Some(8), false)));
}

/// vk-desc-sync-fast: a copy's pins and unpins cancel as multisets; the
/// pages' net counts are those of the whole lists.
#[test]
fn vk_cpu_copy_pins_cancel_their_unpins_as_multisets() {
    let r = |s: u64, e: u64| Range { start: s, end: e };
    let mut pins = vec![r(0, 64), r(128, 256), r(0, 64), r(512, 600)];
    let mut unpins = vec![r(0, 64), r(300, 400), r(512, 600), r(512, 600)];
    let net = |p: &[Range], u: &[Range]| {
        let mut m = std::collections::BTreeMap::<Range, i32>::new();
        p.iter().for_each(|x| *m.entry(*x).or_default() += 1);
        u.iter().for_each(|x| *m.entry(*x).or_default() -= 1);
        m.retain(|_, v| *v != 0);
        m
    };
    let before = net(&pins, &unpins);
    cancel_pin_pairs(&mut pins, &mut unpins);
    assert_eq!(net(&pins, &unpins), before);
    assert_eq!(pins, vec![r(0, 64), r(128, 256)]);
    assert_eq!(unpins, vec![r(300, 400), r(512, 600)]);
    let (mut p, mut u) = (vec![r(1, 2)], vec![]);
    cancel_pin_pairs(&mut p, &mut u);
    assert_eq!((p, u), (vec![r(1, 2)], vec![]));
}

/// WP-M28: a copy reports the textures it names for the first time. A
/// copy's sources already name theirs, so a plain copy reports none; one
/// whose run overlaps itself and overwrites a texture's only slot names it
/// again at its new slot.
#[test]
fn vk_cpu_rev_copy_reports_the_textures_it_names_first() {
    let (a, b) = (TexKey::Resource(0xa0), TexKey::Resource(0xb0));
    let mut rev = Rev::default();
    rev.set(10, named(0xa0, 1, Some(5), false));
    rev.set(11, named(0xb0, 2, Some(6), true));
    let (ops, first) = rev.copy(20, 10, 2);
    assert_eq!(ops.len(), 2);
    assert!(first.is_empty(), "both were named already: {first:?}");
    assert_eq!(rev.slots_of(&a), vec![10, 20]);
    // Nothing copied, nothing reported.
    assert!(rev.copy(100, 200, 5).1.is_empty());
    // 10, 11 go to 11, 12: slot 11 of texture b is taken by a, and b's
    // copy lands at 12 (slot 21 still names b: not new).
    let (_, first) = rev.copy(11, 10, 2);
    assert!(first.is_empty(), "{first:?}");
    // With no other slot, b's copy to 12 is its first name again.
    let mut rev = Rev::default();
    rev.set(10, named(0xa0, 1, Some(5), false));
    rev.set(11, named(0xb0, 2, Some(6), true));
    let (_, first) = rev.copy(11, 10, 2);
    assert_eq!(first, vec![(b, 2)]);
    assert_eq!(rev.slots_of(&a), vec![10, 11]);
    assert_eq!(rev.slots_of(&b), vec![12]);
}
