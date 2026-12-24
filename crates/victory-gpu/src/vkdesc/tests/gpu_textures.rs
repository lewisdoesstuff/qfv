//! Texture views on the card: written, copied, released and pointed elsewhere.

use super::*;

// P3b, vk-lead 12-02: a committed texture's shader and unordered views,
// made through the device's table, write that image's descriptors: each
// slot is of its kind, the view cache's index has it (`forget_image` names
// the slot and its kind), the reverse map keeps it under the texture's
// key, and `textures_pending` does not move. A slot that names an image
// and is written with a buffer lets go of the image first; a view the
// texture cannot show is a null, counted apart.
#[test]
fn gpu_vk_texture_views_land_in_the_heap_and_the_view_index() {
    if !in_vk() {
        return;
    }
    let b = backend();
    let base = title() + 7 * MIB;
    let heap = make_heap(0, 256, true, Some(base));
    let data = (base + 0x20000) as u64;
    let resource = committed_texture(1, 4);
    let key = TexKey::Resource(resource as usize);
    // Slot 10 holds a buffer first, so the texture has something to let go of.
    create_cbv(heap.handle(10), data, 256);
    shows(b, 10, (data, 256));
    let (before, tex_before) = (counts(), tex_counts());
    make_srv(resource, srv_2d(), heap.handle(10));
    make_uav(resource, uav_2d(), heap.handle(11));
    make_srv(resource, srv_2d(), heap.handle(13));
    let got = since(before);
    assert_eq!(
        (got.textures_pending, got.written, got.nulls, got.refused),
        (0, 0, 0, 0),
        "{got:?}"
    );
    let tex_got = tex_counts();
    assert_eq!(tex_got.views - tex_before.views, 3, "{tex_got:?}");
    assert_eq!(tex_got.unsupported, tex_before.unsupported);
    assert_eq!(kind_at(10), Some(NullKind::SampledImage));
    assert_eq!(kind_at(11), Some(NullKind::StorageImage));
    let image = image_of(resource);
    {
        let rev = rev();
        assert_eq!(rev.slots_of(&key), vec![10, 11, 13]);
        for s in [10, 11, 13] {
            assert_eq!(rev.by_slot[&s].image, Some(image));
        }
    }
    // A view the texture cannot show: a format of another family. A null
    // of its kind, kept in the map without an image, counted as unsupported.
    let before = counts();
    let unsupported = tex_counts().unsupported;
    make_srv(
        resource,
        srv_look(91, 4, 0x1688, [0, 1, 0, 0, 0, 0]),
        heap.handle(12),
    );
    assert_eq!(since(before).textures_pending, 0);
    assert_eq!(tex_counts().unsupported, unsupported + 1);
    assert_eq!(kind_at(12), Some(NullKind::SampledImage));
    assert_eq!(rev().by_slot[&12].image, None);
    // The buffer comes back to slot 10: the texture lets go of it.
    create_cbv(heap.handle(10), data, 256);
    shows(b, 10, (data, 256));
    assert_eq!(kind_at(10), Some(NullKind::Uniform));
    assert_eq!(rev().slots_of(&key), vec![11, 12, 13]);
    // The view cache's index names the slots still on the image, with their
    // kinds, and not slot 10 or the null at 12.
    assert_eq!(
        index_of(b, image),
        vec![(11, NullKind::StorageImage), (13, NullKind::SampledImage)]
    );
    // (`forget_image` is what the texture's retire does; its callers null.)
    for (s, k) in [(11, NullKind::StorageImage), (13, NullKind::SampledImage)] {
        let _ = b.heap.write_null(s, k);
    }
    flush_prelude(b);
    drop(heap);
    release(resource);
    vvl_clean();
}

// P3b, vk-lead 12-02 (D4): releasing the texture retires it in vk-mem's
// order: the slots naming it (the views and a copy of one, which the copy
// noted) are the ones `forget_image` returns for nulling before the image
// goes, so none of them keeps a descriptor of it, and the reverse map's
// entries for the key go with the next sweep. A copy over a slot that held
// a texture takes it away.
#[test]
fn gpu_vk_releasing_a_texture_nulls_its_slots_copies_included() {
    if !in_vk() {
        return;
    }
    let b = backend();
    let base = title() + 8 * MIB;
    let heap = make_heap(0, 256, true, Some(base));
    let data = (base + 0x20000) as u64;
    let resource = committed_texture(1, 4);
    let key = TexKey::Resource(resource as usize);
    make_srv(resource, srv_2d(), heap.handle(10));
    make_uav(resource, uav_2d(), heap.handle(11));
    let image = image_of(resource);
    flush_prelude(b);
    // The copy of the two slots, inside the heap: the destinations name
    // the image too (kinds, the map, the index).
    let before = counts();
    copy_simple(2, heap.handle(20), heap.handle(10), 0);
    let got = since(before);
    assert_eq!(
        (got.copied_slots, got.textures_pending, got.written),
        (2, 0, 0)
    );
    assert_eq!(kind_at(20), Some(NullKind::SampledImage));
    assert_eq!(kind_at(21), Some(NullKind::StorageImage));
    assert_eq!(rev().slots_of(&key), vec![10, 11, 20, 21]);
    // A buffer copied over slot 21: the texture lets go of it.
    create_cbv(heap.handle(30), data, 256);
    copy_simple(1, heap.handle(21), heap.handle(30), 0);
    shows(b, 21, (data, 256));
    assert_eq!(rev().slots_of(&key), vec![10, 11, 20]);
    // The release: the views of the image leave the view cache with it.
    let views = b.views.counts().0;
    let retired = crate::vk_tex::counters();
    let pruned = tex_counts().pruned;
    release(resource);
    // `vk-dead-drain` retires it.
    let start = std::time::Instant::now();
    while crate::vk_tex::counters().dead_depth != 0 && start.elapsed().as_secs() < 5 {
        std::thread::yield_now();
    }
    let after = crate::vk_tex::counters();
    assert_eq!(after.retired, retired.retired + 1, "{after:?}");
    assert_eq!(after.dead_depth, 0, "the release woke the drain");
    assert_eq!(
        b.views.counts().0,
        views - 2,
        "the image's two views were retired with it"
    );
    // `tex::retire` took every slot out of the index (and nulled them): it
    // has none left to give.
    assert_eq!(index_of(b, image), vec![]);
    // The reverse map forgot the key at the release (`forget_key`, step 3
    // of `Textures::release`, WP-20b), counted with the pruned: no sweep
    // is needed, and a texture made under the same key adopts nothing.
    assert!(rev().slots_of(&key).is_empty());
    assert_eq!(tex_counts().pruned, pruned + 3);
    drop(heap);
    vvl_clean();
}

// P3b, vk-lead 12-02 (WP-20b): `repoint` decodes the slots of a key again
// against another image: each moves in the view cache's index to the new
// image (so the old one's forget finds none), holds the new image's
// descriptor, and a slot that waited for a texture (a null) is filled. A
// key no slot names is left alone.
#[test]
fn gpu_vk_repoint_moves_the_slots_to_another_image() {
    if !in_vk() {
        return;
    }
    let b = backend();
    let base = title() + 9 * MIB;
    let heap = make_heap(0, 256, true, Some(base));
    let (a, c) = (committed_texture(1, 4), committed_texture(1, 4));
    let (key_a, key_c) = (TexKey::Resource(a as usize), TexKey::Resource(c as usize));
    make_srv(a, srv_2d(), heap.handle(20));
    make_uav(a, uav_2d(), heap.handle(21));
    make_srv(c, srv_2d(), heap.handle(30));
    let (image_a, image_c) = (image_of(a), image_of(c));
    assert_ne!(image_a, image_c);
    // A slot of `a` that waits for its texture: a null in the map.
    let waiting = Named::new(
        key_a,
        View::Shader(a as usize, Some(srv_2d())),
        false,
        0,
        None,
    );
    assert!(b.heap.write_null(22, NullKind::SampledImage).is_ok());
    rev().set(22, waiting);
    flush_prelude(b);

    let texture_c = crate::vk_tex::global()
        .lookup(&key_c)
        .expect("the texture of c");
    // A key no slot names: nothing happens.
    let (counted, mapped) = (tex_counts(), rev().by_slot.len());
    repoint(TexKey::Resource(0xdead_0000), &texture_c);
    assert_eq!((tex_counts(), rev().by_slot.len()), (counted, mapped));
    assert_eq!(rev().by_slot[&20].image, Some(image_a));
    // vk-fix-slot-audit: the views the re-point writes are made first
    // (the UAV of slot 21: c's own slot 30 made the SRV one), once; the
    // re-point then makes none. vk-w20a: the SRV one is as young, so the
    // re-point is to wait for both.
    let cur = texture_c.texture();
    let prepared = PREPARED_VIEWS.load(Relaxed);
    let young = prepare_views(key_a, cur.image, &cur.desc, cur.first_level, false);
    assert_eq!(young, 2, "the storage and the shader view of c's image");
    assert_eq!(
        PREPARED_VIEWS.load(Relaxed) - prepared,
        1,
        "the storage view of c's image is made now"
    );
    // Everything submitted before the views were made has run.
    let gate = w20a_gate_read(|| b.submit.handle().submitted());
    assert!(
        b.submit
            .handle()
            .wait_epoch(gate, 10_000_000_000)
            .expect("the wait")
    );
    w20a_reached(gate);
    assert_eq!(
        prepare_views(key_a, cur.image, &cur.desc, cur.first_level, false),
        0,
        "made already"
    );
    drop(cur);
    let views_before = b.views.counts().0;
    // The slots of `a` go to the image of `c`.
    repoint(key_a, &texture_c);
    assert_eq!(
        b.views.counts().0,
        views_before,
        "no view made by the re-point"
    );
    let counted_after = tex_counts();
    assert_eq!(counted_after.repoints, counted.repoints + 1);
    assert_eq!(counted_after.repointed_slots, counted.repointed_slots + 3);
    {
        let rev = rev();
        assert_eq!(rev.slots_of(&key_a), vec![20, 21, 22]);
        for s in [20, 21, 22] {
            let n = &rev.by_slot[&s];
            assert_eq!((n.image, n.texture_id), (Some(image_c), texture_c.id()));
        }
    }
    // The old image's index has none of them; the new one's has them and
    // its own slot.
    assert_eq!(index_of(b, image_a), vec![]);
    assert_eq!(
        index_of(b, image_c),
        vec![
            (20, NullKind::SampledImage),
            (21, NullKind::StorageImage),
            (22, NullKind::SampledImage),
            (30, NullKind::SampledImage)
        ]
    );
    for (s, k) in [
        (20, NullKind::SampledImage),
        (21, NullKind::StorageImage),
        (22, NullKind::SampledImage),
        (30, NullKind::SampledImage),
    ] {
        let _ = b.heap.write_null(s, k);
    }
    drop(texture_c);
    drop(heap);
    release(a);
    release(c);
    vvl_clean();
}

/// The image array's word of `slot` is a null.
fn image_null_at(b: &Backend, slot: u32) -> bool {
    let (_, nulls) = b.heap.image_array_words().expect("the image array");
    let w = b
        .heap
        .image_slot_shadow_word(slot)
        .expect("a slot of the heap");
    w == 0 || nulls.contains(&w)
}

// vk-fix-slot-audit (playtest-house-20261209: device lost reading an image
// destroyed 14-19 s before). A retire takes its image's slots out of the
// view index, then nulls them; a `CopyDescriptors` of one of them in
// between read the reverse map (which never forgets a retired image) and
// noted the copy under the image *after* the take: an index entry no
// retire takes again, on a slot holding the image's descriptor, which was
// then destroyed. Now the take leaves the image dying (a checked note is
// refused) and the copy gives the destination the image null, in the map
// too. The other order (the copy noted first, the retire's null landed
// before the copy's store) is caught by the check after the stores.
#[test]
fn gpu_vk_a_copy_racing_a_retire_never_keeps_the_dying_image() {
    if !in_vk() {
        return;
    }
    let b = backend();
    let base = title() + 10 * MIB;
    let heap = make_heap(0, 256, true, Some(base));
    let resource = committed_texture(1, 4);
    let key = TexKey::Resource(resource as usize);
    flush_prelude(b);
    for unfixed in [true, false] {
        UNFIXED[FIX_COPY].store(unfixed, Relaxed);
        make_srv(resource, srv_2d(), heap.handle(10));
        let image = image_of(resource);
        assert!(!image_null_at(b, 10));
        // A destination of its own: a copy of the record a slot has already
        // is skipped (`copy_same`).
        let to = if unfixed { 20 } else { 21 };
        // The image's retire (`tex::retire_image`), between its take and
        // its nulls.
        let (slots, tomb) = b.views.forget_image_held(
            image,
            b.submit.retire(),
            b.submit.handle().submitted(),
            &mut |_, _| {},
        );
        assert_eq!(slots, vec![(10, NullKind::SampledImage)]);
        // The title copies slot 10, still holding the descriptor, to `to`.
        copy_simple(1, heap.handle(to), heap.handle(10), 0);
        let (held, listed) = (!image_null_at(b, to), b.views.slot_image(to));
        if unfixed {
            // The bug: `to` holds the dying image, listed where no retire
            // looks again (the retire's take is done: `slots` above).
            assert!(held, "before the fix the copy keeps the descriptor");
            assert_eq!(listed, Some((image, NullKind::SampledImage)));
        } else {
            assert!(!held, "the copy of a dying image is the image null");
            assert_eq!(listed, None, "and not in the index");
            assert_eq!(rev().by_slot[&to].image, None, "nor in the map");
            assert_eq!(rev().by_slot[&to].key, key, "the key stays for a repoint");
        }
        // The retire's nulls, then the image is gone.
        for s in [10, to] {
            let _ = b.heap.write_null(s, NullKind::SampledImage);
            b.views.slot_cleared(s);
        }
        tomb.lift();
    }
    UNFIXED[FIX_COPY].store(false, Relaxed);
    // The other order: the copy noted 30 before the take, and its store
    // landed after the retire's null of 30.
    make_srv(resource, srv_2d(), heap.handle(10));
    let image = image_of(resource);
    let bytes = b.views.image_descriptors(image)[0];
    b.views.note_slot(image, 30, NullKind::SampledImage);
    let gen0 = b.views.take_gen();
    let (slots, tomb) = b.views.forget_image_held(
        image,
        b.submit.retire(),
        b.submit.handle().submitted(),
        &mut |_, _| {},
    );
    // (The sync may have decoded slot 20's copied record again since: it
    // names the texture, so 20 is the image's too.)
    let slots: Vec<u32> = slots.into_iter().map(|(s, _)| s).collect();
    assert!(slots.contains(&10) && slots.contains(&30), "{slots:?}");
    let _ = b.heap.write_null(30, NullKind::SampledImage);
    b.heap.write_image(30, &bytes).expect("the copy's store");
    let mut noted = vec![Some(image)];
    copy_retire_check(b, 30, gen0, &mut noted);
    assert_eq!(noted, vec![None]);
    assert!(
        image_null_at(b, 30),
        "the check nulls what the retire missed"
    );
    assert_eq!(b.views.slot_image(30), None);
    // An unchanged generation: nothing to check (a copy beside no retire).
    let mut kept = vec![Some(image)];
    copy_retire_check(b, 30, b.views.take_gen(), &mut kept);
    assert_eq!(kept, vec![Some(image)]);
    let _ = b.heap.write_null(10, NullKind::SampledImage);
    tomb.lift();
    drop(heap);
    release(resource);
    vvl_clean();
}

// vk-fix-slot-audit: `Rev::set` drops the slots of a key's other texture
// from the reverse map only; such a slot stayed in the view index. When
// the title then wrote a buffer view over it, `leave_image` (keyed on the
// map's entry) left the index alone, and the image's retire later nulled
// the slot's binding 0, the buffer's descriptor (and let its pin go
// unaccounted). Now the index lets go of any image-kind slot written with
// a non-image, under the slot's shard lock.
#[test]
fn gpu_vk_a_slot_the_map_dropped_leaves_the_index_when_overwritten() {
    if !in_vk() {
        return;
    }
    let b = backend();
    let base = title() + 11 * MIB;
    let heap = make_heap(0, 256, true, Some(base));
    let data = (base + 0x20000) as u64;
    let resource = committed_texture(1, 4);
    let key = TexKey::Resource(resource as usize);
    flush_prelude(b);
    for unfixed in [true, false] {
        UNFIXED[FIX_LEAVE].store(unfixed, Relaxed);
        make_srv(resource, srv_2d(), heap.handle(10));
        let image = image_of(resource);
        let id = crate::vk_tex::global()
            .lookup(&key)
            .expect("the texture")
            .id();
        assert_eq!(
            b.views.slot_image(10),
            Some((image, NullKind::SampledImage))
        );
        // Another texture of the key names slot 11 (same shard): the map
        // drops slot 10, the index keeps it.
        rev().set(
            11,
            Named::new(
                key,
                View::Shader(resource as usize, Some(srv_2d())),
                false,
                id + 1_000_000,
                None,
            ),
        );
        assert!(!rev().by_slot.contains_key(&10));
        assert_eq!(
            b.views.slot_image(10),
            Some((image, NullKind::SampledImage))
        );
        // The title writes a buffer view over slot 10.
        create_cbv(heap.handle(10), data, 256);
        assert_eq!(kind_at(10), Some(NullKind::Uniform));
        assert!(image_null_at(b, 10));
        let taken = index_of(b, image);
        if unfixed {
            // The bug: the image's retire would null the buffer's slot.
            assert_eq!(taken, vec![(10, NullKind::SampledImage)]);
        } else {
            assert_eq!(taken, vec![], "the buffer's slot is no image's");
        }
    }
    UNFIXED[FIX_LEAVE].store(false, Relaxed);
    drop(heap);
    release(resource);
    vvl_clean();
}

// Pending slots (a texture key with no texture yet: a null in the heap, in no
// view index) are given to buffers by one thread while the key goes on
// another, by each way a key goes. No buffer's descriptor is replaced by a
// null of the release. (With the entries dropped before the nulls were
// written, some were within these rounds.)
#[test]
fn gpu_vk_a_buffer_over_a_pending_slot_survives_the_keys_release() {
    if !in_vk() {
        return;
    }
    let b = backend();
    // Two pages of slots, of two shards.
    const FIRST: u32 = 6016;
    const SLOTS: u32 = 256;
    const SPARE_BUFFER: u32 = 5001;
    let desc = BufferDesc::Storage {
        address: b.strides.address,
        len: 256,
        writable: false,
    };
    let put = |slot: u32| {
        b.heap
            .write_buffer(&b.dev, slot, &desc, None)
            .expect("a descriptor")
    };
    put(SPARE_BUFFER);
    let want = b.heap.slot_bytes(SPARE_BUFFER);
    // The texture `forget_key_to` is given is not `new`'s: the slots are nulled.
    let resource = committed_texture(1, 4);
    let heap = make_heap(0, 256, true, Some(title() + 13 * MIB));
    make_srv(resource, srv_2d(), heap.handle(1));
    let other = crate::vk_tex::global()
        .lookup(&TexKey::Resource(resource as usize))
        .expect("the texture was made for its view");
    flush_prelude(b);
    for round in 0..600usize {
        let key = TexKey::Resource(0x7000_0000 + round * 0x100);
        for slot in FIRST..FIRST + SLOTS {
            let view = View::Shader(1, Some(srv_2d()));
            rev_slot(slot).set(slot, Named::new(key, view, false, 0, None));
            b.heap
                .write_null(slot, NullKind::SampledImage)
                .expect("a null");
        }
        let start = std::sync::Barrier::new(2);
        std::thread::scope(|s| {
            s.spawn(|| {
                start.wait();
                // As the sync's pre-pass, a few slots at a time, and as a
                // title thread's own write.
                for at in (FIRST..FIRST + SLOTS).step_by(8) {
                    let slots: Vec<u32> = (at..at + 8).collect();
                    if at % 16 == 0 {
                        leave_images(b, &slots);
                    } else {
                        for &slot in &slots {
                            leave_image(b, slot, Some(NullKind::SampledImage));
                        }
                    }
                    for slot in slots {
                        put(slot);
                    }
                }
            });
            start.wait();
            if round % 2 == 0 {
                forget_key(key);
            } else {
                forget_key_to(key, TexKey::Resource(0x7fff_ff00), &other);
            }
        });
        for slot in FIRST..FIRST + SLOTS {
            assert_eq!(
                b.heap.slot_bytes(slot),
                want,
                "round {round}, slot {slot}: the buffer's descriptor stays"
            );
            assert!(!rev_maybe_present(slot));
        }
    }
    drop(other);
    drop(heap);
    release(resource);
    vvl_clean();
}
