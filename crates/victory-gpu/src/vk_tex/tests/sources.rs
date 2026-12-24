//! Textures by where their source bytes are, and the counters.

use super::*;

// ---- WP-M20a: textures by where their source bytes are ----

/// A class A reservation of 16 MiB at `at` (what xmem tells the glue).
fn reserve_class_a(card: &FakeCard, at: u64) {
    card.glue
        .on_reserved(at as usize, (16 * MIB) as usize, 0x2004, 0x3000);
    card.glue.on_committed(at as usize, (16 * MIB) as usize);
}

/// Every class is counted at create (count and the bytes the source covers),
/// including a texture with no source and one over memory nothing records.
#[test]
fn m20a_textures_are_counted_by_where_their_source_is() {
    use crate::vk_heap::{Purpose, SourceClass as S};
    let (t, card) = setup();
    reserve_class_a(&card, addr(1));
    let pool = crate::vk_arenas::PLACEHOLDER_FLOOR + 0x4000_0000;
    card.glue
        .on_reserved(pool as usize, (16 * MIB) as usize, 0x404, 0x2040_2000);
    let buffer = card
        .heap
        .alloc(MIB, 0x1_0000, Purpose::Buffer)
        .expect("room");
    let other = card
        .heap
        .alloc(MIB, 0x1_0000, Purpose::Other)
        .expect("room");
    let desc = plain(64, 64, RGBA8, 1);
    let size = source_layout(&desc)
        .expect("a layout")
        .subresources
        .iter()
        .map(|&(o, l)| o + l)
        .max()
        .unwrap();
    let ask = |n: u64, d: &Desc, at: u64| t.get_or_create(key(n), d, at).expect("made");
    let target = Desc {
        flags: RENDER_TARGET,
        ..plain(64, 64, RGBA8, 1)
    };
    // A class A reservation at a fixed address: the kernel does not watch it.
    reserve_class_a(&card, addr(2));
    card.space
        .unwatched
        .lock()
        .unwrap()
        .push((addr(2), 16 * MIB));
    let kept = [
        ask(1, &desc, addr(1) + 0x1_0000),
        ask(2, &desc, addr(1) + 0x2_0000),
        ask(3, &desc, other.at),
        ask(4, &desc, buffer.at),
        ask(5, &desc, pool),
        ask(6, &desc, 0x2010fd50000), // the Rust heap: nothing records it
        ask(7, &target, addr(1) + 0x4_0000),
        ask(8, &desc, addr(2) + 0x1_0000),
    ];
    let c = t.counters();
    let by = |s: S| (c.class_created[s.index()], c.class_bytes[s.index()]);
    assert_eq!(by(S::TitleWatched), (2, 2 * size));
    assert_eq!(by(S::TitleUnwatched), (1, size));
    assert_eq!(by(S::HeapOther), (1, size));
    assert_eq!(by(S::HeapBuffer), (1, size));
    assert_eq!(by(S::ClassB), (1, size));
    assert_eq!(by(S::ClassC), (0, 0));
    assert_eq!(by(S::Unhomed), (1, size));
    // No source: the bytes are the footprint the title asked for.
    let foot = victory_decode::texture::footprint(&target)
        .expect("a layout")
        .size;
    assert_eq!(by(S::NoSource), (1, foot));
    assert_eq!(c.class_created.iter().sum::<u64>(), c.created);
    let classes: Vec<S> = kept.iter().map(|k| k.source_class()).collect();
    assert_eq!(
        classes,
        [
            S::TitleWatched,
            S::TitleWatched,
            S::HeapOther,
            S::HeapBuffer,
            S::ClassB,
            S::Unhomed,
            S::NoSource,
            S::TitleUnwatched
        ]
    );
}

/// Uploads are counted per class, the first of each subresource apart from the
/// ones after it: the class that is never marked shows no second upload.
#[test]
fn m20a_reuploads_are_counted_per_class() {
    use crate::vk_heap::SourceClass as S;
    let (t, card) = setup();
    reserve_class_a(&card, addr(1));
    let a = t
        .get_or_create(key(1), &plain(256, 256, RGBA8, 2), addr(1) + 0x1_0000)
        .expect("class A");
    let u = t
        .get_or_create(key(2), &plain(256, 256, RGBA8, 2), addr(2))
        .expect("unhomed");
    let both = |t0: &VkTexture, i: usize| (t0.texture_id(), sub_range(t0, i));
    let k = |c: &Counters, s: S| (c.class_uploads[s.index()], c.class_reuploads[s.index()]);
    t.on_release_with(&rec(), &[both(&a, 0), both(&u, 0)], &mut Vec::new());
    let c = t.counters();
    assert_eq!(k(&c, S::TitleWatched), (1, 0), "mip 0, first time");
    assert_eq!(k(&c, S::Unhomed), (1, 0));
    // The same subresource again, and a new one.
    t.on_release_with(&rec(), &[both(&a, 0), both(&a, 1)], &mut Vec::new());
    let c = t.counters();
    assert_eq!(k(&c, S::TitleWatched), (2, 1));
    assert_eq!(k(&c, S::Unhomed), (1, 0), "never marked again");
    // A subresource the card did not do is not counted; its retry is the first.
    *card.not_done.lock().unwrap() = vec![1];
    t.on_release_with(&rec(), &[both(&u, 1)], &mut Vec::new());
    assert_eq!(k(&t.counters(), S::Unhomed), (1, 0));
    card.not_done.lock().unwrap().clear();
    t.on_release_with(&rec(), &[both(&u, 0)], &mut Vec::new());
    let c = t.counters();
    assert_eq!(
        k(&c, S::Unhomed),
        (2, 1),
        "the pending mip 1 is done now, mip 0 again"
    );
}

/// `VICTORY_VK_PLANE_LOG_FROM_FRAME` (default 65): nothing is logged before
/// the frame, and the cap of 16 per class counts from it (run 1121 filled
/// every cap before the intro movie began).
#[test]
fn m20a_the_per_class_log_starts_at_the_asked_frame_and_its_cap_counts_from_there() {
    use crate::vk_heap::SourceClass as S;
    let (t, card) = setup();
    reserve_class_a(&card, addr(1));
    t.set_log_from_frame(10);
    let make_a = |n: u64| {
        t.get_or_create(key(n), &plain(64, 64, RGBA8, 1), addr(1) + n * 0x1_0000)
            .expect("class A")
    };
    // Frame 9: the movie has not begun; a class that would have filled its
    // cap is silent.
    card.frame.store(9, Relaxed);
    let early: Vec<_> = (1..=40).map(make_a).collect();
    assert_eq!(t.counters().class_logged, [0; S::COUNT]);
    // Frame 10: the first 16 count from here, and no more.
    card.frame.store(10, Relaxed);
    let late: Vec<_> = (41..=60).map(make_a).collect();
    let c = t.counters();
    assert_eq!(c.class_logged[S::TitleWatched.index()], 16);
    assert_eq!(c.class_created[S::TitleWatched.index()], 60);
    // Another class has its own cap: three unhomed textures, three lines.
    for n in 0..3 {
        t.get_or_create(
            key(100 + n),
            &plain(64, 64, RGBA8, 1),
            addr(5) + n * 0x1_0000,
        )
        .expect("unhomed");
    }
    let c = t.counters();
    assert_eq!(c.class_logged[S::Unhomed.index()], 3);
    assert_eq!(c.class_logged[S::TitleWatched.index()], 16);
    drop((early, late));
}

#[test]
fn m20a_the_log_frame_defaults_to_65() {
    if std::env::var_os("VICTORY_VK_PLANE_LOG_FROM_FRAME").is_none() {
        assert_eq!(log_from_frame_from_env(), 65);
    }
}

/// A class A texture's source range is held while it lives; Release (and a
/// drop without one, at the drain) takes it away.
#[test]
fn m20a_the_source_range_goes_at_release_and_at_a_drop_without_one() {
    use crate::vk_heap::SourceClass as S;
    let (t, card) = setup();
    reserve_class_a(&card, addr(1));
    let held = || card.heap.class_harvest(S::TitleWatched).1;
    let a = t
        .get_or_create(key(1), &plain(64, 64, RGBA8, 1), addr(1))
        .unwrap();
    let b = t
        .get_or_create(key(2), &plain(64, 64, RGBA8, 1), addr(1) + 0x10_0000)
        .unwrap();
    assert_eq!(held(), 2);
    drop(a);
    assert!(t.release(&key(1), || {}, || {}, || {}));
    assert_eq!(held(), 1, "Release took the range");
    // Dropped without a Release (the frontend's table lost it): the drain.
    t.clear_slots_for_test();
    drop(b);
    t.drain_dead();
    assert_eq!(held(), 0);
}

/// A texture made through the table has its source range in the harvest from
/// the create (no hand-made range): exactly the extent its subresources
/// cover, and a CPU write inside it is found while one outside is not read.
/// (The engine's marking is the heap tests' with the real engine.)
#[test]
fn m20a_a_class_a_texture_made_through_the_table_is_harvested_over_its_source_extent() {
    let (t, card) = setup();
    reserve_class_a(&card, addr(1));
    let at = addr(1) + 0x1_0000;
    let desc = plain(128, 128, RGBA8, 1);
    let extent = source_layout(&desc)
        .expect("a layout")
        .subresources
        .iter()
        .map(|&(o, l)| o + l)
        .max()
        .unwrap();
    let _a = t.get_or_create(key(1), &desc, at).unwrap();
    card.space
        .dirty
        .lock()
        .unwrap()
        .extend([(at + 0x2000, 0x1000), (at + extent + 0x1_0000, 0x1000)]);
    assert_eq!(card.heap.harvest_writes(), 1, "the page inside only");
    assert_eq!(
        card.space.asked.lock().unwrap().clone(),
        vec![(at, extent.next_multiple_of(0x1000))]
    );
}

// ---- counters ----

#[test]
fn counters_count_creates_retires_reasons_hook_heaps_uploads_and_the_dead_queue() {
    let (t, card) = setup();
    assert_eq!(t.counters(), Counters::default());

    // Four textures, one per outcome that matters, plus the two refusals.
    let sampled = make(&t, 1);
    let ask = |n: u64, d: &Desc| t.get_or_create(key(n), d, addr(n));
    let depth = ask(
        2,
        &Desc {
            flags: DEPTH,
            ..plain(256, 256, 40, 1)
        },
    )
    .unwrap();
    let planes = ask(
        3,
        &Desc {
            layout: 0x105,
            ..plain(128, 128, 45, 1)
        },
    )
    .unwrap();
    let slabs = ask(4, &volume(64, 64, 1, 9)).unwrap();
    assert_eq!(
        ask(5, &buffer(64)).err(),
        Some(CreateError::NoTexture(NoSource::Buffer))
    );
    assert_eq!(
        ask(6, &plain(16, 16, 66, 0)).err(),
        Some(CreateError::NoTexture(NoSource::NoLayout))
    );
    let c = t.counters();
    assert_eq!((c.created, c.live, c.retired, c.dead_depth), (4, 4, 0, 0));
    // NotAddressable, Planes, Slabs (3-D multi-slab volumes now have a source layout), NoLayout, Buffer.
    assert_eq!(c.no_source, [1, 1, 0, 1, 1]);
    assert_eq!(c.create_failed, 0);
    invariant(&c);

    // The dead queue: a list holds the depth texture across its release.
    let list = depth.clone();
    drop((sampled, depth, planes, slabs));
    t.release(&key(1), || {}, || {}, || {}); // the frontend's Arc was the last
    t.release(&key(2), || {}, || {}, || {}); // `list` still holds it
    let c = t.counters();
    assert_eq!((c.live, c.retired, c.dead_depth), (3, 1, 0));
    invariant(&c);
    drop(list);
    let c = t.counters();
    assert_eq!((c.live, c.retired, c.dead_depth), (2, 1, 1));
    invariant(&c);
    assert_eq!(t.drain_dead(), 1);
    let c = t.counters();
    assert_eq!((c.live, c.retired, c.dead_depth), (2, 2, 0));
    invariant(&c);

    // The hook: one id nothing has, one upload.
    let known = t.lookup(&key(3)).unwrap();
    let dirty = [
        (TextureId(5000), Range::new(addr(3), 16)),
        (known.texture_id(), Range::new(addr(3), 16)),
    ];
    t.on_release_with(&rec(), &dirty, &mut Vec::new());
    let c = t.counters();
    assert_eq!(
        (c.hook_skips, c.hook_uploads, c.hook_not_done, c.hook_errors),
        (1, 0, 0, 0)
    );
    // (`known` has no source, so no subresource is dirty: no upload call.)
    assert!(!card.log().iter().any(|op| matches!(op, Op::Upload { .. })));

    // D2: create_heap and allocate_upload, calls and bytes.
    t.note_heap(32 * MIB);
    t.note_heap(MIB);
    for _ in 0..3 {
        t.note_allocate_upload(0x280);
    }
    let c = t.counters();
    assert_eq!((c.heap_calls, c.heap_bytes), (2, 33 * MIB));
    assert_eq!((c.upload_calls, c.upload_bytes), (3, 3 * 0x280));
    // All-time counters never go down: releasing the rest.
    t.release(&key(3), || {}, || {}, || {});
    t.release(&key(4), || {}, || {}, || {});
    drop(known);
    t.drain_dead();
    let c = t.counters();
    assert_eq!((c.created, c.live, c.retired, c.dead_depth), (4, 0, 4, 0));
    assert_eq!(c.no_source, [1, 1, 0, 1, 1]);
    invariant(&c);
}
