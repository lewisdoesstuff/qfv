//! Ids, creation, release and the drain.

use super::*;

// ---- ids ----

#[test]
fn ids_are_never_reused() {
    let (t, _card) = setup();
    let mut seen = HashSet::new();
    let mut last = 0;
    for round in 0..3 {
        let made: Vec<_> = (0..4).map(|i| make(&t, round * 10 + i)).collect();
        for m in &made {
            assert!(seen.insert(m.id()), "id {} given twice", m.id());
            assert!(m.id() > last, "ids only go up");
            last = m.id();
            assert_eq!(u64::from(m.texture_id().0), m.id());
        }
        // Release them all: their ids are never given out again.
        for i in 0..4 {
            assert!(t.release(&key(round * 10 + i), || {}, || {}, || {}));
        }
        drop(made);
        t.drain_dead();
    }
    // From many threads at once.
    let threads: Vec<_> = (0..8u64)
        .map(|n| {
            let t = t.clone();
            std::thread::spawn(move || {
                (0..25)
                    .map(|i| make(&t, 1000 + n * 100 + i).id())
                    .collect::<Vec<_>>()
            })
        })
        .collect();
    for h in threads {
        for id in h.join().unwrap() {
            assert!(seen.insert(id), "id {id} given twice across threads");
        }
    }
}

#[test]
fn ids_past_u32_are_refused_never_wrapped() {
    // `TextureId` is 32 bits: the id after u32::MAX is refused, and keeps
    // being refused (no wrap to an id a plan might still carry).
    let (t, card) = setup();
    t.next_id.store(u64::from(u32::MAX) - 1, Relaxed);
    let last = make(&t, 1);
    assert_eq!(last.id(), u64::from(u32::MAX));
    for n in 2..4 {
        let r = t.get_or_create(key(n), &plain(64, 64, RGBA8, 1), addr(n));
        assert_eq!(r.err(), Some(CreateError::IdsExhausted));
    }
    assert_eq!(card.creates.load(Relaxed), 1, "the card was not asked");
}

// ---- the drop (D4: the leaf push) ----

#[test]
fn a_drop_under_held_foreign_locks_pushes_and_takes_nothing_else() {
    let (t, card) = setup();
    let a = make(&t, 1);
    let list = a.clone();
    drop(a);
    // Release: the frontend's Arc goes, the list's stays, so no retire yet.
    card.set_epoch(5);
    assert!(t.release(&key(1), || {}, || {}, || {}));
    assert!(!card.log().iter().any(|op| matches!(op, Op::Retire { .. })));
    // The last Arc drops where a `Retire` closure drops it: under the
    // submitter's lock, with the backend's other locks held by this thread
    // (and the table's, which only a title thread's map operation holds).
    let _st = card.st.lock().unwrap();
    let _images = card.images.lock().unwrap();
    let _views = card.views.lock().unwrap();
    let _addr = card.addr.write().unwrap();
    let _arena = card.arena_state.lock().unwrap();
    let _table = t.table.lock().unwrap();
    within("the drop of the last Arc", move || drop(list));
    assert!(
        !card.log().iter().any(|op| matches!(op, Op::Retire { .. })),
        "the drop never calls tex::retire"
    );
    drop((_table, _arena, _addr, _views, _images, _st));
    assert_eq!(t.counters().dead_depth, 1, "pushed");
    assert_eq!(t.drain_dead(), 1);
    assert_eq!(card.violations.load(Relaxed), 0);
}

// ---- the drain ----

#[test]
fn the_drain_retires_at_the_last_stored_at_release() {
    let (t, card) = setup();
    let a = make(&t, 1);
    let id = a.texture_id();
    let list = a.clone();
    drop(a);
    card.set_epoch(5);
    t.release(&key(1), || {}, || {}, || {});
    // Work submitted after the release moves the submitted epoch on; the
    // retire is still at the epoch of the release.
    card.set_epoch(9);
    assert_eq!(t.drain_dead(), 0, "a list still names it");
    assert_eq!(list.last(), Some(e(5)));
    drop(list);
    assert_eq!(t.drain_dead(), 1);
    assert_eq!(t.drain_dead(), 0, "drained once");
    let log = card.log();
    assert_eq!(
        log.iter()
            .filter_map(|op| match op {
                Op::Retire { id: i, last } if *i == id => Some(*last),
                _ => None,
            })
            .collect::<Vec<_>>(),
        vec![e(5)]
    );
    // The drain called the card with nothing of ours held.
    assert_eq!(card.violations.load(Relaxed), 0);
    let c = t.counters();
    assert_eq!((c.retired, c.retired_unreleased, c.dead_depth), (1, 0, 0));
}

#[test]
fn a_texture_dropped_without_a_release_retires_at_submitted_read_at_the_drain() {
    let (t, card) = setup();
    let a = make(&t, 1);
    // A texture whose frontend entry is gone without a Release (a creation
    // that lost a race, a teardown): no stored `last`.
    t.clear_slots_for_test();
    card.set_epoch(7);
    drop(a);
    assert_eq!(t.counters().dead_depth, 1);
    assert_eq!(t.drain_dead(), 1);
    assert_eq!(
        card.log().last(),
        Some(&Op::Retire {
            id: TextureId(1),
            last: e(7)
        })
    );
    assert!(card.log().contains(&Op::Submitted));
    assert_eq!(t.counters().retired_unreleased, 1);
}

// ---- release (R09) ----

#[test]
fn release_runs_in_the_order_of_d4() {
    let (t, card) = setup();
    let a = make(&t, 1);
    let id = a.texture_id();
    drop(a);
    card.set_epoch(5);
    *card.expect_gone.lock().unwrap() = Some((key(1), id));
    let (c0, c1, c2) = (card.clone(), card.clone(), card.clone());
    let had = t.release(
        &key(1),
        move || c0.push(Op::RemoveLookups),
        move || c1.push(Op::ForgetDescriptors),
        move || c2.push(Op::FreeTitleMemory),
    );
    assert!(had);
    assert_eq!(
        card.log(),
        vec![
            Op::Create(id),
            // 1: the frontend's own lookups (PLACED_TEXTURES, TARGETS_AT,
            // the table of textures), and ours (the key table and the
            // hook's id lookup, checked inside `submitted`); then 2:
            Op::RemoveLookups,
            Op::Submitted,
            // 3:
            Op::ForgetDescriptors,
            // 4 (the frontend's Arc was the last) and the drain:
            Op::Retire { id, last: e(5) },
            // 5:
            Op::FreeTitleMemory,
        ]
    );
    // `submitted` took `st` with the table free and the texture already out
    // of the key table and the hook's lookup.
    assert_eq!(card.violations.load(Relaxed), 0);
    assert!(t.lookup(&key(1)).is_none());
    assert!(t.by_id(id).is_none());
}

#[test]
fn the_title_memory_is_freed_after_the_retire_is_queued() {
    let (t, card) = setup();
    // The frontend's Arc is the last holder: the retire is queued before the
    // title memory goes.
    make(&t, 1);
    let c = card.clone();
    t.release(
        &key(1),
        || {},
        || {},
        move || {
            let retired = c.log().iter().any(|op| matches!(op, Op::Retire { .. }));
            assert!(
                retired,
                "free_title_memory ran before tex::retire was queued"
            );
            c.push(Op::FreeTitleMemory);
        },
    );
    assert!(card.log().contains(&Op::FreeTitleMemory));

    // A list still names it: the retire waits for the list (its `last` is
    // already stored), the title memory does not wait for it. It is safe:
    // the texture is out of the hook's lookup and the release's
    // `submitted()` ordered every hook upload before it.
    let list = make(&t, 2);
    let c = card.clone();
    t.release(&key(2), || {}, || {}, move || c.push(Op::FreeTitleMemory));
    let log = card.log();
    assert!(
        !log.iter()
            .any(|op| matches!(op, Op::Retire { id, .. } if *id == list.texture_id())),
        "no retire while a list holds the Arc"
    );
    assert_eq!(log.last(), Some(&Op::FreeTitleMemory));
    drop(list);
    assert_eq!(t.drain_dead(), 1);
    assert!(matches!(card.log().last(), Some(Op::Retire { .. })));
    assert_eq!(card.violations.load(Relaxed), 0);
}

#[test]
fn release_of_a_resource_no_draw_used_still_runs_the_frontends_steps() {
    let (t, card) = setup();
    let (c0, c1, c2) = (card.clone(), card.clone(), card.clone());
    let had = t.release(
        &key(77),
        move || c0.push(Op::RemoveLookups),
        move || c1.push(Op::ForgetDescriptors),
        move || c2.push(Op::FreeTitleMemory),
    );
    assert!(!had);
    assert_eq!(
        card.log(),
        vec![
            Op::RemoveLookups,
            Op::ForgetDescriptors,
            Op::FreeTitleMemory
        ]
    );
}

// ---- lazy creation ----

#[test]
fn lazy_create_happens_once_under_races() {
    let (t, card) = setup();
    *card.create_delay.lock().unwrap() = Duration::from_millis(30);
    let barrier = Arc::new(Barrier::new(16));
    let threads: Vec<_> = (0..16)
        .map(|_| {
            let (t, b) = (t.clone(), barrier.clone());
            std::thread::spawn(move || {
                b.wait();
                make(&t, 5)
            })
        })
        .collect();
    let got: Vec<_> = threads.into_iter().map(|h| h.join().unwrap()).collect();
    assert!(
        got.iter().all(|g| Arc::ptr_eq(g, &got[0])),
        "every thread got the one texture"
    );
    assert_eq!(card.creates.load(Relaxed), 1, "tex::create ran once");
    assert_eq!(t.counters().created, 1);
    assert!(Arc::ptr_eq(&t.lookup(&key(5)).unwrap(), &got[0]));
    assert!(Arc::ptr_eq(&t.by_id(got[0].texture_id()).unwrap(), &got[0]));
    // (No `violations` check here: the probe cannot tell which thread holds
    // the table, and the 15 waiters take it too. That `create` runs with it
    // free is pinned by the single-thread tests.)
}

/// WP-M18b: a texture whose source lies in the title heap's `Buffer` region
/// (`create_heap` memory, a buffer block) gets no write watch, so its CPU
/// writes read stale: counted, with the bytes it covers. One over the watched
/// `Other` region, or at any other address, is not.
#[test]
fn a_texture_over_unwatched_title_heap_memory_is_counted() {
    use crate::vk_heap::{self, Purpose};
    let (t, _card) = setup();
    let desc = plain(64, 64, RGBA8, 1);
    let size = victory_decode::texture::footprint(&desc)
        .expect("a layout")
        .size;
    let buffer = vk_heap::alloc(0x10_0000, 0x1_0000, Purpose::Buffer).expect("heap memory");
    let other = vk_heap::alloc(0x10_0000, 0x1_0000, Purpose::Other).expect("heap memory");
    let before = vk_heap::unwatched_textures();
    // Over Buffer-region memory: counted.
    t.get_or_create(key(1), &desc, buffer.at).expect("made");
    assert_eq!(
        vk_heap::unwatched_textures(),
        (before.0 + 1, before.1 + size)
    );
    // Over the watched region, a class A address elsewhere: not.
    t.get_or_create(key(2), &desc, other.at).expect("made");
    t.get_or_create(key(3), &desc, addr(3)).expect("made");
    assert_eq!(
        vk_heap::unwatched_textures(),
        (before.0 + 1, before.1 + size)
    );
    // A second texture over the same block counts too (each is a texture).
    t.get_or_create(key(4), &plain(32, 32, RGBA8, 1), buffer.at + 0x8_0000)
        .expect("made");
    assert_eq!(vk_heap::unwatched_textures().0, before.0 + 2);
}

#[test]
fn a_failed_creation_is_counted_not_cached_and_can_be_asked_again() {
    let (t, card) = setup();
    card.fail_create.store(true, Relaxed);
    let r = t.get_or_create(key(1), &plain(64, 64, RGBA8, 1), addr(1));
    assert!(matches!(r, Err(CreateError::Card(_))));
    assert!(t.lookup(&key(1)).is_none());
    let c = t.counters();
    assert_eq!((c.created, c.create_failed, c.live), (0, 1, 0));
    card.fail_create.store(false, Relaxed);
    assert!(
        t.get_or_create(key(1), &plain(64, 64, RGBA8, 1), addr(1))
            .is_ok()
    );
    assert_eq!(t.counters().created, 1);
}

#[test]
fn a_buffer_makes_no_texture_and_is_counted() {
    let (t, card) = setup();
    let r = t.get_or_create(key(1), &buffer(4096), addr(1));
    assert_eq!(r.err(), Some(CreateError::NoTexture(NoSource::Buffer)));
    assert_eq!(card.creates.load(Relaxed), 0);
    assert_eq!(t.counters().no_source[NoSource::Buffer.index()], 1);
}

// ---- R04: the placed key ----

#[test]
fn the_r04_key_normalises_the_filler_words() {
    let words: [u32; 14] = [3, 0xdead, 0, 256, 256, 1, 1, 28, 1, 0, 0, 0, 0, 0xbeef];
    let mut other = words;
    other[1] = 0x1111;
    other[13] = 0x2222;
    // Words 1 and 13 are zeroed: two views of one texture that differ only
    // there are one key (and one texture).
    let k = placed_key(A, &words, false);
    assert_eq!(k, placed_key(A, &other, false));
    let mut blank = words;
    blank[1] = 0;
    blank[13] = 0;
    assert_eq!(
        k,
        TexKey::Placed {
            address: A,
            desc: blank
        }
    );
    // Any other word, or the address, is part of the key.
    for i in (0..14).filter(|&i| i != 1 && i != 13) {
        let mut d = words;
        d[i] ^= 1;
        assert_ne!(placed_key(A, &d, false), k, "word {i}");
    }
    assert_ne!(placed_key(A + 0x10000, &words, false), k);
    // `VICTORY_PLACED_FILLER=1` keeps them.
    assert_ne!(placed_key(A, &words, true), placed_key(A, &other, true));
    assert_ne!(placed_key(A, &words, true), k);
    // One texture for both spellings.
    let (t, card) = setup();
    let d = plain(256, 256, RGBA8, 1);
    let a = t
        .get_or_create(placed_key(A, &words, false), &d, A)
        .unwrap();
    let b = t
        .get_or_create(placed_key(A, &other, false), &d, A)
        .unwrap();
    assert!(Arc::ptr_eq(&a, &b));
    assert_eq!(card.creates.load(Relaxed), 1);
}

#[test]
fn the_global_counters_start_at_zero() {
    // The process-global instance (nothing in the CPU set feeds it).
    assert_eq!(super::super::counters(), Counters::default());
}

// ---- phase 2: vk-mem's decisions ----

#[test]
fn release_stops_the_watch_in_step_one_before_submitted() {
    // The title memory can be freed and reused long before the deferred
    // retire: the engine's watch and the policy's entry go at Release.
    let (t, card) = setup();
    let a = make(&t, 1);
    let id = a.texture_id();
    let list = a.clone();
    drop(a);
    let c = card.clone();
    t.release(&key(1), move || c.push(Op::RemoveLookups), || {}, || {});
    // Once, with the log at [Create, RemoveLookups]: before `Submitted`.
    assert_eq!(*card.watch_forgets.lock().unwrap(), vec![(id, 2)]);
    assert_eq!(card.log()[2], Op::Submitted);
    // The list still names it, so the retire is later; no second forget.
    drop(list);
    assert_eq!(t.drain_dead(), 1);
    assert_eq!(card.watch_forgets.lock().unwrap().len(), 1);
    assert_eq!(card.violations.load(Relaxed), 0);
    // A resource no draw used has nothing to forget.
    t.release(&key(9), || {}, || {}, || {});
    assert_eq!(card.watch_forgets.lock().unwrap().len(), 1);
}

#[test]
fn the_engines_and_the_policys_forgets_are_idempotent() {
    // `tex::retire` forgets again what Release already forgot.
    let engine = victory_mem::Engine::new(Range::new(1 << 34, 1 << 30));
    let policy = victory_mem::ResidencyPolicy::new();
    let (dead, live) = (TextureId(3), TextureId(4));
    let span = Range::new(A, 0x10000);
    engine.textures.watch(dead, span);
    policy.track(dead, &[0x10000, 0x4000], 2);
    // As `tex::create`: every level reported present.
    policy.set_present(dead, 0, true);
    policy.set_present(dead, 1, true);
    assert_eq!(engine.textures.len(), 1);
    assert_eq!(policy.wanted(dead), Some(0));
    for _ in 0..3 {
        engine.textures.forget(dead);
        policy.forget(dead);
    }
    assert!(engine.textures.is_empty());
    assert_eq!(policy.wanted(dead), None);
    // The range is reused by a new texture; a late forget of the dead id
    // leaves the new one's watch alone.
    engine.textures.watch(live, span);
    policy.track(live, &[0x10000], 1);
    policy.set_present(live, 0, true);
    engine.textures.forget(dead);
    policy.forget(dead);
    assert_eq!(engine.textures.over(span), vec![(live, span)]);
    assert_eq!(policy.wanted(live), Some(0));
    // Never watched: a no-op.
    engine.textures.forget(TextureId(99));
    policy.forget(TextureId(99));
    assert_eq!(engine.textures.len(), 1);
}
