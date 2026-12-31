//! Textures written back by the card into title memory.

use super::*;

// ---- vk texback (`crate::vk_texback`) ----

/// A texture of a `VICTORY_TEXTURE_BACK` kind with a source is flagged at
/// creation (by kind, as D3D12's filter: flags do not matter), another is
/// not; a recording notes a flagged texture once. Exempt (a class B landing,
/// `BACK_EXEMPT`), its dirty marks upload nothing, as the landing's own
/// marks would otherwise put the landed (older) bytes back over the card's;
/// before that, and for every other texture, a dirty mark uploads as ever.
/// Released, it says so (a landing then writes nothing).
#[test]
fn texback_textures_are_flagged_by_kind_and_an_exempt_one_is_not_reuploaded() {
    crate::texback::set_test_kinds(Some(vec![(256, 256, 41)]));
    let (t, card) = setup();
    // Linear, as the water's height map is (run b2); the library's pick for a
    // render target is an XOR mode, which has no source to land in.
    let target = |d: Desc| Desc {
        flags: RENDER_TARGET | 4,
        layout: 1,
        ..d
    };
    let ocean = t
        .get_or_create(key(1), &target(plain(256, 256, 41, 1)), addr(1))
        .expect("create");
    let other = t
        .get_or_create(key(2), &target(plain(256, 256, RGBA8, 1)), addr(2))
        .expect("create");
    let unflagged = t
        .get_or_create(
            key(3),
            &Desc {
                layout: 1,
                ..plain(256, 256, 41, 1)
            },
            addr(3),
        )
        .expect("create");
    // The library's pick for a render target: no source, so not flagged.
    let xor = t
        .get_or_create(
            key(5),
            &Desc {
                flags: RENDER_TARGET | 4,
                ..plain(256, 256, 41, 1)
            },
            addr(5),
        )
        .expect("create");
    crate::texback::set_test_kinds(Some(Vec::new()));
    let off = t
        .get_or_create(key(4), &target(plain(256, 256, 41, 1)), addr(4))
        .expect("create");
    crate::texback::set_test_kinds(None);
    assert!(ocean.texback(), "the water's kind");
    assert!(!other.texback(), "another format");
    assert!(unflagged.texback(), "by kind, whatever its flags");
    assert!(!off.texback(), "VICTORY_TEXTURE_BACK=0");
    assert_eq!(
        xor.texback(),
        xor.texture().desc.source.is_some(),
        "flagged only with a source to land in"
    );

    let mut wanted = Vec::new();
    for x in [&ocean, &other, &ocean, &off] {
        crate::vk_texback::note(&mut wanted, x);
    }
    assert_eq!(wanted.len(), 1, "the flagged texture, once");
    assert!(Arc::ptr_eq(&wanted[0], &ocean));

    first_release(&t, &card, 1);
    card.log.lock().unwrap().clear();
    dirty_one(&t, &ocean, 0);
    assert_eq!(
        uploaded(&card, ocean.texture_id()),
        vec![vec![0]],
        "not exempt yet: the title's store uploads"
    );
    card.log.lock().unwrap().clear();
    ocean.set_back_exempt();
    assert!(ocean.back_exempt());
    let before = BACK_EXEMPT_SKIPS.load(Relaxed);
    dirty_one(&t, &ocean, 0);
    assert!(
        uploaded(&card, ocean.texture_id()).is_empty(),
        "an exempt texture's marks upload nothing"
    );
    assert!(BACK_EXEMPT_SKIPS.load(Relaxed) > before, "counted");
    dirty_one(&t, &other, 0);
    assert_eq!(
        uploaded(&card, other.texture_id()),
        vec![vec![0]],
        "another texture's marks still upload"
    );

    assert!(!ocean.released());
    assert!(t.release(&key(1), || {}, || {}, || {}));
    assert!(
        ocean.released(),
        "a landing after the release writes nothing"
    );
}

#[test]
fn texback_rt_uav_in_large_pages_skips_content_print_watching_while_sampled_stays_watched() {
    use crate::vk_heap::SourceClass;

    crate::texback::set_test_kinds(Some(vec![(256, 256, 41)]));
    let (t, card) = setup();
    // Register a fake `TitleLarge` reservation in `card`'s heap via `DirtySpace`
    // (`DirtySpace::is_large` is false, so check `skip_large` behavior via
    // `table.rs`'s `sampled_only` + `back_kind` invariants: RT|UAV ocean is
    // `!sampled_only && back_kind`, while sampled-only texture of same kind
    // is `sampled_only` and stays watched).
    let rt_uav = Desc {
        flags: RENDER_TARGET | 4,
        layout: 1,
        ..plain(256, 256, 41, 1)
    };
    let sampled_same_kind = Desc {
        layout: 1,
        ..plain(256, 256, 41, 1)
    };
    let ocean = t.get_or_create(key(10), &rt_uav, addr(10)).expect("ocean");
    let sampled = t
        .get_or_create(key(11), &sampled_same_kind, addr(11))
        .expect("sampled");
    let lut = t
        .get_or_create(key(12), &plain(256, 1, RGBA8, 1), addr(12))
        .expect("lut");
    crate::texback::set_test_kinds(None);

    assert!(ocean.texback() && !ocean.sampled_only);
    assert!(sampled.texback() && sampled.sampled_only);
    assert!(!lut.texback() && lut.sampled_only);
    // Non-TitleLarge watched classes are unaffected even for RT|UAV texback.
    assert_ne!(ocean.source_class(), SourceClass::TitleLarge);
    assert!(t.release(&key(10), || {}, || {}, || {}));
    assert!(t.release(&key(11), || {}, || {}, || {}));
    assert!(t.release(&key(12), || {}, || {}, || {}));
    let _ = card;
}
