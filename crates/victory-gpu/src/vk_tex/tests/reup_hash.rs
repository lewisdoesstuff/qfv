//! Main 12-07 (runs 1624/1628: static BC mip chains re-uploaded every frame,
//! `hash_skip_mb=0`): the re-upload content-hash skip. The gate and the
//! hash bookkeeping on their own, then through the release hook with the
//! fake card hashing.

use super::*;

const MIPS: u16 = 4;

const BIG: StepBudget = StepBudget {
    max_items: 100,
    max_time: Duration::from_secs(60),
    max_grow_bytes: u64::MAX,
};

fn ask() -> HashAsk {
    HashAsk {
        on: true,
        sampled_only: true,
        card_wrote: false,
        aliased: false,
        reupload: true,
        misses: 0,
    }
}

// ---- the gate ----

#[test]
fn the_gate_hashes_only_repeat_uploads_of_sampled_textures_only_the_hook_writes() {
    assert!(hash_gate(ask()));
    // Off, a first upload, a texture the card writes or may write, an image
    // whose memory another image shares: never hashed.
    assert!(!hash_gate(HashAsk { on: false, ..ask() }));
    assert!(!hash_gate(HashAsk {
        reupload: false,
        ..ask()
    }));
    assert!(!hash_gate(HashAsk {
        sampled_only: false,
        ..ask()
    }));
    assert!(!hash_gate(HashAsk {
        card_wrote: true,
        ..ask()
    }));
    assert!(!hash_gate(HashAsk {
        aliased: true,
        ..ask()
    }));
}

// ---- vk-reup-killer: the hash mode ----

#[test]
fn every_eligible_upload_is_hashed_and_the_streak_only_picks_when() {
    use tex::HashMode::*;
    let mode = |a| hash_mode(a, true);
    // A first upload: hashed by its copy only.
    assert_eq!(
        mode(HashAsk {
            reupload: false,
            ..ask()
        }),
        Some(CopyOnly)
    );
    // A re-upload after a skip (or the first): hashed first.
    assert_eq!(mode(ask()), Some(First));
    // After any number of misses: hashed while copied, never let through
    // unhashed (the 12-07 gate's back-off).
    for misses in [
        1,
        HASH_MISS_LIMIT,
        HASH_MISS_LIMIT + 1,
        HASH_MISS_LIMIT + HASH_PROBE_EVERY + 3,
        u32::MAX,
    ] {
        assert_eq!(
            mode(HashAsk { misses, ..ask() }),
            Some(Fused),
            "{misses} misses"
        );
    }
    // What the card holds or may hold other bytes of: never hashed, first
    // upload or not.
    for reupload in [false, true] {
        for a in [
            HashAsk { on: false, ..ask() },
            HashAsk {
                sampled_only: false,
                ..ask()
            },
            HashAsk {
                card_wrote: true,
                ..ask()
            },
            HashAsk {
                aliased: true,
                ..ask()
            },
        ] {
            assert_eq!(mode(HashAsk { reupload, ..a }), None, "{a:?}");
        }
    }
}

#[test]
fn with_fused_off_the_mode_is_the_12_07_gate() {
    for misses in 0..HASH_MISS_LIMIT + 2 * HASH_PROBE_EVERY {
        for reupload in [false, true] {
            for card_wrote in [false, true] {
                let a = HashAsk {
                    misses,
                    reupload,
                    card_wrote,
                    ..ask()
                };
                assert_eq!(
                    hash_mode(a, false),
                    hash_gate(a).then_some(tex::HashMode::First),
                    "{a:?}"
                );
            }
        }
    }
}

#[test]
fn a_texture_whose_bytes_keep_changing_is_only_probed() {
    let gate = |misses| hash_gate(HashAsk { misses, ..ask() });
    for m in 0..HASH_MISS_LIMIT {
        assert!(gate(m), "{m} misses: still hashed");
    }
    // At the limit: a probe, then HASH_PROBE_EVERY - 1 let through, then a
    // probe again.
    assert!(gate(HASH_MISS_LIMIT));
    for k in 1..HASH_PROBE_EVERY {
        assert!(!gate(HASH_MISS_LIMIT + k), "{k} past the limit");
    }
    assert!(gate(HASH_MISS_LIMIT + HASH_PROBE_EVERY));
}

// ---- the bookkeeping ----

#[test]
fn settling_keeps_only_hashes_that_describe_the_image() {
    let mut store = vec![(0, 10), (1, 11), (2, 12), (3, 13)];
    // 0: staged with a new hash; 1: skipped (the image has those bytes);
    // 2: uploaded without a hash; 3: not done (the image was not written).
    settle_hashes(&mut store, &[0, 1, 2], &[(0, 20)], &[1]);
    store.sort_unstable();
    assert_eq!(store, vec![(0, 20), (1, 11), (3, 13)]);
    // A first hash is added; a hash for something not done is not taken.
    settle_hashes(&mut store, &[2], &[(2, 22), (3, 99)], &[]);
    store.sort_unstable();
    assert_eq!(store, vec![(0, 20), (1, 11), (2, 22), (3, 13)]);
    // A plain upload (no hashes at all) drops what it wrote.
    settle_hashes(&mut store, &[0, 3], &[], &[]);
    store.sort_unstable();
    assert_eq!(store, vec![(1, 11), (2, 22)]);
}

// ---- through the hook ----

/// A 256x256 RGBA8 texture of `MIPS` levels with the fake card hashing.
fn hashing() -> (Arc<Textures>, Arc<FakeCard>, Arc<VkTexture>) {
    let (t, card) = setup();
    card.hashing.store(true, Relaxed);
    let a = t
        .get_or_create(key(1), &plain(256, 256, RGBA8, MIPS), addr(1))
        .expect("create");
    assert!(a.sampled_only);
    (t, card, a)
}

/// One release whose plan marks subresource `s` of `a`, in a frame of its
/// own as far as `a` goes (the hook coalesces a hot texture's re-uploads
/// within one frame, and the frame counter does not move in a test).
fn mark(t: &Textures, a: &VkTexture, s: usize) {
    a.last_upload_frame.store(u32::MAX, Relaxed);
    t.on_release_with(
        &rec(),
        &[(a.texture_id(), sub_range(a, s))],
        &mut Vec::new(),
    );
}

fn uploads_to(card: &FakeCard, image: u64) -> Vec<Vec<u32>> {
    card.uploads_to
        .lock()
        .unwrap()
        .iter()
        .filter(|(i, _)| *i == image)
        .map(|(_, s)| s.clone())
        .collect()
}

fn image_of(a: &VkTexture) -> u64 {
    a.texture().image.as_raw()
}

fn modes(card: &FakeCard) -> Vec<tex::HashMode> {
    card.hash_modes.lock().unwrap().clone()
}

#[test]
fn a_re_upload_of_unchanged_bytes_is_skipped_and_a_change_is_not() {
    use tex::HashMode::*;
    let (t, card, a) = hashing();
    let img = image_of(&a);
    let skips0 = HASH_SKIP_TOTAL[0].load(Relaxed);
    // The first upload is hashed by its copy (vk-reup-killer): the image
    // holds a digest from the start.
    mark(&t, &a, 0);
    assert_eq!(modes(&card), vec![CopyOnly]);
    assert_eq!(uploads_to(&card, img), vec![vec![0]]);
    // So the first re-upload of the same bytes is skipped already, and any
    // number after it.
    for _ in 0..5 {
        mark(&t, &a, 0);
    }
    assert_eq!(uploads_to(&card, img).len(), 1, "unchanged: skipped");
    assert_eq!(
        modes(&card),
        vec![CopyOnly, First, First, First, First, First]
    );
    assert!(HASH_SKIP_TOTAL[0].load(Relaxed) >= skips0 + 5);
    // The title's bytes change: uploaded, once; then skipped again.
    card.digests.lock().unwrap().insert(0, 42);
    mark(&t, &a, 0);
    mark(&t, &a, 0);
    assert_eq!(uploads_to(&card, img), vec![vec![0], vec![0]]);
    // Another subresource: its first upload is hashed by its copy, its
    // re-upload of the same bytes skipped.
    mark(&t, &a, 1);
    assert_eq!(uploads_to(&card, img).last(), Some(&vec![1]));
    mark(&t, &a, 1);
    assert_eq!(uploads_to(&card, img).len(), 3);
    // The miss above made the next one after it `Fused`, its skip ended
    // the streak.
    assert_eq!(a.hash_misses.load(Relaxed), 0);
}

#[test]
fn bytes_that_change_every_time_are_hashed_while_copied_and_skip_once_they_stop() {
    use tex::HashMode::*;
    let (t, card, a) = hashing();
    mark(&t, &a, 0); // first upload (CopyOnly)
    let mut digest = 100;
    let n = 3 * (HASH_MISS_LIMIT + HASH_PROBE_EVERY);
    for _ in 0..n {
        digest += 1;
        card.digests.lock().unwrap().insert(0, digest);
        mark(&t, &a, 0);
    }
    // Every one uploaded, every one hashed: the first re-upload first (no
    // miss yet), every one after a miss while copied. No back-off.
    assert_eq!(uploads_to(&card, image_of(&a)).len(), 1 + n as usize);
    let m = modes(&card);
    assert_eq!(m.len(), 1 + n as usize);
    assert_eq!(&m[..2], &[CopyOnly, First]);
    assert!(m[2..].iter().all(|&x| x == Fused), "{m:?}");
    assert_eq!(a.hash_misses.load(Relaxed), n);
    // The bytes stop changing: the very next re-upload skips (the image
    // holds the digest of its last upload), and the streak ends.
    mark(&t, &a, 0);
    assert_eq!(uploads_to(&card, image_of(&a)).len(), 1 + n as usize);
    assert_eq!(a.hash_misses.load(Relaxed), 0, "a skip ends the streak");
    mark(&t, &a, 0);
    assert_eq!(modes(&card).last(), Some(&First));
    assert_eq!(uploads_to(&card, image_of(&a)).len(), 1 + n as usize);
}

#[test]
fn the_kill_switch_off_or_a_card_that_cannot_hash_uploads_every_mark() {
    let (t, card, a) = hashing();
    card.hashing.store(false, Relaxed);
    for _ in 0..4 {
        mark(&t, &a, 0);
    }
    assert_eq!(card.hashed_calls.load(Relaxed), 0);
    assert_eq!(uploads_to(&card, image_of(&a)).len(), 4);
}

/// The 12-07 back-off through the hook: only with `VICTORY_VK_REUP_FUSED=0`
/// (the pure rule is `with_fused_off_the_mode_is_the_12_07_gate`).
#[test]
fn bytes_that_change_every_time_stop_being_hashed_then_are_probed() {
    if reup_fused_on() {
        return;
    }
    let (t, card, a) = hashing();
    mark(&t, &a, 0); // first upload
    let mut digest = 100;
    let mut step = || {
        digest += 1;
        card.digests.lock().unwrap().insert(0, digest);
        mark(&t, &a, 0);
    };
    // The first hashed re-upload has nothing to compare with (no miss); each
    // one after it is a miss, up to the limit.
    for _ in 0..=HASH_MISS_LIMIT {
        step();
    }
    let hashed = |n: u32| u64::from(HASH_MISS_LIMIT + n);
    assert_eq!(card.hashed_calls.load(Relaxed), hashed(1));
    assert_eq!(a.hash_misses.load(Relaxed), HASH_MISS_LIMIT);
    // The probe at the limit (another miss), then HASH_PROBE_EVERY - 1
    // re-uploads let through unhashed.
    for _ in 0..HASH_PROBE_EVERY {
        step();
    }
    assert_eq!(card.hashed_calls.load(Relaxed), hashed(2));
    // Every one of them uploaded.
    let n = 1 + (HASH_MISS_LIMIT + 1) + HASH_PROBE_EVERY;
    assert_eq!(uploads_to(&card, image_of(&a)).len(), n as usize);
    // The bytes stop changing. The next probe has nothing to compare with
    // (the unhashed uploads dropped the hash): staged, not a miss, so the
    // one after it probes too, and skips.
    mark(&t, &a, 0);
    assert_eq!(card.hashed_calls.load(Relaxed), hashed(3));
    mark(&t, &a, 0);
    assert_eq!(card.hashed_calls.load(Relaxed), hashed(4));
    assert_eq!(uploads_to(&card, image_of(&a)).len(), n as usize + 1);
    assert_eq!(a.hash_misses.load(Relaxed), 0, "a skip ends the streak");
    mark(&t, &a, 0);
    assert_eq!(uploads_to(&card, image_of(&a)).len(), n as usize + 1);
}

/// A swap's new image holds no hashes: its first upload of a subresource is
/// staged even when the bytes match the old image's last upload (the copy
/// may have carried bytes from before it, or not have that level at all).
#[test]
fn a_swaps_new_image_is_uploaded_whatever_the_old_one_held() {
    let (t, card) = setup();
    card.hashing.store(true, Relaxed);
    card.create_first.store(2, Relaxed);
    let a = t
        .get_or_create(key(1), &plain(256, 256, RGBA8, MIPS), addr(1))
        .expect("create");
    card.create_first.store(0, Relaxed);
    let id = a.texture_id();
    let old = image_of(&a);
    // Subresource 3 uploaded and hashed into the old image (by its copy).
    mark(&t, &a, 3);
    mark(&t, &a, 3); // skipped
    mark(&t, &a, 3); // skipped
    assert_eq!(uploads_to(&card, old), vec![vec![3]]);
    // A grow to every level: phase 1, then the title marks 3 again (the
    // same bytes): skipped on the old image, but in the swap's window.
    card.policy.stamp(&[id], 100);
    t.note_use(&a);
    assert_eq!(t.residency_step(BIG).grows, 1);
    mark(&t, &a, 3);
    assert_eq!(uploads_to(&card, old).len(), 1);
    *card.reached_to.lock().unwrap() = e(10);
    assert_eq!(t.residency_step(BIG).finished, 1);
    let new = image_of(&a);
    assert_ne!(new, old);
    // The window's 3 reaches the new image and is staged (no hashes there).
    t.on_release_with(&rec(), &[], &mut Vec::new());
    assert_eq!(uploads_to(&card, new), vec![vec![3]]);
    // Level 0 was never in the old image: uploaded to the new one.
    mark(&t, &a, 0);
    assert_eq!(uploads_to(&card, new), vec![vec![3], vec![0]]);
    // From here the new image's own hashes skip unchanged bytes.
    mark(&t, &a, 3);
    assert_eq!(uploads_to(&card, new).len(), 2);
}

// ---- vk-reup-narrow: a marked re-upload hashed only where it was marked ----

/// The kept stripes follow the digests ([`settle_hashes`]'s rules), and a
/// subresource asked and not done loses them (its marks went with the ask).
#[test]
fn narrow_kept_stripes_follow_the_digests_and_go_when_asked_and_not_done() {
    let mut store: Vec<(u32, Vec<u64>)> = vec![
        (0, vec![1, 2]),
        (1, vec![3, 4]),
        (2, vec![5, 6]),
        (3, vec![7, 8]),
        (9, vec![0, 0]),
    ];
    // Asked 0-3: 0 staged with new stripes, 1 skipped, 2 staged with no
    // stripes, 3 not done; 9 not asked.
    settle_stripes(
        &mut store,
        &[0, 1, 2, 3],
        &[0, 1, 2],
        vec![(0, vec![9, 9])],
        &[1],
    );
    store.sort_unstable();
    assert_eq!(
        store,
        vec![(0, vec![9, 9]), (1, vec![3, 4]), (9, vec![0, 0])]
    );
    // A first set is kept, unless it is one stripe (the whole hash).
    settle_stripes(
        &mut store,
        &[4, 5],
        &[4, 5],
        vec![(4, vec![1]), (5, vec![1, 2])],
        &[],
    );
    store.sort_unstable();
    assert_eq!(
        store.iter().map(|e| e.0).collect::<Vec<_>>(),
        vec![0, 1, 5, 9]
    );
    // New stripes for one not done are not taken; a one-stripe set for a
    // kept one drops it.
    settle_stripes(
        &mut store,
        &[5, 6],
        &[5],
        vec![(5, vec![7]), (6, vec![1, 2])],
        &[],
    );
    assert_eq!(store.iter().map(|e| e.0).collect::<Vec<_>>(), vec![0, 1, 9]);
    // A plain upload (no stripes at all) drops what it wrote.
    settle_stripes(&mut store, &[0], &[0], Vec::new(), &[]);
    assert_eq!(store.iter().map(|e| e.0).collect::<Vec<_>>(), vec![1, 9]);
}

/// Only a subresource the marks name (not asked whole) with kept stripes is
/// narrowed, and only to the marks over it.
#[test]
fn narrow_plan_names_mark_asked_subresources_with_kept_stripes_and_their_marks() {
    let (_t, _card, a) = hashing();
    let cur = a.texture();
    let (r0, r1, r2) = (sub_range(&a, 0), sub_range(&a, 1), sub_range(&a, 2));
    let kept = vec![(0, vec![1, 2]), (1, vec![3, 4])];
    let inner = Range {
        start: r0.start + 10,
        end: r0.start + 20,
    };
    // 0 by a mark inside it; 1 asked whole; 2 has no stripes kept.
    let whole: BTreeSet<u32> = [1].into();
    let plan = narrow_plan(&cur, &[0, 1, 2], &whole, &[inner, r1, r2], &kept);
    assert_eq!(
        plan,
        vec![tex::Narrow {
            index: 0,
            stripes: vec![1, 2],
            dirty: vec![inner],
        }]
    );
    // A subresource no mark reaches (asked whole by the caller's own rule)
    // is not narrowed.
    assert!(narrow_plan(&cur, &[0], &BTreeSet::new(), &[r1], &kept).is_empty());
}

/// Through the hook: a first upload keeps its stripes; a marked re-upload is
/// narrowed to its mark (and skipped when unchanged); after a miss the next
/// one hashes first (narrowed) instead of while copying.
#[test]
fn a_marked_re_upload_is_narrowed_to_its_mark_and_hashes_first_even_after_a_miss() {
    use tex::HashMode::*;
    if !reup_narrow_on() {
        return;
    }
    let (t, card, a) = hashing();
    card.stripe_count.store(4, Relaxed);
    let img = image_of(&a);
    let kept =
        |a: &VkTexture| -> Vec<u32> { lock(&a.texture().stripes).iter().map(|e| e.0).collect() };
    mark(&t, &a, 0);
    assert_eq!(modes(&card), vec![CopyOnly]);
    assert!(
        card.narrows.lock().unwrap()[0].is_empty(),
        "a first upload is whole"
    );
    assert_eq!(kept(&a), vec![0], "its stripes are kept");
    mark(&t, &a, 0);
    let n = card.narrows.lock().unwrap().last().cloned().unwrap();
    assert_eq!(n.len(), 1);
    assert_eq!((n[0].index, n[0].stripes.len()), (0, 4));
    assert_eq!(n[0].dirty, vec![sub_range(&a, 0)]);
    assert_eq!(uploads_to(&card, img).len(), 1, "unchanged: skipped");
    // A change: uploaded (a miss); the next re-upload would hash while
    // copying, but narrowed it hashes first.
    card.digests.lock().unwrap().insert(0, 42);
    mark(&t, &a, 0);
    assert_eq!(uploads_to(&card, img).len(), 2);
    assert_eq!(a.hash_misses.load(Relaxed), 1);
    mark(&t, &a, 0);
    assert_eq!(modes(&card), vec![CopyOnly, First, First, First]);
    assert_eq!(uploads_to(&card, img).len(), 2, "unchanged since: skipped");
    assert_eq!(a.hash_misses.load(Relaxed), 0);
    // A subresource never uploaded: its first upload is whole.
    mark(&t, &a, 1);
    assert!(card.narrows.lock().unwrap().last().unwrap().is_empty());
    assert_eq!(kept(&a), vec![0, 1]);
}
