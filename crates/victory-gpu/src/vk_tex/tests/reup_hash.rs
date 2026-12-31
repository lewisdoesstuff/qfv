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
    if stream_write::on() {
        return streaming_write_bypass_then_skip_once_they_stop(&t, &card, &a, n);
    }
    // `VICTORY_VK_TEX_HASH_ADAPTIVE=0`: every one uploaded, every one
    // hashed: the first re-upload first (no miss yet), every one after a
    // miss while copied. No back-off.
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

/// W39-1 (`VICTORY_VK_TEX_HASH_ADAPTIVE`, on): the same texture, its bytes
/// new at each of `n` re-uploads after its first upload. Every change still
/// reaches the image; after [`stream_write::WASTE_LIMIT`] wasted hashes a
/// run goes unhashed. Once the bytes stop changing, a re-upload skips
/// within one bypass run and its probe (a baseline, then the compare), and
/// skipping goes on from there.
fn streaming_write_bypass_then_skip_once_they_stop(
    t: &Textures,
    card: &FakeCard,
    a: &VkTexture,
    n: u32,
) {
    use tex::HashMode::*;
    let ups = || uploads_to(card, image_of(a)).len();
    assert_eq!(
        ups(),
        1 + n as usize,
        "every change uploaded, hashed or not"
    );
    let m = modes(card);
    assert_eq!(&m[..2], &[CopyOnly, First]);
    assert!(
        m.len() > stream_write::WASTE_LIMIT as usize,
        "hashed until the streak: {m:?}"
    );
    assert!(m.len() < 1 + n as usize, "then bypassed: {m:?}");
    // The bytes stop changing.
    let mut extra = 0usize;
    loop {
        let before = ups();
        mark(t, a, 0);
        if ups() == before {
            break;
        }
        extra += 1;
        assert!(
            extra <= stream_write::BYPASS_RUN as usize + 1,
            "no skip within a run and its probe"
        );
    }
    let want_sw = if stream_write::high_chg_on() {
        (stream_write::WASTE_LIMIT - 1).saturating_sub(stream_write::SKIP_CREDIT)
    } else {
        0
    };
    assert_eq!(
        a.stream_write.load(Relaxed),
        want_sw,
        "a skip credits/ends the streak"
    );
    mark(t, a, 0);
    assert_eq!(ups(), 1 + n as usize + extra, "and it keeps skipping");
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

// ---- vk-tex-hook-opt: the batched walk (`VICTORY_VK_TEX_PAR`) ----

/// Runs `f` with the walk this thread's hook takes: batched (`par`) on
/// `threads` threads, or serial.
fn walk<R>(par: bool, threads: usize, f: impl FnOnce() -> R) -> R {
    TEX_PAR_TEST.with(|c| c.set(Some(par)));
    TEX_PAR_THREADS_TEST.with(|c| c.set(Some(threads)));
    let r = f();
    TEX_PAR_TEST.with(|c| c.set(None));
    TEX_PAR_THREADS_TEST.with(|c| c.set(None));
    r
}

/// `a_re_upload_of_unchanged_bytes_is_skipped_and_a_change_is_not`'s steps:
/// the modes, the uploads to the image, and the miss streak at the end.
fn skip_scenario() -> (Vec<tex::HashMode>, Vec<Vec<u32>>, u32) {
    let (t, card, a) = hashing();
    for _ in 0..3 {
        mark(&t, &a, 0);
    }
    card.digests.lock().unwrap().insert(0, 42);
    mark(&t, &a, 0);
    mark(&t, &a, 0);
    card.digests.lock().unwrap().insert(0, 43);
    mark(&t, &a, 0);
    mark(&t, &a, 0);
    mark(&t, &a, 1);
    mark(&t, &a, 1);
    (
        modes(&card),
        uploads_to(&card, image_of(&a)),
        a.hash_misses.load(Relaxed),
    )
}

/// The batched walk hashes, skips and settles each texture exactly as the
/// serial one: same modes, same uploads, same streak (it shares
/// `begin_visit` / `finish_visit` with it).
#[test]
fn the_batched_walk_hashes_and_skips_as_the_serial_one() {
    let serial = walk(false, 1, skip_scenario);
    assert_eq!(serial.1.len(), 4, "{serial:?}");
    for threads in [1, 4] {
        assert_eq!(
            walk(true, threads, skip_scenario),
            serial,
            "{threads} threads"
        );
    }
}

/// vk-reup-narrow through the batched walk: the plan reaches the card
/// (`prepare_batch_item` used to pass no `Narrow` and never upgrade a
/// `Fused` re-upload to `First`), and the narrow counters move.
#[test]
fn the_batched_walk_narrows_marked_re_uploads_as_the_serial_one() {
    use tex::HashMode::*;
    if !reup_narrow_on() {
        return;
    }
    let run = || {
        let (t, card, a) = hashing();
        card.stripe_count.store(4, Relaxed);
        mark(&t, &a, 0);
        mark(&t, &a, 0);
        card.digests.lock().unwrap().insert(0, 42);
        mark(&t, &a, 0);
        mark(&t, &a, 0);
        let narrows: Vec<usize> = card.narrows.lock().unwrap().iter().map(Vec::len).collect();
        (modes(&card), narrows, uploads_to(&card, image_of(&a)).len())
    };
    let serial = walk(false, 1, run);
    assert_eq!(serial.0, vec![CopyOnly, First, First, First]);
    assert_eq!(serial.1, vec![0, 1, 1, 1], "every re-upload narrowed");
    let first0 = TEX_HOOK_STATS.narrow_first.load(Relaxed);
    assert_eq!(walk(true, 2, run), serial);
    assert!(
        TEX_HOOK_STATS.narrow_first.load(Relaxed) > first0,
        "the batched walk upgrades a narrowed Fused to First"
    );
}

/// A texback texture whose marks are ours ([`BACK_EXEMPT`]) is not
/// re-uploaded by the batched walk either (`prepare_batch_item` used to
/// upload it: the card's newer bytes overwritten by the landed ones).
#[test]
fn the_batched_walk_skips_a_back_exempt_textures_marks() {
    walk(true, 4, || {
        let (t, card, a) = hashing();
        mark(&t, &a, 0);
        assert_eq!(uploads_to(&card, image_of(&a)).len(), 1);
        a.set_back_exempt();
        let before = BACK_EXEMPT_SKIPS.load(Relaxed);
        card.digests.lock().unwrap().insert(0, 77);
        mark(&t, &a, 0);
        assert_eq!(
            uploads_to(&card, image_of(&a)).len(),
            1,
            "an exempt texture's marks upload nothing"
        );
        assert!(BACK_EXEMPT_SKIPS.load(Relaxed) > before);
    });
}

/// A hot texture already uploaded this frame is coalesced by the batched
/// walk as by the serial one: its marks wait in `pending` (re-armed later),
/// nothing is staged twice in a frame.
#[test]
fn the_batched_walk_coalesces_a_hot_texture_within_a_frame() {
    walk(true, 2, || {
        let (t, card, a) = hashing();
        for k in 0..6 {
            card.digests.lock().unwrap().insert(0, 100 + k);
            mark(&t, &a, 0);
        }
        let n = uploads_to(&card, image_of(&a)).len();
        assert_eq!(n, 6);
        assert!(a.reup_count.load(Relaxed) >= 4);
        // The same frame: the next mark waits.
        card.digests.lock().unwrap().insert(0, 200);
        t.on_release_with(
            &rec(),
            &[(a.texture_id(), sub_range(&a, 0))],
            &mut Vec::new(),
        );
        assert_eq!(uploads_to(&card, image_of(&a)).len(), n, "coalesced");
        assert!(a.needs_rearm.load(Relaxed));
        // vk-tex-sup-reup-opt: held to a later frame (`Table::held`), or in
        // `pending` with the hold off.
        {
            let table = lock(&t.table);
            if coalesce_hold_on() {
                assert!(table.held.contains_key(&a.texture_id()));
                assert!(!table.pending.contains_key(&a.texture_id()));
            } else {
                assert!(table.pending.contains_key(&a.texture_id()));
            }
        }
        // Another frame: uploaded, and re-armed then.
        a.last_upload_frame.store(u32::MAX, Relaxed);
        lock(&t.table).held_frame = u32::MAX;
        t.on_release_with(&rec(), &[], &mut Vec::new());
        assert_eq!(uploads_to(&card, image_of(&a)).len(), n + 1);
        assert!(!a.needs_rearm.load(Relaxed));
    });
}

/// Many textures in one release: one batch, prepared on several threads,
/// emitted in one `emit_uploads` call, each texture settled on its own
/// (all skipped when unchanged, all uploaded when changed).
#[test]
fn a_batch_of_many_textures_is_prepared_in_parallel_and_emitted_once() {
    walk(true, 4, || {
        let (t, card) = setup();
        card.hashing.store(true, Relaxed);
        let xs: Vec<_> = (1..=24)
            .map(|n| {
                t.get_or_create(key(n), &plain(256, 256, RGBA8, MIPS), addr(n))
                    .expect("create")
            })
            .collect();
        let release = || {
            for x in &xs {
                x.last_upload_frame.store(u32::MAX, Relaxed);
            }
            let marks: Vec<_> = xs
                .iter()
                .map(|x| (x.texture_id(), sub_range(x, 0)))
                .collect();
            card.emits.lock().unwrap().clear();
            t.on_release_with(&rec(), &marks, &mut Vec::new());
            card.emits.lock().unwrap().clone()
        };
        assert_eq!(release(), vec![24], "one batch, one emit");
        let staged = |card: &FakeCard| card.uploads_to.lock().unwrap().len();
        assert_eq!(staged(&card), 24);
        // Unchanged: every one skipped by its own hash.
        release();
        assert_eq!(staged(&card), 24);
        for x in &xs {
            assert_eq!(x.hash_misses.load(Relaxed), 0);
        }
        // Changed: every one staged again.
        card.digests.lock().unwrap().insert(0, 9);
        release();
        assert_eq!(staged(&card), 48);
        for x in &xs {
            assert_eq!(uploads_to(&card, image_of(x)), vec![vec![0], vec![0]]);
        }
    });
}

/// The ring runs out inside a batch: the textures not started (and the
/// rest of the one cut) wait in `pending`, whole, and the walk stops; the
/// next release with room uploads them, each exactly once overall.
#[test]
fn a_batch_cut_by_a_full_ring_leaves_the_rest_pending() {
    walk(true, 1, || {
        let (t, card) = setup();
        card.hashing.store(true, Relaxed);
        let xs: Vec<_> = (1..=12)
            .map(|n| {
                t.get_or_create(key(n), &plain(256, 256, RGBA8, MIPS), addr(n))
                    .expect("create")
            })
            .collect();
        *card.ring_room.lock().unwrap() = Some(3);
        let marks: Vec<_> = xs
            .iter()
            .map(|x| (x.texture_id(), sub_range(x, 0)))
            .collect();
        t.on_release_with(&rec(), &marks, &mut Vec::new());
        let done = |card: &FakeCard| card.uploads_to.lock().unwrap().len();
        assert_eq!(done(&card), 3, "three fit");
        assert!(card.ring_refusals.load(Relaxed) >= 1);
        let waiting = lock(&t.table).pending.len();
        assert_eq!(waiting, 9, "the rest wait");
        *card.ring_room.lock().unwrap() = None;
        t.on_release_with(&rec(), &[], &mut Vec::new());
        assert_eq!(done(&card), 12);
        assert!(lock(&t.table).pending.is_empty());
        for x in &xs {
            assert_eq!(uploads_to(&card, image_of(x)), vec![vec![0]], "once each");
        }
    });
}

// ---- vk-tex-hook-round2: every turn on the pool, the emit overlapped ----

/// Runs `f` with the batched walk's turns on the pool (`begin`) or only the
/// prepares (the 12-10 batch), the card halves overlapped with the next
/// batch or not, on `threads` threads.
fn walk_par<R>(begin: bool, overlap: bool, threads: usize, f: impl FnOnce() -> R) -> R {
    TEX_PAR_BEGIN_TEST.with(|c| c.set(Some(begin)));
    TEX_EMIT_OVERLAP_TEST.with(|c| c.set(Some(overlap)));
    let r = walk(true, threads, f);
    TEX_PAR_BEGIN_TEST.with(|c| c.set(None));
    TEX_EMIT_OVERLAP_TEST.with(|c| c.set(None));
    r
}

/// Every way of running the batched walk: turns on the pool or not, emit
/// overlapped or not, 1 or 4 threads.
const PAR_WAYS: [(bool, bool, usize); 6] = [
    (false, false, 4),
    (true, false, 1),
    (true, false, 4),
    (true, true, 1),
    (true, true, 4),
    (true, true, 6),
];

/// With each texture's whole turn on the pool, the hash modes, the skips,
/// the uploads and the streak are the serial walk's.
#[test]
fn the_turns_on_the_pool_hash_and_skip_as_the_serial_walk() {
    let serial = walk(false, 1, skip_scenario);
    assert_eq!(serial.1.len(), 4, "{serial:?}");
    for (begin, overlap, threads) in PAR_WAYS {
        assert_eq!(
            walk_par(begin, overlap, threads, skip_scenario),
            serial,
            "begin={begin} overlap={overlap} threads={threads}"
        );
    }
}

/// vk-reup-narrow with the turns on the pool: the same plans reach the
/// card (only the asked subresources' digests and stripes are copied out
/// of the image now).
#[test]
fn the_turns_on_the_pool_narrow_as_the_serial_walk() {
    if !reup_narrow_on() {
        return;
    }
    let run = || {
        let (t, card, a) = hashing();
        card.stripe_count.store(4, Relaxed);
        mark(&t, &a, 0);
        mark(&t, &a, 1);
        mark(&t, &a, 0);
        card.digests.lock().unwrap().insert(0, 42);
        mark(&t, &a, 0);
        mark(&t, &a, 0);
        mark(&t, &a, 1);
        let narrows: Vec<Vec<u32>> = card
            .narrows
            .lock()
            .unwrap()
            .iter()
            .map(|v| v.iter().map(|n| n.index).collect())
            .collect();
        let kept: Vec<u32> = lock(&a.texture().stripes).iter().map(|e| e.0).collect();
        (modes(&card), narrows, uploads_to(&card, image_of(&a)), kept)
    };
    let serial = walk(false, 1, run);
    for (begin, overlap, threads) in PAR_WAYS {
        assert_eq!(
            walk_par(begin, overlap, threads, run),
            serial,
            "begin={begin} overlap={overlap} threads={threads}"
        );
    }
}

/// More textures than a batch takes: each batch's card halves are
/// recorded once, in walk order, whether or not they wait for the next
/// batch's turns; every texture staged once, then skipped by its own hash.
#[test]
fn several_batches_are_emitted_in_order_with_or_without_the_overlap() {
    for (begin, overlap, threads) in PAR_WAYS {
        several_batches(begin, overlap, threads);
    }
}

fn several_batches(begin: bool, overlap: bool, threads: usize) {
    walk_par(begin, overlap, threads, || {
        let (t, card) = setup();
        card.hashing.store(true, Relaxed);
        let n = tex_batch_max() * 2 + 22;
        let xs: Vec<_> = (1..=n as u64)
            .map(|k| {
                t.get_or_create(key(k), &plain(64, 64, RGBA8, 1), addr(k))
                    .expect("create")
            })
            .collect();
        let release = || {
            for x in &xs {
                x.last_upload_frame.store(u32::MAX, Relaxed);
            }
            let marks: Vec<_> = xs
                .iter()
                .map(|x| (x.texture_id(), sub_range(x, 0)))
                .collect();
            card.emits.lock().unwrap().clear();
            t.on_release_with(&rec(), &marks, &mut Vec::new());
            card.emits.lock().unwrap().clone()
        };
        let b = tex_batch_max();
        assert_eq!(release(), vec![b, b, 22], "begin={begin} overlap={overlap}");
        let staged = |card: &FakeCard| card.uploads_to.lock().unwrap().len();
        assert_eq!(staged(&card), n);
        release();
        assert_eq!(staged(&card), n, "unchanged: skipped");
        card.digests.lock().unwrap().insert(0, 5);
        release();
        assert_eq!(staged(&card), 2 * n, "changed: staged again");
        for x in &xs {
            assert_eq!(uploads_to(&card, image_of(x)), vec![vec![0], vec![0]]);
        }
        assert!(lock(&t.table).pending.is_empty());
    });
}

/// The ring runs out while several threads take turns: what was not
/// started, and what a refused prepare did not do, waits in `pending`; the
/// next release with room uploads each texture exactly once overall.
#[test]
fn a_full_ring_under_parallel_turns_leaves_the_rest_pending_once() {
    for (begin, overlap, threads) in PAR_WAYS {
        full_ring(begin, overlap, threads);
    }
}

fn full_ring(begin: bool, overlap: bool, threads: usize) {
    walk_par(begin, overlap, threads, || {
        let (t, card) = setup();
        card.hashing.store(true, Relaxed);
        let xs: Vec<_> = (1..=12)
            .map(|n| {
                t.get_or_create(key(n), &plain(256, 256, RGBA8, MIPS), addr(n))
                    .expect("create")
            })
            .collect();
        *card.ring_room.lock().unwrap() = Some(3);
        let marks: Vec<_> = xs
            .iter()
            .map(|x| (x.texture_id(), sub_range(x, 0)))
            .collect();
        t.on_release_with(&rec(), &marks, &mut Vec::new());
        let done = |card: &FakeCard| card.uploads_to.lock().unwrap().len();
        assert_eq!(done(&card), 3, "three fit");
        assert!(card.ring_refusals.load(Relaxed) >= 1);
        assert_eq!(lock(&t.table).pending.len(), 9, "the rest wait");
        *card.ring_room.lock().unwrap() = None;
        t.on_release_with(&rec(), &[], &mut Vec::new());
        assert_eq!(done(&card), 12);
        assert!(lock(&t.table).pending.is_empty());
        for x in &xs {
            assert_eq!(uploads_to(&card, image_of(x)), vec![vec![0]], "once each");
        }
        assert_eq!(
            card.violations.load(Relaxed),
            0,
            "no card call under `table`"
        );
    });
}

/// Wave 40-5: big uncached class A turns taken on the walk's thread before
/// the pool (`WC_UNNEST_TEST`: every turn, or every other one): batches are
/// still emitted in order, each texture staged once and skipped by its own
/// hash; a full ring still leaves the rest pending, each uploaded once.
#[test]
fn big_uncached_turns_before_the_pool_keep_the_batch_order_and_the_ring() {
    for k in [1u8, 2] {
        WC_UNNEST_TEST.with(|c| c.set(Some(k)));
        let before = WC_UNNEST_RAN.with(std::cell::Cell::get);
        for (begin, overlap, threads) in PAR_WAYS.into_iter().filter(|w| w.0 && w.2 > 1) {
            several_batches(begin, overlap, threads);
            full_ring(begin, overlap, threads);
        }
        WC_UNNEST_TEST.with(|c| c.set(None));
        assert!(
            WC_UNNEST_RAN.with(std::cell::Cell::get) > before,
            "turns were taken before the pool (k={k})"
        );
    }
}

/// A texture released between the plan and its turn is skipped (and
/// counted) by a turn on the pool as by the serial walk.
#[test]
fn a_texture_released_before_its_turn_is_skipped_on_the_pool() {
    walk_par(true, true, 4, || {
        let (t, card) = setup();
        card.hashing.store(true, Relaxed);
        let known = make(&t, 1);
        let gone = make(&t, 2);
        let (gone_id, gone_range) = (gone.texture_id(), sub_range(&gone, 0));
        drop(gone);
        t.release(&key(2), || {}, || {}, || {});
        let held = make(&t, 3);
        t.release(&key(3), || {}, || {}, || {});
        let dirty = [
            (TextureId(9999), Range::new(addr(1), 16)),
            (gone_id, gone_range),
            (held.texture_id(), sub_range(&held, 0)),
            (known.texture_id(), sub_range(&known, 0)),
        ];
        let mut uploads = Vec::new();
        t.on_release_with(&rec(), &dirty, &mut uploads);
        assert_eq!(
            *card.uploads_to.lock().unwrap(),
            vec![(image_of(&known), vec![0])]
        );
        let c = t.counters();
        assert_eq!((c.hook_skips, c.hook_uploads), (3, 1));
    });
}

/// The emit's cut: an image on the alias pool alone, the plain ones
/// between them together, in order.
#[test]
fn an_aliased_image_is_emitted_alone_and_the_rest_in_runs() {
    assert_eq!(emit_runs(&[]), Vec::<std::ops::Range<usize>>::new());
    assert_eq!(emit_runs(&[false, false, false]), vec![0..3]);
    assert_eq!(emit_runs(&[true]), vec![0..1]);
    assert_eq!(
        emit_runs(&[false, true, false, false, true, true]),
        vec![0..1, 1..2, 2..4, 4..5, 5..6]
    );
}

/// A class C source (read on the card: no CPU hash) gets no hash mode
/// (run 1882's glyph caches showed `hm=First` with nothing ever hashed).
#[test]
fn a_class_c_source_is_never_hashed() {
    use crate::vk_heap::SourceClass as S;
    for c in S::ALL {
        assert_eq!(hash_class_ok(c), c != S::ClassC, "{c:?}");
    }
}

/// The changed-stripe count of a re-upload is against the one before it:
/// nothing for a subresource not seen before or hashed in another number of
/// stripes, and the newest hashes are the ones kept. (The map is the
/// process's; no other test names this texture.)
#[test]
fn changed_stripes_are_counted_against_the_last_upload() {
    let id = 0xf00d_0001;
    let up = |subs: &[(u32, &[u64])]| {
        let subs: Vec<(u32, Vec<u64>)> = subs.iter().map(|(s, h)| (*s, h.to_vec())).collect();
        stripe_changes(id, &subs)
    };
    assert_eq!(up(&[(0, &[1, 2, 3]), (1, &[])]), (0, 0), "first seen");
    assert_eq!(up(&[(0, &[1, 9, 3]), (1, &[])]), (1, 3));
    assert_eq!(up(&[(0, &[1, 9])]), (0, 0), "another number of stripes");
    assert_eq!(up(&[(0, &[1, 9]), (1, &[4])]), (0, 2));
    assert_eq!(up(&[(0, &[2, 8]), (1, &[4])]), (2, 3));
}

/// A tiled subresource's source size (`src.subresources[s].1`) can exceed
/// its linear pixel size (`Sub::bytes()`, reported in `hash_skipped_b`).
/// When every done subresource was skipped by hash, `finish_visit_out` must
/// not treat the alignment padding as an upload or stamp `last_upload_frame`
/// / `reup_count` (which would falsely coalesce a real write later in the
/// same frame).
#[test]
fn all_hash_skipped_tiled_subresource_does_not_bump_reup_or_coalesce() {
    let (t, card, a) = hashing();
    let cur = a.texture();
    let src_len = cur
        .desc
        .source
        .as_ref()
        .and_then(|s| s.subresources.first())
        .map(|s| s.1)
        .expect("source subresource 0");
    assert!(src_len > 1);
    // Simulate a previous upload in an earlier frame so `reup_count` is hot.
    lock(&a.uploaded).insert(0);
    a.reup_count.store(4, Relaxed);
    a.last_upload_frame.store(10, Relaxed);

    let item = BatchItem {
        id: a.texture_id(),
        t: a.clone(),
        cur,
        subs: vec![0],
        dirty: true,
        cur_frame: 42,
        prev_hashes: Some(vec![(0, 123)]),
        mode: Some(tex::HashMode::First),
        narrow: Vec::new(),
        prev_stripes: Vec::new(),
        offered: false,
        bypass: false,
    };
    let outcome = VisitOutcome {
        up: tex::Uploaded {
            not_done: Vec::new(),
            ring_full: false,
        },
        mode: Some(tex::HashMode::First),
        fresh_hashes: Vec::new(),
        hash_skipped: vec![0],
        // Strictly smaller than the tiled source length, as `Sub::bytes()` is.
        hash_skipped_b: src_len - 1,
        after_copy: 0,
        fresh_stripes: Vec::new(),
        narrow_bytes: 0,
        narrow_full_bytes: 0,
        part_subs: 0,
        part_saved: 0,
        part_dense: 0,
    };
    let (full, rest, homeless) = t.finish_visit_out(&*card, item, Ok(outcome));
    assert!(!full);
    assert!(rest.is_empty());
    assert!(!homeless);
    assert_eq!(a.last_upload_frame.load(Relaxed), 10);
    assert_eq!(a.reup_count.load(Relaxed), 4);
    assert!(!coalesces_now(&a));
}
