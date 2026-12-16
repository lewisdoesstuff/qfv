//! W42-2: the frame's upload budget (`VICTORY_VK_TEX_BUDGET_US`) on the
//! batched walk, and its round robin over `pending`. The budget is a test's
//! (`TEX_BUDGET_TEST`: over after so many batches), so the cuts do not hang
//! on the clock; batches are 4 textures (`TEX_BATCH_TEST`).

use super::*;

/// Runs `f` on the batched walk (2 threads), 4 textures a batch, with a
/// budget of `batches` batches a call (`None`: the env's, off in tests:
/// the frame counter never passes 600).
fn budgeted<R>(batches: Option<u32>, f: impl FnOnce() -> R) -> R {
    TEX_PAR_TEST.with(|c| c.set(Some(true)));
    TEX_PAR_THREADS_TEST.with(|c| c.set(Some(2)));
    TEX_BATCH_TEST.with(|c| c.set(Some(4)));
    TEX_BUDGET_TEST.with(|c| c.set(batches));
    let r = f();
    TEX_PAR_TEST.with(|c| c.set(None));
    TEX_PAR_THREADS_TEST.with(|c| c.set(None));
    TEX_BATCH_TEST.with(|c| c.set(None));
    TEX_BUDGET_TEST.with(|c| c.set(None));
    r
}

/// Twelve textures (ids in creation order) with the fake card hashing, so
/// the hook takes the batched walk.
fn twelve() -> (Arc<Textures>, Arc<FakeCard>, Vec<Arc<VkTexture>>) {
    let (t, card) = setup();
    card.hashing.store(true, Relaxed);
    let xs: Vec<_> = (1..=12)
        .map(|n| {
            t.get_or_create(key(n), &plain(256, 256, RGBA8, 2), addr(n))
                .expect("create")
        })
        .collect();
    for w in xs.windows(2) {
        assert!(w[0].texture_id() < w[1].texture_id());
    }
    (t, card, xs)
}

/// One release marking subresource 0 of `marked`, each texture in a frame
/// of its own as far as the frame coalescing goes.
fn release(t: &Textures, xs: &[Arc<VkTexture>], marked: &[&Arc<VkTexture>]) {
    for x in xs {
        x.last_upload_frame.store(u32::MAX, Relaxed);
    }
    let marks: Vec<_> = marked
        .iter()
        .map(|x| (x.texture_id(), sub_range(x, 0)))
        .collect();
    t.on_release_with(&rec(), &marks, &mut Vec::new());
}

/// Uploads staged for `x` so far.
fn uploads(card: &FakeCard, x: &VkTexture) -> usize {
    let image = x.texture().image.as_raw();
    card.uploads_to
        .lock()
        .unwrap()
        .iter()
        .filter(|(i, _)| *i == image)
        .count()
}

fn pending_len(t: &Textures) -> usize {
    lock(&t.table).pending.len()
}

/// (a) A budget of one batch a call: a release marking twelve textures
/// uploads the first batch (four) and defers the rest into `pending`; the
/// next releases take a batch each from there, until every texture is
/// uploaded exactly once. A budget spent before the first batch still
/// lets the frame's first call do one.
#[test]
fn the_batched_walk_stops_at_the_budget_after_a_batch_and_defers_the_rest() {
    for allowed in [1, 0] {
        budgeted(Some(allowed), || {
            let (t, card, xs) = twelve();
            let all: Vec<&Arc<VkTexture>> = xs.iter().collect();
            let stopped = t.counts.walk_stopped.load(Relaxed);
            release(&t, &xs, &all);
            let n = |card: &FakeCard| xs.iter().filter(|x| uploads(card, x) > 0).count();
            assert_eq!(n(&card), 4, "allowed {allowed}: one batch, then the stop");
            assert_eq!(pending_len(&t), 8, "the rest waits in `pending`");
            assert_eq!(t.counts.walk_stopped.load(Relaxed), stopped + 1);
            release(&t, &xs, &[]);
            assert_eq!(n(&card), 8);
            release(&t, &xs, &[]);
            assert_eq!(n(&card), 12);
            assert_eq!(pending_len(&t), 0);
            for x in &xs {
                assert_eq!(uploads(&card, x), 1, "each once");
            }
        });
    }
}

/// (b) Four low-id textures marked again at every release, a budget of
/// one batch (four) a call: the walk rotates through `pending` from where
/// the last budget stop left it, so the eight higher ids are all uploaded
/// within three releases. Popping from the front, the four marked ones
/// (deferred into `pending` at every stop) would be taken first every time
/// and ids 9-12 would wait forever.
#[test]
fn the_budgeted_walk_rotates_so_textures_behind_hot_low_ids_are_not_starved() {
    budgeted(Some(1), || {
        let (t, card, xs) = twelve();
        let all: Vec<&Arc<VkTexture>> = xs.iter().collect();
        let low: Vec<&Arc<VkTexture>> = xs[..4].iter().collect();
        release(&t, &xs, &all);
        for _ in 0..2 {
            release(&t, &xs, &low);
        }
        for (i, x) in xs.iter().enumerate().skip(4) {
            assert_eq!(uploads(&card, x), 1, "texture {} uploaded", i + 1);
        }
        // And the low ones keep their turn as the rotation comes round.
        let before: usize = xs[..4].iter().map(|x| uploads(&card, x)).sum();
        card.digests.lock().unwrap().insert(0, 7);
        for _ in 0..3 {
            release(&t, &xs, &low);
        }
        let after: usize = xs[..4].iter().map(|x| uploads(&card, x)).sum();
        assert!(after > before, "the marked low ids are visited again");
        assert!(lock(&t.table).budget_cursor > 0, "the cursor moved");
    });
}

/// (c) No budget (`=0`, or a frame before 601, as in every test): one
/// release uploads all twelve textures, three batches, and leaves nothing
/// waiting; the cursor is not used.
#[test]
fn with_no_budget_the_batched_walk_does_everything() {
    budgeted(None, || {
        let (t, card, xs) = twelve();
        let all: Vec<&Arc<VkTexture>> = xs.iter().collect();
        let stopped = t.counts.walk_stopped.load(Relaxed);
        release(&t, &xs, &all);
        for x in &xs {
            assert_eq!(uploads(&card, x), 1);
        }
        assert_eq!(pending_len(&t), 0);
        assert_eq!(t.counts.walk_stopped.load(Relaxed), stopped);
        assert_eq!(lock(&t.table).budget_cursor, 0);
        assert!(!WalkBudget::begin().on(), "no budget in a test's frames");
    });
}

/// H31: runs `f` with a test budget that never stops between batches (100 a
/// call) but stops a batch once `mid` of its turns started
/// (`TEX_BUDGET_MID_TEST`), on `threads` walk threads and the texture
/// claim pool (`pool`) or `vk-par`.
fn budgeted_mid<R>(mid: usize, threads: usize, pool: bool, f: impl FnOnce() -> R) -> R {
    TEX_PAR_THREADS_TEST.with(|c| c.set(Some(threads)));
    TEX_BUDGET_MID_TEST.with(|c| c.set(Some(mid)));
    crate::vk_tex::h31::TEX_POOL_TEST.with(|c| c.set(Some(pool)));
    let r = budgeted(Some(100), || {
        // `budgeted` set 2 threads; this test's count wins.
        TEX_PAR_THREADS_TEST.with(|c| c.set(Some(threads)));
        f()
    });
    TEX_BUDGET_MID_TEST.with(|c| c.set(None));
    crate::vk_tex::h31::TEX_POOL_TEST.with(|c| c.set(None));
    r
}

/// (d) H31, one walk thread (deterministic): a batch the budget stops after
/// two turns uploads two textures, and the rest (its two unstarted ones and
/// the eight it never took) wait in `pending`, the walk counted stopped;
/// the next walk starts at the lowest unstarted id (the cursor), so every
/// texture is uploaded exactly once within six releases, two a release.
#[test]
fn h31_a_batch_stops_mid_way_at_the_budget_and_the_rest_goes_first_next() {
    budgeted_mid(2, 1, true, || {
        let (t, card, xs) = twelve();
        let all: Vec<&Arc<VkTexture>> = xs.iter().collect();
        let n = |card: &FakeCard| xs.iter().filter(|x| uploads(card, x) > 0).count();
        let stopped = t.counts.walk_stopped.load(Relaxed);
        release(&t, &xs, &all);
        assert_eq!(n(&card), 2, "two turns, then the mid-batch stop");
        assert_eq!(uploads(&card, &xs[0]), 1);
        assert_eq!(uploads(&card, &xs[1]), 1);
        assert_eq!(pending_len(&t), 10, "the rest waits in `pending`");
        assert_eq!(t.counts.walk_stopped.load(Relaxed), stopped + 1);
        assert_eq!(
            lock(&t.table).budget_cursor,
            xs[2].texture_id().0,
            "the next walk starts at the first turn not started"
        );
        release(&t, &xs, &[]);
        assert_eq!(n(&card), 4);
        assert_eq!(uploads(&card, &xs[2]), 1, "the unstarted ones first");
        assert_eq!(uploads(&card, &xs[3]), 1);
        for _ in 0..4 {
            release(&t, &xs, &[]);
        }
        assert_eq!(n(&card), 12);
        assert_eq!(pending_len(&t), 0);
        for x in &xs {
            assert_eq!(uploads(&card, x), 1, "each once");
        }
    });
}

/// (e) H31: a budget already spent (`mid` 0) still starts the frame's first
/// turn, so every release makes progress; on the claim pool with several
/// threads (where a turn or two more may start in the race) every texture
/// is still uploaded exactly once and nothing is left waiting.
#[test]
fn h31_a_spent_budget_still_starts_one_turn_and_the_pool_uploads_each_once() {
    for (mid, threads, pool) in [(0, 1, true), (0, 3, true), (2, 3, true), (2, 3, false)] {
        budgeted_mid(mid, threads, pool, || {
            let (t, card, xs) = twelve();
            let all: Vec<&Arc<VkTexture>> = xs.iter().collect();
            let n = |card: &FakeCard| xs.iter().filter(|x| uploads(card, x) > 0).count();
            let mut last = 0;
            let mut first = true;
            for _ in 0..24 {
                release(&t, &xs, if first { &all } else { &[] });
                first = false;
                let now = n(&card);
                assert!(
                    now > last || now == 12,
                    "mid {mid} threads {threads} pool {pool}: progress ({last} -> {now})"
                );
                last = now;
                if now == 12 {
                    break;
                }
            }
            assert_eq!(n(&card), 12, "mid {mid} threads {threads} pool {pool}");
            assert_eq!(pending_len(&t), 0);
            for x in &xs {
                assert_eq!(uploads(&card, x), 1, "each once");
            }
        });
    }
}

/// (f) H31: with no budget, the walk on the claim pool and on `vk-par`
/// upload the same: every texture once, nothing waiting, in one release.
#[test]
fn h31_the_claim_pool_and_vk_par_walk_upload_the_same() {
    for pool in [true, false] {
        crate::vk_tex::h31::TEX_POOL_TEST.with(|c| c.set(Some(pool)));
        budgeted(None, || {
            TEX_PAR_THREADS_TEST.with(|c| c.set(Some(4)));
            let (t, card, xs) = twelve();
            let all: Vec<&Arc<VkTexture>> = xs.iter().collect();
            release(&t, &xs, &all);
            for x in &xs {
                assert_eq!(uploads(&card, x), 1, "pool {pool}");
            }
            assert_eq!(pending_len(&t), 0);
        });
        crate::vk_tex::h31::TEX_POOL_TEST.with(|c| c.set(None));
    }
}

/// `pop_pending`: without rotation the front, as ever; with it, from the
/// cursor on, wrapping round, each entry once, the cursor past the last.
#[test]
fn pop_pending_takes_the_front_or_rotates_from_the_cursor() {
    let make = || -> BTreeMap<TextureId, BTreeSet<u32>> {
        [3u32, 5, 9, 12]
            .into_iter()
            .map(|i| (TextureId(i), BTreeSet::from([i])))
            .collect()
    };
    let drain = |rotate: bool, mut cursor: u32| {
        let mut p = make();
        let mut order = Vec::new();
        while let Some((id, subs)) = pop_pending(&mut p, &mut cursor, rotate) {
            assert_eq!(subs, BTreeSet::from([id.0]));
            order.push(id.0);
        }
        (order, cursor)
    };
    assert_eq!(drain(false, 9).0, vec![3, 5, 9, 12]);
    assert_eq!(drain(true, 0), (vec![3, 5, 9, 12], 13));
    assert_eq!(drain(true, 6), (vec![9, 12, 3, 5], 6));
    assert_eq!(drain(true, 13), (vec![3, 5, 9, 12], 13));
    let mut p = make();
    let mut cursor = u32::MAX;
    p.insert(TextureId(u32::MAX), BTreeSet::new());
    assert_eq!(
        pop_pending(&mut p, &mut cursor, true).map(|e| e.0),
        Some(TextureId(u32::MAX))
    );
    assert_eq!(cursor, 0, "past the last id: from the front");
}
