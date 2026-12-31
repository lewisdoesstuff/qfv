//! The release hook: what is uploaded, what is kept for later, and in what
//! order.

use super::*;

// ---- the release hook ----

#[test]
fn the_hook_skips_unknown_or_forgotten_ids_and_counts_them() {
    let (t, card) = setup();
    let known = make(&t, 1);
    let gone = make(&t, 2);
    let (gone_id, gone_range) = (gone.texture_id(), sub_range(&gone, 0));
    drop(gone);
    t.release(&key(2), || {}, || {}, || {});
    // A third, released while a list still holds its Arc: the Weak is alive,
    // but a released texture must get no upload (its image dies at `last`,
    // which a later release's upload could outlive).
    let held = make(&t, 3);
    t.release(&key(3), || {}, || {}, || {});
    let dirty = [
        (TextureId(9999), Range::new(addr(1), 16)), // never made
        (gone_id, gone_range),                      // forgotten
        (held.texture_id(), sub_range(&held, 0)),   // released, list-held
        (known.texture_id(), sub_range(&known, 0)), // known
    ];
    let mut uploads = Vec::new();
    t.on_release_with(&rec(), &dirty, &mut uploads);
    let log = card.log();
    let ups: Vec<_> = log
        .iter()
        .filter(|op| matches!(op, Op::Upload { .. }))
        .collect();
    assert_eq!(
        ups,
        vec![&Op::Upload {
            id: known.texture_id(),
            subs: vec![0]
        }]
    );
    let c = t.counters();
    assert_eq!((c.hook_skips, c.hook_uploads), (3, 1));
    assert_eq!(uploads.len(), 1);
}

#[test]
fn the_hook_records_one_upload_per_texture_with_its_dirty_subresources() {
    let (t, card) = setup();
    let a = make(&t, 1);
    let b = make(&t, 2);
    *card.not_done.lock().unwrap() = vec![1];
    // Two ranges of one texture (mip 1, then mip 0), one of another, and a
    // second range of the first again: one call each, in order of first
    // appearance, subresources ascending without repeats.
    let dirty = [
        (a.texture_id(), sub_range(&a, 1)),
        (b.texture_id(), sub_range(&b, 0)),
        (a.texture_id(), sub_range(&a, 0)),
        (a.texture_id(), sub_range(&a, 1)),
    ];
    let mut uploads = vec![Ticket(1)];
    t.on_release_with(&rec(), &dirty, &mut uploads);
    let ups: Vec<_> = card
        .log()
        .into_iter()
        .filter(|op| matches!(op, Op::Upload { .. }))
        .collect();
    assert_eq!(
        ups,
        vec![
            Op::Upload {
                id: a.texture_id(),
                subs: vec![0, 1]
            },
            Op::Upload {
                id: b.texture_id(),
                subs: vec![0]
            },
        ]
    );
    // The tickets were appended to the release's, not replaced.
    assert_eq!(
        uploads,
        vec![Ticket(1), Ticket(1000 + a.id()), Ticket(1000 + b.id())]
    );
    // `record_upload` said subresource 1 was not done, for both calls.
    let c = t.counters();
    assert_eq!((c.hook_uploads, c.hook_not_done, c.hook_skips), (2, 2, 0));
    assert_eq!(
        card.violations.load(Relaxed),
        0,
        "no lock of ours held in the card call"
    );
}

// ---- WP-M20b: texture-source guards ----

/// The guard calls (guard, re-arm, unguard); the initial marks are
/// [`src_marks`].
pub(super) fn src_ops(card: &FakeCard) -> Vec<SrcOp> {
    card.src_ops
        .lock()
        .unwrap()
        .iter()
        .filter(|o| !matches!(o, SrcOp::Mark { .. }))
        .cloned()
        .collect()
}

fn src_marks(card: &FakeCard) -> Vec<SrcOp> {
    card.src_ops
        .lock()
        .unwrap()
        .iter()
        .filter(|o| matches!(o, SrcOp::Mark { .. }))
        .cloned()
        .collect()
}

/// The source bytes of a texture: the sum of its subresources.
fn source_bytes(t: &VkTexture) -> u64 {
    let cur = t.texture();
    let s = cur.desc.source.as_ref().expect("a source");
    s.subresources.iter().map(|r| r.1).sum()
}

/// Position of the first log entry that satisfies `f`.
pub(super) fn pos(card: &FakeCard, f: impl Fn(&Op) -> bool) -> usize {
    card.log().iter().position(f).expect("in the log")
}

/// A texture with a source is guarded at create (only then: a refusal by the
/// card is counted as nothing). A Release ends the guard, before the
/// release's `submitted()`; a texture dropped without one is unguarded at its
/// retire.
#[test]
fn a_texture_source_is_guarded_at_create_and_unguarded_at_release_or_retire() {
    let (t, card) = setup();
    let a = make(&t, 1);
    let id = a.texture_id();
    assert_eq!(
        src_ops(&card),
        vec![SrcOp::Guard {
            id,
            subresources: 2
        }]
    );
    assert_eq!(t.counters().src_guarded, 1);

    // The card says it is not class B: created all the same, not counted.
    card.guard_ok.store(false, Relaxed);
    let other = make(&t, 3);
    card.guard_ok.store(true, Relaxed);
    assert_eq!(t.counters().src_guarded, 1);

    drop(a);
    assert!(t.release(&key(1), || {}, || {}, || {}));
    let ops = src_ops(&card);
    let unguards: Vec<usize> = ops
        .iter()
        .filter_map(|o| match o {
            SrcOp::Unguard { id: i, at } if *i == id => Some(*at),
            _ => None,
        })
        .collect();
    assert_eq!(unguards.len(), 2, "at Release, and again at the retire");
    assert!(
        unguards[0] <= pos(&card, |o| *o == Op::Submitted),
        "the guard ends in Release's step 1b, before `submitted()`"
    );
    assert!(unguards[1] <= pos(&card, |o| matches!(o, Op::Retire { id: i, .. } if *i == id)));
    assert_eq!(t.counters().src_unguarded, 1);

    // Dropped without a Release (its frontend entry gone, as in a creation
    // that lost a race): the retire unguards it.
    let loose = other.texture_id();
    t.clear_slots_for_test();
    drop(other);
    assert_eq!(t.drain_dead(), 1);
    assert!(
        src_ops(&card).contains(&SrcOp::Unguard {
            id: loose,
            at: pos(
                &card,
                |o| matches!(o, Op::Retire { id: i, .. } if *i == loose)
            )
        }),
        "{:?}",
        src_ops(&card)
    );
    assert_eq!(card.violations.load(Relaxed), 0);
}

/// A texture without a source (a buffer-like, not addressable) is not guarded.
#[test]
fn a_texture_without_a_source_is_not_guarded() {
    let (t, card) = setup();
    // The depth array run 1000 logged: no source (`Planes`).
    let depth = Desc {
        depth_or_array_size: 6,
        flags: 2_150_629_382,
        ..plain(128, 128, 53, 1)
    };
    let d = t.get_or_create(key(5), &depth, addr(5)).expect("create");
    assert!(d.texture().desc.source.is_none());
    assert!(src_ops(&card).is_empty(), "{:?}", src_ops(&card));
    let c = t.counters();
    assert_eq!((c.src_guarded, c.src_rearms), (0, 0));
    assert_eq!((c.initial_marks, c.initial_mark_bytes), (0, 0), "no source");
    assert!(src_marks(&card).is_empty());
}

/// WP-M20b, the run 1120 hole: a vk texture is made lazily, at its first use,
/// so the title may have written its source long before: DirectStorage
/// loads, CPU fills, the Bink planes. Nothing else would ever upload those
/// bytes (the zero-filled image waits for a write that never comes). The
/// create marks the whole source, after the guard (a store racing the create
/// faults and marks again) and after the texture is findable by id (a hook
/// call on another thread finds it), and counts it. The next submission's
/// plan names every subresource, and the hook uploads all of them before the
/// list's own work, with no later write.
#[test]
fn a_texture_made_over_bytes_the_title_wrote_earlier_is_uploaded_whole_at_the_next_release() {
    let (t, card) = setup();
    let a = make(&t, 1); // a 256x256 RGBA8 of two mips, class A source
    let id = a.texture_id();
    let total = source_bytes(&a);
    assert_eq!(
        src_marks(&card),
        vec![SrcOp::Mark {
            id,
            bytes: total,
            found: true
        }]
    );
    assert!(
        matches!(
            card.src_ops.lock().unwrap()[..],
            [SrcOp::Guard { .. }, SrcOp::Mark { .. }]
        ),
        "guard first, then mark: {:?}",
        card.src_ops.lock().unwrap()
    );
    let c = t.counters();
    assert_eq!((c.initial_marks, c.initial_mark_bytes), (1, total));

    // The next submission: the plan drains the mark, the hook uploads, the
    // list's work follows. No write anywhere.
    let plan = card.engine.begin_submission(1, &[]);
    assert_eq!(
        plan.dirty_textures.iter().map(|d| d.0).collect::<Vec<_>>(),
        vec![id]
    );
    t.on_release_with(&rec(), &plan.dirty_textures, &mut Vec::new());
    card.push(Op::ListWork);
    assert_eq!(
        card.log(),
        vec![
            Op::Create(id),
            Op::Upload {
                id,
                subs: vec![0, 1]
            },
            Op::ListWork
        ],
        "every subresource, before the list"
    );
    // Once: nothing more is marked.
    assert!(
        card.engine
            .begin_submission(2, &[])
            .dirty_textures
            .is_empty()
    );

    // A source the engine does not guard (the card says not class B) is
    // marked all the same.
    card.guard_ok.store(false, Relaxed);
    let b = make(&t, 2);
    assert_eq!(t.counters().src_guarded, 1);
    assert_eq!(t.counters().initial_marks, 2);
    let plan = card.engine.begin_submission(3, &[]);
    assert_eq!(
        plan.dirty_textures.iter().map(|d| d.0).collect::<Vec<_>>(),
        vec![b.texture_id()]
    );
    assert_eq!(card.violations.load(Relaxed), 0);
}

/// WP-M20b: a subresource with a page nothing maps is not retried at every
/// hook (a streamed texture's unmapped finer mips: tens of thousands of
/// textures); it is counted, and xmem's map of its pages (a mark) uploads it.
/// One on a page the card owns stays in the retry set (those pages come back
/// to the CPU with no map event).
#[test]
fn an_unmapped_subresource_is_dropped_from_the_retry_set_and_a_map_mark_uploads_it() {
    let (t, card) = setup();
    let a = make(&t, 1); // two mips
    let id = a.texture_id();
    let uploads = |card: &FakeCard| {
        card.log()
            .into_iter()
            .filter_map(|o| match o {
                Op::Upload { id: i, subs } if i == id => Some(subs),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    // Subresource 1 has an unmapped page: the upload says not done for it.
    *card.not_done.lock().unwrap() = vec![1];
    card.unmapped_subs.lock().unwrap().insert(1);
    let plan = card.engine.begin_submission(1, &[]);
    t.on_release_with(&rec(), &plan.dirty_textures, &mut Vec::new());
    assert_eq!(uploads(&card), vec![vec![0, 1]]);
    let c = t.counters();
    assert_eq!((c.hook_not_done, c.dropped_unmapped), (1, 1));
    assert!(t.table.lock().unwrap().pending.is_empty(), "not kept");
    // Later releases, no new mark: not tried again.
    for _ in 0..3 {
        t.on_release_with(&rec(), &[], &mut Vec::new());
    }
    assert_eq!(uploads(&card).len(), 1);
    assert_eq!(t.counters().hook_not_done, 1);

    // The title maps its pages: xmem's `mapped()` marks the texture over the
    // address; the next hook uploads it.
    card.unmapped_subs.lock().unwrap().clear();
    card.not_done.lock().unwrap().clear();
    card.engine.mark_textures(sub_range(&a, 1));
    let plan = card.engine.begin_submission(2, &[]);
    t.on_release_with(&rec(), &plan.dirty_textures, &mut Vec::new());
    assert_eq!(uploads(&card), vec![vec![0, 1], vec![1]]);

    // A card-owned subresource (not done, not unmapped) is kept and retried.
    *card.not_done.lock().unwrap() = vec![1];
    card.engine.mark_textures(sub_range(&a, 1));
    let plan = card.engine.begin_submission(3, &[]);
    t.on_release_with(&rec(), &plan.dirty_textures, &mut Vec::new());
    assert_eq!(
        t.table.lock().unwrap().pending.get(&id).map(|s| s.len()),
        Some(1)
    );
    t.on_release_with(&rec(), &[], &mut Vec::new());
    assert_eq!(uploads(&card).len(), 4, "retried by id");
    assert_eq!(t.counters().dropped_unmapped, 1);
}

/// WP-M20b: a first upload bigger than the staging ring comes back partly not
/// done. The rest is kept by id and finished by later hooks, each
/// subresource once, and nothing is left when it is done.
#[test]
fn a_first_upload_bigger_than_the_ring_is_finished_by_later_releases() {
    let (t, card) = setup();
    *card.ring_limit.lock().unwrap() = Some(1);
    let a = t
        .get_or_create(key(1), &plain(256, 256, RGBA8, 4), addr(1))
        .expect("create");
    let id = a.texture_id();
    let plan = card.engine.begin_submission(1, &[]);
    t.on_release_with(&rec(), &plan.dirty_textures, &mut Vec::new());
    // Later releases carry nothing new: the leftovers are retried by id.
    for _ in 0..5 {
        t.on_release_with(&rec(), &[], &mut Vec::new());
    }
    let ups: Vec<Vec<u32>> = card
        .log()
        .into_iter()
        .filter_map(|o| match o {
            Op::Upload { id: i, subs } if i == id => Some(subs),
            _ => None,
        })
        .collect();
    assert_eq!(ups, vec![vec![0], vec![1], vec![2], vec![3]], "each once");
    let c = t.counters();
    assert_eq!((c.hook_uploads, c.hook_not_done), (4, 3 + 2 + 1));
    // The pending set is empty: a fifth call found nothing to do.
    assert!(t.table.lock().unwrap().pending.is_empty());
}

/// The hook guards each dirty texture's source again **before** it reads any
/// byte of it: the card sees the re-arm before the upload, for a texture
/// whose range hits no subresource too (the units a fault opened must go back
/// on whatever came of it). An id nothing knows gets none, and nor does a
/// retry of subresources an earlier call left.
#[test]
fn the_hook_guards_a_texture_again_before_it_reads_its_bytes() {
    let (t, card) = setup();
    let a = make(&t, 1);
    let b = make(&t, 2);
    let (ia, ib) = (a.texture_id(), b.texture_id());
    let far = Range::new(addr(2) + 0x800_0000, 16); // inside no subresource
    *card.not_done.lock().unwrap() = vec![1];
    let dirty = [
        (TextureId(9999), Range::new(addr(1), 16)), // never made
        (ia, sub_range(&a, 0)),
        (ib, far),
    ];
    t.on_release_with(&rec(), &dirty, &mut Vec::new());
    let rearms: Vec<(TextureId, usize)> = src_ops(&card)
        .iter()
        .filter_map(|o| match o {
            SrcOp::Rearm { id, at } => Some((*id, *at)),
            _ => None,
        })
        .collect();
    assert_eq!(
        rearms.iter().map(|r| r.0).collect::<Vec<_>>(),
        vec![ia, ib],
        "one for each dirty texture, none for the unknown id"
    );
    let upload_a = pos(&card, |o| matches!(o, Op::Upload { id, .. } if *id == ia));
    assert!(
        rearms[0].1 <= upload_a,
        "the re-arm of a came after its upload began: {rearms:?} vs {upload_a}"
    );
    assert!(
        !card
            .log()
            .iter()
            .any(|o| matches!(o, Op::Upload { id, .. } if *id == ib)),
        "the far range hit nothing"
    );
    assert_eq!(t.counters().src_rearms, 2);

    // The retry of the subresource a's upload left (not done): no re-arm.
    t.on_release_with(&rec(), &[], &mut Vec::new());
    assert_eq!(t.counters().src_rearms, 2);
    assert!(
        card.log()
            .iter()
            .filter(|o| matches!(o, Op::Upload { id, .. } if *id == ia))
            .count()
            >= 2,
        "a's leftover was retried"
    );
    assert_eq!(card.violations.load(Relaxed), 0);
}

/// H32 (`VICTORY_VK_TEX_REARM_OPT`): the batched walk re-arms a batch's
/// dirty textures at once, on the walk's thread, before any turn of the
/// batch reads a byte (none of their uploads comes before it), and the
/// turns do not re-arm them again; an id the walk does not know gets none.
/// A later retry of a leftover subresource re-arms nothing, as before.
#[test]
fn a_batch_is_re_armed_at_once_before_any_of_its_uploads() {
    let (t, card) = setup();
    card.hashing.store(true, Relaxed);
    card.batch_rearm.store(true, Relaxed);
    let a = make(&t, 1);
    let b = make(&t, 2);
    let (ia, ib) = (a.texture_id(), b.texture_id());
    *card.not_done.lock().unwrap() = vec![1];
    let dirty = [
        (TextureId(9999), Range::new(addr(1), 16)), // never made
        (ia, sub_range(&a, 0)),
        (ib, sub_range(&b, 0)),
    ];
    let before = card.log().len();
    t.on_release_with(&rec(), &dirty, &mut Vec::new());
    let batches = card.rearm_batches.lock().unwrap().clone();
    let mut all: Vec<TextureId> = batches.iter().flat_map(|b| b.0.clone()).collect();
    all.sort_by_key(|i| i.0);
    let mut want = vec![ia, ib];
    want.sort_by_key(|i| i.0);
    assert_eq!(
        all, want,
        "each dirty texture once, in a batch: {batches:?}"
    );
    let log = card.log();
    for (ids, at) in &batches {
        for id in ids {
            if let Some(k) = log
                .iter()
                .enumerate()
                .skip(before)
                .find(|(_, o)| matches!(o, Op::Upload { id: i, .. } if i == id))
                .map(|(k, _)| k)
            {
                assert!(
                    *at <= k,
                    "{id:?} uploaded at {k} before its batch re-arm at {at}"
                );
            }
        }
    }
    let rearms = |card: &FakeCard| {
        src_ops(card)
            .iter()
            .filter(|o| matches!(o, SrcOp::Rearm { .. }))
            .count()
    };
    assert_eq!(rearms(&card), 2, "no second re-arm in the turns");
    assert_eq!(t.counters().src_rearms, 2);
    // A retry of what was left: no re-arm, batched or not.
    t.on_release_with(&rec(), &[], &mut Vec::new());
    assert_eq!(rearms(&card), 2);
    assert_eq!(t.counters().src_rearms, 2);
    assert_eq!(card.violations.load(Relaxed), 0);
}

#[test]
fn the_hook_takes_no_lock_that_is_taken_before_st_and_calls_nothing_that_takes_st() {
    let (t, card) = setup();
    let a = make(&t, 1);
    let dirty = vec![
        (a.texture_id(), sub_range(&a, 0)),
        (TextureId(4242), Range::new(addr(1), 16)), // unknown: the skip path too
    ];
    card.log.lock().unwrap().clear();
    // As the submitter runs it: `st` is held (and is not re-entrant), and so
    // are the locks that are taken before `st` (the backend's addr RwLock,
    // images, views, the arena glue's state), and the dead queue's.
    let _st = card.st.lock().unwrap();
    let _addr = card.addr.write().unwrap();
    let _images = card.images.lock().unwrap();
    let _views = card.views.lock().unwrap();
    let _arena = card.arena_state.lock().unwrap();
    let _dead = t.dead.q.lock().unwrap();
    let t2 = t.clone();
    let uploads = within("the release hook body", move || {
        let mut uploads = Vec::new();
        t2.on_release_with(&rec(), &dirty, &mut uploads);
        uploads
    });
    assert_eq!(uploads.len(), 1);
    // The card saw one record_upload and nothing else: no create, no
    // retire, no submitted.
    assert_eq!(
        card.log(),
        vec![Op::Upload {
            id: a.texture_id(),
            subs: vec![0]
        }]
    );
    assert_eq!(card.violations.load(Relaxed), 0);
}

#[test]
fn a_creation_in_progress_does_not_hold_the_table_the_hook_takes() {
    let (t, card) = setup();
    let a = make(&t, 1);
    card.hold_create.store(true, Relaxed);
    card.creating.store(false, Relaxed);
    let t2 = t.clone();
    let maker = std::thread::spawn(move || make(&t2, 2));
    while !card.creating.load(Relaxed) {
        std::thread::sleep(Duration::from_millis(1));
    }
    // `tex::create` is under way for texture 2 (a slow one, outside any
    // lock): the hook (which runs under `st`) still gets through for 1.
    let (t3, dirty) = (t.clone(), vec![(a.texture_id(), sub_range(&a, 0))]);
    within("the hook during a creation", move || {
        let mut uploads = Vec::new();
        t3.on_release_with(&rec(), &dirty, &mut uploads);
    });
    assert!(t.by_id(a.texture_id()).is_some());
    card.hold_create.store(false, Relaxed);
    maker.join().unwrap();
    assert_eq!(
        card.violations.load(Relaxed),
        0,
        "create ran with the table held"
    );
}

#[test]
fn a_not_done_subresource_is_uploaded_at_the_next_release() {
    let (t, card) = setup();
    let a = make(&t, 1);
    let id = a.texture_id();
    let both = [(id, sub_range(&a, 0)), (id, sub_range(&a, 1))];
    *card.not_done.lock().unwrap() = vec![1];
    t.on_release_with(&rec(), &both, &mut Vec::new());
    // The next release has nothing dirty and the page is mapped now: the
    // subresource that was left is done.
    card.not_done.lock().unwrap().clear();
    t.on_release_with(&rec(), &[], &mut Vec::new());
    // And only once.
    t.on_release_with(&rec(), &[], &mut Vec::new());
    let ups: Vec<_> = card
        .log()
        .into_iter()
        .filter(|op| matches!(op, Op::Upload { .. }))
        .collect();
    assert_eq!(
        ups,
        vec![
            Op::Upload {
                id,
                subs: vec![0, 1]
            },
            Op::Upload { id, subs: vec![1] },
        ]
    );
    let c = t.counters();
    assert_eq!((c.hook_uploads, c.hook_not_done, c.hook_skips), (2, 1, 0));
}

#[test]
fn a_pending_subresource_is_merged_with_the_next_dirty_list_in_one_call() {
    let (t, card) = setup();
    let a = make(&t, 1);
    let id = a.texture_id();
    *card.not_done.lock().unwrap() = vec![1];
    t.on_release_with(&rec(), &[(id, sub_range(&a, 1))], &mut Vec::new());
    card.not_done.lock().unwrap().clear();
    // This release dirties subresource 0; 1 comes along, ascending.
    t.on_release_with(&rec(), &[(id, sub_range(&a, 0))], &mut Vec::new());
    assert_eq!(
        card.log().last(),
        Some(&Op::Upload {
            id,
            subs: vec![0, 1]
        })
    );
    assert_eq!(t.counters().hook_uploads, 2);
}

#[test]
fn a_release_drops_the_pending_subresources() {
    let (t, card) = setup();
    let a = make(&t, 1);
    let id = a.texture_id();
    *card.not_done.lock().unwrap() = vec![0, 1];
    t.on_release_with(&rec(), &[(id, sub_range(&a, 0))], &mut Vec::new());
    card.not_done.lock().unwrap().clear();
    t.release(&key(1), || {}, || {}, || {});
    let before = card.log().len();
    // The texture is gone (a list still holds it): no upload, and no skip
    // counted for ids nobody dirtied.
    t.on_release_with(&rec(), &[], &mut Vec::new());
    assert!(
        !card.log()[before..]
            .iter()
            .any(|op| matches!(op, Op::Upload { .. }))
    );
    assert_eq!(t.counters().hook_skips, 0);
    drop(a);
}

// ---- WP-M23b: a full staging ring stops the release hook's walk ----

/// The ids with something still pending, with what is pending (id order).
pub(super) fn pending_of(t: &Textures) -> Vec<(u32, Vec<u32>)> {
    let table = t.table.lock().unwrap();
    let mut v: Vec<(u32, Vec<u32>)> = table
        .pending
        .iter()
        .map(|(id, s)| (id.0, s.iter().copied().collect()))
        .collect();
    v.sort();
    v
}

/// The uploads the card was given, in order, as `(id, subresources)`.
pub(super) fn uploads_of(card: &FakeCard) -> Vec<(u32, Vec<u32>)> {
    card.log()
        .into_iter()
        .filter_map(|o| match o {
            Op::Upload { id, subs } if !subs.is_empty() => Some((id.0, subs)),
            _ => None,
        })
        .collect()
}

/// The first release after `n` textures were made: their initial marks.
pub(super) fn first_release(t: &Textures, card: &FakeCard, frame: u32) {
    let plan = card.engine.begin_submission(frame, &[]);
    t.on_release_with(&rec(), &plan.dirty_textures, &mut Vec::new());
}

/// Run 1139's storm in miniature (48,644 refusals): the ring has room for 3
/// of 12 two-subresource textures. The walk used to call `record_upload`
/// (and then `unmapped`) for all 12; it must stop at the first refusal, keep
/// the other textures' subresources pending, and a later release with room
/// uploads each of them once.
#[test]
fn a_full_ring_stops_the_walk_and_the_rest_waits_untouched() {
    let (t, card) = setup();
    let made: Vec<_> = (1..=12).map(|n| make(&t, n)).collect();
    let ids: Vec<u32> = made.iter().map(|m| m.texture_id().0).collect();
    *card.ring_room.lock().unwrap() = Some(6); // three textures' worth
    first_release(&t, &card, 1);

    // Three whole textures, then the fourth is refused: four calls, not twelve.
    let calls = card.upload_calls.load(Relaxed);
    eprintln!(
        "walk: {calls} record_upload calls, {} unmapped calls for 12 pending and a ring of 3",
        card.unmapped_calls.load(Relaxed)
    );
    assert!(
        calls <= 4,
        "{calls} record_upload calls for a ring that holds 3"
    );
    assert_eq!(card.ring_refusals.load(Relaxed), 1);
    assert!(
        card.unmapped_calls.load(Relaxed) <= 1,
        "the unvisited textures were not asked about unmapped pages ({})",
        card.unmapped_calls.load(Relaxed)
    );
    let done: Vec<u32> = uploads_of(&card).iter().map(|u| u.0).collect();
    assert_eq!(done, ids[..3], "the oldest first");

    // Nothing was lost: the refused texture and the eight unvisited ones wait
    // with both their subresources.
    let waiting: Vec<(u32, Vec<u32>)> = ids[3..].iter().map(|&i| (i, vec![0, 1])).collect();
    assert_eq!(pending_of(&t), waiting);
    let c = t.counters();
    assert_eq!((c.walk_stopped, c.walk_skipped), (1, 8));

    // Every dirty texture was guarded again, visited or not.
    let rearmed: std::collections::BTreeSet<u32> = card
        .src_ops
        .lock()
        .unwrap()
        .iter()
        .filter_map(|o| match o {
            SrcOp::Rearm { id, .. } => Some(id.0),
            _ => None,
        })
        .collect();
    assert_eq!(rearmed.len(), 12, "{rearmed:?}");

    // A later release with room uploads each remaining subresource once.
    *card.ring_room.lock().unwrap() = None;
    t.on_release_with(&rec(), &[], &mut Vec::new());
    let mut per: std::collections::BTreeMap<u32, Vec<u32>> = Default::default();
    for (id, subs) in uploads_of(&card) {
        per.entry(id).or_default().extend(subs);
    }
    for id in &ids {
        assert_eq!(per[id], vec![0, 1], "texture {id}: each subresource once");
    }
    assert!(pending_of(&t).is_empty());
    drop(made);
}

/// The texture that was refused is the first one tried next time (ascending
/// id, as before), not starved behind newer ones.
#[test]
fn the_refused_texture_goes_first_next_time() {
    let (t, card) = setup();
    let made: Vec<_> = (1..=6).map(|n| make(&t, n)).collect();
    let ids: Vec<u32> = made.iter().map(|m| m.texture_id().0).collect();
    *card.ring_room.lock().unwrap() = Some(3); // one and a half textures
    first_release(&t, &card, 1);
    // Texture 1 whole, texture 2 half (sub 0), refused on sub 1.
    assert_eq!(
        uploads_of(&card),
        vec![(ids[0], vec![0, 1]), (ids[1], vec![0])]
    );
    assert_eq!(pending_of(&t)[0], (ids[1], vec![1]), "the refused is first");
    // Room for two more subresources: texture 2's rest, then texture 3's first.
    *card.ring_room.lock().unwrap() = Some(2);
    t.on_release_with(&rec(), &[], &mut Vec::new());
    let next: Vec<(u32, Vec<u32>)> = uploads_of(&card).into_iter().skip(2).collect();
    assert_eq!(next, vec![(ids[1], vec![1]), (ids[2], vec![0])]);
    drop(made);
}

/// No texture waits forever: with one texture's room per release and a new
/// texture arriving every release, the first five textures are all uploaded
/// within five releases of the start, in id order.
#[test]
fn an_old_pending_texture_is_uploaded_within_a_bounded_number_of_releases() {
    let (t, card) = setup();
    let mut keep = Vec::new();
    let first: Vec<_> = (1..=5).map(|n| make(&t, n)).collect();
    let first_ids: Vec<u32> = first.iter().map(|m| m.texture_id().0).collect();
    *card.ring_room.lock().unwrap() = Some(0);
    first_release(&t, &card, 1); // refused at once; all five pending
    assert_eq!(pending_of(&t).len(), 5);
    for round in 0..5u64 {
        // A newer texture arrives, with its own dirty range, every release.
        keep.push(make(&t, 100 + round));
        *card.ring_room.lock().unwrap() = Some(2);
        let plan = card.engine.begin_submission(2 + round as u32, &[]);
        t.on_release_with(&rec(), &plan.dirty_textures, &mut Vec::new());
    }
    let done: Vec<u32> = uploads_of(&card).iter().map(|u| u.0).collect();
    assert_eq!(done, first_ids, "the first five, oldest first, none passed");
    drop((first, keep));
}

/// Hybrid B3 (`VICTORY_HYBRID_GEOM_DECOMMIT`): only sampled-only, tiled,
/// block-compressed (BC1–BC7) textures `>= 64 KiB` with `first_level == 0`
/// and zero prior re-uploads/aliasing/staleness are eligible for post-upload
/// host `MEM_DECOMMIT`.
#[test]
fn host_decommit_eligibility_rejects_unsafe_textures_and_accepts_bc_tiled() {
    use super::super::visit::{MIN_HOST_DECOMMIT_BYTES, host_decommit_eligible, is_bc_format};

    // BC1..BC5 (70..=84) and BC6H..BC7 (94..=99) accepted.
    for dxgi in (70..=84).chain(94..=99) {
        assert!(is_bc_format(dxgi), "BC dxgi={dxgi} must be accepted");
    }
    // Uncompressed / ramp / Bink2 R8 / HDR / depth formats rejected.
    for dxgi in [0u32, 2, 10, 28, 40, 45, 54, 61, 65, 87, 91, 100] {
        assert!(!is_bc_format(dxgi), "non-BC dxgi={dxgi} must be rejected");
    }

    let (t, card) = setup();
    let pool = crate::vk_arenas::PLACEHOLDER_FLOOR + 0x4000_0000;
    card.glue
        .on_reserved(pool as usize, (16 * MIB) as usize, 0x404, 0x2040_2000);
    let bc7_desc = Desc {
        layout: 0x100 | 9,        // SW_64KB_D (tiled, non-zero)
        ..plain(512, 512, 98, 2)  // DXGI_FORMAT_BC7_UNORM
    };
    let ok_tex = t
        .get_or_create(TexKey::Resource(0x1000), &bc7_desc, pool)
        .expect("create BC7 tiled ClassB");
    assert_eq!(ok_tex.source_class(), SourceClass::ClassB);
    let cur = ok_tex.texture();
    let src = cur.desc.source.as_ref().expect("source");
    let extent = src
        .subresources
        .iter()
        .map(|&(o, n)| o.saturating_add(n))
        .max()
        .unwrap_or(0);
    assert!(extent >= MIN_HOST_DECOMMIT_BYTES);
    assert!(src.tiling != 0);
    assert!(
        host_decommit_eligible(&ok_tex, &cur, src, extent),
        "sampled-only tiled BC7 >=64 KiB ClassB must be eligible"
    );

    // Small (< 64 KiB) rejected.
    assert!(!host_decommit_eligible(
        &ok_tex,
        &cur,
        src,
        MIN_HOST_DECOMMIT_BYTES - 1
    ));

    // LINEAR (tiling == 0, e.g. Bink2) rejected.
    let mut linear_src = src.clone();
    linear_src.tiling = 0;
    assert!(!host_decommit_eligible(&ok_tex, &cur, &linear_src, extent));

    // Re-uploaded / dynamic texture rejected.
    ok_tex.reup_count.store(1, Relaxed);
    assert!(!host_decommit_eligible(&ok_tex, &cur, src, extent));
    ok_tex.reup_count.store(0, Relaxed);

    // Superseded / stale / swap_maybe rejected.
    ok_tex.superseded.store(true, Relaxed);
    assert!(!host_decommit_eligible(&ok_tex, &cur, src, extent));
    ok_tex.superseded.store(false, Relaxed);
    ok_tex.swap_maybe.store(true, Relaxed);
    assert!(!host_decommit_eligible(&ok_tex, &cur, src, extent));
    ok_tex.swap_maybe.store(false, Relaxed);
    *lock(&ok_tex.stale) = true;
    assert!(!host_decommit_eligible(&ok_tex, &cur, src, extent));
    *lock(&ok_tex.stale) = false;

    // Already decommitted rejected.
    ok_tex.host_decommitted.store(true, Release);
    assert!(!host_decommit_eligible(&ok_tex, &cur, src, extent));

    // Non-BC (RGBA8) rejected.
    let rgba = t
        .get_or_create(
            TexKey::Resource(0x2000),
            &Desc {
                layout: 0x100 | 9,
                ..plain(512, 512, RGBA8, 2)
            },
            pool + 0x20_0000,
        )
        .expect("create RGBA8");
    let rgba_cur = rgba.texture();
    let rgba_src = rgba_cur.desc.source.as_ref().unwrap();
    assert!(!host_decommit_eligible(
        &rgba,
        &rgba_cur,
        rgba_src,
        256 * 1024
    ));

    // Render target rejected.
    let rt = t
        .get_or_create(
            TexKey::Resource(0x3000),
            &Desc {
                flags: RENDER_TARGET,
                layout: 0x100 | 9,
                ..plain(512, 512, 98, 1)
            },
            pool + 0x40_0000,
        )
        .expect("create RT");
    let rt_cur = rt.texture();
    assert!(!rt.sampled_only);
    assert!(!host_decommit_eligible(&rt, &rt_cur, src, 256 * 1024));

    // Non-ClassB non-handle texture (Class A) rejected.
    card.glue
        .on_reserved(addr(4) as usize, (16 * MIB) as usize, 0x2004, 0x3000);
    card.glue
        .on_committed(addr(4) as usize, (16 * MIB) as usize);
    let class_a = t
        .get_or_create(TexKey::Resource(0x4000), &bc7_desc, addr(4))
        .expect("create ClassA");
    assert_eq!(class_a.source_class(), SourceClass::TitleWatched);
    let ca_cur = class_a.texture();
    let ca_src = ca_cur.desc.source.as_ref().unwrap();
    assert!(!host_decommit_eligible(&class_a, &ca_cur, ca_src, extent));
}

/// Hybrid B3 invariant: once a texture's host backing is marked
/// `host_decommitted`, `queue_swap` refuses shrinks (so `prepare_grow` can
/// never later read decommitted host pages), while GPU-to-GPU relocate (`mv`)
/// remains allowed.
#[test]
fn host_decommitted_texture_never_shrinks_so_prepare_grow_never_reads_decommitted_host() {
    let (t, card) = setup();
    let tex = make(&t, 1);
    let id = tex.texture_id();
    tex.host_decommitted.store(true, Release);

    // Shrink (`to > from`, `mv = false`) MUST be skipped.
    let mut batch = SwapBatch::new(true);
    let shrink = t.queue_swap(&*card, id, 1, 64 * 1024, false, &mut batch);
    assert!(
        matches!(shrink, Started::Skipped),
        "host_decommitted texture must never be shrunk"
    );

    // Relocate (`to == from`, `mv = true`) is GPU-to-GPU and remains allowed.
    let mut batch_mv = SwapBatch::new(true);
    let mv = t.queue_swap(&*card, id, 0, 0, true, &mut batch_mv);
    assert!(
        matches!(mv, Started::Yes),
        "GPU-to-GPU relocate must remain allowed on host_decommitted texture"
    );
}

/// Hybrid B3 invariant: if `mips::level_image` is called on a `mips::loaded`
/// BC7 texture whose host memory was post-upload `MEM_DECOMMIT`ed, it reads
/// the level back from the uploaded `VkImage` (`TexCard::read_image_level`)
/// instead of returning `None` (preventing run 3191 `0x142e78200` crashes).
#[test]
fn decommitted_bc7_level_image_recovers_via_card_readback() {
    struct ReadbackCard {
        inner: FakeCard,
        level0: Vec<u8>,
    }
    impl TexCard for ReadbackCard {
        fn create(
            &self,
            id: TextureId,
            desc: &tex::TextureDesc,
            present: Option<&[bool]>,
        ) -> Result<tex::Texture, String> {
            self.inner.create(id, desc, present)
        }
        fn retire(&self, t: tex::Texture, last: GpuEpoch) {
            self.inner.retire(t, last);
        }
        fn record_upload(
            &self,
            rec: &Rec<'_>,
            t: &tex::Texture,
            subresources: &[u32],
            tickets: &mut Vec<Ticket>,
        ) -> Result<tex::Uploaded, String> {
            self.inner.record_upload(rec, t, subresources, tickets)
        }
        fn submitted(&self) -> GpuEpoch {
            self.inner.submitted()
        }
        fn prelude_queued(&self, image: vk::Image) -> bool {
            self.inner.prelude_queued(image)
        }
        fn policy(&self) -> &victory_mem::resid::ResidencyPolicy {
            self.inner.policy()
        }
        fn pressure(&self) -> u64 {
            self.inner.pressure()
        }
        fn swap_prepare(&self, t: &tex::Texture, first: u32, mv: bool) -> Result<Prepared, String> {
            self.inner.swap_prepare(t, first, mv)
        }
        fn swaps_begin(&self, jobs: Vec<(&tex::Texture, Prepared)>) -> Vec<Result<Swap, String>> {
            self.inner.swaps_begin(jobs)
        }
        fn reached(&self, e: GpuEpoch) -> bool {
            self.inner.reached(e)
        }
        fn prepare_views(
            &self,
            key: TexKey,
            image: vk::Image,
            desc: &tex::TextureDesc,
            first_level: u32,
            twinned: bool,
        ) -> usize {
            self.inner
                .prepare_views(key, image, desc, first_level, twinned)
        }
        fn repoint(&self, key: TexKey, t: &VkTexture) {
            self.inner.repoint(key, t);
        }
        fn retire_replaced(&self, old: tex::Texture, last: GpuEpoch) {
            self.inner.retire_replaced(old, last);
        }
        fn read_image_level(
            &self,
            t: &tex::Texture,
            level: u32,
            total_bytes: usize,
        ) -> Option<Vec<u8>> {
            if level == 0 && t.first_level == 0 && total_bytes == self.level0.len() {
                Some(self.level0.clone())
            } else {
                None
            }
        }
    }

    let layout = victory_formats::texture::Layout::new(&victory_formats::texture::Desc {
        dimension: victory_formats::texture::Dimension::Tex2d,
        width: 16,
        height: 16,
        depth: 1,
        mips: 1,
        element_bytes: 16, // BC7: 16 bytes per 4x4 block
        block: 4,
        samples: 1,
        swizzle: victory_formats::texture::Swizzle::SW_64KB_S,
    })
    .expect("BC7 layout");
    // 16x16 BC7 = 4x4 blocks * 16 bytes = 256 bytes.
    let expected: Vec<u8> = (0u8..=255u8).collect();
    let card = ReadbackCard {
        inner: FakeCard::new(),
        level0: expected.clone(),
    };
    let (td, _) = super::super::texture_desc(
        &Desc {
            layout: 0x100 | 9,
            ..plain(16, 16, 98, 1)
        },
        addr(9),
    )
    .expect("texture_desc");
    let made = card
        .create(TextureId(1), &td, None)
        .expect("create fake BC7");
    let img = mips::readback_level_from_card(&card, &made, &layout, 0)
        .expect("decommitted BC7 texture must recover CpuImage via GPU readback");
    assert_eq!(img.width, 16);
    assert_eq!(img.height, 16);
    assert_eq!(img.depth, 1);
    assert_eq!(img.row_bytes, 64);
    assert_eq!(img.rows, 4);
    assert_eq!(&*img.bytes, expected.as_slice());
}
