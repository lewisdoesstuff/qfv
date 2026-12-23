//! Superseded textures that no slot names go stale, and come back when named.

use super::*;

// ---- WP-M28: superseded textures no slot names go stale ----

/// An old texture (key 1) with a newer one over its source (key 101) and a
/// lone one (key 3, over its own); the audit has flagged the old one; the
/// card says no slot names anything; the gate is on.
fn stale_setup() -> (
    Arc<Textures>,
    Arc<FakeCard>,
    Arc<VkTexture>,
    Arc<VkTexture>,
    Arc<VkTexture>,
) {
    let (t, card) = setup();
    t.stale_on.store(true, Relaxed);
    *card.named_slots.lock().unwrap() = Some(Default::default());
    let old = make(&t, 1);
    let new = over(&t, 101, 1);
    let lone = make(&t, 3);
    t.audit();
    assert!(old.superseded() && !new.superseded() && !lone.superseded());
    (t, card, old, new, lone)
}

/// The re-arms the card was asked for `id`.
pub(super) fn rearms_of(card: &FakeCard, id: TextureId) -> usize {
    card.src_ops
        .lock()
        .unwrap()
        .iter()
        .filter(|o| matches!(o, SrcOp::Rearm { id: i, .. } if *i == id))
        .count()
}

/// The uploads the card was given for `id`.
pub(super) fn uploaded(card: &FakeCard, id: TextureId) -> Vec<Vec<u32>> {
    uploads_of(card)
        .into_iter()
        .filter(|u| u.0 == id.0)
        .map(|u| u.1)
        .collect()
}

/// Dirties subresource `i` of `t` in one release.
pub(super) fn dirty_one(t: &Textures, x: &VkTexture, i: usize) {
    t.on_release_with(
        &rec(),
        &[(x.texture_id(), sub_range(x, i))],
        &mut Vec::new(),
    );
}

/// The decision, when every condition holds: the texture goes stale at its
/// dirty mark; its guard is not armed again; no upload, nothing pending; the
/// counters say what was dropped. Found dirty again, it stays stale and the
/// bytes dropped add up.
#[test]
fn m28_a_superseded_unnamed_sampled_texture_goes_stale_when_found_dirty() {
    let (t, card, old, _new, _lone) = stale_setup();
    dirty_one(&t, &old, 0);
    assert!(old.is_stale());
    assert_eq!(rearms_of(&card, old.texture_id()), 0, "no re-arm");
    assert!(uploaded(&card, old.texture_id()).is_empty(), "no upload");
    assert!(pending_of(&t).is_empty());
    let c = t.counters();
    assert_eq!(
        (c.went_stale, c.named_stale, c.stale_now),
        (1, 0, 1),
        "{c:?}"
    );
    assert_eq!(c.stale_bytes_skipped, sub_bytes(&old, 0));
    // The mark is still counted (the walk saw the texture dirty).
    assert_eq!((c.marks, c.marks_superseded), (1, 1));
    // Dirty again (a store the guard still faulted on): still stale, no
    // second `went_stale`; the Wave 31 / `stale_fast` fast path skips walking
    // subresources on repeat marks of an already-stale superseded texture.
    dirty_one(&t, &old, 1);
    let c = t.counters();
    assert_eq!((c.went_stale, c.stale_now), (1, 1));
    assert_eq!(c.stale_bytes_skipped, sub_bytes(&old, 0));
    assert_eq!(rearms_of(&card, old.texture_id()), 0);
    assert!(uploaded(&card, old.texture_id()).is_empty());
}

/// The gate off: the decision does nothing; the texture is guarded again and
/// uploaded as before.
#[test]
fn m28_with_the_gate_off_nothing_changes() {
    let (t, card, old, _new, _lone) = stale_setup();
    t.stale_on.store(false, Relaxed);
    dirty_one(&t, &old, 0);
    assert!(!old.is_stale());
    assert_eq!(rearms_of(&card, old.texture_id()), 1);
    assert_eq!(uploaded(&card, old.texture_id()), vec![vec![0]]);
    let c = t.counters();
    assert_eq!(
        (
            c.went_stale,
            c.named_stale,
            c.stale_bytes_skipped,
            c.stale_now
        ),
        (0, 0, 0, 0)
    );
    // `on_named` of a table with the gate off does nothing either.
    t.on_named_with(key(1), old.id());
    assert!(pending_of(&t).is_empty());
    assert_eq!(rearms_of(&card, old.texture_id()), 1);
}

/// Not superseded: a texture no newer one overlaps never goes stale.
#[test]
fn m28_a_texture_that_is_not_superseded_does_not_go_stale() {
    let (t, card, _old, _new, lone) = stale_setup();
    dirty_one(&t, &lone, 0);
    assert!(!lone.is_stale());
    assert_eq!(rearms_of(&card, lone.texture_id()), 1);
    assert_eq!(uploaded(&card, lone.texture_id()), vec![vec![0]]);
    assert_eq!(t.counters().went_stale, 0);
}

/// A heap slot names it: not stale (the answer is asked with the lock held).
#[test]
fn m28_a_texture_a_slot_names_does_not_go_stale() {
    let (t, card, old, _new, _lone) = stale_setup();
    *card.named_slots.lock().unwrap() = Some([(key(1), 1)].into());
    // The gate is the audit's answer (`superseded_unslotted`): audit again.
    t.audit();
    dirty_one(&t, &old, 0);
    assert!(!old.is_stale());
    assert_eq!(rearms_of(&card, old.texture_id()), 1);
    assert_eq!(uploaded(&card, old.texture_id()), vec![vec![0]]);
    assert_eq!(t.counters().went_stale, 0);
}

/// vk-fix-mottled-tex (runs 1813/1816/1817: a billboard showing other
/// textures and a generator in mottled BC blocks until exit): a superseded
/// texture a live heap slot names never goes stale, however cold (last named
/// long ago: a bindless slot written once and sampled every frame) or hot
/// (re-uploaded again and again) it is. Every title write lands; a stale one
/// would keep its old image, since only a 0 -> 1 naming revives it and a slot
/// that stays never makes one.
#[test]
fn m28_a_superseded_texture_a_live_slot_names_never_goes_stale_cold_or_hot() {
    let (t, card) = setup();
    t.stale_on.store(true, Relaxed);
    let old = make(&t, 1);
    let new = over(&t, 101, 1);
    // One slot names the old texture; it was last named 999 frames before
    // the clock (cold by the 12-06 rule's 15 frames).
    *card.named_slots.lock().unwrap() = Some([(key(1), 1)].into());
    card.policy.note_use(old.texture_id(), 1);
    card.policy.note_use(new.texture_id(), 1000);
    t.audit();
    assert!(old.superseded() && !new.superseded());
    assert!(
        !old.superseded_unslotted.load(Relaxed),
        "named: not unslotted, however cold"
    );
    // Hot: written and uploaded again and again (the 12-06 rule staled it
    // from the second re-upload).
    for round in 0..6 {
        dirty_one(&t, &old, round % 2);
    }
    assert!(old.reup_count.load(Relaxed) >= 2, "hot");
    // The audit again (it runs every few seconds): still not unslotted.
    t.audit();
    dirty_one(&t, &old, 0);
    assert!(!old.is_stale());
    let c = t.counters();
    assert_eq!((c.went_stale, c.stale_bytes_skipped), (0, 0), "{c:?}");
    assert!(
        uploaded(&card, old.texture_id()).len() >= 3,
        "the writes landed: {:?}",
        uploaded(&card, old.texture_id())
    );
    // The slot goes: from the next audit on, it may go stale. (The count is
    // cleared so the hot deferral, 4+ re-uploads in one frame, does not hold
    // the write back before the decision: every release here is frame 1.)
    *card.named_slots.lock().unwrap() = Some(Default::default());
    old.reup_count.store(0, Relaxed);
    t.audit();
    dirty_one(&t, &old, 1);
    assert!(old.is_stale());
    drop(new);
}

/// The audit's gate, as a function: superseded and no slot (`Some(0)`).
/// The 12-06 cold rule (`VICTORY_VK_STALE_NAMED=1` only) also took a named
/// texture whose last-named stamp was old.
#[test]
fn m28_unslotted_is_superseded_and_named_by_no_slot() {
    assert!(unslotted(true, Some(0), Some(990), 1000, None));
    assert!(unslotted(true, Some(0), None, 1000, None));
    assert!(
        !unslotted(true, Some(1), Some(5), 1000, None),
        "named, however cold"
    );
    assert!(!unslotted(true, Some(3), None, 1000, None));
    assert!(!unslotted(true, None, None, 1000, None), "slots unknown");
    assert!(
        !unslotted(false, Some(0), None, 1000, None),
        "not superseded"
    );
    // The old rule: a stamp at least `cold` frames old counts, slots or not.
    let cold = Some(COLD_SUPER_FRAMES);
    assert!(unslotted(true, Some(1), Some(5), 1000, cold));
    assert!(unslotted(true, Some(1), None, 1000, cold));
    assert!(!unslotted(true, Some(1), Some(990), 1000, cold));
    assert!(!unslotted(false, Some(1), Some(5), 1000, cold));
}

/// The card cannot say which slots name textures: never stale.
#[test]
fn m28_a_card_that_does_not_know_the_slots_never_makes_a_texture_stale() {
    let (t, card, old, _new, _lone) = stale_setup();
    *card.named_slots.lock().unwrap() = None;
    t.audit();
    dirty_one(&t, &old, 0);
    assert!(!old.is_stale());
    assert_eq!(uploaded(&card, old.texture_id()), vec![vec![0]]);
}

/// A texture a copy, resolve or present read is sticky: never stale.
#[test]
fn m28_a_copy_source_does_not_go_stale() {
    let (t, card, old, _new, _lone) = stale_setup();
    old.note_copy_src();
    old.note_copy_src();
    dirty_one(&t, &old, 0);
    assert!(!old.is_stale());
    assert_eq!(rearms_of(&card, old.texture_id()), 1);
    assert_eq!(uploaded(&card, old.texture_id()), vec![vec![0]]);
    assert_eq!(t.counters().went_stale, 0);
}

/// A texture with a storage usage (not sampled only) never goes stale.
#[test]
fn m28_a_texture_with_a_storage_usage_does_not_go_stale() {
    let (t, card, _old, _new, _lone) = stale_setup();
    let uav = Desc {
        flags: 4,
        ..plain(256, 256, RGBA8, 2)
    };
    let old = t.get_or_create(key(5), &uav, addr(5)).expect("create");
    let _new = over(&t, 105, 5);
    t.audit();
    assert!(old.superseded());
    assert!(old.texture().desc.source.is_some(), "it has a source");
    dirty_one(&t, &old, 0);
    assert!(!old.is_stale());
    assert_eq!(rearms_of(&card, old.texture_id()), 1);
    assert_eq!(uploaded(&card, old.texture_id()), vec![vec![0]]);
    assert_eq!(t.counters().went_stale, 0);
}

/// What an earlier release left pending for the texture goes with its dirty
/// subresources (the visit's path).
#[test]
fn m28_the_pending_entry_of_a_texture_that_goes_stale_is_dropped() {
    let (t, card, old, _new, _lone) = stale_setup();
    lock(&t.table)
        .pending
        .entry(old.texture_id())
        .or_default()
        .extend([1u32]);
    dirty_one(&t, &old, 0);
    assert!(old.is_stale());
    assert!(pending_of(&t).is_empty());
    assert!(uploaded(&card, old.texture_id()).is_empty());
    let c = t.counters();
    assert_eq!(
        c.stale_bytes_skipped,
        sub_bytes(&old, 0) + sub_bytes(&old, 1)
    );
}

/// The stop's path (`defer`): a full ring stops the walk at a texture before
/// it; the dirty old one it did not visit goes stale there, and its pending
/// entry (still in the table) goes too.
#[test]
fn m28_a_texture_the_stopped_walk_did_not_visit_goes_stale_and_leaves_pending() {
    let (t, card) = setup();
    t.stale_on.store(true, Relaxed);
    *card.named_slots.lock().unwrap() = Some(Default::default());
    let first = make(&t, 1);
    let old = make(&t, 2);
    let _new = over(&t, 102, 2);
    t.audit();
    assert!(old.superseded());
    // Both wait; the ring has no room: the first is refused, the walk stops.
    for x in [&first, &old] {
        lock(&t.table)
            .pending
            .entry(x.texture_id())
            .or_default()
            .extend([0u32, 1]);
    }
    *card.ring_room.lock().unwrap() = Some(0);
    dirty_one(&t, &old, 0);
    assert!(old.is_stale());
    assert_eq!(rearms_of(&card, old.texture_id()), 0);
    assert_eq!(pending_of(&t), vec![(first.texture_id().0, vec![0, 1])]);
    let c = t.counters();
    assert_eq!((c.went_stale, c.stale_now), (1, 1));
    assert_eq!(
        c.stale_bytes_skipped,
        sub_bytes(&old, 0) + sub_bytes(&old, 1)
    );
    // Room again: only the first texture is uploaded.
    *card.ring_room.lock().unwrap() = None;
    t.on_release_with(&rec(), &[], &mut Vec::new());
    assert_eq!(uploaded(&card, first.texture_id()), vec![vec![0, 1]]);
    assert!(uploaded(&card, old.texture_id()).is_empty());
}

/// A slot names a stale texture: its guard is armed again, and every
/// subresource is queued, so the next release uploads them all.
#[test]
fn m28_naming_a_stale_texture_queues_every_subresource_and_arms_it() {
    let (t, card, old, _new, _lone) = stale_setup();
    dirty_one(&t, &old, 0);
    assert!(old.is_stale());
    t.on_named_with(key(1), old.id());
    assert!(!old.is_stale());
    assert_eq!(rearms_of(&card, old.texture_id()), 1);
    assert_eq!(pending_of(&t), vec![(old.texture_id().0, vec![0, 1])]);
    let c = t.counters();
    assert_eq!((c.named_stale, c.stale_now, c.went_stale), (1, 0, 1));
    // The next release uploads them, with the re-arm before the read.
    t.on_release_with(&rec(), &[], &mut Vec::new());
    assert_eq!(uploaded(&card, old.texture_id()), vec![vec![0, 1]]);
    assert!(pending_of(&t).is_empty());
    // Naming it again does nothing.
    t.on_named_with(key(1), old.id());
    assert_eq!(t.counters().named_stale, 1);
    assert_eq!(rearms_of(&card, old.texture_id()), 1);
}

/// Naming a texture that is not stale does nothing: no re-arm, nothing
/// queued, nothing counted. (Unknown ids and keys are no-ops too.)
#[test]
fn m28_naming_a_texture_that_is_not_stale_does_nothing() {
    let (t, card, old, _new, lone) = stale_setup();
    t.on_named_with(key(1), old.id());
    t.on_named_with(key(3), lone.id());
    t.on_named_with(key(99), 4242);
    // A key that is not the texture's.
    t.on_named_with(key(3), old.id());
    assert!(pending_of(&t).is_empty());
    assert!(
        card.src_ops
            .lock()
            .unwrap()
            .iter()
            .all(|o| !matches!(o, SrcOp::Rearm { .. }))
    );
    let c = t.counters();
    assert_eq!((c.named_stale, c.went_stale, c.stale_now), (0, 0, 0));
}

/// A stale texture the title releases leaves the gauge, and nothing of it
/// stays pending.
#[test]
fn m28_releasing_a_stale_texture_takes_it_out_of_the_gauge() {
    let (t, _card, old, _new, _lone) = stale_setup();
    dirty_one(&t, &old, 0);
    assert_eq!(t.counters().stale_now, 1);
    assert!(t.release(&key(1), || {}, || {}, || {}));
    assert_eq!(t.counters().stale_now, 0);
    drop(old);
}

/// The lock order: the decision holds the stale lock while it asks the card
/// for the slots (vkdesc's map), and `on_named_with` holds it while it takes
/// `table`; neither takes the stale lock while holding `table`. A release
/// that holds `table` must not be able to deadlock with a thread naming the
/// texture: run both many times against each other.
#[test]
fn m28_deciding_and_naming_from_two_threads_do_not_deadlock() {
    let (t, _card, old, _new, _lone) = stale_setup();
    let (t2, old2) = (t.clone(), old.clone());
    let namer = std::thread::spawn(move || {
        for _ in 0..200 {
            t2.on_named_with(key(1), old2.id());
        }
    });
    let t3 = t.clone();
    let old3 = old.clone();
    within("the decision against on_named", move || {
        for i in 0..200 {
            dirty_one(&t3, &old3, i % 2);
        }
    });
    namer.join().unwrap();
    // Whatever the interleaving, no texture is stale and also queued: the
    // counters balance.
    let c = t.counters();
    assert_eq!(c.went_stale, c.named_stale + c.stale_now, "{c:?}");
}
