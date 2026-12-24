//! Retirement of dead superseded textures (`vk_tex/retire.rs`) and the lean
//! audit, through the fake card of the parent module.

use super::*;

/// An old texture over `addr(1)` with a newer one over the same source; the
/// audit has run (the old one is superseded, no slot names either).
fn superseded_pair() -> (Arc<Textures>, Arc<FakeCard>, Arc<VkTexture>, Arc<VkTexture>) {
    let (t, card) = setup();
    *card.named_slots.lock().unwrap() = Some(Default::default());
    let old = make(&t, 1);
    let new = over(&t, 101, 1);
    t.audit();
    assert!(old.superseded() && !new.superseded());
    (t, card, old, new)
}

/// The audit's candidates: superseded, covered whole, sampled-only, no slot,
/// old enough (or never named).
#[test]
fn retire_candidates_follow_the_audit_figures() {
    let (_t, _card, old, new) = superseded_pair();
    let live = vec![old.clone(), new.clone()];
    let item = |id: u32, superseded: bool, slots: Option<u32>, last_use: Option<u32>| audit::Item {
        id,
        superseded,
        covered: superseded,
        eligible: true,
        slots,
        last_use,
        ..audit::Item::default()
    };
    let ids = |v: Vec<Arc<VkTexture>>| v.iter().map(|a| a.texture_id()).collect::<Vec<_>>();
    // Never named, no slot: a candidate; the newer one is not superseded.
    let items = [item(1, true, Some(0), None), item(2, false, Some(0), None)];
    assert_eq!(
        ids(crate::vk_tex::retire::candidates_with(
            &live, &items, 1000, 600, 10
        )),
        vec![old.texture_id()]
    );
    // A slot names it, or the slots are not known: not a candidate.
    for slots in [Some(1), None] {
        let items = [item(1, true, slots, None), item(2, false, Some(0), None)];
        assert!(crate::vk_tex::retire::candidates_with(&live, &items, 1000, 600, 10).is_empty());
    }
    // Named 599 frames back: too young; 600: old enough.
    let items = [
        item(1, true, Some(0), Some(401)),
        item(2, false, Some(0), None),
    ];
    assert!(crate::vk_tex::retire::candidates_with(&live, &items, 1000, 600, 10).is_empty());
    let items = [
        item(1, true, Some(0), Some(400)),
        item(2, false, Some(0), None),
    ];
    assert_eq!(
        crate::vk_tex::retire::candidates_with(&live, &items, 1000, 600, 10).len(),
        1
    );
    // Partly covered: not a candidate.
    let mut items = [item(1, true, Some(0), None), item(2, false, Some(0), None)];
    items[0].covered = false;
    assert!(crate::vk_tex::retire::candidates_with(&live, &items, 1000, 600, 10).is_empty());
    // vk-tex-super-and-res-opt (`VICTORY_VK_TEX_RETIRE_PARTIAL`): partly
    // covered is enough; a slot still keeps it, and not superseded is never.
    assert_eq!(
        ids(crate::vk_tex::retire::candidates_partial(
            &live, &items, 1000, 600, 10, true
        )),
        vec![old.texture_id()]
    );
    items[0].slots = Some(1);
    assert!(
        crate::vk_tex::retire::candidates_partial(&live, &items, 1000, 600, 10, true).is_empty()
    );
    items[0].slots = Some(0);
    items[0].superseded = false;
    assert!(
        crate::vk_tex::retire::candidates_partial(&live, &items, 1000, 600, 10, true).is_empty()
    );
    // A copy source: not a candidate.
    old.copy_src.store(true, Relaxed);
    let items = [item(1, true, Some(0), None), item(2, false, Some(0), None)];
    assert!(crate::vk_tex::retire::candidates_with(&live, &items, 1000, 600, 10).is_empty());
}

/// Unlinked at one pass (no lookup finds it), checked at the next (no slot
/// named it meanwhile), dropped at a title entry, retired by the drain.
#[test]
fn a_superseded_texture_no_slot_names_is_unlinked_then_retired() {
    let (t, card, old, new) = superseded_pair();
    let id = old.texture_id();
    let retired0 = t.counters().retired;
    t.retire_pass(&*card, vec![old.clone()]);
    assert!(t.lookup(&key(1)).is_none());
    assert!(t.by_id(id).is_none());
    assert!(t.lookup(&key(101)).is_some(), "the newer one stays");
    assert_eq!(t.retire_counts()[0], 1, "unlinked");
    // A second pass: nothing named it, so it is ready to drop.
    t.retire_pass(&*card, Vec::new());
    let c = t.retire_counts();
    assert_eq!((c[5], c[6]), (0, 1), "limbo, ready: {c:?}");
    t.retire_drops(8);
    assert_eq!(t.retire_counts()[3], 1, "dropped");
    // Our own Arc is the last one: its drop queues the retire.
    drop(old);
    t.drain_dead();
    assert_eq!(t.counters().retired, retired0 + 1);
    // The key names nothing now: the title naming the resource again makes a
    // fresh texture.
    let again = make(&t, 1);
    assert_ne!(again.texture_id(), id);
    drop((again, new));
}

/// A slot named it between the two passes and its key has no texture: it goes
/// back into the tables unchanged.
#[test]
fn a_texture_named_while_unlinked_is_relinked() {
    let (t, card, old, _new) = superseded_pair();
    t.retire_pass(&*card, vec![old.clone()]);
    assert!(t.lookup(&key(1)).is_none());
    *card.named_slots.lock().unwrap() = Some([(key(1), 1)].into());
    t.retire_pass(&*card, Vec::new());
    let found = t.lookup(&key(1)).expect("back in the table");
    assert!(Arc::ptr_eq(&found, &old));
    assert!(t.by_id(old.texture_id()).is_some());
    let c = t.retire_counts();
    assert_eq!(
        (c[1], c[5], c[6]),
        (1, 0, 0),
        "relinked, limbo, ready: {c:?}"
    );
}

/// A stale superseded texture (`go_stale` dropped its mark), unlinked by a
/// pass.
fn stale_in_limbo() -> (Arc<Textures>, Arc<FakeCard>, Arc<VkTexture>, Arc<VkTexture>) {
    let (t, card, old, new) = superseded_pair();
    t.stale_on.store(true, Relaxed);
    dirty_one(&t, &old, 0);
    assert!(old.is_stale());
    t.retire_pass(&*card, vec![old.clone()]);
    assert!(t.by_id(old.texture_id()).is_none(), "in limbo");
    (t, card, old, new)
}

/// What a stale texture is once a slot names it: live, guarded again, every
/// subresource queued, and uploaded by the next release.
fn assert_live_again(t: &Textures, card: &FakeCard, old: &VkTexture) {
    assert!(!old.is_stale(), "live");
    assert!(!old.superseded_unslotted.load(Relaxed), "a slot names it");
    assert!(rearms_of(card, old.texture_id()) >= 1, "guarded again");
    assert_eq!(pending_of(t), vec![(old.texture_id().0, vec![0, 1])]);
    let c = t.counters();
    assert_eq!((c.went_stale, c.named_stale, c.stale_now), (1, 1, 0));
    t.on_release_with(&rec(), &[], &mut Vec::new());
    assert_eq!(uploaded(card, old.texture_id()), vec![vec![0, 1]]);
    // A later store to it is uploaded as any live texture's.
    dirty_one(t, old, 1);
    assert_eq!(uploaded(card, old.texture_id()), vec![vec![0, 1], vec![1]]);
    assert_eq!(
        card.violations.load(Relaxed),
        0,
        "no card call under a lock"
    );
}

/// A stale texture's slot is written while it is in limbo: `on_named` finds
/// nothing under its id, and the slot stays, so no second naming comes. The
/// relink must make it live, or it shows its old image for good.
#[test]
fn a_stale_texture_named_while_unlinked_comes_back_live() {
    let (t, card, old, _new) = stale_in_limbo();
    *card.named_slots.lock().unwrap() = Some([(key(1), 1)].into());
    t.on_named_with(key(1), old.id());
    t.retire_pass(&*card, Vec::new());
    assert_eq!(t.retire_counts()[1], 1, "relinked");
    assert!(Arc::ptr_eq(&t.lookup(&key(1)).unwrap(), &old));
    assert_live_again(&t, &card, &old);
}

/// The naming looked the stale texture up before the pass unlinked it, and
/// goes on after: nothing can be queued (it is in no table), so it must not
/// be taken for live either. The relink revives it.
#[test]
fn a_naming_overtaken_by_the_unlink_leaves_the_texture_to_the_relink() {
    let (t, card, old, _new) = stale_in_limbo();
    *card.named_slots.lock().unwrap() = Some([(key(1), 1)].into());
    t.named(&old);
    assert!(old.is_stale(), "in no table: still stale");
    assert!(
        pending_of(&t).is_empty(),
        "nothing queued for an id not found"
    );
    assert_eq!(t.counters().stale_now, 1);
    t.retire_pass(&*card, Vec::new());
    assert_live_again(&t, &card, &old);
}

/// A stale texture that nothing named in limbo goes: it is not made live,
/// and leaves the gauge.
#[test]
fn a_stale_texture_no_slot_names_in_limbo_goes_and_leaves_the_gauge() {
    let (t, card, old, _new) = stale_in_limbo();
    t.retire_pass(&*card, Vec::new());
    let c = t.retire_counts();
    assert_eq!((c[1], c[6]), (0, 1), "relinked, ready: {c:?}");
    assert_eq!(rearms_of(&card, old.texture_id()), 0);
    t.retire_drops(8);
    assert!(lock(&t.table).limbo.is_empty());
    let c = t.counters();
    assert_eq!((c.went_stale, c.named_stale, c.stale_now), (1, 0, 0));
}

/// The title writes to a texture while it is in limbo, then a slot names it.
/// The release finds no texture for the mark; with nothing kept of it the
/// relink put the texture back with its old bytes, and with the written page
/// open, so that no later store was seen either.
#[test]
fn a_texture_written_while_unlinked_shows_the_new_bytes_once_named() {
    let (t, card, old, _new) = superseded_pair();
    t.stale_on.store(true, Relaxed);
    t.retire_pass(&*card, vec![old.clone()]);
    assert!(!old.is_stale());
    dirty_one(&t, &old, 1);
    assert!(old.is_stale(), "marked in limbo");
    assert!(uploaded(&card, old.texture_id()).is_empty());
    *card.named_slots.lock().unwrap() = Some([(key(1), 1)].into());
    t.on_named_with(key(1), old.id());
    t.retire_pass(&*card, Vec::new());
    assert_eq!(t.retire_counts()[1], 1, "relinked");
    assert!(lock(&t.table).limbo.is_empty());
    assert_live_again(&t, &card, &old);
}

/// The hook found the texture in limbo just before the relink, and marks it
/// stale just after: it is live again at once, not stale in the tables.
#[test]
fn a_mark_overtaken_by_the_relink_is_not_lost() {
    let (t, card, old, _new) = superseded_pair();
    t.stale_on.store(true, Relaxed);
    t.retire_pass(&*card, vec![old.clone()]);
    *card.named_slots.lock().unwrap() = Some([(key(1), 1)].into());
    t.retire_pass(&*card, Vec::new());
    assert!(t.by_id(old.texture_id()).is_some(), "put back");
    // What `missed` held when it looked, before the relink.
    lock(&t.table)
        .limbo
        .insert(old.texture_id(), Arc::downgrade(&old));
    t.missed(&*card, old.texture_id());
    assert_live_again(&t, &card, &old);
}

/// A texture released by the title, or never made, has no work to keep.
#[test]
fn a_mark_of_a_texture_that_went_keeps_nothing() {
    let (t, card, old, _new) = superseded_pair();
    t.stale_on.store(true, Relaxed);
    let id = old.texture_id();
    t.retire_pass(&*card, vec![old.clone()]);
    t.retire_pass(&*card, Vec::new());
    t.retire_drops(8);
    t.missed(&*card, id);
    t.missed(&*card, TextureId(9_999));
    assert!(!old.is_stale());
    let c = t.counters();
    assert_eq!((c.went_stale, c.stale_now), (0, 0));
}

/// One that waits to be dropped may still be asked about, and go stale: it
/// leaves the gauge when it goes.
#[test]
fn a_texture_stale_while_it_waits_to_be_dropped_leaves_the_gauge() {
    let (t, card, old, _new) = superseded_pair();
    t.stale_on.store(true, Relaxed);
    t.retire_pass(&*card, vec![old.clone()]);
    t.retire_pass(&*card, Vec::new());
    assert!(t.go_stale(&*card, &old, &Default::default(), &[], false));
    assert_eq!(t.counters().stale_now, 1);
    t.retire_drops(8);
    assert_eq!(t.counters().stale_now, 0);
}

/// The other half of a missed naming: a superseded texture held at its
/// coarsest level may grow again once a slot names it, in limbo too.
#[test]
fn a_texture_held_small_and_named_while_unlinked_may_grow_again() {
    let (t, card, old, _new) = superseded_pair();
    old.held_small.store(true, Relaxed);
    t.retire_pass(&*card, vec![old.clone()]);
    *card.named_slots.lock().unwrap() = Some([(key(1), 1)].into());
    t.on_named_with(key(1), old.id());
    assert!(old.held_small.load(Relaxed), "not found in limbo");
    t.retire_pass(&*card, Vec::new());
    assert!(!old.held_small.load(Relaxed));
    assert_eq!(t.counters().super_named, 1);
    assert!(lock(&t.resid).recompute.contains(&old.texture_id()));
}

/// A slot named it between the two passes and a fresh texture of the key was
/// made meanwhile: the key's slots are re-pointed at the fresh one and the old
/// one goes.
///
/// vk-fix-slot-audit (runs 1846-1850): the fresh texture's views are made
/// (or found) first and the re-point waits for a pass after everything
/// submitted by then is done: a list in flight that reads these slots may
/// have been submitted before the fresh views took their texture-header
/// indices, and would read an index's old header (a destroyed image).
/// Fails on the code before: it re-pointed at the second pass.
#[test]
fn a_texture_named_while_unlinked_with_a_fresh_one_is_repointed() {
    let (t, card, old, _new) = superseded_pair();
    card.prepare_makes.store(2, Relaxed);
    t.retire_pass(&*card, vec![old.clone()]);
    let fresh = make(&t, 1);
    assert!(!Arc::ptr_eq(&fresh, &old));
    *card.named_slots.lock().unwrap() = Some([(key(1), 1)].into());
    card.set_epoch(7);
    t.retire_pass(&*card, Vec::new());
    let repoints = |card: &FakeCard| {
        card.log()
            .iter()
            .filter(|op| matches!(op, Op::Repoint { .. }))
            .count()
    };
    let fresh_image = fresh.texture().image.as_raw();
    assert_eq!(
        card.prepares
            .lock()
            .unwrap()
            .iter()
            .map(|p| (p.0, p.1))
            .collect::<Vec<_>>(),
        vec![(fresh_image, 2)],
        "the fresh texture's views"
    );
    let c = t.retire_counts();
    assert_eq!((c[2], c[5], c[6]), (0, 1, 0), "waits in limbo: {c:?}");
    assert_eq!(repoints(&card), 0);
    // Lists submitted up to e(7) still run: nothing again.
    *card.reached_to.lock().unwrap() = e(6);
    t.retire_pass(&*card, Vec::new());
    assert_eq!((t.retire_counts()[2], repoints(&card)), (0, 0));
    // Done: re-pointed (the views there already), and the old one goes.
    *card.reached_to.lock().unwrap() = e(7);
    t.retire_pass(&*card, Vec::new());
    let c = t.retire_counts();
    assert_eq!(
        (c[2], c[5], c[6]),
        (1, 0, 1),
        "repointed, limbo, ready: {c:?}"
    );
    assert_eq!(repoints(&card), 1);
    assert!(Arc::ptr_eq(&t.lookup(&key(1)).unwrap(), &fresh));
}

/// With the fresh texture's views all made before (none made now), the
/// re-point still waits one pass: they may be newer than a list in flight.
#[test]
fn a_fresh_texture_whose_views_exist_is_repointed_a_pass_later() {
    let (t, card, old, _new) = superseded_pair();
    t.retire_pass(&*card, vec![old.clone()]);
    let fresh = make(&t, 1);
    *card.named_slots.lock().unwrap() = Some([(key(1), 1)].into());
    t.retire_pass(&*card, Vec::new());
    assert_eq!(t.retire_counts()[2], 0);
    *card.reached_to.lock().unwrap() = *card.epoch.lock().unwrap();
    t.retire_pass(&*card, Vec::new());
    assert_eq!(t.retire_counts()[2], 1);
    assert!(Arc::ptr_eq(&t.lookup(&key(1)).unwrap(), &fresh));
}

/// vk-vram-fast-retire-and-reback: the limbo check between passes takes
/// only what has sat in limbo for the limbo time; a pass takes it all.
#[test]
fn the_limbo_check_waits_out_the_limbo_time() {
    let (t, card, old, _new) = superseded_pair();
    t.retire_pass(&*card, vec![old.clone()]);
    let hour = std::time::Duration::from_secs(3600);
    assert!(!t.retire_check(&*card, Some(hour)), "too young to check");
    let c = t.retire_counts();
    assert_eq!((c[5], c[6]), (1, 0), "limbo, ready: {c:?}");
    std::thread::sleep(std::time::Duration::from_millis(20));
    assert!(t.retire_check(&*card, Some(std::time::Duration::from_millis(10))));
    let c = t.retire_counts();
    assert_eq!((c[5], c[6]), (0, 1), "limbo, ready: {c:?}");
    // A pass (no wait) checks it at once, whatever its time there.
    let (t, card, old2, _new2) = superseded_pair();
    t.retire_pass(&*card, vec![old2.clone()]);
    assert!(t.retire_check(&*card, None));
    assert_eq!(t.retire_counts()[6], 1);
    drop((old, old2));
}

/// A candidate the title released, or no longer superseded, is not unlinked.
#[test]
fn a_released_texture_is_not_unlinked() {
    let (t, card, old, _new) = superseded_pair();
    assert!(t.release(&key(1), || {}, || {}, || {}));
    t.retire_pass(&*card, vec![old.clone()]);
    assert_eq!(t.retire_counts()[0], 0);
}

/// The lean audit (the default outside tests) reads the same superseded
/// flags and retirable figures; the clusters stay empty.
#[test]
fn the_lean_audit_keeps_the_superseded_figures() {
    let (t, card) = setup();
    card.image_bytes.store(MIB, Relaxed);
    *card.named_slots.lock().unwrap() = Some(Default::default());
    let (o1, o2) = (make(&t, 1), make(&t, 2));
    let (n1, n2) = (over(&t, 101, 1), over(&t, 102, 2));
    card.policy.note_use(n1.texture_id(), 1000); // the clock
    let (full, _, _) = t.audit();
    t.audit_full.store(false, Relaxed);
    for a in [&o1, &o2, &n1, &n2] {
        a.superseded.store(false, Relaxed);
    }
    let (lean, _, _) = t.audit();
    assert!(o1.superseded() && o2.superseded() && !n1.superseded() && !n2.superseded());
    assert_eq!(lean.sup.direct, full.sup.direct);
    assert_eq!(lean.sup.retirable_by_age, full.sup.retirable_by_age);
    assert_eq!(lean.live, full.live);
    assert_eq!(lean.same_shape.clusters, 0);
    assert_eq!(full.same_shape.clusters, 2);
}

/// vk-shadow-angle: a class C texture in a permanent bindless slot, its use
/// stamp long aged out: the audit thread's tick asks the reverse map, and
/// the release hook refreshes what a slot names. With no answer from the
/// card, everything registered stays refreshed.
#[test]
fn class_c_refresh_follows_the_slots_the_audit_thread_finds() {
    let (t, card) = setup();
    let (a, b) = (make(&t, 1), make(&t, 2));
    for x in [&a, &b] {
        t.class_c_refresh
            .register(x.texture_id(), Range::new(addr(1), 64), true);
    }
    // Both named once, at frame 1.
    let due = |frame: u32| -> Vec<TextureId> {
        t.class_c_refresh
            .due(frame, 1, |ids| Some(vec![Some(1); ids.len()]))
            .into_iter()
            .map(|(id, _)| id)
            .collect()
    };
    let both = vec![a.texture_id(), b.texture_id()];
    *card.named_slots.lock().unwrap() = None;
    t.retire_tick();
    assert_eq!(due(1000), both, "not known: fresh rather than stale");
    *card.named_slots.lock().unwrap() = Some([(key(1), 1)].into());
    t.retire_tick();
    assert_eq!(due(1001), vec![a.texture_id()], "the one a slot names");
    *card.named_slots.lock().unwrap() = Some([(key(1), 1), (key(2), 3)].into());
    t.retire_tick();
    assert_eq!(due(1002), both);
    *card.named_slots.lock().unwrap() = Some(Default::default());
    t.retire_tick();
    assert!(due(1003).is_empty(), "no slot, an old stamp: not in use");
}
