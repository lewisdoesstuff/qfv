//! vk-tex-sup-reup-opt: textures superseded at creation and their stale
//! decision at a title entry (`vk_tex/eager_super.rs`), the frame
//! coalescing's hold (`Table::held`) and the walk's stale prefilter, through
//! the fake card of the parent module.

use super::*;

/// An old texture (key 1), a lone one (key 3) and, made after both, a newer
/// one over the old one's source (key 101); the stale gate is on and the card
/// says no slot names anything. No audit has run.
fn eager_setup() -> (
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
    let lone = make(&t, 3);
    let new = over(&t, 101, 1);
    (t, card, old, new, lone)
}

/// The newer texture's creation flags the old one superseded at once (no
/// audit pass), as the audit would; nothing else is flagged, and only the old
/// one waits for the decision.
#[test]
fn eager_a_newer_texture_over_an_old_ones_source_flags_it_superseded_at_once() {
    let (t, _card, old, new, lone) = eager_setup();
    assert!(old.superseded(), "flagged at the newer one's creation");
    assert!(!new.superseded() && !lone.superseded());
    assert_eq!(t.eager.queued(), 1);
    assert_eq!(t.eager.marked.load(Relaxed), 1);
    assert_eq!(t.eager.same_shape.load(Relaxed), 1, "same range and shape");
    assert!(old.sup_same.load(Relaxed));
    // Not stale yet: the decision is the title entry's.
    assert!(!old.is_stale());
    // The audit agrees, and the eager state of what it saw ends.
    t.audit();
    assert!(old.superseded() && !new.superseded() && !lone.superseded());
    assert_eq!(old.eager_gen.load(Relaxed), 0);
}

/// Gate off (the stale rule is off): nothing is flagged at creation.
#[test]
fn eager_with_the_stale_gate_off_nothing_is_flagged_at_creation() {
    let (t, card) = setup();
    t.stale_on.store(false, Relaxed);
    *card.named_slots.lock().unwrap() = Some(Default::default());
    let old = make(&t, 1);
    let _new = over(&t, 101, 1);
    assert!(!old.superseded());
    assert_eq!(t.eager.queued(), 0);
}

/// The decision, no slot naming it: stale at once (before any mark), its
/// guard let go, what it had waiting dropped; a later mark of it uploads
/// nothing and arms nothing.
#[test]
fn eager_the_decision_makes_an_unnamed_superseded_texture_stale_and_drops_its_backlog() {
    let (t, card, old, _new, lone) = eager_setup();
    let id = old.texture_id();
    // Something waiting for it (a not-done subresource).
    t.table
        .lock()
        .unwrap()
        .pending
        .entry(id)
        .or_default()
        .insert(1);
    t.eager_decide_step();
    assert!(old.is_stale());
    assert!(!lone.is_stale());
    assert!(
        !pending_of(&t).iter().any(|(i, _)| *i == id.0),
        "its backlog dropped"
    );
    let c = t.counters();
    assert_eq!((c.went_stale, c.stale_now), (1, 1));
    assert_eq!(c.stale_bytes_skipped, sub_bytes(&old, 1));
    assert_eq!(t.eager.staled.load(Relaxed), 1);
    assert_eq!(t.eager.queued(), 0);
    let rearms = rearms_of(&card, id);
    dirty_one(&t, &old, 0);
    assert_eq!(rearms_of(&card, id), rearms, "no re-arm");
    assert!(uploaded(&card, id).is_empty(), "no upload");
    // The mark is counted (the walk saw it dirty).
    assert_eq!(t.counters().marks, 1);
}

/// A slot names it: never stale (the 21e31b532 rule); asked once more later.
#[test]
fn eager_a_texture_a_slot_names_is_not_made_stale_and_waits_for_one_more_ask() {
    let (t, card, old, _new, _lone) = eager_setup();
    *card.named_slots.lock().unwrap() = Some([(key(1), 1)].into());
    t.eager_decide_step();
    assert!(!old.is_stale());
    assert_eq!(t.eager.named.load(Relaxed), 1);
    assert_eq!(t.eager.queued(), 1, "asked again a few frames later");
    // Dirty: armed again and uploaded as before.
    dirty_one(&t, &old, 0);
    assert!(!old.is_stale());
    assert_eq!(rearms_of(&card, old.texture_id()), 1);
    assert_eq!(uploaded(&card, old.texture_id()), vec![vec![0]]);
}

/// A texture a slot named at its ask is queued again at a later overlap
/// (`VICTORY_VK_TEX_EAGER_REASK`), but not asked sooner than the gap after
/// its last ask; while it waits in the queue a further overlap adds nothing.
#[test]
fn eager_a_named_texture_is_asked_again_at_a_later_overlap_after_the_gap() {
    let (t, card, old, _new, _lone) = eager_setup();
    *card.named_slots.lock().unwrap() =
        Some([(key(1), 1), (key(101), 1), (key(102), 1), (key(103), 1)].into());
    t.eager_decide_step();
    assert_eq!(t.eager.asked.load(Relaxed), 1);
    assert!(old.eager_asked.load(Relaxed) != 0, "its ask frame kept");
    // Its retry waits; a further overlap meanwhile does not queue it twice
    // (key 101, superseded now for the first time, is queued).
    let _newer = over(&t, 102, 1);
    assert_eq!(t.eager.queued(), 2);
    assert_eq!(t.eager.reasked.load(Relaxed), 0);
    // The retry taken (as the worker would, a few frames on): the next
    // overlap queues it again (key 101 waits already, key 102 is new).
    old.eager_queued.store(false, Relaxed);
    let _newest = over(&t, 103, 1);
    assert_eq!(t.eager.reasked.load(Relaxed), 1);
    assert_eq!(t.eager.queued(), 4);
    // What is due now is asked (keys 101 and 102); the old one waits for
    // the gap after its last ask.
    while t.eager_decide_step() {}
    assert_eq!(t.eager.asked.load(Relaxed), 3);
    assert!(!old.is_stale());
}

/// A card that cannot say which slots name it: as named, never stale.
#[test]
fn eager_a_card_that_does_not_know_the_slots_never_makes_a_texture_stale() {
    let (t, card, old, _new, _lone) = eager_setup();
    *card.named_slots.lock().unwrap() = None;
    t.eager_decide_step();
    assert!(!old.is_stale());
}

/// Not what the stale rule takes: a copy source, or a texture released, is
/// skipped by the decision.
#[test]
fn eager_a_copy_source_is_never_made_stale() {
    let (t, _card, old, _new, _lone) = eager_setup();
    old.note_copy_src();
    t.eager_decide_step();
    assert!(!old.is_stale());
    assert_eq!(t.eager.asked.load(Relaxed), 0);
}

/// Named after the decision (a slot written 0 -> 1): live again, armed,
/// every subresource queued, as for any stale texture.
#[test]
fn eager_naming_a_texture_the_decision_made_stale_revives_it() {
    let (t, _card, old, _new, _lone) = eager_setup();
    t.eager_decide_step();
    assert!(old.is_stale());
    t.on_named_with(key(1), old.id());
    assert!(!old.is_stale());
    let n = old
        .texture()
        .desc
        .source
        .as_ref()
        .unwrap()
        .subresources
        .len() as u32;
    assert!(
        pending_of(&t).contains(&(old.texture_id().0, (0..n).collect())),
        "every subresource queued"
    );
    assert_eq!(t.counters().named_stale, 1);
}

/// The decision and a naming from two threads at once do not deadlock (the
/// decision holds the stale lock across the card's answer; the naming takes
/// it after vkdesc let go of its map).
#[test]
fn eager_deciding_and_naming_from_two_threads_do_not_deadlock() {
    for _ in 0..50 {
        let (t, _card, old, _new, _lone) = eager_setup();
        let (t2, old2) = (t.clone(), old.clone());
        let h = std::thread::spawn(move || t2.on_named_with(key(1), old2.id()));
        within("the decision against on_named", move || {
            t.eager_decide_step();
        });
        h.join().unwrap();
    }
}

/// An eager flag made after an audit pass took its snapshot stays through
/// that pass (its newer texture is not in it).
#[test]
fn eager_the_audit_keeps_a_flag_made_after_its_snapshot() {
    let (t, card) = setup();
    t.stale_on.store(true, Relaxed);
    *card.named_slots.lock().unwrap() = Some(Default::default());
    let lone = make(&t, 3);
    // As if flagged by a creation after the next pass's snapshot (far
    // ahead of any pass another test may run meanwhile).
    let ahead = crate::vk_tex::eager_super::AUDIT_GEN
        .load(Relaxed)
        .wrapping_add(1000);
    lone.superseded.store(true, Relaxed);
    lone.eager_gen.store(ahead, Relaxed);
    t.audit();
    assert!(lone.superseded(), "kept");
    assert_eq!(lone.eager_gen.load(Relaxed), ahead);
}

/// The index forgets retired textures: a texture made over the memory of one
/// that is gone flags nothing.
#[test]
fn eager_a_retired_texture_is_not_flagged() {
    let (t, card) = setup();
    t.stale_on.store(true, Relaxed);
    *card.named_slots.lock().unwrap() = Some(Default::default());
    let old = make(&t, 1);
    let id = old.texture_id();
    drop(old);
    assert!(t.release(&key(1), || {}, || {}, || {}));
    t.drain_dead_all();
    let _new = over(&t, 101, 1);
    assert_eq!(t.eager.queued(), 0);
    assert_eq!(t.eager.marked.load(Relaxed), 0);
    t.eager.prune();
    assert!(t.by_id(id).is_none());
}

// ---- the frame coalescing's hold ----

/// A texture re-uploaded four times already (frame coalescing applies), and
/// uploaded again in this frame: its next mark of the frame is held out of
/// the walk (not put back into `pending`), and later calls of the frame do
/// not visit it. A later frame's first call moves it back.
#[test]
fn hold_a_coalesced_mark_waits_for_a_later_frame_out_of_the_walk() {
    if !coalesce_hold_on() {
        return;
    }
    let (t, card) = setup();
    let x = make(&t, 1);
    let id = x.texture_id();
    // Five uploads in the same frame: the fifth leaves `reup_count` at 4.
    for _ in 0..5 {
        dirty_one(&t, &x, 0);
    }
    let n = uploaded(&card, id).len();
    assert!(x.reup_count.load(Relaxed) >= 4);
    dirty_one(&t, &x, 1);
    assert_eq!(uploaded(&card, id).len(), n, "coalesced, not uploaded");
    assert!(
        !pending_of(&t).iter().any(|(i, _)| *i == id.0),
        "held, not pending"
    );
    let held: Vec<u32> = t.table.lock().unwrap().held[&id].iter().copied().collect();
    assert_eq!(held, vec![1]);
    // Later calls of the same frame leave it held.
    t.on_release_with(&rec(), &[], &mut Vec::new());
    assert!(t.table.lock().unwrap().held.contains_key(&id));
    // A later frame: moved back and visited (coalesced again here: the
    // fake frame never moves, so its last upload is still "this frame").
    t.table.lock().unwrap().held_frame = u32::MAX;
    t.on_release_with(&rec(), &[], &mut Vec::new());
    let table = t.table.lock().unwrap();
    assert!(!table.pending.contains_key(&id));
    assert_eq!(table.held_frame, crate::frame::current() as u32);
    assert!(table.held.contains_key(&id));
}

/// A release takes what is held for the texture with it.
#[test]
fn hold_a_release_drops_what_is_held() {
    if !coalesce_hold_on() {
        return;
    }
    let (t, _card) = setup();
    let x = make(&t, 1);
    for _ in 0..6 {
        dirty_one(&t, &x, 0);
    }
    let id = x.texture_id();
    assert!(t.table.lock().unwrap().held.contains_key(&id));
    drop(x);
    assert!(t.release(&key(1), || {}, || {}, || {}));
    assert!(!t.table.lock().unwrap().held.contains_key(&id));
}

// ---- the walk's stale prefilter ----

/// A mark of a stale texture is dropped before any turn (counted as a mark,
/// no re-arm, no upload); a pending-only turn of it still uploads what was
/// pending.
#[test]
fn prefilter_a_mark_of_a_stale_texture_takes_no_turn() {
    let (t, card, old, _new, _lone) = eager_setup();
    // The batched walk (the prefilter is its collect step's).
    card.hashing.store(true, Relaxed);
    t.eager_decide_step();
    assert!(old.is_stale());
    let id = old.texture_id();
    let before = TEX_HOOK_STATS.pre_stale.load(Relaxed);
    dirty_one(&t, &old, 0);
    dirty_one(&t, &old, 1);
    if stale_prefilter_on() {
        assert!(TEX_HOOK_STATS.pre_stale.load(Relaxed) >= before + 2);
    }
    assert_eq!(rearms_of(&card, id), 0);
    assert!(uploaded(&card, id).is_empty());
    assert_eq!(t.counters().marks, 2);
    // Pending only (a naming's queue): uploaded.
    t.table
        .lock()
        .unwrap()
        .pending
        .entry(id)
        .or_default()
        .insert(0);
    t.on_release_with(&rec(), &[], &mut Vec::new());
    assert_eq!(uploaded(&card, id), vec![vec![0]]);
}

/// The page index against a plain list: a texture added finds the older live
/// ones its range overlaps, once each, oldest first; `newer_over` the newer
/// ones; and a pruned index holds the pages of the live ones.
#[test]
fn the_overlap_index_finds_what_a_walk_of_all_textures_finds() {
    use crate::vk_tex::eager_super::Index;
    /// One that was added: its range and shape, and the texture while it
    /// lives (the index is given the ids; the textures are only told apart).
    struct Added {
        id: u32,
        range: (u64, u64),
        shape: u64,
        t: Option<Arc<VkTexture>>,
    }
    let page = 1u64 << 16;
    let mut rng = Rng(0x1dea_1dea_1dea);
    // Nothing but the returned Arc keeps such a texture alive.
    let lone = || {
        let (t, _card) = setup();
        make(&t, 1)
    };
    let index = Index::default();
    let mut all: Vec<Added> = Vec::new();
    let ptrs = |v: &[Arc<VkTexture>]| v.iter().map(Arc::as_ptr).collect::<Vec<_>>();
    let (mut found_older, mut found_newer) = (0, 0);
    for step in 0..400u32 {
        // Pages 0..100, so that some share a shard; ends on a page's edge,
        // or a little to either side.
        let edge = |rng: &mut Rng| (1 + rng.below(100)) * page - 1 + rng.below(3);
        let (from, to) = (edge(&mut rng), edge(&mut rng));
        let range = (from.min(to), from.max(to).min(from.min(to) + 9 * page));
        let live = |a: &&Added| a.t.is_some();
        let meets = |a: &&Added, r: (u64, u64)| a.range.0 < r.1 && r.0 < a.range.1;
        if range.0 < range.1 {
            // Two threads that made textures may add them the other way
            // round: an id may be below one added before.
            let id = 10 * step + 1 + 23 * rng.below(2) as u32;
            let (shape, t) = (rng.below(2), lone());
            let got = index.add(&t, id, range.0, range.1, shape);
            let mut want: Vec<&Added> = all
                .iter()
                .filter(live)
                .filter(|a| a.id < id && meets(a, range))
                .collect();
            want.sort_by_key(|a| a.id);
            let got_t: Vec<_> = got.iter().filter_map(|(w, _)| w.upgrade()).collect();
            let want_t: Vec<_> = want.iter().filter_map(|a| a.t.clone()).collect();
            assert_eq!(ptrs(&got_t), ptrs(&want_t), "step {step}");
            let same: Vec<bool> = want
                .iter()
                .map(|a| a.range == range && a.shape == shape)
                .collect();
            assert_eq!(got.iter().map(|g| g.1).collect::<Vec<_>>(), same);
            found_older += got.len();
            all.push(Added {
                id,
                range,
                shape,
                t: Some(t),
            });
        }
        // Another range of the same kind, and at times an empty one.
        let (from, to) = (edge(&mut rng), edge(&mut rng));
        let older = 10 * rng.below(u64::from(step) + 1) as u32;
        let mut got = index.newer_over(older, from, to);
        let mut want: Vec<Arc<VkTexture>> = all
            .iter()
            .filter(live)
            .filter(|a| from < to && a.id > older && meets(a, (from, to)))
            .filter_map(|a| a.t.clone())
            .collect();
        got.sort_by_key(Arc::as_ptr);
        want.sort_by_key(Arc::as_ptr);
        assert_eq!(ptrs(&got), ptrs(&want), "step {step}: {from:#x}..{to:#x}");
        found_newer += got.len();
        drop((got, want));
        if rng.below(3) != 0 {
            let n = rng.below(all.len().max(1) as u64) as usize;
            if let Some(a) = all.get_mut(n) {
                a.t = None;
            }
        }
        if step % 50 == 49 {
            index.prune();
            let pages: u64 = all
                .iter()
                .filter(live)
                .map(|a| ((a.range.1 - 1) >> 16) - (a.range.0 >> 16) + 1)
                .sum();
            assert_eq!(index.entries.load(Relaxed), pages, "step {step}");
        }
    }
    assert!(
        found_older > 200 && found_newer > 200,
        "{found_older} older, {found_newer} newer"
    );
}
