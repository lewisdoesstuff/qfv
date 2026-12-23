//! The card-budget audit and what it says of superseded textures.

use super::*;

// ---- WP-M23: the card-budget audit ----

#[test]
fn the_audit_counts_live_textures_overlaps_the_backlog_and_unmapped_levels() {
    let (t, card) = setup();
    // Two textures of one description over one source (a second resource
    // object over memory a live one still holds), and a third elsewhere.
    let a = make(&t, 1);
    let b = t
        .get_or_create(key(100), &plain(256, 256, RGBA8, 2), addr(1))
        .expect("a second texture over the same source");
    let c = make(&t, 2);
    // The title unmapped the finer level of the third.
    card.scripted
        .lock()
        .unwrap()
        .insert(addr(2), vec![false, true]);
    // An upload the ring had no room for: two subresources wait.
    lock(&t.table)
        .pending
        .entry(c.texture_id())
        .or_default()
        .extend([0u32, 1]);
    let (r, pending_textures, pending_subs) = t.audit();
    assert_eq!((r.live, r.resource, r.placed, r.no_source), (3, 3, 0, 0));
    assert_eq!((r.same_shape.clusters, r.same_shape.textures), (1, 2));
    assert_eq!(r.format_dup.clusters + r.other.clusters, 0);
    assert_eq!(r.unmapped_textures, 1, "{r:?}");
    assert!(r.unmapped_src_bytes > 0);
    assert_eq!((pending_textures, pending_subs), (1, 2));
    drop((a, b, c));
}

// ---- WP-M25: superseded textures ----

/// A newer texture of the same description over `addr(n)`, under `key(k)`.
pub(super) fn over(t: &Textures, k: u64, n: u64) -> Arc<VkTexture> {
    t.get_or_create(key(k), &plain(256, 256, RGBA8, 2), addr(n))
        .expect("a newer texture over the same source")
}

/// Run 1150 in miniature: three old textures, each with a newer one over its
/// source. The first is named by two heap slots and was named a few frames
/// ago; the second has no slot and was last named 900 frames back; the third
/// has no slot and was never named. The audit says which are retirable.
#[test]
fn m25_the_audit_reads_the_slots_and_last_use_of_the_superseded() {
    let (t, card) = setup();
    card.image_bytes.store(MIB, Relaxed);
    let (o1, o2, o3) = (make(&t, 1), make(&t, 2), make(&t, 3));
    let (n1, n2, n3) = (over(&t, 101, 1), over(&t, 102, 2), over(&t, 103, 3));
    *card.named_slots.lock().unwrap() = Some([(key(1), 2)].into());
    card.policy.note_use(o1.texture_id(), 995);
    card.policy.note_use(o2.texture_id(), 100);
    card.policy.note_use(n1.texture_id(), 1000); // the clock
    let (r, _, _) = t.audit();
    let s = r.sup;
    let tl = |n: u64| audit::Tally {
        textures: n,
        bytes: n * MIB,
    };
    let none = audit::Tally::default();
    assert!(s.slots_known, "{s:?}");
    assert_eq!(s.old, tl(3), "{s:?}");
    assert_eq!(s.old_unnamed, tl(2), "{s:?}");
    assert_eq!(s.old_by_age, [tl(1), none, tl(1), tl(1)], "{s:?}");
    assert_eq!(s.old_unnamed_by_age, [none, none, tl(1), tl(1)], "{s:?}");
    assert_eq!((s.direct, s.direct_covered), (tl(3), tl(3)), "{s:?}");
    assert_eq!(s.retirable_by_age, [none, none, tl(1), tl(1)], "{s:?}");
    // The flags the hook reads.
    for o in [&o1, &o2, &o3] {
        assert!(o.superseded());
    }
    for n in [&n1, &n2, &n3] {
        assert!(!n.superseded());
    }
    // The title releases the newer one over the first: nothing overlaps it
    // any more, and the next pass clears its flag.
    assert!(t.release(&key(101), || {}, || {}, || {}));
    drop(n1);
    t.drain_dead();
    let (r, _, _) = t.audit();
    assert!(!o1.superseded() && o2.superseded() && o3.superseded());
    assert_eq!(r.sup.direct, tl(2));
    assert_eq!(r.sup.old, tl(2));
}

/// A card that cannot say which slots name a texture leaves the "no slot"
/// figures at 0 and says so; the age figures are still read.
#[test]
fn m25_a_card_that_does_not_know_the_slots_is_reported_as_such() {
    let (t, card) = setup();
    card.image_bytes.store(MIB, Relaxed);
    let o = make(&t, 1);
    let n = over(&t, 101, 1);
    card.policy.note_use(o.texture_id(), 10);
    card.policy.note_use(n.texture_id(), 20);
    let (r, _, _) = t.audit();
    assert!(!r.sup.slots_known);
    assert_eq!(r.sup.old.textures, 1);
    assert_eq!(r.sup.old_unnamed, audit::Tally::default());
    assert_eq!(
        r.sup.retirable_by_age,
        [audit::Tally::default(); audit::AGES]
    );
    assert_eq!(
        r.sup.old_by_age[0].textures, 1,
        "10 frames before the clock"
    );
    drop(n);
}

pub(super) fn sub_bytes(t: &VkTexture, i: usize) -> u64 {
    t.texture().desc.source.as_ref().unwrap().subresources[i].1
}

/// The release hook's marks and uploads that land on a superseded texture are
/// counted apart: the marks (a dirty texture per release), the subresources
/// done and their source bytes. What the card did not do is not counted.
#[test]
fn m25_marks_and_uploads_on_superseded_textures_are_counted() {
    let (t, card) = setup();
    let old = make(&t, 1);
    let new = over(&t, 101, 1);
    let lone = make(&t, 2);
    // Before any audit pass nothing is flagged: all of it counts as ordinary.
    t.on_release_with(
        &rec(),
        &[(lone.texture_id(), sub_range(&lone, 0))],
        &mut Vec::new(),
    );
    let c = t.counters();
    assert_eq!((c.marks, c.marks_superseded), (1, 0));
    assert_eq!((c.done_subs, c.done_subs_superseded), (1, 0));
    assert_eq!(c.done_src_bytes, sub_bytes(&lone, 0));

    t.audit();
    assert!(old.superseded() && !new.superseded() && !lone.superseded());
    // The card does not do subresource 1 of any texture (a full ring, say).
    *card.not_done.lock().unwrap() = vec![1];
    let dirty = [
        (old.texture_id(), sub_range(&old, 0)),
        (new.texture_id(), sub_range(&new, 0)),
        (old.texture_id(), sub_range(&old, 1)),
        (lone.texture_id(), sub_range(&lone, 1)),
    ];
    t.on_release_with(&rec(), &dirty, &mut Vec::new());
    let c = t.counters();
    // Three textures marked in this release, one of them superseded.
    assert_eq!((c.marks, c.marks_superseded), (1 + 3, 1));
    // Done: old sub 0, new sub 0 (sub 1 of each came back not done); lone had
    // only sub 1, which is not done.
    assert_eq!((c.done_subs, c.done_subs_superseded), (1 + 2, 1));
    assert_eq!(
        (c.done_src_bytes, c.done_src_bytes_superseded),
        (
            sub_bytes(&lone, 0) + sub_bytes(&old, 0) + sub_bytes(&new, 0),
            sub_bytes(&old, 0)
        )
    );
}
