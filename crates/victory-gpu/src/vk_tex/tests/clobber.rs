//! vk-tex-super-and-res-opt: the re-uploads of a superseded texture's
//! subresources that newer textures own (`vk_tex/clobber.rs`), through the
//! fake card of the parent module.

use super::*;

/// An old texture (key 1, 256x256 RGBA8, two levels) a heap slot names (so
/// the stale rule never takes it), with the stale gate on (the page index is
/// filled); its first release uploaded both levels.
fn clob_setup() -> (Arc<Textures>, Arc<FakeCard>, Arc<VkTexture>) {
    let (t, card) = setup();
    t.stale_on.store(true, Relaxed);
    *card.named_slots.lock().unwrap() = Some([(key(1), 1), (key(101), 1), (key(102), 1)].into());
    let old = make(&t, 1);
    dirty_one(&t, &old, 0);
    assert!(
        !uploaded(&card, old.texture_id()).is_empty(),
        "filled first"
    );
    (t, card, old)
}

/// A newer texture of another shape over the old one's bytes: 512x256, one
/// level (twice the old one's first level).
fn wide_over(t: &Textures, k: u64, n: u64) -> Arc<VkTexture> {
    t.get_or_create(key(k), &plain(512, 256, RGBA8, 1), addr(n))
        .expect("a newer texture of another shape")
}

/// The absolute title range of subresource `i` of `t`.
fn abs(t: &VkTexture, i: usize) -> (u64, u64) {
    let cur = t.texture();
    let s = cur.desc.source.as_ref().unwrap();
    let (o, l) = s.subresources[i];
    (s.address + o, s.address + o + l)
}

fn uploads_of_sub(card: &FakeCard, t: &VkTexture, sub: u32) -> usize {
    uploaded(card, t.texture_id())
        .iter()
        .filter(|u| u.contains(&sub))
        .count()
}

/// Covered whole by a newer texture of another shape, already filled, not
/// named since: with the rule on, its re-upload is skipped; the old texture
/// stays live (not stale, guard armed).
#[test]
fn clobber_a_level_a_newer_texture_of_another_shape_covers_is_not_reuploaded() {
    let (t, card, old) = clob_setup();
    let new = wide_over(&t, 101, 1);
    assert!(old.superseded(), "flagged at the newer one's creation");
    let (n0, n1) = abs(&new, 0);
    let (o0, o1) = abs(&old, 0);
    assert!(
        n0 <= o0 && o1 <= n1 && (n0, n1) != (o0, o1),
        "covered whole, not an alias"
    );
    t.clobber_force.store(true, Relaxed);
    let before = uploads_of_sub(&card, &old, 0);
    let rearms = rearms_of(&card, old.texture_id());
    dirty_one(&t, &old, 0);
    assert_eq!(uploads_of_sub(&card, &old, 0), before, "skipped");
    assert!(!old.is_stale(), "never stale: a slot names it");
    assert_eq!(
        rearms_of(&card, old.texture_id()),
        rearms + 1,
        "its guard re-armed"
    );
    // The newer texture's own upload is untouched.
    dirty_one(&t, &new, 0);
    assert!(uploads_of_sub(&card, &new, 0) >= 1);
}

/// The same with the rule off: uploaded as before.
#[test]
fn clobber_with_the_rule_off_the_level_is_reuploaded() {
    let (t, card, old) = clob_setup();
    let _new = wide_over(&t, 101, 1);
    let before = uploads_of_sub(&card, &old, 0);
    dirty_one(&t, &old, 0);
    assert_eq!(uploads_of_sub(&card, &old, 0), before + 1);
}

/// A newer texture over exactly the same bytes (same range and shape: a
/// view of the same texels) is an alias: uploaded whatever the rule says.
#[test]
fn clobber_an_alias_of_the_same_bytes_is_reuploaded() {
    let (t, card, old) = clob_setup();
    let _same = over(&t, 102, 1);
    assert!(old.superseded());
    t.clobber_force.store(true, Relaxed);
    let before = uploads_of_sub(&card, &old, 0);
    dirty_one(&t, &old, 0);
    assert_eq!(uploads_of_sub(&card, &old, 0), before + 1);
}

/// Named after the newer texture was made (a slot write or list hold says
/// the title still uses it there): uploaded.
#[test]
fn clobber_a_texture_named_after_the_newer_one_was_made_is_reuploaded() {
    let (t, card, old) = clob_setup();
    let new = wide_over(&t, 101, 1);
    card.policy
        .note_use(old.texture_id(), new.born.wrapping_add(1));
    t.clobber_force.store(true, Relaxed);
    let before = uploads_of_sub(&card, &old, 0);
    dirty_one(&t, &old, 0);
    assert_eq!(uploads_of_sub(&card, &old, 0), before + 1);
}

/// Never filled (the newer texture came before the old one's first upload):
/// the first upload goes, the next one is skipped.
#[test]
fn clobber_a_level_never_uploaded_goes_once_then_is_skipped() {
    let (t, card) = setup();
    t.stale_on.store(true, Relaxed);
    *card.named_slots.lock().unwrap() = Some([(key(1), 1), (key(101), 1)].into());
    let old = make(&t, 1);
    let _new = wide_over(&t, 101, 1);
    t.clobber_force.store(true, Relaxed);
    dirty_one(&t, &old, 0);
    assert_eq!(uploads_of_sub(&card, &old, 0), 1, "the first upload goes");
    dirty_one(&t, &old, 0);
    assert_eq!(uploads_of_sub(&card, &old, 0), 1, "then skipped");
}

/// Covered in part (a smaller newer texture over the start of the old
/// level): uploaded.
#[test]
fn clobber_a_level_covered_in_part_is_reuploaded() {
    let (t, card, old) = clob_setup();
    let (o0, o1) = abs(&old, 0);
    let small = t
        .get_or_create(key(101), &plain(64, 64, RGBA8, 1), o0)
        .expect("a small newer texture");
    let (n0, n1) = abs(&small, 0);
    assert!(
        n0 < o1 && o0 < n1 && (n1 - n0) < (o1 - o0),
        "in part: newer {n0:#x}..{n1:#x}, old {o0:#x}..{o1:#x}"
    );
    t.clobber_force.store(true, Relaxed);
    let before = uploads_of_sub(&card, &old, 0);
    dirty_one(&t, &old, 0);
    assert_eq!(uploads_of_sub(&card, &old, 0), before + 1);
}

/// A covering texture that goes (retired, released) covers nothing: the
/// next re-upload goes again (the decision is made from the live index).
#[test]
fn clobber_a_covering_texture_that_goes_covers_nothing() {
    let (t, card, old) = clob_setup();
    let new = wide_over(&t, 101, 1);
    t.clobber_force.store(true, Relaxed);
    let before = uploads_of_sub(&card, &old, 0);
    dirty_one(&t, &old, 0);
    assert_eq!(uploads_of_sub(&card, &old, 0), before, "skipped");
    assert!(t.release(&key(101), || {}, || {}, || {}));
    drop(new);
    t.drain_dead();
    dirty_one(&t, &old, 0);
    assert_eq!(uploads_of_sub(&card, &old, 0), before + 1, "uploaded again");
}
