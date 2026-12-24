//! The slot audit's classes and the key slot set.

use super::*;

// vk-fix-slot-audit: the slot audit's classes on facts read together (run
// 1822's audit read the map and the heap 100-300 ms apart). A depth
// texture's unordered view names its twin, not the current image: not
// "not current" (1822's 316). A slot holding a live view the index does
// not list it under is "unindexed" (the image's retire would miss it);
// one holding no live view is "dangling".
#[test]
fn vk_cpu_slot_audit_classes() {
    use slot_audit::{Books, Class, Snap, classify};
    let (cur, twin, old, other) = (
        vk::Image::from_raw(0x100),
        vk::Image::from_raw(0x200),
        vk::Image::from_raw(0x300),
        vk::Image::from_raw(0x400),
    );
    let (w_cur, w_twin, w_old, w_other) = (0x11u64, 0x22, 0x33, 0x44);
    let live: HashMap<u64, vk::Image> =
        [(w_cur, cur), (w_twin, twin), (w_old, old), (w_other, other)].into();
    let words_of: HashMap<vk::Image, Vec<u64>> = [
        (cur, vec![w_cur]),
        (twin, vec![w_twin]),
        (old, vec![w_old]),
        (other, vec![w_other]),
    ]
    .into();
    let current: HashMap<u64, Option<(vk::Image, Vec<vk::Image>)>> =
        [(7, Some((cur, vec![twin]))), (9, None)].into();
    let books = Books {
        live: &live,
        words_of: &words_of,
        current: &current,
        nulls: [0xAA, 0xBB],
    };
    let key = TexKey::Resource(0x1000);
    let snap = |entry: Option<(TexKey, u64, Option<vk::Image>)>,
                mapped: u64,
                indexed: Option<vk::Image>| Snap {
        slot: 5,
        entry,
        mapped,
        shadow: mapped,
        indexed,
    };
    let c = |s: Snap| classify(&s, &books);
    // Sound: the current image, a twin, a null.
    assert_eq!(c(snap(Some((key, 7, Some(cur))), w_cur, Some(cur))), vec![]);
    assert_eq!(
        c(snap(Some((key, 7, Some(twin))), w_twin, Some(twin))),
        vec![]
    );
    assert_eq!(c(snap(Some((key, 7, None)), 0xAA, None)), vec![]);
    assert_eq!(c(snap(None, 0, None)), vec![]);
    // An old image of the texture (a repoint missed it): not current.
    assert_eq!(
        c(snap(Some((key, 7, Some(old))), w_old, Some(old))),
        vec![Class::NotCurrent]
    );
    // A texture that is gone.
    assert_eq!(
        c(snap(Some((key, 9, Some(cur))), w_cur, Some(cur))),
        vec![Class::NotCurrent]
    );
    // The map names one image, the heap holds another's view.
    assert_eq!(
        c(snap(Some((key, 7, Some(cur))), w_other, Some(other))),
        vec![Class::Wrong]
    );
    // No map entry: untracked; harmless while the index lists it.
    assert_eq!(c(snap(None, w_cur, Some(cur))), vec![Class::Untracked]);
    // Not under its image in the index: the image's retire misses it.
    assert_eq!(
        c(snap(None, w_cur, None)),
        vec![Class::Untracked, Class::Unindexed]
    );
    assert_eq!(
        c(snap(Some((key, 7, Some(cur))), w_cur, Some(other))),
        vec![Class::Unindexed]
    );
    // A descriptor of no live view.
    assert_eq!(
        c(snap(None, 0x99, None)),
        vec![Class::Untracked, Class::Dangling]
    );
    // The heap and the shadow differ.
    let mut s = snap(Some((key, 7, Some(cur))), w_cur, Some(cur));
    s.shadow = 0xAA;
    assert_eq!(c(s), vec![Class::Diverged]);
}

// vk-take-pin-batch: a key's slot set across the list/hash boundary
// behaves as a plain set (inserts twice, removes of absent slots, growth
// past `KEY_SET_BIG` and shrinking back), checked against a BTreeSet.
#[test]
fn vk_cpu_key_slot_set_big_matches_a_plain_set() {
    use std::collections::BTreeSet;
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    let mut saw_big = false;
    for round in 0..40 {
        let mut set = KeySlotSet::default();
        let mut want = BTreeSet::new();
        // Rounds alternate between a pool that stays small and one that
        // grows well past the threshold.
        let pool = if round % 2 == 0 { 20 } else { 400 };
        for _ in 0..3000 {
            let s = rnd(pool) as u32;
            if rnd(3) == 0 {
                set.remove(s);
                want.remove(&s);
            } else {
                set.insert(s);
                want.insert(s);
            }
            saw_big |= matches!(set, KeySlotSet::Big(_));
            assert_eq!(set.len(), want.len());
            assert_eq!(set.is_empty(), want.is_empty());
        }
        assert_eq!(
            set.to_sorted_vec(),
            want.iter().copied().collect::<Vec<_>>()
        );
        let mut each = Vec::new();
        set.for_each(|s| each.push(s));
        each.sort_unstable();
        assert_eq!(each, want.iter().copied().collect::<Vec<_>>());
        // Emptied whole, it is `Empty` again.
        for s in want.clone() {
            set.remove(s);
        }
        assert!(set.is_empty() && matches!(set, KeySlotSet::Empty));
    }
    assert!(saw_big, "the large pool never made a Big set");
}
