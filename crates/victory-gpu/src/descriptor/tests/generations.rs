//! An entry's generation at the end of its bits.

use super::*;

/// The generation after the last one is 1: it stays below the bits that say
/// a record is no table entry, and is never 0, which says "free" in `LIVE`.
/// A record of the last generation names nothing once its view went.
#[test]
fn the_generation_after_the_last_is_the_first() {
    // A resource address no other test uses.
    const RESOURCE: usize = 0x6666_0000_1230;
    let view = View::Shader(RESOURCE, None);
    let [i, _] = {
        let mut views = views_write();
        let [i, generation] = views.entry(view.clone());
        // As after 2^30 - 2 views in this entry.
        assert!(generation >= 1);
        views.list[i as usize].1 = GENERATIONS;
        set_live(i, GENERATIONS);
        [i, GENERATIONS]
    };
    assert_eq!(GENERATIONS >> KIND_SHIFT, 0, "still a table entry");
    let words = [VIEW_TAG, i, GENERATIONS];
    assert_eq!(view_at(i, GENERATIONS), Some(view));
    assert!(record_still_names(words));
    forget(RESOURCE);
    assert_eq!(view_at(i, GENERATIONS), None);
    assert!(!record_still_names(words));
    // 1, or a little more if another test's views had the entry since.
    let next = views_read().list[i as usize].1;
    assert!((1..1000).contains(&next), "{next:#x}");
}
