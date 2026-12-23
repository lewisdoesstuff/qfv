use super::{SHADER_HEAPS, snap_find};
use std::sync::atomic::Ordering::Release;

/// `VICTORY_HEAP_SNAP`: a thread's snapshot finds a registered range,
/// finds nothing outside every range without a lock, and follows a heap
/// made or dropped (the generation moves).
#[test]
fn the_snapshot_follows_heaps_made_and_dropped() {
    // Far from any real heap's handles; our own fake heap addresses.
    let (a, b) = (0x7e00_0000_0000u64, 0x7e00_1000_0000u64);
    let bump = || crate::front_cache::HEAPS_GENERATION.fetch_add(1, Release);
    {
        let mut heaps = SHADER_HEAPS.write().unwrap();
        heaps.push((a, a + 0x1000, 0x1111));
        bump();
    }
    assert_eq!(snap_find(a + 0x10), Some(0x1111));
    assert_eq!(snap_find(b + 0x10), None, "outside every range");
    {
        let mut heaps = SHADER_HEAPS.write().unwrap();
        heaps.push((b, b + 0x1000, 0x2222));
        bump();
    }
    assert_eq!(snap_find(b + 0x10), Some(0x2222), "a heap made later");
    {
        let mut heaps = SHADER_HEAPS.write().unwrap();
        heaps.retain(|&(_, _, at)| at != 0x1111 && at != 0x2222);
        bump();
    }
    assert_eq!(snap_find(a + 0x10), None, "a dropped heap");
    assert_eq!(snap_find(b + 0x10), None);
}
