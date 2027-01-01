use super::{
    FUNCTIONS, Heap, HeapDesc, SHADER_HEAPS, SHADER_HEAPS_HI, SHADER_HEAPS_LO, shader_heap_bounds,
    shader_slot, snap_find, update_shader_heap_bounds,
};
use crate::object::Object;
use std::sync::atomic::Ordering::{Acquire, Release};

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
        update_shader_heap_bounds(&heaps);
        bump();
    }
    assert_eq!(snap_find(a + 0x10), Some(0x1111));
    assert_eq!(snap_find(b + 0x10), None, "outside every range");
    {
        let mut heaps = SHADER_HEAPS.write().unwrap();
        heaps.push((b, b + 0x1000, 0x2222));
        update_shader_heap_bounds(&heaps);
        bump();
    }
    assert_eq!(snap_find(b + 0x10), Some(0x2222), "a heap made later");
    {
        let mut heaps = SHADER_HEAPS.write().unwrap();
        heaps.retain(|&(_, _, at)| at != 0x1111 && at != 0x2222);
        update_shader_heap_bounds(&heaps);
        bump();
    }
    assert_eq!(snap_find(a + 0x10), None, "a dropped heap");
    assert_eq!(snap_find(b + 0x10), None);
}

#[test]
fn shader_heap_bounds_empty_single_multiple_and_removal() {
    assert_eq!(shader_heap_bounds(&[]), (u64::MAX, 0));
    let a = (0x1_0000_0000u64, 0x1_0001_0000u64, 1);
    let b = (0x2_0000_0000u64, 0x2_0002_0000u64, 2);
    let c = (0x0_8000_0000u64, 0x0_8000_4000u64, 3);
    assert_eq!(shader_heap_bounds(&[a]), (a.0, a.1));
    assert_eq!(shader_heap_bounds(&[a, b]), (a.0, b.1));
    assert_eq!(shader_heap_bounds(&[a, b, c]), (c.0, b.1));
    // Remove lowest, highest, and remaining.
    assert_eq!(shader_heap_bounds(&[a, b]), (a.0, b.1));
    assert_eq!(shader_heap_bounds(&[a]), (a.0, a.1));
    assert_eq!(shader_heap_bounds(&[]), (u64::MAX, 0));
}

/// Serial test of `SHADER_HEAPS_LO..SHADER_HEAPS_HI` and `shader_slot` across
/// empty state, single heap, multiple heaps, and heap removal (saving and
/// restoring any pre-existing entries from earlier tests in the process).
#[test]
fn serial_shader_slot_bounds_tracks_empty_single_multiple_and_removal() {
    struct Restore(Vec<(u64, u64, usize)>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
            *heaps = std::mem::take(&mut self.0);
            update_shader_heap_bounds(&heaps);
            crate::front_cache::HEAPS_GENERATION.fetch_add(1, Release);
        }
    }
    let saved = {
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        let old = std::mem::take(&mut *heaps);
        update_shader_heap_bounds(&heaps);
        crate::front_cache::HEAPS_GENERATION.fetch_add(1, Release);
        old
    };
    let _restore = Restore(saved);

    let make_heap = |start: u64, count: u32| -> Box<Heap> {
        let h = Box::new(Heap {
            object: Object::new(&FUNCTIONS),
            desc: HeapDesc {
                kind: 0,
                count,
                flags: 1,
                nodes: 0,
            },
            start,
            memory: None,
            written: None,
        });
        let at = std::ptr::from_ref::<Heap>(&h) as usize;
        let end = start + u64::from(count) * 32;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.push((start, end, at));
        update_shader_heap_bounds(&heaps);
        crate::front_cache::HEAPS_GENERATION.fetch_add(1, Release);
        h
    };

    // Empty bounds: (u64::MAX, 0), every handle rejected.
    assert_eq!(SHADER_HEAPS_LO.load(Acquire), u64::MAX);
    assert_eq!(SHADER_HEAPS_HI.load(Acquire), 0);
    assert!(shader_slot(0).is_none());
    assert!(shader_slot(0x7f00_0000_0000).is_none());
    assert!(shader_slot(u64::MAX).is_none());

    // Single heap: [A, A + 64 * 32).
    let a_start = 0x7f00_1000_0000u64;
    let a_end = a_start + 64 * 32;
    let ha = make_heap(a_start, 64);
    assert_eq!(SHADER_HEAPS_LO.load(Acquire), a_start);
    assert_eq!(SHADER_HEAPS_HI.load(Acquire), a_end);
    assert!(shader_slot(a_start - 32).is_none());
    assert_eq!(shader_slot(a_start).map(|(_, i)| i), Some(0));
    assert_eq!(shader_slot(a_end - 32).map(|(_, i)| i), Some(63));
    assert!(shader_slot(a_end).is_none());

    // Add a lower heap and a higher heap: bounds span [C, B_end).
    let b_start = 0x7f00_2000_0000u64;
    let b_end = b_start + 32 * 32;
    let c_start = 0x7f00_0000_0000u64;
    let c_end = c_start + 16 * 32;
    let hb = make_heap(b_start, 32);
    let hc = make_heap(c_start, 16);
    assert_eq!(SHADER_HEAPS_LO.load(Acquire), c_start);
    assert_eq!(SHADER_HEAPS_HI.load(Acquire), b_end);
    assert!(shader_slot(c_start - 32).is_none());
    assert_eq!(shader_slot(c_start).map(|(_, i)| i), Some(0));
    assert!(shader_slot(c_end).is_none(), "gap between C and A");
    assert_eq!(shader_slot(a_start + 64).map(|(_, i)| i), Some(2));
    assert!(shader_slot(a_end).is_none(), "gap between A and B");
    assert_eq!(shader_slot(b_start + 32).map(|(_, i)| i), Some(1));
    assert!(shader_slot(b_end).is_none());

    // Drop lowest (C): LO tightens to A.
    drop(hc);
    assert_eq!(SHADER_HEAPS_LO.load(Acquire), a_start);
    assert_eq!(SHADER_HEAPS_HI.load(Acquire), b_end);
    assert!(shader_slot(c_start).is_none());
    assert_eq!(shader_slot(a_start).map(|(_, i)| i), Some(0));
    assert_eq!(shader_slot(b_start).map(|(_, i)| i), Some(0));

    // Drop highest (B): HI tightens to A_end.
    drop(hb);
    assert_eq!(SHADER_HEAPS_LO.load(Acquire), a_start);
    assert_eq!(SHADER_HEAPS_HI.load(Acquire), a_end);
    assert!(shader_slot(b_start).is_none());
    assert_eq!(shader_slot(a_start).map(|(_, i)| i), Some(0));

    // Drop last (A): bounds return to empty (u64::MAX, 0).
    drop(ha);
    assert_eq!(SHADER_HEAPS_LO.load(Acquire), u64::MAX);
    assert_eq!(SHADER_HEAPS_HI.load(Acquire), 0);
    assert!(shader_slot(a_start).is_none());
}
