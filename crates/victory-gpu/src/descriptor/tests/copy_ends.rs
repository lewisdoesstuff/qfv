//! Where the two ends of a descriptor copy are, and the heaps' snapshot when
//! it does not hold them all.

use std::sync::atomic::Ordering::Release;

use super::*;
use crate::vkdesc::CopyEnds;

/// A heap whose slots start at `start` (addresses only: nothing here reads a
/// descriptor), known to the lookups if `visible`; it leaves them when it is
/// dropped.
fn heap_at(start: u64, kind: u32, count: u32, visible: bool) -> Box<Heap> {
    let heap = Box::new(Heap {
        object: Object::new(&FUNCTIONS),
        desc: HeapDesc {
            kind,
            count,
            flags: u32::from(visible),
            nodes: 0,
        },
        start,
        memory: None,
        written: None,
    });
    if visible {
        let at = std::ptr::from_ref::<Heap>(&heap) as usize;
        let size = u64::from(increment(kind).unwrap()) * u64::from(count.max(1));
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.push((start, start + size, at));
        update_shader_heap_bounds(&heaps);
        crate::front_cache::HEAPS_GENERATION.fetch_add(1, Release);
    }
    heap
}

fn slot(found: Option<(&Heap, u32)>) -> Option<(usize, u32)> {
    found.map(|(h, i)| (std::ptr::from_ref(h) as usize, i))
}

/// The destination is always looked up; the source only for a copy of views
/// into a shader-visible view heap, the one kind a slot copy takes. Each is
/// what `shader_slot` says of the handle.
#[test]
fn a_copys_ends_are_what_each_lookup_finds() {
    const AT: u64 = 0x7d00_0000_0000;
    let views = heap_at(AT, 0, 64, true);
    let samplers = heap_at(AT + 0x10_0000, 1, 64, true);
    // A shader-visible heap of no descriptors: its bytes hold one, no slot.
    let empty = heap_at(AT + 0x20_0000, 0, 0, true);
    let plain = heap_at(AT + 0x30_0000, 0, 64, false);
    let at = |h: &Heap, i: u64| h.start + i * u64::from(increment(h.desc.kind).unwrap());
    let handles = [
        at(&views, 0),
        at(&views, 63),
        at(&views, 64),
        at(&samplers, 5),
        at(&empty, 0),
        at(&plain, 9),
        AT - 32,
    ];
    let views_at = std::ptr::from_ref::<Heap>(&views) as usize;
    let mut slot_copies = 0;
    for kind in [0, 1] {
        for dst in handles {
            for src in handles {
                let ends = CopyEnds::find(kind, dst, src);
                assert_eq!(slot(ends.to), slot(shader_slot(dst)));
                let into_views = kind == 0 && slot(ends.to).is_some_and(|(h, _)| h == views_at);
                let want = if into_views { shader_slot(src) } else { None };
                assert_eq!(
                    slot(ends.from),
                    slot(want),
                    "kind {kind}, {src:#x} to {dst:#x}"
                );
                slot_copies += u32::from(ends.from.is_some());
            }
        }
    }
    // Two destination slots in the view heap; three sources have a slot.
    assert_eq!(slot_copies, 2 * 3);
    assert_eq!(slot(shader_slot(at(&empty, 0))), None);
    assert!(
        snap_find(at(&empty, 0)).is_some(),
        "the bytes are the heap's"
    );
}

/// With more heaps than a thread's snapshot holds, every lookup reads the
/// list; with few again, the snapshot. Both find each heap and nothing else.
#[test]
fn more_heaps_than_the_snapshot_holds_are_all_found() {
    const AT: u64 = 0x7c00_0000_0000;
    const STEP: u64 = 0x1_0000;
    let mut heaps: Vec<Box<Heap>> = (0..20)
        .map(|i| heap_at(AT + i * STEP, 0, 8, true))
        .collect();
    while !heaps.is_empty() {
        for i in 0..20 {
            let start = AT + i * STEP;
            let want = heaps
                .iter()
                .find(|h| h.start == start)
                .map(|h| std::ptr::from_ref::<Heap>(h) as usize);
            assert_eq!(snap_find(start), want, "heap {i} of {}", heaps.len());
            assert_eq!(snap_find(start + 8 * 32 - 1), want);
            assert_eq!(snap_find(start + 8 * 32), None);
            assert_eq!(
                slot(shader_slot(start + 3 * 32)),
                want.map(|h| (h, 3)),
                "heap {i} of {}",
                heaps.len()
            );
        }
        // (Not in the order they were made.)
        heaps.swap_remove(heaps.len() / 3);
    }
    assert_eq!(snap_find(AT), None);
}
