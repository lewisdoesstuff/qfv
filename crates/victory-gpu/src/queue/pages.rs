//! The page mappings `CopyPageMappingsBatchX` names, as the title passes them
//! and as calls to the page mapper.

/// Bytes per mapped page.
pub(super) const PAGE: u64 = 64 << 10;

/// A run of destination pages: how they are mapped (0 pool pages from
/// `start` on, 1 pool page `start` each, 2 unmapped, 3 left as they are)
/// and how many.
#[repr(C)]
pub(crate) struct PageRange {
    pub(super) kind: u32,
    pub(super) start: u32,
    pub(super) count: u32,
}

/// The ranges mapped from a destination address on.
#[repr(C)]
pub(crate) struct PageBatch {
    pub(super) destination: u64,
    pub(super) count: u32,
    pub(super) ranges: *const PageRange,
}

impl PageBatch {
    /// The batch's ranges (none for a batch with no list).
    pub(super) fn ranges(&self) -> &[PageRange] {
        if self.ranges.is_null() {
            return &[];
        }
        // SAFETY: the title passes `count` ranges with each batch.
        unsafe { std::slice::from_raw_parts(self.ranges, self.count as usize) }
    }
}

/// Maps every range of `batches`, in order, with `map(at, source, bytes)`
/// (source 0: unmapped). False if one could not be mapped: a mapping refused,
/// a range past the pool's `pool_pages`, or a kind this build does not know;
/// the ranges after it are mapped all the same.
pub(super) fn map_all(
    batches: &[PageBatch],
    pool: u64,
    pool_pages: u32,
    mut map: impl FnMut(u64, u64, u64) -> bool,
) -> bool {
    let mut ok = true;
    for b in batches {
        let mut at = b.destination;
        for r in b.ranges() {
            let len = u64::from(r.count) * PAGE;
            let inside = |pages: u32| r.start.checked_add(pages).is_some_and(|e| e <= pool_pages);
            let source = pool + u64::from(r.start) * PAGE;
            ok &= match r.kind {
                0 if inside(r.count) => map(at, source, len),
                1 if inside(1) => (0..u64::from(r.count)).all(|k| map(at + k * PAGE, source, PAGE)),
                2 => map(at, 0, len),
                3 => true,
                _ => false,
            };
            at += len;
        }
    }
    ok
}

#[cfg(test)]
mod tests {
    use super::*;

    const POOL: u64 = 0x10_0000_0000;
    const AT: u64 = 0x20_0000_0000;

    fn range(kind: u32, start: u32, count: u32) -> PageRange {
        PageRange { kind, start, count }
    }

    fn batch(destination: u64, ranges: &[PageRange]) -> PageBatch {
        PageBatch {
            destination,
            count: ranges.len() as u32,
            ranges: ranges.as_ptr(),
        }
    }

    /// The calls to the mapper, and whether all of it was mapped.
    fn mapped(batches: &[PageBatch], pool_pages: u32) -> (Vec<(u64, u64, u64)>, bool) {
        let mut calls = Vec::new();
        let ok = map_all(batches, POOL, pool_pages, |at, source, len| {
            calls.push((at, source, len));
            true
        });
        (calls, ok)
    }

    /// A range the title leaves as it is still takes its place: the next one
    /// goes behind it.
    #[test]
    fn each_kind_maps_its_pages_one_range_behind_the_other() {
        let ranges = [
            range(0, 4, 3),
            range(3, 9, 2),
            range(1, 7, 2),
            range(2, 0, 5),
        ];
        let (calls, ok) = mapped(&[batch(AT, &ranges)], 16);
        assert!(ok);
        assert_eq!(
            calls,
            [
                (AT, POOL + 4 * PAGE, 3 * PAGE),
                (AT + 5 * PAGE, POOL + 7 * PAGE, PAGE),
                (AT + 6 * PAGE, POOL + 7 * PAGE, PAGE),
                (AT + 7 * PAGE, 0, 5 * PAGE),
            ]
        );
    }

    #[test]
    fn a_range_past_the_pool_is_refused_and_the_rest_still_mapped() {
        for (bad, pages) in [
            (range(0, 14, 3), 3u64),
            (range(1, 16, 2), 2),
            (range(0, u32::MAX, 2), 2),
            (range(1, u32::MAX, 1), 1),
            (range(8, 0, 4), 4),
        ] {
            let ranges = [bad, range(0, 0, 1)];
            let (calls, ok) = mapped(&[batch(AT, &ranges)], 16);
            assert!(!ok);
            assert_eq!(calls, [(AT + pages * PAGE, POOL, PAGE)]);
        }
        // The pool's last page is inside it.
        let ranges = [range(0, 13, 3), range(1, 15, 1)];
        assert!(mapped(&[batch(AT, &ranges)], 16).1);
    }

    #[test]
    fn a_refused_mapping_does_not_stop_the_others() {
        let (a, b) = ([range(0, 0, 1), range(2, 0, 1)], [range(0, 1, 1)]);
        let mut calls = 0;
        let ok = map_all(&[batch(AT, &a), batch(AT * 2, &b)], POOL, 4, |at, _, _| {
            calls += 1;
            at != AT
        });
        assert!(!ok);
        assert_eq!(calls, 3);
    }

    #[test]
    fn a_batch_with_no_list_maps_nothing() {
        let none = PageBatch {
            destination: AT,
            count: 3,
            ranges: std::ptr::null(),
        };
        let ranges = [range(0, 2, 1)];
        let (calls, ok) = mapped(&[none, batch(AT, &ranges), batch(AT, &[])], 4);
        assert!(ok);
        assert_eq!(calls, [(AT, POOL + 2 * PAGE, PAGE)]);
        assert!(mapped(&[], 4).1);
    }
}
