//! Which shards of the reverse map a run of slots needs.

use super::*;

/// The mask of a run is exactly the shards its slots are in, one by one:
/// none left unlocked, none locked for nothing.
#[test]
fn a_runs_shards_are_those_of_its_slots() {
    let page = 1usize << REV_PAGE_SHIFT;
    let whole = REV_SHARDS * page;
    let slot_by_slot = |start: usize, n: usize| {
        (start..start + n).fold(0u64, |m, s| m | 1 << rev_shard_of(s as u32))
    };
    for start in [
        0,
        1,
        page - 1,
        page,
        5 * page + 3,
        whole - 1,
        whole,
        3 * whole - page / 2,
    ] {
        for n in [
            0,
            1,
            2,
            page - 1,
            page,
            page + 1,
            7 * page,
            whole - page,
            whole - 1,
            whole,
            whole + 5,
            3 * whole,
        ] {
            assert_eq!(
                rev_range_mask(start, n),
                slot_by_slot(start, n),
                "{n} slots from {start}"
            );
        }
    }
}
