//! WP-M27: `Engine::claim_written`, the post-hoc claim of shader-reported
//! writes. A claim skips the pages whose virtual slot changed (map, remap,
//! unmap) after the recorder's `map_seq` capture, and counts them.

use crate::{
    ArenaId, Backing, Class, Engine, GpuEpoch, Home, Kind, Owner, PAGE, PhysPage, PhysRange, Range,
    SectionId,
};

const POOL: Range = Range::new(1 << 34, 1 << 30);
const A: u64 = 1 << 34;
const E: GpuEpoch = GpuEpoch([5, 0, 0]);

fn engine() -> Engine {
    let e = Engine::new(POOL);
    e.edit_ranges(|t| {
        t.insert(
            POOL,
            Home {
                class: Class::Section,
                kind: Kind::CardOnly,
                arena: ArenaId(1),
                offset: 0,
            },
        )
        .unwrap()
    });
    e
}

fn pg(page: u32) -> PhysPage {
    PhysPage {
        section: SectionId(1),
        page,
    }
}

/// Maps `pages[i]` at `A + i * PAGE`, backs the ones in `backed`, and takes
/// the binds, as a first submission would.
fn rig(pages: &[u32], backed: &[u32]) -> Engine {
    let e = engine();
    let mut named = Vec::new();
    for (i, &p) in pages.iter().enumerate() {
        let va = A + i as u64 * PAGE;
        e.map(va, pg(p));
        named.push(Range::new(va, 4));
    }
    e.begin_submission(1, &named);
    for &p in backed {
        e.backed(pg(p), Backing { block: 0, page: p });
    }
    e.take_binds();
    e
}

fn slot(i: u64) -> Range {
    Range::new(A + i * PAGE, 0x100)
}

fn owner(e: &Engine, p: u32) -> Owner {
    e.owners.owner(pg(p))
}

#[test]
fn an_unchanged_mapping_is_claimed() {
    let e = rig(&[0, 1], &[0, 1]);
    let seq0 = e.map_seq();
    e.claim_written(&[slot(0)], seq0, E);
    assert_eq!(owner(&e, 0), Owner::Gpu(E));
    assert_eq!(owner(&e, 1), Owner::Cpu, "slot 1 was not reported");
    let c = e.claim_written_counters();
    assert_eq!((c.remapped, c.unbacked), (0, 0));
}

#[test]
fn a_change_before_seq0_does_not_skip() {
    let e = rig(&[0, 7], &[0, 7]); // pg 7 shows at slot 1
    e.map(A, pg(7)); // slot 0 remapped before the capture
    let seq0 = e.map_seq();
    e.claim_written(&[slot(0)], seq0, E);
    assert_eq!(owner(&e, 7), Owner::Gpu(E), "the mapping the capture saw");
    assert_eq!(e.claim_written_counters().remapped, 0);
}

#[test]
fn a_remap_after_seq0_skips_the_page_and_counts_it() {
    let e = rig(&[0, 1, 9], &[0, 1, 9]); // pg 9 shows at slot 2
    let seq0 = e.map_seq();
    // xmem shows another page at slot 0 after the record.
    assert_eq!(e.map(A, pg(9)), Some(pg(0)));
    e.claim_written(&[slot(0), slot(1)], seq0, E);
    assert_eq!(
        owner(&e, 9),
        Owner::Cpu,
        "the new page never had the writes"
    );
    assert_eq!(
        owner(&e, 0),
        Owner::Cpu,
        "the old page is not resolved through slot 0"
    );
    assert_eq!(
        owner(&e, 1),
        Owner::Gpu(E),
        "an untouched slot is still claimed"
    );
    assert_eq!(e.claim_written_counters().remapped, 1);
}

#[test]
fn an_unmap_after_seq0_skips_the_page_and_counts_it() {
    let e = rig(&[0, 1], &[0, 1]);
    let seq0 = e.map_seq();
    assert_eq!(e.unmap(A), Some(pg(0)));
    e.claim_written(&[slot(0), slot(1)], seq0, E);
    assert_eq!(owner(&e, 0), Owner::Cpu);
    assert_eq!(owner(&e, 1), Owner::Gpu(E));
    assert_eq!(e.claim_written_counters().remapped, 1);
}

#[test]
fn a_drop_section_after_seq0_skips_its_pages() {
    let e = rig(&[0, 1], &[0, 1]);
    let seq0 = e.map_seq();
    e.drop_section(SectionId(1));
    e.claim_written(&[slot(0), slot(1)], seq0, E);
    assert_eq!(owner(&e, 0), Owner::Cpu);
    assert_eq!(owner(&e, 1), Owner::Cpu);
    assert_eq!(e.claim_written_counters().remapped, 2);
}

#[test]
fn a_remap_to_the_same_page_after_seq0_still_skips() {
    // The stamp records that the slot was written to, not that its page
    // differs: a map and unmap in between can't be told apart afterwards.
    let e = rig(&[0], &[0]);
    let seq0 = e.map_seq();
    e.map(A, pg(0));
    e.claim_written(&[slot(0)], seq0, E);
    assert_eq!(owner(&e, 0), Owner::Cpu);
    assert_eq!(e.claim_written_counters().remapped, 1);
}

#[test]
fn repeated_and_overlapping_ranges_are_claimed_once() {
    let e = rig(&[0, 1, 2], &[0]);
    let seq0 = e.map_seq();
    e.map(A + PAGE, pg(1)); // slot 1 changes after seq0: counted once, not per range
    let mut ranges = Vec::new();
    for i in 0..2_000u64 {
        ranges.push(Range::new(A + (i % 8) * 0x100, 0x180)); // overlapping, inside slot 0
        ranges.push(Range::new(A + PAGE + (i % 4) * 0x40, 0x80)); // slot 1
        ranges.push(Range::new(A + 2 * PAGE, 0x100)); // slot 2: unbacked
    }
    e.claim_written(&ranges, seq0, E);
    assert_eq!(owner(&e, 0), Owner::Gpu(E));
    let c = e.claim_written_counters();
    assert_eq!(c.remapped, 1, "one page, however many ranges name it");
    assert_eq!(c.unbacked, 1, "one page, however many ranges name it");
    // The same at the page table: one run per page after the union.
    let (runs, skipped) = e.pages.resolve_unchanged(&ranges, seq0);
    assert_eq!(skipped, 1);
    let first = PhysRange {
        page: pg(0),
        offset: 0,
        len: 7 * 0x100 + 0x180,
    };
    assert_eq!(
        runs,
        vec![
            first,
            PhysRange {
                page: pg(2),
                offset: 0,
                len: 0x100
            }
        ]
    );
}

#[test]
fn an_unbacked_page_is_counted_and_left_alone() {
    let e = rig(&[0, 1], &[0]);
    let seq0 = e.map_seq();
    e.claim_written(&[slot(0), slot(1)], seq0, E);
    assert_eq!(owner(&e, 0), Owner::Gpu(E));
    assert_eq!(owner(&e, 1), Owner::Cpu, "no backing: nothing on the card");
    let c = e.claim_written_counters();
    assert_eq!((c.remapped, c.unbacked), (0, 1));
}

#[test]
fn the_counters_add_up_over_claims() {
    let e = rig(&[0, 1], &[0]);
    let seq0 = e.map_seq();
    e.claim_written(&[slot(1)], seq0, E);
    e.claim_written(&[slot(1)], seq0, E);
    e.unmap(A);
    e.claim_written(&[slot(0)], seq0, E);
    let c = e.claim_written_counters();
    assert_eq!((c.remapped, c.unbacked), (1, 2));
}

#[test]
fn map_seq_moves_on_every_change_of_a_slot_and_only_then() {
    let e = engine();
    let s0 = e.map_seq();
    e.map(A, pg(0));
    let s1 = e.map_seq();
    assert!(s1 > s0, "map");
    e.map(A, pg(1));
    let s2 = e.map_seq();
    assert!(s2 > s1, "remap");
    e.unmap(A);
    let s3 = e.map_seq();
    assert!(s3 > s2, "unmap");
    assert_eq!(e.unmap(A), None);
    assert_eq!(e.map_seq(), s3, "an unmap of nothing changes nothing");
    e.map(A + POOL.len(), pg(2)); // outside the window: ignored
    assert_eq!(e.map_seq(), s3, "outside the window");
}

/// The stamps hold the low 32 bits of the sequence; "changed after `seq0`"
/// is the wrapping difference, so it holds across the 2^32 boundary (and a
/// `map_seq` that is past it).
#[test]
fn the_stamp_compare_survives_the_wrap_of_the_low_32_bits() {
    let e = engine();
    e.pages.set_map_seq_for_test(0xFFFF_FFF0);
    e.map(A, pg(0)); // stamp 0xFFFF_FFF1
    e.map(A + PAGE, pg(1)); // stamp 0xFFFF_FFF2
    e.map(A + 2 * PAGE, pg(8)); // stamp 0xFFFF_FFF3
    let named = [Range::new(A, 4), Range::new(A + PAGE, 4)];
    e.begin_submission(1, &named);
    e.backed(pg(0), Backing { block: 0, page: 0 });
    e.backed(pg(1), Backing { block: 0, page: 1 });
    e.backed(pg(8), Backing { block: 0, page: 8 });
    e.take_binds();
    let seq0 = e.map_seq();
    assert_eq!(seq0, 0xFFFF_FFF3);
    // Past the boundary: the next change stamps 0, numerically below seq0.
    e.pages.set_map_seq_for_test(0xFFFF_FFFF);
    e.map(A + PAGE, pg(8)); // seq 0x1_0000_0000, stamp 0
    assert_eq!(e.map_seq(), 0x1_0000_0000);
    e.claim_written(&[slot(0), slot(1)], seq0, E);
    assert_eq!(
        owner(&e, 0),
        Owner::Gpu(E),
        "stamp 0xFFFF_FFF1 is before seq0"
    );
    assert_eq!(
        owner(&e, 1),
        Owner::Cpu,
        "stamp 0 is after seq0 across the wrap"
    );
    assert_eq!(owner(&e, 8), Owner::Cpu);
    assert_eq!(e.claim_written_counters().remapped, 1);
    // A seq0 captured after the wrap: everything older than it is claimed.
    let seq1 = e.map_seq();
    e.claim_written(&[slot(1)], seq1, GpuEpoch([6, 0, 0]));
    assert_eq!(owner(&e, 8), Owner::Gpu(GpuEpoch([6, 0, 0])));
    assert_eq!(e.claim_written_counters().remapped, 1);
}
