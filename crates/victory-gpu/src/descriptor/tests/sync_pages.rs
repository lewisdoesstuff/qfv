//! How the sync's written ranges become pages, and which are the ring's.

use super::*;
use crate::vram_home::{DESC_FED, DESC_PAGE, DESC_REST};
use crate::watch::PAGE;

const START: u64 = 0x5_0000_0100;
const STEP: u64 = 32;
const END: u64 = START + 4096 * STEP;

fn pages_of(from: usize, to: usize, kind: u8) -> Vec<SyncPage> {
    let mut work = Vec::new();
    push_sync_pages(&mut work, 7, START, END, STEP, from, to, kind);
    work
}

/// The pieces of a written range follow one another without a gap from its
/// start to its end, each in one page and one piece of the heap, and carry the
/// heap they are of.
#[test]
fn a_written_range_is_cut_at_every_page_and_nowhere_else() {
    let start = START as usize;
    for (from, to) in [
        (start, start + 1),
        (start, start + PAGE),
        (start + 17, start + 3 * PAGE + 5),
        (
            (start & !(PAGE - 1)) + PAGE,
            (start & !(PAGE - 1)) + 2 * PAGE,
        ),
    ] {
        for kind in [DESC_PAGE, DESC_REST] {
            let work = pages_of(from, to, kind);
            let mut at = from;
            for p in &work {
                assert_eq!((p.at, p.start, p.step, p.kind), (7, START, STEP, kind));
                assert_eq!(p.from, at);
                assert!(p.from < p.to);
                assert_eq!(p.from / PAGE, (p.to - 1) / PAGE, "one page");
                let of = |at: usize| (at - start) / piece();
                assert_eq!(of(p.from), of(p.to - 1), "one piece");
                // A cut is a page's end, or one between two records.
                assert!(p.to == to || p.to % PAGE == 0 || (p.to - start) % piece() == 0);
                at = p.to;
            }
            assert_eq!(at, to, "all of it");
        }
    }
}

#[test]
fn a_piece_is_a_power_of_two_up_to_a_page() {
    let kb = |v| piece_of(v) >> 10;
    assert_eq!([None, Some(0), Some(64)].map(kb), [8, 64, 64]);
    assert_eq!([1, 4, 5, 16, 100].map(|v| kb(Some(v))), [4, 4, 8, 16, 64]);
}

/// A range the heap feed announced is grown to whole records first, inside
/// the heap: each of its ends may be inside one.
#[test]
fn a_fed_range_holds_whole_records() {
    let (start, end) = (START as usize, END as usize);
    for (from, to, want) in [
        (start + 40, start + 41, Some((start + 32, start + 64))),
        (start + 32, start + 64, Some((start + 32, start + 64))),
        (start - 100, start + 1, Some((start, start + 32))),
        (end - 1, end + 100, Some((end - 32, end))),
        (end, end + 64, None),
        (start - 64, start, None),
    ] {
        let work = pages_of(from, to, DESC_FED);
        let got = work.first().map(|p| (p.from, work[work.len() - 1].to));
        assert_eq!(got, want, "{:#x}..{:#x}", from - start, to - start);
    }
}

/// The pages outside the ring leave the work, those that touch it stay, both
/// in the order they were in.
#[test]
fn the_rings_pages_stay_in_the_work() {
    let page = |from: usize, to: usize| SyncPage {
        at: 1,
        start: 0,
        step: STEP,
        from,
        to,
        kind: DESC_PAGE,
        subpage_mask: 0xFF,
    };
    let (ring, ring_end) = (0x10_0000, 0x20_0000);
    let mut work = vec![
        page(ring_end, ring_end + 64),
        page(ring - 64, ring),
        page(ring - 64, ring + 1),
        page(ring, ring + 64),
        page(ring_end - 1, ring_end + 64),
        page(0, 64),
        page(0, ring_end + 64),
    ];
    let out = take_outside(&mut work, ring, ring_end);
    let ranges = |w: &[SyncPage]| w.iter().map(|p| (p.from, p.to)).collect::<Vec<_>>();
    assert_eq!(
        ranges(&out),
        [(ring_end, ring_end + 64), (ring - 64, ring), (0, 64)]
    );
    assert_eq!(
        ranges(&work),
        [
            (ring - 64, ring + 1),
            (ring, ring + 64),
            (ring_end - 1, ring_end + 64),
            (0, ring_end + 64),
        ]
    );
}

/// The second look finds the records that are other ones now, by their first
/// three words, and leaves one cut by the page's ends to the other page.
#[test]
fn a_second_look_finds_the_records_written_since() {
    let p = SyncPage {
        at: 1,
        start: START,
        step: STEP,
        // Inside slot 2 to inside slot 7.
        from: START as usize + 80,
        to: START as usize + 240,
        kind: DESC_PAGE,
        subpage_mask: 0xFF,
    };
    let was = vec![7u8; p.to - p.from];
    let mut is = was.clone();
    let found = |is: &[u8]| overtaken(&was, is, &p, 2..8).collect::<Vec<_>>();
    assert_eq!(found(&is), []);
    let at = |slot: usize, byte: usize| slot * 32 + byte - 80;
    is[at(2, 17)] = 1; // cut: the page before has its start
    is[at(4, 11)] = 9; // its last word
    is[at(5, 12)] = 9; // past its words
    is[at(6, 0)] = 9;
    is[at(7, 0)] = 9; // cut by the end
    let seven = 0x0707_0707;
    assert_eq!(
        found(&is),
        [
            (4, [seven, seven, 0x0907_0707]),
            (6, [0x0707_0709, seven, seven])
        ]
    );
}
