//! Wave 27A: the node-tiled pin counts ([`crate::pin_tree`]) answer exactly
//! as the per-page counts do, for any mix of ranges, and never show a page
//! that stays pinned as unpinned while a slot moves from one range to
//! another.

use crate::pin_tree::{LEVELS, PinLevels, tile};
use crate::{PAGE, PageTable, Range};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

const A: u64 = 1 << 34;

/// xorshift64*: the tests' own small generator.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

#[test]
fn tiling_covers_the_span_exactly_with_aligned_nodes() {
    let mut r = Rng(0x9e37_79b9_7f4a_7c15);
    let mut spans: Vec<(usize, usize)> =
        vec![(0, 1), (0, 1 << 12), (15, 17), (16, 32), (1, 1 << 11)];
    for _ in 0..20_000 {
        let i0 = r.below(5000) as usize;
        let long = r.below(8) == 0;
        let len = 1 + r.below(if long { 4000 } else { 64 }) as usize;
        spans.push((i0, i0 + len));
    }
    for (i0, i1) in spans {
        let mut at = i0;
        let mut nodes = 0usize;
        tile(i0, i1, |k, idx| {
            assert!(k < LEVELS);
            assert_eq!(idx << k, at, "nodes come in page order, no gap or overlap");
            at += 1 << k;
            nodes += 1;
        });
        assert_eq!(at, i1, "the nodes end at the span's end");
        // At most two nodes a level, plus one per extra top node.
        let top = (i1 - i0) >> (LEVELS - 1);
        assert!(nodes <= 2 * LEVELS + top, "{nodes} nodes for {i0}..{i1}");
    }
}

#[test]
fn a_forty_page_range_takes_a_handful_of_nodes() {
    // The house-pan mean (run 2114): ~40 pages a pin.
    let mut total = 0;
    for i0 in 0..1024 {
        tile(i0, i0 + 40, |_, _| total += 1);
    }
    let mean = total as f64 / 1024.0;
    assert!(mean < 8.0, "mean nodes {mean}");
}

/// Pages of `t` that read pinned, `0..n` pages from `A`.
fn pinned_set(t: &PageTable, n: u64) -> Vec<bool> {
    (0..n).map(|i| t.pinned(A + i * PAGE)).collect()
}

#[test]
fn node_counts_answer_as_page_counts_do() {
    let n = 6000u64;
    let w = Range::new(A, n * PAGE);
    let tree = PageTable::with_pin_tree(w, true);
    let flat = PageTable::with_pin_tree(w, false);
    assert!(tree.pin_tree() && !flat.pin_tree());
    let mut r = Rng(0x1234_5678_9abc_def1);
    let mut live: Vec<Range> = Vec::new();
    for step in 0..6000 {
        let pin = live.is_empty() || r.below(5) < 3;
        if pin {
            // Byte ranges: unaligned starts and ends, ranges across 1 MiB
            // (16-page) boundaries, single pages, long runs past the top
            // level (512 pages), and a few that reach outside the window.
            let start_page = r.below(n + 20);
            let pages = match r.below(10) {
                0 => 1 + r.below(1500),
                1 => 1,
                _ => 1 + r.below(80),
            };
            let start = A + start_page * PAGE + r.below(PAGE);
            let len = (pages * PAGE).saturating_sub(r.below(PAGE)).max(1);
            let range = Range::new(start, len);
            tree.pin(range);
            flat.pin(range);
            live.push(range);
        } else {
            let range = live.swap_remove(r.below(live.len() as u64) as usize);
            tree.unpin(range);
            flat.unpin(range);
        }
        if step % 97 == 0 || live.len() < 3 {
            assert_eq!(pinned_set(&tree, n), pinned_set(&flat, n), "step {step}");
            assert_eq!(
                tree.counters().pinned,
                flat.counters().pinned,
                "step {step}"
            );
        }
    }
    for range in live.drain(..) {
        tree.unpin(range);
        flat.unpin(range);
    }
    assert!(pinned_set(&tree, n).iter().all(|&p| !p));
    assert_eq!(tree.counters().pinned, 0);
    assert_eq!(flat.counters().pinned, 0);
}

#[test]
fn the_neighbours_of_a_pinned_range_stay_unpinned() {
    // A 1 MiB-block count would show these pinned; the tiling does not.
    let t = PageTable::with_pin_tree(Range::new(A, 64 * PAGE), true);
    let r = Range::new(A + 5 * PAGE + 100, 30 * PAGE);
    t.pin(r);
    for i in 0..64 {
        assert_eq!(t.pinned(A + i * PAGE), (5..=35).contains(&i), "page {i}");
    }
    assert_eq!(t.counters().pinned, 31);
    t.unpin(r);
    assert_eq!(t.counters().pinned, 0);
}

#[test]
fn a_map_at_a_pinned_page_names_it_with_the_tree() {
    let t = PageTable::with_pin_tree(Range::new(A, 64 * PAGE), true);
    t.pin(Range::new(A + 3 * PAGE, 20 * PAGE));
    let _ = t.take_newly_named(1);
    // Page 17 (inside, held by a level > 0 node) and page 40 (outside).
    let phys = |page| crate::PhysPage {
        section: crate::SectionId(1),
        page,
    };
    t.map(A + 17 * PAGE, phys(7));
    t.map(A + 40 * PAGE, phys(8));
    let named = t.take_newly_named(2);
    assert_eq!(named.back, vec![phys(7)], "only the pinned page is named");
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "unpin below 0")]
fn an_unpin_below_zero_panics_in_debug_with_the_tree() {
    let t = PageTable::with_pin_tree(Range::new(A, 64 * PAGE), true);
    t.unpin(Range::new(A, 8 * PAGE));
}

/// The worst that a slot can do to a reader: before each word the reader reads
/// it moves on, the new pin first, to the level the reader will come to last.
/// Two passes over the levels, in whatever order, see none of these pins.
#[test]
fn a_reader_outrun_by_moves_never_reads_unpinned() {
    // Page 512 of a table whose level 0 is `pins`; the node of level `k` at it
    // is a range of its own.
    const P: usize = 512;
    let node = |k: usize| (P, P + (1 << k));
    for moves in 0..200 {
        let levels = PinLevels::new(1024);
        let pins: Vec<AtomicU32> = (0..1024).map(|_| AtomicU32::new(0)).collect();
        let (lo, hi) = node(LEVELS - 1);
        levels.pin(&pins, lo, hi);
        // `at` is the level it is pinned at, `next` the one read next.
        let (mut at, mut next, mut made) = (LEVELS - 1, 0, 0);
        let pinned = levels.pinned_with(&pins, P, || {
            if next == at && made < moves {
                let to = (next + LEVELS - 1) % LEVELS;
                let ((a, b), (c, d)) = (node(to), node(at));
                levels.pin(&pins, a, b);
                levels.unpin(&pins, c, d);
                (at, made) = (to, made + 1);
            }
            next = (next + 1) % LEVELS;
        });
        assert!(pinned, "{moves} moves");
        assert_eq!(levels.count_pinned(&pins, 1024), 1 << at);
        let (a, b) = node(at);
        levels.unpin(&pins, a, b);
        assert!(!levels.pinned(&pins, P), "none left");
        assert_eq!(levels.count_pinned(&pins, 1024), 0);
    }
}

/// The unpins a node has had never show as a count, also once they wrap.
#[test]
fn a_nodes_unpins_wrap_without_a_trace_in_its_count() {
    let levels = PinLevels::new(8);
    let pins: Vec<AtomicU32> = (0..8).map(|_| AtomicU32::new(0)).collect();
    levels.pin(&pins, 3, 4);
    for _ in 0..2000 {
        levels.pin(&pins, 3, 4);
        assert_eq!(levels.unpin(&pins, 3, 4), (1, None));
        assert!(levels.pinned(&pins, 3));
        // One too many is put back and says so.
        assert_eq!(levels.unpin(&pins, 5, 6), (1, Some(5)));
        assert!(!levels.pinned(&pins, 5));
    }
    assert_eq!(levels.unpin(&pins, 3, 4), (1, None));
    assert_eq!(levels.count_pinned(&pins, 8), 0);
}

/// A slot moves between ranges that all hold page `P`, pinning the new
/// range before it unpins the old one (as `put_buffer_core` does): the
/// nodes holding `P` change level on every move. Readers must never see `P`
/// unpinned.
#[test]
fn a_page_held_across_moves_never_reads_unpinned() {
    const P: u64 = 300;
    let t = Arc::new(PageTable::with_pin_tree(Range::new(A, 1024 * PAGE), true));
    // Ranges around P with every alignment, so P sits at levels 0..9.
    let ranges: Vec<Range> = (0..64u64)
        .map(|k| {
            let before = (k * 7) % 290;
            let after = (k * 13) % 300;
            Range::new(A + (P - before) * PAGE, (before + after + 1) * PAGE)
        })
        .collect();
    t.pin(ranges[0]);
    let stop = Arc::new(AtomicBool::new(false));
    let readers: Vec<_> = (0..2)
        .map(|_| {
            let (t, stop) = (t.clone(), stop.clone());
            std::thread::spawn(move || {
                let mut reads = 0u64;
                while !stop.load(Ordering::Relaxed) {
                    assert!(
                        t.pinned(A + P * PAGE),
                        "P read unpinned after {reads} reads"
                    );
                    reads += 1;
                }
                reads
            })
        })
        .collect();
    let writer = {
        let t = t.clone();
        let ranges = ranges.clone();
        std::thread::spawn(move || {
            let mut cur = 0;
            for step in 0..400_000usize {
                let next = (cur + 1 + step % 5) % ranges.len();
                t.pin(ranges[next]);
                t.unpin(ranges[cur]);
                cur = next;
            }
            cur
        })
    };
    let last = writer.join().unwrap();
    stop.store(true, Ordering::Relaxed);
    for h in readers {
        assert!(h.join().unwrap() > 0);
    }
    t.unpin(ranges[last]);
    assert_eq!(t.counters().pinned, 0);
}

#[test]
fn pins_and_unpins_from_many_threads_net_to_zero() {
    let t = Arc::new(PageTable::with_pin_tree(Range::new(A, 2048 * PAGE), true));
    let hs: Vec<_> = (0..4u64)
        .map(|s| {
            let t = t.clone();
            std::thread::spawn(move || {
                let mut r = Rng(0xdead_beef ^ (s << 32) | 1);
                let mut live = Vec::new();
                for _ in 0..50_000 {
                    if live.len() < 32 && r.below(2) == 0 {
                        let range = Range::new(
                            A + r.below(2000) * PAGE + r.below(PAGE),
                            1 + r.below(60 * PAGE),
                        );
                        t.pin(range);
                        live.push(range);
                    } else if let Some(range) = live.pop() {
                        t.unpin(range);
                    }
                }
                for range in live {
                    t.unpin(range);
                }
            })
        })
        .collect();
    for h in hs {
        h.join().unwrap();
    }
    assert_eq!(t.counters().pinned, 0);
    assert!((0..2048).all(|i| !t.pinned(A + i * PAGE)));
}
