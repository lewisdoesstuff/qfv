//! The title ranges that a recording names (`VICTORY_VK_NAMED_PAGES`, on;
//! `=0`: every name goes into the list, as before).
//!
//! A draw names its arguments, its count, its index and vertex buffers and its
//! root views: several ranges of some bytes each, all others than those of the
//! draw before it, but in the same few pages. `Recorder::finish` rounds the names
//! to whole pages, sorts them and joins what overlaps. A list of some thousand
//! draws kept, grew and sorted ten thousand ranges to end with a hundred.
//!
//! Here a name whose pages the recording named already is left out when it is
//! made. Invariant: what `finish` makes of the names is the same. Only names of
//! at most [`SMALL`] bytes are looked at and remembered, which every
//! `strong_max` counts as exact, so the exact names are the same too.

use std::sync::OnceLock;

use victory_mem::{PAGE, Range};

/// The longest name that is remembered (the least `strong::strong_max` there is).
const SMALL: u64 = 1 << 20;

/// Pages remembered, by the low bits of their number.
const PLACES: usize = 1024;

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_NAMED_PAGES").map_or(true, |v| v.trim() != "0"))
}

/// Pages that names in the list cover. (Default: none is ever left out.)
#[derive(Default)]
pub(super) struct NamedPages {
    /// Per place: `stamp << 32 | page`.
    seen: Vec<u64>,
    /// This recording's (0 is none's: a place not used yet).
    stamp: u32,
}

impl NamedPages {
    pub(super) fn new() -> NamedPages {
        NamedPages::with(on())
    }

    pub(super) fn with(on: bool) -> NamedPages {
        NamedPages {
            seen: vec![0; if on { PLACES } else { 0 }],
            stamp: 1,
        }
    }

    /// For another recording: no page is named.
    pub(super) fn renew(&mut self) {
        self.stamp = self.stamp.checked_add(1).unwrap_or_else(|| {
            self.seen.fill(0);
            1
        });
    }

    /// Puts `r` into `names` unless they cover its pages.
    #[inline]
    pub(super) fn push(&mut self, names: &mut Vec<Range>, r: Range) {
        if !self.seen.is_empty() && r.end > r.start && r.end - r.start <= SMALL {
            let (first, last) = (r.start / PAGE, (r.end - 1) / PAGE);
            // (Title addresses are below 2^47; a page past `u32` is not kept.)
            if last <= u64::from(u32::MAX) {
                let mut new = false;
                for page in first..=last {
                    let place = &mut self.seen[page as usize % PLACES];
                    let key = u64::from(self.stamp) << 32 | page;
                    if *place != key {
                        *place = key;
                        new = true;
                    }
                }
                if !new {
                    return;
                }
            }
        }
        super::push_unless_last(names, r);
    }
}

/// The last ranges that a recording declared written. A dispatch's UAVs lie in a
/// few buffers, each claimed again whenever a root of its changed, to the buffer's
/// end: every claim walked all of its pages into `WrittenPages` and made the list
/// that `Recorder::finish` sorts and rids of repeats longer.
///
/// Invariant: a range that is here is in `Recorder::gpu_writes` and in its
/// `WrittenPages`, which only grow while it records.
pub(super) struct Written {
    slots: [Range; WRITTEN],
    stamps: [u32; WRITTEN],
    stamp: u32,
}

const WRITTEN: usize = 32;

impl Written {
    pub(super) const fn new() -> Written {
        Written {
            slots: [Range { start: 0, end: 0 }; WRITTEN],
            stamps: [0; WRITTEN],
            stamp: 1,
        }
    }

    /// O(1) reset for a recycled recorder.
    #[inline]
    pub(super) fn clear(&mut self) {
        self.stamp = self.stamp.checked_add(1).unwrap_or_else(|| {
            self.stamps.fill(0);
            1
        });
    }

    /// Whether `r` was declared already; it is from now on.
    #[inline]
    pub(super) fn again(&mut self, r: Range) -> bool {
        let key = (r.start ^ r.end.rotate_left(24)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let idx = (key >> 59) as usize % WRITTEN;
        if self.stamps[idx] == self.stamp && self.slots[idx] == r && r.start < r.end {
            return true;
        }
        self.stamps[idx] = self.stamp;
        self.slots[idx] = r;
        false
    }
}

/// Puts `writes` (sorted) into `names`, small ones that touch as one: a list of some
/// thousand dispatches declares as many ranges, in some dozens of pages, and
/// `Recorder::finish` sorts the names once or twice more.
///
/// Invariant: what `finish` makes of the names is what it makes of `writes` one by
/// one. It rounds them to whole pages, and tells them apart by length only past
/// [`SMALL`], which no name made here is.
pub(super) fn name_writes(names: &mut Vec<Range>, writes: &[Range]) {
    let mut run = Range { start: 0, end: 0 };
    for &w in writes {
        if w.end <= w.start {
            continue;
        }
        let end = w.end.checked_next_multiple_of(PAGE);
        let pages = Range {
            start: w.start & !(PAGE - 1),
            end: end.unwrap_or(u64::MAX),
        };
        if end.is_none() || pages.end - pages.start > SMALL {
            names.push(w);
        } else if run.end > run.start
            && pages.start <= run.end
            && pages.end.max(run.end) - run.start <= SMALL
        {
            // (Sorted: it does not begin before the run.)
            run.end = run.end.max(pages.end);
        } else {
            if run.end > run.start {
                names.push(run);
            }
            run = pages;
        }
    }
    if run.end > run.start {
        names.push(run);
    }
}

#[cfg(test)]
mod tests {
    use super::super::{WrittenPages, coalesce_pages, push_unless_last};
    use super::*;
    use crate::mem::sparse::strong::narrow_unknown;

    fn next(x: &mut u64) -> u64 {
        *x ^= *x << 13;
        *x ^= *x >> 7;
        *x ^= *x << 17;
        *x
    }

    /// A list ends with the same names, exact ones too, whether its writes are named
    /// one by one or joined: small and broad ones, empty ones, over each other.
    #[test]
    fn vk_cpu_joined_writes_name_what_each_does() {
        let mut x = 0x1234_5678_9abc_def1u64;
        let mut fewer = 0;
        for round in 0..400 {
            let some = |x: &mut u64, n: u64| {
                let mut v: Vec<Range> = (0..n)
                    .map(|_| {
                        let start = 0x10_0000_0000 + next(x) % (96 << 20);
                        let len = match next(x) % 16 {
                            0 => 0,
                            1 => (1 << 20) + next(x) % (40 << 20),
                            2 => (1 << 20) - next(x) % 70_000,
                            3 => 1 << 20,
                            _ => next(x) % 90_000,
                        };
                        Range::new(start, len)
                    })
                    .collect();
                v.sort_unstable();
                v.dedup();
                v
            };
            let (names, writes) = (some(&mut x, round % 40), some(&mut x, round * 2));
            let ends = |joined: bool| {
                let mut named = names.clone();
                if joined {
                    name_writes(&mut named, &writes);
                } else {
                    named.extend_from_slice(&writes);
                }
                let n = named.len();
                let max = [1 << 20, 16 << 20, u64::MAX][round as usize % 3];
                let mut exact = narrow_unknown(&mut named, &[], max, 1 << 16);
                exact.iter_mut().for_each(coalesce_pages);
                coalesce_pages(&mut named);
                // (None: every name is exact.)
                (named.clone(), exact.unwrap_or(named), n)
            };
            let (each, joined) = (ends(false), ends(true));
            assert_eq!((&each.0, &each.1), (&joined.0, &joined.1), "{round}");
            fewer += each.2 - joined.2;
        }
        assert!(fewer > 10_000, "{fewer}");
        let mut end = Vec::new();
        name_writes(
            &mut end,
            &[Range {
                start: 5,
                end: u64::MAX,
            }],
        );
        assert_eq!(
            end,
            [Range {
                start: 5,
                end: u64::MAX
            }]
        );
    }

    /// What a list ends with is the same with the names left out: small ones and
    /// broad ones, across pages, empty, over each other and past the last place.
    #[test]
    fn vk_cpu_names_left_out_change_nothing_that_a_list_ends_with() {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        for round in 0..200u64 {
            let (mut few, mut all) = (NamedPages::with(true), NamedPages::with(false));
            let (mut a, mut b) = (Vec::new(), Vec::new());
            // Dense, sparse, and at addresses whose pages share places.
            let span = [1u64 << 21, 1 << 28, 1 << 47][round as usize % 3];
            for _ in 0..600 {
                let at = next(&mut x) % span;
                let at = if x >> 60 & 1 == 0 {
                    at & !(PAGE - 1)
                } else {
                    at
                };
                let len = match next(&mut x) % 16 {
                    0 => 0,
                    1 => PAGE,
                    2 => next(&mut x) % (3 * PAGE),
                    3 => SMALL + next(&mut x) % 2,
                    4 => next(&mut x) % (1 << 25),
                    _ => 1 + next(&mut x) % 256,
                };
                few.push(&mut a, Range::new(at, len));
                all.push(&mut b, Range::new(at, len));
            }
            assert!(a.len() <= b.len());
            for max in [SMALL, 16 << 20, u64::MAX] {
                let end = |v: &[Range]| {
                    let mut named = v.to_vec();
                    let mut exact = narrow_unknown(&mut named, &[], max, u64::MAX);
                    exact.iter_mut().for_each(coalesce_pages);
                    coalesce_pages(&mut named);
                    (named, exact)
                };
                assert_eq!(end(&a), end(&b), "round {round}, max {max:#x}");
            }
        }
    }

    /// The writes that a list ends with, and the pages it says are written, are the
    /// same with the claims made again left out.
    #[test]
    fn vk_cpu_writes_left_out_change_nothing_that_a_list_ends_with() {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        for round in 0..100u64 {
            let mut seen = Written::new();
            let (mut a, mut b) = (Vec::new(), Vec::new());
            let (mut pa, mut pb) = (WrittenPages::new(), WrittenPages::new());
            // Some of them often, some once, empty ones and one at 0 among them.
            let few: Vec<Range> = (0..1 + round)
                .map(|_| Range::new((next(&mut x) % 64) << 14, (next(&mut x) % 5) << 13))
                .collect();
            for _ in 0..400 {
                let r = few[(next(&mut x) % few.len() as u64) as usize];
                pb.add(r);
                push_unless_last(&mut b, r);
                if !seen.again(r) {
                    pa.add(r);
                    push_unless_last(&mut a, r);
                }
                assert_eq!((pa.bits, pa.all), (pb.bits, pb.all));
            }
            assert!(a.len() <= b.len());
            for v in [&mut a, &mut b] {
                v.sort_unstable();
                v.dedup();
            }
            assert_eq!(a, b, "round {round}");
        }
    }

    #[test]
    fn vk_cpu_written_clear_resets_across_recordings_and_wraparound() {
        let mut seen = Written::new();
        let r1 = Range::new(0x10_0000, 0x2000);
        let r2 = Range::new(0x20_0000, 0x4000);
        assert!(!seen.again(r1));
        assert!(seen.again(r1));
        assert!(!seen.again(r2));
        // Clearing must forget all previously seen ranges in O(1).
        seen.clear();
        assert!(!seen.again(r1));
        assert!(seen.again(r1));
        assert!(!seen.again(r2));
        // Exercise u32 stamp wraparound cleanly.
        seen.stamp = u32::MAX;
        seen.clear();
        assert_eq!(seen.stamp, 1);
        assert!(!seen.again(r1));
        assert!(!seen.again(r2));
    }

    /// Prints what the names of a dense list cost: the pushes and the end.
    #[test]
    fn vk_cpu_bench_names_of_a_dense_list() {
        const DRAWS: u64 = 1500;
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        // A draw's arguments, an index and a vertex buffer, two constants.
        let draws: Vec<[Range; 5]> = (0..DRAWS)
            .map(|i| {
                let mut one = |base: u64, pages: u64, len: u64| {
                    let at = (base + next(&mut x) % (pages * PAGE)) & !255;
                    Range::new(at, len)
                };
                [
                    Range::new(0x10_0000_0000 + i * 20, 20),
                    one(0x20_0000_0000, 200, 6000),
                    one(0x30_0000_0000, 400, 9000),
                    one(0x40_0000_0000, 16, 256),
                    one(0x40_0100_0000, 16, 1024),
                ]
            })
            .collect();
        for on in [false, true] {
            let mut best = f64::MAX;
            let mut left = 0;
            for _ in 0..40 {
                let t = std::time::Instant::now();
                let (mut p, mut names) = (NamedPages::with(on), Vec::new());
                for r in draws.iter().flatten() {
                    p.push(&mut names, *r);
                }
                coalesce_pages(&mut names);
                best = best.min(t.elapsed().as_nanos() as f64 / DRAWS as f64);
                left = std::hint::black_box(names).len();
            }
            eprintln!("names left out: {on}: {best:.0} ns a draw ({left} ranges at the end)");
        }
    }
}
