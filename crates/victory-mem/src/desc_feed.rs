//! The descriptor sync's use of the heap feed (`VICTORY_VK_DESC_FEED=1`,
//! verifier `VICTORY_VK_DESC_FEED_CHECK=1`; both off): the pure parts, run
//! by victory-gpu's ring dirty hub (`vram_home`, `heap_feed`).
//!
//! **Why.** The descriptor sync (`descriptor::sync_heaps`) re-reads every
//! 4 KiB page of the title's shader-visible heap the kernel's write watch
//! says was written (run 1628: ~500 pages, ~205k records a frame, 52% of
//! them unchanged, 4.8 ms/f). That heap overlaps the ring by exactly the
//! title's GPU page pool, whose every write the heap feed's hooks announce
//! as an exact `(va, len)` (run 1626: `unfed=0`, late writes within 16
//! drains).
//!
//! **What it walks.** Per drain, inside the cover (the pool):
//! - `fed`: the held fed ranges (`heap_feed::Hold`, so a write up to `hold`
//!   drains after its allocation is still seen) **intersected with the
//!   pages the kernel said were written at this drain or the one before**
//!   (the one before: a write whose range is announced just after a drain
//!   read the ring). Never more bytes than the page walk; a held range
//!   whose pages are not written again is not re-read. Where the kernel was
//!   not asked about the cover (`VICTORY_VK_HEAP_FEED=1` skips it), `fed`
//!   is the held ranges alone (with the feed on, `heap_feed` asks the
//!   kernel about the held ranges' pages anyway, so that part is small).
//!   The ranges announced at the drain itself are read wherever they lie.
//!   No range is re-read because it is held: the hold widens what is
//!   watched, it does not multiply the walk (run 1631: marking every held
//!   page at every drain took sync from 9 to 17-20 ms/f at hold 32).
//! - `rest` (verifier only): the written pages' bytes outside the held
//!   ranges. They are walked too (the sync stays complete), and each record
//!   that changed there is a candidate miss: at the next drain it is a race
//!   if a range announced since covers it, a miss otherwise
//!   (`missed_slots` must stay 0).
//!
//! Outside the cover, or at a drain that could not see every announcement
//! (the ring lapped), the pages are walked whole, as without the feed.

use crate::Range;
use crate::heap_feed::{coalesce, subtract};

/// `VICTORY_VK_DESC_FEED=1`.
pub fn desc_feed_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| flag("VICTORY_VK_DESC_FEED"))
}

/// `VICTORY_VK_DESC_FEED_CHECK=1` (the verifier; it walks the feed's ranges
/// and the rest of the written pages).
pub fn desc_check_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| flag("VICTORY_VK_DESC_FEED_CHECK"))
}

/// Either switch.
pub fn desc_wanted() -> bool {
    desc_feed_on() || desc_check_on()
}

fn flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| {
        let v = v.trim();
        !v.is_empty() && v != "0"
    })
}

/// The parts of `a` inside `b` (both coalesced, sorted).
pub fn intersect(a: &[Range], b: &[Range]) -> Vec<Range> {
    subtract(a, &subtract(a, b))
}

/// Sorted page indices (of `page` bytes from `base`) as coalesced ranges.
pub fn page_ranges(pages: &[usize], base: u64, page: u64) -> Vec<Range> {
    let mut out: Vec<Range> = pages
        .iter()
        .map(|&p| {
            let s = base + p as u64 * page;
            Range {
                start: s,
                end: s + page,
            }
        })
        .collect();
    out.sort_unstable_by_key(|r| r.start);
    coalesce(&mut out, 0);
    out
}

/// `r` grown to whole records of `step` bytes from `start`, clipped to
/// `[start, end)` (a record half inside a fed range is read whole).
pub fn whole_records(r: Range, start: u64, step: u64, end: u64) -> Option<Range> {
    if step == 0 {
        return None;
    }
    let s = r.start.max(start);
    let e = r.end.min(end);
    if s >= e {
        return None;
    }
    let s = start + (s - start) / step * step;
    let e = (start + (e - start).div_ceil(step) * step).min(end);
    (s < e).then_some(Range { start: s, end: e })
}

/// One drain's split of the cover for the descriptor sync.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Split {
    /// Walked as fed (exact) ranges.
    pub fed: Vec<Range>,
    /// The verifier's rest: written bytes outside the held ranges.
    pub rest: Vec<Range>,
    /// Bytes a page walk would have read in the cover at this drain.
    pub page_walk: u64,
    /// The cover's pages last reported written, per part asked (the next
    /// drain's `before`).
    pub before: Vec<Range>,
}

/// The split at one drain over `within`. `fresh` the ranges announced at
/// this drain (read wherever they lie in the drain's part of the cover:
/// newly handed out, so written), `held` the held fed ranges,
/// `cover` the cover, `asks` the parts of `within` the kernel was asked
/// about, `now` the pages (as ranges) it said were written, `before` the
/// cover's pages it said were written at the last drain that asked about
/// them, `check` the verifier. All coalesced and sorted.
///
/// - The cover's parts in `within` the kernel was not asked about (the
///   feed skips them): the held ranges there.
/// - The parts it was asked about: the held ranges on pages written now or
///   at the last report (a write whose range is announced just after the
///   drain read the ring is found at the next); the verifier's rest is the
///   written bytes outside the held ranges.
/// - The cover outside `within`: nothing (a drain over it says).
pub fn split(
    fresh: &[Range],
    held: &[Range],
    cover: &[Range],
    within: Range,
    asks: &[Range],
    now: &[Range],
    before: &[Range],
    check: bool,
) -> Split {
    let in_drain = intersect(cover, &[within]);
    let asked = intersect(&in_drain, asks);
    let skipped = subtract(&in_drain, &asked);
    let held = intersect(held, &in_drain);
    let now = intersect(now, &asked);
    let page_walk = now.iter().map(Range::len).sum();
    let mut written: Vec<Range> = now
        .iter()
        .chain(intersect(before, &asked).iter())
        .copied()
        .collect();
    written.sort_unstable_by_key(|r| r.start);
    coalesce(&mut written, 0);
    let mut fed = intersect(&held, &written);
    fed.extend(intersect(&held, &skipped));
    fed.extend(intersect(fresh, &in_drain));
    fed.sort_unstable_by_key(|r| r.start);
    coalesce(&mut fed, 0);
    let rest = if check {
        subtract(&now, &held)
    } else {
        Vec::new()
    };
    let mut next: Vec<Range> = subtract(before, &asked);
    next.extend(now.iter().copied());
    next.sort_unstable_by_key(|r| r.start);
    coalesce(&mut next, 0);
    Split {
        fed,
        rest,
        page_walk,
        before: next,
    }
}

/// `dst` keeps its bits for pages `[p0, p1)` from `snap` (taken before a
/// drain marked them): inside the cover the descriptor sync takes ranges,
/// not pages, so a drain's page marks there are undone.
pub fn restore_bits(dst: &mut [u64], snap: &[u64], p0: usize, p1: usize) {
    let mut p = p0;
    while p < p1 {
        let w = p >> 6;
        let lo = p & 63;
        let hi = (p1 - (w << 6)).min(64);
        let mask = if hi - lo == 64 {
            !0u64
        } else {
            ((1u64 << (hi - lo)) - 1) << lo
        };
        if let (Some(d), Some(s)) = (dst.get_mut(w), snap.get(w)) {
            *d = (*d & !mask) | (s & mask);
        }
        p = (w + 1) << 6;
    }
}

/// The verifier's verdict on changed records of the rest: `(raced, missed)`
/// addresses, by whether a range held now covers them.
pub fn sort_rest_changes(changed: &[u64], held: &[Range]) -> (Vec<u64>, Vec<u64>) {
    changed
        .iter()
        .partition(|&&a| held.iter().any(|r| r.start <= a && a < r.end))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(start: u64, end: u64) -> Range {
        Range { start, end }
    }

    #[test]
    fn ranges_and_records() {
        assert_eq!(
            intersect(&[r(0, 100), r(200, 300)], &[r(50, 250)]),
            vec![r(50, 100), r(200, 250)]
        );
        assert_eq!(
            page_ranges(&[3, 1, 2, 7], 0x1000, 0x1000),
            vec![r(0x2000, 0x5000), r(0x8000, 0x9000)]
        );
        assert_eq!(
            whole_records(r(0x105, 0x141), 0x100, 32, 0x200),
            Some(r(0x100, 0x160))
        );
        assert_eq!(
            whole_records(r(0x1f0, 0x300), 0x100, 32, 0x200),
            Some(r(0x1e0, 0x200))
        );
        assert_eq!(whole_records(r(0, 0x80), 0x100, 32, 0x200), None);
        assert_eq!(whole_records(r(0x100, 0x110), 0x100, 0, 0x200), None);
    }

    #[test]
    fn the_split_walks_held_bytes_of_written_pages_only() {
        let cover = [r(0x1_0000, 0x2_0000)];
        let all = r(0, 0x10_0000);
        // Held: an allocation over pages 0x10000-0x12000, one at 0x13010.
        let held = [
            r(0x1_0f00, 0x1_1100),
            r(0x1_3010, 0x1_3050),
            r(0x5_0000, 0x5_0100),
        ];
        let now = [
            r(0x1_1000, 0x1_2000),
            r(0x1_3000, 0x1_4000),
            r(0x3_0000, 0x3_1000),
        ];
        let before = [r(0x1_0000, 0x1_1000)];
        let s = split(&[], &held, &cover, all, &[all], &now, &before, false);
        assert_eq!(s.fed, vec![r(0x1_0f00, 0x1_1100), r(0x1_3010, 0x1_3050)]);
        assert!(s.rest.is_empty());
        assert_eq!(s.page_walk, 0x2000, "two written pages in the cover");
        assert_eq!(s.before, vec![r(0x1_1000, 0x1_2000), r(0x1_3000, 0x1_4000)]);
        // The verifier: the written pages' other bytes.
        let s = split(&[], &held, &cover, all, &[all], &now, &before, true);
        assert_eq!(
            s.rest,
            vec![
                r(0x1_1100, 0x1_2000),
                r(0x1_3000, 0x1_3010),
                r(0x1_3050, 0x1_4000)
            ]
        );
        // The kernel not asked about the cover (the feed skips it): the held
        // ranges alone, no rest, `before` kept.
        let asks = [r(0, 0x1_0000), r(0x2_0000, 0x10_0000)];
        let s = split(&[], &held, &cover, all, &asks, &[], &before, true);
        assert_eq!(s.fed, vec![r(0x1_0f00, 0x1_1100), r(0x1_3010, 0x1_3050)]);
        assert!(s.rest.is_empty());
        assert_eq!(s.before, before.to_vec());
        // A range announced now is read even where no page was reported
        // (written after the kernel was asked, or on a page not asked about).
        let s = split(
            &[r(0x1_7000, 0x1_7040)],
            &held,
            &cover,
            all,
            &[all],
            &[],
            &[],
            false,
        );
        assert_eq!(s.fed, vec![r(0x1_7000, 0x1_7040)]);
        // A held range whose pages are not written again: not re-read.
        let s = split(
            &[],
            &held,
            &cover,
            all,
            &[all],
            &[r(0x1_5000, 0x1_6000)],
            &[],
            false,
        );
        assert!(s.fed.is_empty());
        // A drain that does not span the cover (the vram sync's tail): nothing
        // there, `before` kept.
        let tail = r(0x2_0000, 0x10_0000);
        let s = split(
            &[],
            &held,
            &cover,
            tail,
            &[tail],
            &[r(0x3_0000, 0x3_1000)],
            &before,
            true,
        );
        assert_eq!(
            s,
            Split {
                before: before.to_vec(),
                ..Split::default()
            }
        );
        // Half the cover asked: `before` updated there only.
        let half = r(0x1_0000, 0x1_8000);
        let s = split(
            &[],
            &held,
            &cover,
            half,
            &[half],
            &[r(0x1_3000, 0x1_4000)],
            &before,
            false,
        );
        assert_eq!(
            s.fed,
            vec![r(0x1_0f00, 0x1_1000), r(0x1_3010, 0x1_3050)],
            "the last report's page too (a race is found one drain late)"
        );
        assert_eq!(s.before, vec![r(0x1_3000, 0x1_4000)]);
    }

    #[test]
    fn page_marks_in_the_cover_are_undone() {
        let snap = [0b1010u64, 0, u64::MAX];
        let mut dst = [u64::MAX, u64::MAX, 0];
        restore_bits(&mut dst, &snap, 2, 130);
        assert_eq!(dst[0], 0b1011, "bits 0-1 kept, 2.. from the snapshot");
        assert_eq!(dst[1], 0);
        assert_eq!(
            dst[2], 0b11,
            "pages 128-129 from the snapshot, the rest kept"
        );
        let mut one = [0u64];
        restore_bits(&mut one, &[u64::MAX], 0, 64);
        assert_eq!(one[0], u64::MAX);
        restore_bits(&mut one, &[0], 5, 5);
        assert_eq!(one[0], u64::MAX, "empty");
    }

    #[test]
    fn rest_changes_are_races_when_announced_since() {
        let (raced, missed) = sort_rest_changes(&[0x10, 0x20, 0x30], &[r(0x18, 0x28)]);
        assert_eq!((raced, missed), (vec![0x20], vec![0x10, 0x30]));
    }
}
