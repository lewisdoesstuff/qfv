//! R1 slice 2 (`inplace/R1.md`): the title pages that may have been written
//! since a copy in R1 last looked at them, as one bit a 64 KiB page over the
//! title-VA table's span (2^37 bytes: 2^21 bits, 256 KiB). Set wherever the
//! watch learns of a write:
//! - `watch::note`: every page the journal notes (write-watch walks, the
//!   kernel's writes, ours, DirectStorage destinations, remaps);
//! - `watch::unclean`: every guarded block going from clean to open (the
//!   title's faults, and every other opening).
//!
//! A copy in R1 refreshes a range by taking the range's bits and asking only
//! the runs they make (`crate::shadow`). So its cost follows the pages
//! written, not the pages read. A bit is only a "look here": the journal and
//! the copy's stamps still decide what is stale, as before. A page taken
//! but only partly refreshed (a range's edge) is set again. A copy entering
//! R1 sets all its pages once.
//!
//! Lock-free (safe in the fault handler); pages above the span are ignored
//! (no copy there is in the table).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::watch::PAGE;

const PAGES: usize = (crate::c4table::SPAN as usize) / PAGE;
static BITS: [AtomicU64; PAGES / 64] = [const { AtomicU64::new(0) }; PAGES / 64];

/// Page `page` (a 64 KiB page number) may have been written.
pub(crate) fn mark(page: usize) {
    if page < PAGES {
        BITS[page / 64].fetch_or(1 << (page % 64), Relaxed);
    }
}

/// Pages `[first, last)` may have been written.
pub(crate) fn mark_range(first: usize, last: usize) {
    let last = last.min(PAGES);
    let mut page = first;
    while page < last {
        let word = page / 64;
        let lo = page % 64;
        let hi = (last - word * 64).min(64);
        let mask = if hi - lo == 64 {
            u64::MAX
        } else {
            ((1u64 << (hi - lo)) - 1) << lo
        };
        BITS[word].fetch_or(mask, Relaxed);
        page = word * 64 + hi;
    }
}

/// Pages remapped since the last line (the R1 line).
pub(crate) static REMAPPED: AtomicU64 = AtomicU64::new(0);

/// The runtime mapped or unmapped pages `[first, last)`: marked whole.
pub(crate) fn remapped(first: usize, last: usize) {
    REMAPPED.fetch_add(last.saturating_sub(first) as u64, Relaxed);
    mark_range(first, last);
}

/// Takes the marked pages of `[first, last)`, in order, as runs
/// `(first, last)`, clearing them.
pub(crate) fn take(first: usize, last: usize) -> Vec<(usize, usize)> {
    let last = last.min(PAGES);
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut page = first;
    while page < last {
        let word = page / 64;
        let lo = page % 64;
        let hi = (last - word * 64).min(64);
        let mask = if hi - lo == 64 {
            u64::MAX
        } else {
            ((1u64 << (hi - lo)) - 1) << lo
        };
        let got = BITS[word].fetch_and(!mask, Relaxed) & mask;
        let mut bits = got;
        while bits != 0 {
            let p = word * 64 + bits.trailing_zeros() as usize;
            bits &= bits - 1;
            match runs.last_mut() {
                Some(r) if r.1 == p => r.1 = p + 1,
                _ => runs.push((p, p + 1)),
            }
        }
        page = word * 64 + hi;
    }
    runs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marks_are_taken_once_as_runs() {
        let base = 1 << 20;
        mark(base + 3);
        mark_range(base + 60, base + 130);
        assert_eq!(
            take(base, base + 200),
            vec![(base + 3, base + 4), (base + 60, base + 130)]
        );
        assert!(take(base, base + 200).is_empty(), "taken once");
        mark_range(base + 5, base + 70);
        assert_eq!(take(base + 10, base + 20), vec![(base + 10, base + 20)]);
        assert_eq!(
            take(base, base + 200),
            vec![(base + 5, base + 10), (base + 20, base + 70)]
        );
        mark(PAGES + 5);
        assert!(
            take(PAGES - 1, PAGES + 10).is_empty(),
            "above the span: ignored"
        );
    }
}
