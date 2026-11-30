//! Stage 2b-2's marks from the title's table fillers (inplace's hooks,
//! `crate::classhooks`; Mythos's sites +0x4d9efd0 and +0x4eec8e0 and their
//! copiers): each run of records the title copies into a per-draw table is
//! handed here ([`title_records_filled`]) on the copying thread, right
//! after the copy. A mark is then on the CPU before the submission that
//! reads the table, where the draw log's pass (`crate::draw_log`) has it
//! only after the fence.
//!
//! - **Entries:** a record of ours with an entry in dword 3 stamps the
//!   frame into [`stamp`]'s word for it.
//! - **Pages:** a buffer view whose dword 7 checks marks its 64 KiB title
//!   pages; pages new since the last submission are listed and go to stage
//!   3's eviction (`s31::card_used`) at the next one ([`at_submission`]).
//! - The heap slot itself (`dst`) is inplace's: it marks it dirty before
//!   calling here.
//!
//! No lock on the copying threads but a short one for a page new this
//! submission; relaxed atomics otherwise.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use victory_shader::emit::RECORD_TEXTURE_NULLS;

use crate::record_textures::RANGE;

/// Title pages the bits cover: 40-bit addresses, 64 KiB pages.
const PAGES: usize = 1 << 24;
/// A view's pages marked at most (as the pass).
const VIEW_PAGES_MOST: u64 = 4096;

struct Marks {
    /// Per entry, the frame (low 32 bits, never 0) a filler last copied a
    /// record of it.
    entries: Box<[AtomicU32]>,
    /// A bit per page, set since the last submission.
    bits: Box<[AtomicU64]>,
    /// A bit per page of the heap a filler wrote since the last submission.
    dirty: Box<[AtomicU64]>,
}

fn marks() -> &'static Marks {
    static M: OnceLock<Marks> = OnceLock::new();
    M.get_or_init(|| Marks {
        entries: (0..RANGE).map(|_| AtomicU32::new(0)).collect(),
        bits: (0..PAGES / 64).map(|_| AtomicU64::new(0)).collect(),
        dirty: (0..PAGES / 64).map(|_| AtomicU64::new(0)).collect(),
    })
}

/// Pages newly marked since the last submission.
static NEW_PAGES: Mutex<Vec<u32>> = Mutex::new(Vec::new());
/// Heap pages the fillers wrote since the last submission (runs 842 and
/// 845: R1 pushes the heap whole once, at register, then only marked pages,
/// and nothing marked the title's per-draw tables: the image on the card
/// read zero everywhere the draw log looked).
static NEW_DIRTY: Mutex<Vec<u32>> = Mutex::new(Vec::new());

/// Since the start: runs and records handed over, records of ours with an
/// entry, buffer records whose pages were marked, views whose pages were
/// cut, heap pages handed to R1's push.
pub(crate) static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// The frame as the stamps hold it (never 0).
fn frame_stamp() -> u32 {
    (crate::queue::frames_presented() as u32).max(1)
}

/// The title copied `records` into a table at `dst` (inplace's hook note,
/// on the copying thread, after the copy).
pub(crate) fn title_records_filled(dst: usize, records: &[[u32; 8]]) {
    // The heap pages written, for R1's push at the next submission.
    mark_dirty(dst, records.len());
    // (Counted with the check only: title threads call this ~100k times a
    // frame, and shared counters would pass their line between them.)
    let counted = crate::record_textures::check_on();
    if counted {
        COUNTS[0].fetch_add(1, Relaxed);
        COUNTS[1].fetch_add(records.len() as u64, Relaxed);
    }
    if !ANY.load(Relaxed) {
        ANY.store(true, Relaxed);
    }
    let m = marks();
    let frame = frame_stamp();
    for r in records {
        if r[0] != crate::descriptor::VIEW_TAG {
            continue;
        }
        let e = r[3];
        if (RECORD_TEXTURE_NULLS..RANGE).contains(&e) {
            // (Read first: an entry drawn a thousand times a frame is
            // written once.)
            let stamp = &m.entries[e as usize];
            if stamp.load(Relaxed) != frame {
                stamp.store(frame, Relaxed);
            }
            if counted {
                COUNTS[2].fetch_add(1, Relaxed);
            }
        }
        if r[6] != 0 && r[7] == victory_shader::emit::record_buffer_check(r[0], r[1], r[2]) {
            if counted {
                COUNTS[3].fetch_add(1, Relaxed);
            }
            mark_pages(m, r);
        }
    }
}

/// Marks the pages of the buffer view inline in `r` (dwords 4-6).
fn mark_pages(m: &Marks, r: &[u32; 8]) {
    let address = u64::from(r[4]) | u64::from(r[5] & 0xFF) << 32;
    let end = address + u64::from(r[6]) - 1;
    let (first, mut last) = (address >> 16, end >> 16);
    if last - first >= VIEW_PAGES_MOST {
        COUNTS[4].fetch_add(1, Relaxed);
        last = first + VIEW_PAGES_MOST - 1;
    }
    for p in first..=last {
        let p = p as usize & (PAGES - 1);
        let bit = 1u64 << (p % 64);
        if m.bits[p / 64].fetch_or(bit, Relaxed) & bit == 0 {
            NEW_PAGES
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(p as u32);
        }
    }
}

/// Marks the heap pages of `[dst, dst + 32 n)` written.
fn mark_dirty(dst: usize, n: usize) {
    if n == 0 {
        return;
    }
    let m = marks();
    let (first, last) = (dst >> 16, (dst + 32 * n - 1) >> 16);
    for p in first..=last {
        let p = p & (PAGES - 1);
        let bit = 1u64 << (p % 64);
        // (Read first: a page written a thousand times a submission is set
        // once.)
        if m.dirty[p / 64].load(Relaxed) & bit != 0 {
            continue;
        }
        if m.dirty[p / 64].fetch_or(bit, Relaxed) & bit == 0 {
            NEW_DIRTY
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(p as u32);
        }
    }
}

/// The frame a filler last copied a record of entry `e` (0: never).
pub(crate) fn stamp(e: u32) -> u32 {
    marks()
        .entries
        .get(e as usize)
        .map_or(0, |s| s.load(Relaxed))
}

/// Whether any filler has handed anything over (the hooks are in).
pub(crate) fn any() -> bool {
    ANY.load(Relaxed)
}

static ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// At a submission, on the thread that submits: the pages marked since the
/// last one go to stage 3 and their bits clear.
pub(crate) fn at_submission(submission: u64) {
    if !any() {
        return;
    }
    let m = marks();
    // The heap pages the fillers wrote: up with R1's push at this
    // submission's start (`c4push::mark`; c4table::flush pushes after this).
    let dirty = std::mem::take(&mut *NEW_DIRTY.lock().unwrap_or_else(|e| e.into_inner()));
    for &p in &dirty {
        m.dirty[p as usize / 64].fetch_and(!(1u64 << (p % 64)), Relaxed);
        crate::c4push::mark(u64::from(p) << 16, 1 << 16);
    }
    COUNTS[5].fetch_add(dirty.len() as u64, Relaxed);
    let pages = std::mem::take(&mut *NEW_PAGES.lock().unwrap_or_else(|e| e.into_inner()));
    if pages.is_empty() {
        return;
    }
    for &p in &pages {
        m.bits[p as usize / 64].fetch_and(!(1u64 << (p % 64)), Relaxed);
    }
    crate::s31::card_used(&pages, submission);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_run_across_a_page_marks_both_heap_pages_once() {
        // Four records ending 64 bytes past a page (the 128-byte copy).
        let dst = 0x5_1234_FFC0;
        mark_dirty(dst, 4);
        mark_dirty(dst, 4);
        let mut got: Vec<u32> = NEW_DIRTY
            .lock()
            .unwrap()
            .iter()
            .copied()
            .filter(|&p| p >> 4 == 0x5123)
            .collect();
        got.sort_unstable();
        assert_eq!(got, [0x5_1234, 0x5_1235]);
    }

    #[test]
    fn a_filled_record_stamps_its_entry_and_marks_its_pages_once() {
        let view = crate::descriptor::VIEW_TAG;
        let (i, g) = (0x55, 3);
        let check = victory_shader::emit::record_buffer_check(view, i, g);
        // Entry 4000; a buffer over two pages at 0x7_0000_FFF0.
        let buffer = [view, i, g, 4000, 0x0000_FFF0, 0x07, 0x20, check];
        let wrong = [view, i, g, 4001, 0x0010_0000, 0x07, 0x20, check ^ 1];
        let null = [view, i, g, 5, 0, 0, 0, 0];
        let foreign = [0xDEAD_BEEF, 0, 0, 4002, 0, 0, 0, 0];
        title_records_filled(0, &[buffer, wrong, null, foreign, buffer]);
        assert_ne!(stamp(4000), 0);
        assert_ne!(stamp(4001), 0, "the entry counts without the check");
        assert_eq!((stamp(5), stamp(4002)), (0, 0));
        let mut pages = NEW_PAGES.lock().unwrap().clone();
        pages.sort_unstable();
        pages.retain(|&p| p >> 16 == 0x7);
        assert_eq!(pages, [0x7_0000, 0x7_0001]);
    }
}
