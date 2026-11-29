//! Diagnostics: where reads of title addresses land in our upload memory
//! (`allocate_upload`, a block per call, kept by its list until that
//! list's submission has run or its reset). On the console that memory
//! lives until its allocator's reset (GDK survey §1), so a title may read
//! one list's block from another list. Here the block can be gone by the
//! time the other list's copy is made at its submission (with
//! `VICTORY_ECL_ASYNC` that copy comes tens of ms after the title's call),
//! and the bytes copied are whatever the heap put there since (cpath's run
//! 732, DEVICE_HUNG in async compute). Counted, by when the address is
//! read: at recording (a copy's lookup, a fill), inside a live block of
//! the recording's own list, another list's, a list unknown (not a
//! recording thread), or a block freed in the last [`FREED_FRAMES`]
//! frames; and at the submission's copies (fills and refreshes), live or
//! freed.

use std::collections::BTreeMap;
use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

/// How long a freed block is remembered, in frames.
const FREED_FRAMES: u64 = 8;

struct Block {
    end: usize,
    /// The title list it was allocated in.
    owner: usize,
    /// The frame it was freed in, if it was.
    freed: Option<u64>,
}

static BLOCKS: RwLock<BTreeMap<usize, Block>> = RwLock::new(BTreeMap::new());
/// The lowest start and highest end of any block so far (a quick no).
static LO: AtomicUsize = AtomicUsize::new(usize::MAX);
static HI: AtomicUsize = AtomicUsize::new(0);

/// Since the last frame line: at recording, own / another list's /
/// unknown list's live block, a freed block; at submission, a live block,
/// a freed one.
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

fn frame() -> u64 {
    crate::queue::frames_presented()
}

/// A block `[start, end)` allocated in title list `owner`.
pub(crate) fn made(start: usize, end: usize, owner: usize) {
    LO.fetch_min(start, Relaxed);
    HI.fetch_max(end, Relaxed);
    let mut blocks = BLOCKS.write().unwrap_or_else(|e| e.into_inner());
    // Freed blocks the heap gave out again are forgotten.
    let stale: Vec<usize> = blocks
        .range(..end)
        .rev()
        .take(16)
        .filter(|&(_, b)| b.end > start)
        .map(|(&s, _)| s)
        .collect();
    for s in stale {
        blocks.remove(&s);
    }
    blocks.insert(
        start,
        Block {
            end,
            owner,
            freed: None,
        },
    );
}

/// The block at `start` was freed.
pub(crate) fn freed(start: usize) {
    if let Some(b) = BLOCKS
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .get_mut(&start)
    {
        b.freed = Some(frame());
    }
}

/// Where `at` lands: the block's owner and whether it was freed.
fn landing(at: usize) -> Option<(usize, bool)> {
    if at < LO.load(Relaxed) || at >= HI.load(Relaxed) {
        return None;
    }
    let blocks = BLOCKS.read().unwrap_or_else(|e| e.into_inner());
    let (_, b) = blocks.range(..=at).next_back()?;
    (at < b.end).then_some((b.owner, b.freed.is_some()))
}

/// A recording reads title address `at` (a copy's lookup, a fill).
pub(crate) fn at_record(at: u64) {
    let Some((owner, freed)) = landing(at as usize) else {
        return;
    };
    let i = if freed {
        3
    } else {
        match crate::list_defer::recording_for() {
            0 => 2,
            l if l == owner => 0,
            _ => 1,
        }
    };
    COUNTS[i].fetch_add(1, Relaxed);
}

/// A submission copies from title address `at` (a fill, a refresh).
pub(crate) fn at_submit(at: u64) {
    if let Some((_, freed)) = landing(at as usize) {
        COUNTS[4 + usize::from(freed)].fetch_add(1, Relaxed);
    }
}

/// With the frame line: [`COUNTS`] per frame; freed blocks older than
/// [`FREED_FRAMES`] are forgotten.
pub(crate) fn line(frames: f64) {
    let now = frame();
    BLOCKS
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|_, b| {
            b.freed
                .is_none_or(|f| now.saturating_sub(f) <= FREED_FRAMES)
        });
    let c: [u64; 6] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    if c.iter().all(|&n| n == 0) {
        return;
    }
    let per = |n: u64| n as f64 / frames;
    tracing::info!(
        "reads of upload memory per frame: at recording {:.1} in the list's own block, {:.1} in another list's, {:.1} in a block of a list unknown, {:.2} in a freed block (last {FREED_FRAMES} frames); at submission {:.1} live, {:.2} freed",
        per(c[0]),
        per(c[1]),
        per(c[2]),
        per(c[3]),
        per(c[4]),
        per(c[5]),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A block is found live by its owner, then freed; a block the heap
    /// gives out again in its place is found live again.
    #[test]
    fn blocks_are_found_live_then_freed() {
        let mut a = vec![0u8; 256];
        let at = a.as_mut_ptr() as usize;
        made(at, at + 256, 0x1000);
        assert_eq!(landing(at + 10), Some((0x1000, false)));
        assert_eq!(landing(at + 256), None);
        freed(at);
        assert_eq!(landing(at + 10), Some((0x1000, true)));
        made(at + 64, at + 128, 0x2000);
        assert_eq!(landing(at + 70), Some((0x2000, false)));
        drop(a);
    }
}
