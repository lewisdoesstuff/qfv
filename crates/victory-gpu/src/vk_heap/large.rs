//! The harvest over the title's pools in 2 MiB pages
//! (`VICTORY_TITLE_LARGE_PAGES`; why by content: `prints.rs`).
//!
//! The kernel says which large pages were written, for whatever is in them.
//! Only there are the textures' own bytes looked at: by the hot pass the hot
//! ones, which leaves the page noted for the sweep, and by the sweep all of
//! them. Which pieces to look at is settled under the pass lock; the sweep
//! then looks without it, [`CHUNK`] bytes at a time (who waits for whom:
//! `prints.rs`).

use std::collections::BTreeSet;
use std::sync::{Mutex, RwLock};
use std::time::Instant;

use super::prints::Prints;
use super::sources::{GRAIN, SourceClass};
use super::{GLOBAL, HarvestStep, Heap, Relaxed};

/// The host's large pages.
const LARGE: u64 = 2 << 20;
/// A texture here is hot for this many passes at most. A hot one is hashed on
/// the title's submitting thread at every pass, where the write watch answers
/// for nearly nothing: with the usual 120 that thread spent 0.2 ms a frame
/// (runs 2771, 2773). A write to one that has cooled is the sweep's to find,
/// as for any cold texture.
pub(super) const HOT_PASSES: u64 = 16;
/// Looked at in one go (some microseconds).
const CHUNK: u64 = 64 << 10;

/// The title's pools in 2 MiB pages of the host's, `(base, len)`.
static POOLS: RwLock<Vec<(u64, u64)>> = RwLock::new(Vec::new());

/// Whether `at` lies in one.
pub(super) fn holds(at: u64) -> bool {
    let pools = POOLS.read().unwrap_or_else(|e| e.into_inner());
    pools.iter().any(|&(b, l)| at >= b && at - b < l)
}

/// Runs `read` if `at` lies in one, which cannot go meanwhile.
pub(super) fn reading(at: u64, read: impl FnOnce()) -> bool {
    let pools = POOLS.read().unwrap_or_else(|e| e.into_inner());
    let there = pools.iter().any(|&(b, l)| at >= b && at - b < l);
    if there {
        read();
    }
    there
}

/// xmem reserved `[at, at + len)` for the title in 2 MiB pages, which the
/// kernel write-watches 2 MiB at a time.
pub(crate) fn large_pool(at: u64, len: u64) {
    let mut pools = POOLS.write().unwrap_or_else(|e| e.into_inner());
    pools.push((at, len));
}

/// The title is about to release the pool at `at`: nothing reads it again.
pub(crate) fn large_pool_gone(at: u64) {
    let mut pools = POOLS.write().unwrap_or_else(|e| e.into_inner());
    let Some(k) = pools.iter().position(|p| p.0 == at) else {
        return;
    };
    let (_, len) = pools.swap_remove(k);
    drop(pools);
    if let Some(h) = GLOBAL.get() {
        let mut held = h.inner.prints.lock();
        held.pages.retain(|&p, _| p < at || p - at >= len);
    }
}

/// A part of a texture source in one large page of reservation `res`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Piece {
    res: u64,
    start: u64,
    end: u64,
}

/// Large pages (by number) a hot pass found written: the sweep has yet to
/// look at the other textures there.
pub(super) type Later = Mutex<BTreeSet<u64>>;

impl Heap {
    /// What a pass has to look at: reads and resets the write watch over the
    /// large pages that hold the hot sources, or all of them (`cold`). Under
    /// the pass lock.
    pub(super) fn large_pieces(&self, seq: u64, cold: bool) -> Vec<Piece> {
        let i = &*self.inner;
        let class = SourceClass::TitleLarge;
        let plan = if cold {
            i.sources.plan(class)
        } else {
            i.sources.hot_plan(class, seq)
        };
        let mut pieces = Vec::new();
        let mut wide = Vec::new();
        for span in &plan.spans {
            let lo = (span.start / LARGE * LARGE).max(span.res);
            let hi = (span.end.div_ceil(LARGE) * LARGE).min(span.res + span.res_len);
            wide.clear();
            // Refused: every large page counts as written.
            if !i.space.take_dirty(lo, hi - lo, &mut wide) {
                wide.clear();
                wide.push((lo, hi - lo));
            }
            let mut written: BTreeSet<u64> = wide
                .iter()
                .flat_map(|&(at, len)| at / LARGE..(at + len).div_ceil(LARGE))
                .collect();
            let mut later = i.later_large.lock().unwrap_or_else(|e| e.into_inner());
            if cold {
                let mine = lo / LARGE..hi.div_ceil(LARGE);
                written.extend(later.extract_if(.., |p| mine.contains(p)));
            } else {
                later.extend(&written);
            }
            drop(later);
            let runs = plan.runs_of(span);
            for page in written {
                let (from, to) = (page * LARGE, (page + 1) * LARGE);
                let k = runs.partition_point(|r| r.end <= from);
                for r in runs[k..].iter().take_while(|r| r.start < to) {
                    pieces.push(Piece {
                        res: span.res,
                        start: r.start.max(from),
                        end: r.end.min(to),
                    });
                }
            }
        }
        pieces
    }

    /// Looks at `pieces` by content: pages that changed are marked and make
    /// their textures hot. The title thread (`title`) leaves what somebody
    /// else is looking at to the sweep. The pages found.
    pub(super) fn look_at(&self, pieces: &[Piece], seq: u64, title: bool) -> u64 {
        if pieces.is_empty() {
            return 0;
        }
        let i = &*self.inner;
        let class = SourceClass::TitleLarge;
        let began = Instant::now();
        let hot_until = seq + i.hot_len.load(Relaxed).min(HOT_PASSES);
        let mut got = HarvestStep::default();
        let mut found = Vec::new();
        for p in pieces {
            got.asked += 1;
            got.scanned += p.end - p.start;
            for start in (p.start..p.end).step_by(CHUNK as usize) {
                let end = (start + CHUNK).min(p.end);
                found.clear();
                if !title {
                    let read = |new: &mut Vec<u128>| i.space.prints(start, end, new);
                    i.prints.changed_apart((start, end), read, &mut found);
                } else if let Some(mut held) = i.prints.try_lock() {
                    let print = |at| i.space.print(at);
                    Prints::changed_in(&mut held.pages, (start, end), print, &mut found);
                } else {
                    i.skipped.fetch_add(1, Relaxed);
                }
                for &(at, bytes) in &found {
                    got.runs += 1;
                    got.pages += bytes / GRAIN;
                    i.glue.mark_textures(at, bytes);
                    i.sources
                        .heat_over(class, p.res, at, at + bytes, seq, hot_until);
                }
            }
        }
        self.count_harvest(class, &got, 0, began, title);
        got.pages
    }
}
