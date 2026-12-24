//! Completions of storage reads, by address, to the changes they were for.

use super::*;

// ---- landing ------------------------------------------------------------------

/// Whether any region waits for bytes (DirectStorage asks before [`landed`]).
pub(crate) fn regions_live() -> bool {
    REGIONS.load(Relaxed) != 0
}

/// A storage request into `[at, at + len)` ended, `ok` or failed
/// (DirectStorage, on its worker, before the request's status entry is
/// written; also for a request dropped unrun). If it lies in a region, its
/// bytes have landed: a read whose bytes all have is done, and the changes
/// that completes go to the worker, so a change is complete before the
/// title's poll can see its reads done.
pub(crate) fn landed(at: usize, len: usize, ok: bool) {
    if len == 0 || REGIONS.load(Relaxed) == 0 {
        return;
    }
    let _t = timed(Spot::landed);
    let woke = if split() {
        // The index alone, then (a read done) the records: a completion
        // that ends no read takes only the index's lock.
        let (done, gone) = {
            let mut regions = lock_landings();
            land(&mut regions, at, len, ok)
        };
        // A region whose reads all landed may hold its memory's last
        // reference: let go outside both locks.
        drop(gone);
        done.is_some_and(|d| with_mips(|m| apply(m, d)))
    } else {
        // As run 2002: all of it under the records' lock.
        with_mips(|m| {
            let (done, gone) = {
                let mut regions = lock_landings();
                land(&mut regions, at, len, ok)
            };
            drop(gone);
            done.is_some_and(|d| apply(m, d))
        })
    };
    if woke {
        wake();
    }
}

/// Reads that a completion ended, for their change ([`apply`]).
pub(super) struct Landed {
    pub(super) handle: u64,
    pub(super) change: u64,
    pub(super) done: u32,
    pub(super) failed: bool,
    /// What of the region has landed so far.
    pub(super) ranges: BTreeMap<usize, usize>,
}

/// A completion into `[at, at + len)` in the landing index: the reads it
/// ended (none: nothing more to do), and the region's entry if every read
/// of it has landed (out of the index).
pub(super) fn land(
    regions: &mut BTreeMap<usize, Landing>,
    at: usize,
    len: usize,
    ok: bool,
) -> (Option<Landed>, Option<Landing>) {
    let Some((&start, l)) = regions.range_mut(..=at).next_back() else {
        return (None, None);
    };
    if at >= start + l.memory.len {
        return (None, None);
    }
    let from = at - start;
    let to = (from + len).min(l.memory.len);
    if from + len > l.memory.len {
        let handle = l.handle;
        premise(Premise::Outside, || {
            format!(
                "a request of {len:#x} bytes at {from:#x} of handle {handle:#x}'s region runs past it"
            )
        });
    }
    if cover(&mut l.landed, from, to) {
        let handle = l.handle;
        premise(Premise::Outside, || {
            format!(
                "a request into handle {handle:#x}'s region brings bytes that had landed (counted once)"
            )
        });
    }
    l.failed |= !ok;
    let mut done = 0u32;
    for read in l.reads.iter_mut().filter(|r| !r.2) {
        if covers(&l.landed, read.0, read.1) {
            read.2 = true;
            done += 1;
        }
    }
    if done == 0 {
        return (None, None);
    }
    let (handle, change, failed) = (l.handle, l.change, l.failed);
    let all = l.reads.iter().all(|r| r.2);
    let ranges = if change == u64::MAX {
        BTreeMap::new()
    } else if all {
        std::mem::take(&mut l.landed)
    } else {
        l.landed.clone()
    };
    let gone = all.then(|| {
        REGIONS.fetch_sub(1, Relaxed);
        regions.remove(&start)
    });
    let landed = (change != u64::MAX).then_some(Landed {
        handle,
        change,
        done,
        failed,
        ranges,
    });
    (landed, gone.flatten())
}

/// The ended reads count for their change (in any order: what landed only
/// adds up, and the count only falls), and the changes that completes go to
/// the worker; whether any did.
pub(super) fn apply(m: &mut Mips, d: Landed) -> bool {
    let Mips {
        entries,
        store,
        work,
        ..
    } = m;
    let handle = d.handle;
    let Ok(r) = record_in(entries, handle) else {
        return false;
    };
    let Some(c) = r.changes.iter_mut().find(|c| c.id == d.change) else {
        return false;
    };
    c.open = c.open.saturating_sub(d.done);
    c.failed |= d.failed;
    // (A change's region may have had an index entry before this one, for
    // reads that landed before the next was asked: what each brought adds
    // up.)
    for (s, e) in d.ranges {
        cover(&mut c.landed, s, e);
    }
    if d.failed {
        premise(Premise::Unlanded, || {
            format!("a read into handle {handle:#x}'s region failed: its levels are not uploaded")
        });
    }
    advance(store, work, handle, r);
    true
}
