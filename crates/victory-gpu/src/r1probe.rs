//! Diagnostics: R1's first experiment (P1, `inplace/R1.md`;
//! review2-cleanslate §4 R1). With the C4 table and C4-3 on
//! (`VICTORY_C4_TABLE=1 VICTORY_C4_READ=1`), at each submission's start,
//! for the title pages the table holds for copies in the card's memory
//! (`crate::c4read`'s owned tiles): what a write-driven push would have to
//! send up, against what the read-driven refresh reads.
//!
//! - **Guarded view memory** (64 KiB blocks): a block written faults once
//!   and stays open until an asking guards it again, so the pages written
//!   since the last submission are bounded: from below by the blocks that
//!   went from clean to written since then ([`dirtied`], from
//!   `watch::unclean`), from above by the blocks open now.
//! - **Write-watched memory**: one submission in [`WW_EVERY`], the kernel's
//!   write watch is asked without resetting (`GetWriteWatch` flag 0) over
//!   the owned pages it watches: the pages written since the refresh last
//!   asked, in 4 KiB parts (an upper bound in the same way).
//! - Of each: under writes of pending submissions' shaders (the merge path),
//!   and not read by this submission (the push's over-copy: no refresh step
//!   of the submission covers them).
//!
//! Nothing here changes what is copied or guarded.

use std::collections::BTreeSet;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::watch::PAGE;

/// One submission in this many asks the write watch (it walks page tables).
const WW_EVERY: u64 = 4;
/// The kernel's page.
const KERNEL_PAGE: usize = 4096;

/// Blocks (64 KiB) that went from clean to written since the last
/// submission.
static DIRTIED: Mutex<BTreeSet<usize>> = Mutex::new(BTreeSet::new());

/// Counts since the last line (see [`line`]).
static C: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
const SUBMISSIONS: usize = 0;
const OWNED: usize = 1;
const LOW: usize = 2;
const LOW_PENDING: usize = 3;
const LOW_UNREAD: usize = 4;
const HIGH: usize = 5;
const HIGH_PENDING: usize = 6;
const HIGH_UNREAD: usize = 7;
const WW_ASKED: usize = 8;
const WW_OWNED: usize = 9;
const WW_PAGES: usize = 10;
const WW_PARTS: usize = 11;
const WW_PENDING: usize = 12;
const WW_UNREAD: usize = 13;
const WW_REFUSED: usize = 14;
const READ_OWNED: usize = 15;
const NS: usize = 16;
// R1 slice 2's sizing: copies in R1 only.
/// Pages of R1 copies' read ranges, merged: guarded, write-watched.
const R1_READ_GUARDED: usize = 17;
const R1_READ_WW: usize = 18;
/// Write-watched pages of R1 read ranges as today asks them (each range,
/// unmerged): the walk option (i) saves against.
const R1_WW_ASKED_TODAY: usize = 19;
/// Guarded blocks of table copies that faulted since the last submission
/// (what a drain re-guards), and their runs (VirtualProtect calls).
const R1_REGUARD_BLOCKS: usize = 20;
const R1_REGUARD_RUNS: usize = 21;
/// Write-watched pages of R1 read ranges written (asked 1 in WW_EVERY, no
/// reset): faults per submission under option (ii); and their 4 KiB parts.
const R1_WW_WRITTEN: usize = 22;
const R1_WW_WRITTEN_PARTS: usize = 23;
const R1_WW_ASKED: usize = 24;
const N: usize = 25;

fn on() -> bool {
    crate::c4read::on()
}

/// `watch::unclean`: guarded block `block` went from clean to written.
pub(crate) fn dirtied(block: usize) {
    if on() {
        DIRTIED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(block);
    }
}

/// A submission begins: `reads` are its refresh steps' title ranges, each
/// with whether its copy has shader writes pending.
pub(crate) fn submission(reads: &[(usize, usize, bool, bool)]) {
    if !on() {
        return;
    }
    let began = std::time::Instant::now();
    let dirtied = std::mem::take(&mut *DIRTIED.lock().unwrap_or_else(|e| e.into_inner()));
    let owned = crate::c4read::owned_tiles();
    // Pages this submission reads, and those under pending shader writes.
    let mut read: Vec<(usize, usize)> = reads
        .iter()
        .map(|&(a, b, ..)| (a / PAGE, b.div_ceil(PAGE)))
        .collect();
    let mut pending: Vec<(usize, usize)> = reads
        .iter()
        .filter(|r| r.2)
        .map(|&(a, b, ..)| (a / PAGE, b.div_ceil(PAGE)))
        .collect();
    // R1 copies' read ranges: as today asks them, and merged.
    let mut r1_read: Vec<(usize, usize)> = reads
        .iter()
        .filter(|r| r.3)
        .map(|&(a, b, ..)| (a / PAGE, b.div_ceil(PAGE)))
        .collect();
    let mut n_r1 = [0u64; N];
    for &(a, b) in &r1_read {
        for page in a..b {
            if crate::watch::block_open(page).is_none() {
                n_r1[R1_WW_ASKED_TODAY] += 1;
            }
        }
    }
    let merge = |v: &mut Vec<(usize, usize)>| {
        v.sort_unstable();
        let mut out: Vec<(usize, usize)> = Vec::with_capacity(v.len());
        for &(a, b) in v.iter() {
            match out.last_mut() {
                Some(last) if a <= last.1 => last.1 = last.1.max(b),
                _ => out.push((a, b)),
            }
        }
        *v = out;
    };
    merge(&mut read);
    merge(&mut pending);
    merge(&mut r1_read);
    let mut r1_ww_runs: Vec<(usize, usize)> = Vec::new();
    for &(a, b) in &r1_read {
        for page in a..b {
            if crate::watch::block_open(page).is_some() {
                n_r1[R1_READ_GUARDED] += 1;
            } else {
                n_r1[R1_READ_WW] += 1;
                match r1_ww_runs.last_mut() {
                    Some(r) if r.1 == page => r.1 = page + 1,
                    _ => r1_ww_runs.push((page, page + 1)),
                }
            }
        }
    }
    let inside = |v: &[(usize, usize)], page: usize| {
        let i = v.partition_point(|&(_, b)| b <= page);
        i < v.len() && v[i].0 <= page
    };
    let ask_ww = C[SUBMISSIONS].fetch_add(1, Relaxed) % WW_EVERY == 0;
    let mut n = [0u64; N];
    let mut ww_runs: Vec<(usize, usize)> = Vec::new();
    for &(first, count) in &owned {
        let (first, count) = (first as usize, count as usize);
        n[OWNED] += count as u64;
        for page in first..first + count {
            let unread = !inside(&read, page);
            let under = inside(&pending, page);
            if !unread {
                n[READ_OWNED] += 1;
            }
            match crate::watch::block_open(page) {
                Some(open) => {
                    if dirtied.contains(&page) {
                        n[LOW] += 1;
                        n[LOW_PENDING] += u64::from(under);
                        n[LOW_UNREAD] += u64::from(unread);
                    }
                    if open {
                        n[HIGH] += 1;
                        n[HIGH_PENDING] += u64::from(under);
                        n[HIGH_UNREAD] += u64::from(unread);
                    }
                }
                None => {
                    n[WW_OWNED] += 1;
                    if ask_ww {
                        match ww_runs.last_mut() {
                            Some(r) if r.1 == page => r.1 = page + 1,
                            _ => ww_runs.push((page, page + 1)),
                        }
                    }
                }
            }
        }
    }
    // What a drain would re-guard: table copies' blocks that faulted since
    // the last submission, in runs.
    {
        let owned_block = |b: usize| {
            owned
                .iter()
                .any(|&(f, c)| (f as usize..f as usize + c as usize).contains(&b))
        };
        let mut last: Option<usize> = None;
        for &b in &dirtied {
            if !owned_block(b) {
                continue;
            }
            n_r1[R1_REGUARD_BLOCKS] += 1;
            if last != Some(b.wrapping_sub(1)) {
                n_r1[R1_REGUARD_RUNS] += 1;
            }
            last = Some(b);
        }
    }
    if ask_ww {
        n_r1[R1_WW_ASKED] = 1;
        for &(a, b) in &r1_ww_runs {
            if let Some(parts) = ww_written(a, b) {
                let mut pages: Vec<usize> = parts.iter().map(|p| p / PAGE).collect();
                n_r1[R1_WW_WRITTEN_PARTS] += pages.len() as u64;
                pages.dedup();
                n_r1[R1_WW_WRITTEN] += pages.len() as u64;
            }
        }
    }
    for i in R1_READ_GUARDED..N {
        n[i] += n_r1[i];
    }
    if ask_ww {
        n[WW_ASKED] = 1;
        for &(a, b) in &ww_runs {
            match ww_written(a, b) {
                Some(parts) => {
                    // Parts by page: pages with a part written.
                    let mut i = 0;
                    while i < parts.len() {
                        let page = parts[i] / PAGE;
                        let mut j = i;
                        while j < parts.len() && parts[j] / PAGE == page {
                            j += 1;
                        }
                        n[WW_PAGES] += 1;
                        n[WW_PARTS] += (j - i) as u64;
                        n[WW_PENDING] += u64::from(inside(&pending, page));
                        n[WW_UNREAD] += u64::from(!inside(&read, page));
                        i = j;
                    }
                }
                None => n[WW_REFUSED] += 1,
            }
        }
    }
    n[NS] = began.elapsed().as_nanos() as u64;
    for (i, v) in n.iter().enumerate() {
        if i != SUBMISSIONS {
            C[i].fetch_add(*v, Relaxed);
        }
    }
}

/// The 4 KiB parts written in pages `[a, b)` since the write watch was last
/// reset there, in order; `None` if the kernel refused (not one
/// reservation of write-watched memory).
fn ww_written(a: usize, b: usize) -> Option<Vec<usize>> {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    let mut found = vec![0usize; (b - a) * PAGE / KERNEL_PAGE];
    let mut count = found.len();
    let mut granularity = 0;
    // SAFETY: the answer buffer holds `count` entries; no reset.
    let failed = unsafe {
        GetWriteWatch(
            0,
            (a * PAGE) as *const _,
            (b - a) * PAGE,
            found.as_mut_ptr().cast(),
            &mut count,
            &mut granularity,
        )
    } != 0;
    if failed {
        return None;
    }
    found.truncate(count);
    found.sort_unstable();
    Some(found)
}

/// The frame line.
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let c: Vec<u64> = (0..N).map(|i| C[i].swap(0, Relaxed)).collect();
    let subs = c[SUBMISSIONS] as f64;
    if subs == 0.0 {
        return;
    }
    // Per submission, then per frame; write-watched counts scaled from the
    // submissions that asked.
    let per = |i: usize| c[i] as f64 / subs;
    let mb = |pages: f64| pages * PAGE as f64 / (1 << 20) as f64;
    let asked = c[WW_ASKED].max(1) as f64;
    let ww = |i: usize| c[i] as f64 / asked;
    let ww_mb_parts = c[WW_PARTS] as f64 / asked * KERNEL_PAGE as f64 / (1 << 20) as f64;
    let spf = subs / frames;
    let cost: Vec<u64> = crate::shadow::R1_COST
        .iter()
        .map(|c| c.swap(0, Relaxed))
        .collect();
    let r1_ww = |i: usize| c[i] as f64 / c[R1_WW_ASKED].max(1) as f64;
    tracing::info!(
        "R1 slice 2 sizing per submission ({:.1} a frame): R1 copies' read pages, merged: {:.0} guarded, {:.0} write-watched ({:.1} MB to walk once, option i), \
         as today asks them {:.0} write-watched ({:.1} MB); a drain re-guards {:.0} faulted blocks of table copies in {:.0} runs; \
         write-watched R1 read pages written {:.0} ({:.0} 4 KiB parts; faults a submission under option ii); \
         today, per frame, for copies in R1: update {:.2} ms in {:.0} calls, per-draw refresh noting {:.2} ms in {:.0} calls (diagnostics)",
        spf,
        per(R1_READ_GUARDED),
        per(R1_READ_WW),
        mb(per(R1_READ_WW)),
        per(R1_WW_ASKED_TODAY),
        mb(per(R1_WW_ASKED_TODAY)),
        per(R1_REGUARD_BLOCKS),
        per(R1_REGUARD_RUNS),
        r1_ww(R1_WW_WRITTEN),
        r1_ww(R1_WW_WRITTEN_PARTS),
        cost[0] as f64 / 1e6 / frames,
        cost[1] as f64 / frames,
        cost[2] as f64 / 1e6 / frames,
        cost[3] as f64 / frames,
    );
    tracing::info!(
        "R1 probe (P1) per submission ({:.1} a frame): table pages {:.0} ({:.0} MB), read by the submission {:.0}; \
         guarded, written since the last submission: at least {:.0} pages ({:.1} MB; {:.0} under pending shader writes, {:.0} not read), \
         at most {:.0} ({:.1} MB; {:.0} pending, {:.0} not read); \
         write-watched {:.0} pages: written {:.0} pages ({:.1} MB) in {:.0} 4 KiB parts ({:.2} MB; {:.0} pending, {:.0} not read; {:.1} askings refused); \
         {:.2} ms a submission on the submitting thread (diagnostics)",
        spf,
        per(OWNED),
        mb(per(OWNED)),
        per(READ_OWNED),
        per(LOW),
        mb(per(LOW)),
        per(LOW_PENDING),
        per(LOW_UNREAD),
        per(HIGH),
        mb(per(HIGH)),
        per(HIGH_PENDING),
        per(HIGH_UNREAD),
        per(WW_OWNED),
        ww(WW_PAGES),
        mb(ww(WW_PAGES)),
        ww(WW_PARTS),
        ww_mb_parts,
        ww(WW_PENDING),
        ww(WW_UNREAD),
        ww(WW_REFUSED),
        c[NS] as f64 / 1e6 / subs
    );
}
