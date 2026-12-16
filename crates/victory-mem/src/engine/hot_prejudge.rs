//! W40-3 (`VICTORY_VK_HOT_PREJUDGE`, on; `=0` off): the carry's hot units
//! judged at the submission's start, so only the ones that changed enter
//! the write log.
//!
//! **Why.** Run 2339 (23:20:54): `release_before` spent 13.4 ms a frame
//! (2,538 ms/10 s), `drain + prep + judge + wpb` 1,005 ms of it, mostly on
//! `carry.hot`: up to 2,048 open hot units (8 MiB) recorded into the log at
//! every release (`Engine::begin_submission_ex`), drained, planned, backed,
//! hashed and judged, 83% of them unchanged.
//!
//! **What.** Before the drain, each hot run of whole open hot units (not
//! probing, resting, final or final-pending: those keep the old path) is
//! hashed from its page's bytes and compared with its units' last push
//! (`GuardTable::prejudge_hot`). An unchanged run is kept out of the log:
//! its units count as same-value drops, as the release's judge counts an
//! unchanged run, and nothing else changes in the guard table. A changed
//! run is recorded as before and judged at the release (its hashes are not
//! recorded here, so that judge sees it changed).
//!
//! **What stays the same.**
//! - The arm sees a kept run as pushed (`GuardTable::after_push_kept`), so
//!   the hot aging, finals and the carried hot list come out as before.
//! - A kept run with a unit the arm re-armed (the hot re-check), or no
//!   longer hot, comes back into the pushes ([`Engine::take_unkept`], right
//!   after the arm): its bytes are read after the protect, as any push's,
//!   so no store between this read and the protect is lost. Its drops are
//!   uncounted (the release judges it).
//! - The textures the drain would have marked from a kept run's bytes, and
//!   its arena's written bytes, are marked and counted here.
//! - A kept run on a page given back or bypassed leaves the plan as a push
//!   would (its drops uncounted).
//!
//! Bytes the title stores into a kept unit after this read are pushed at
//! the next submission: the unit stays open and hot, so it is in the next
//! carry. The title's own order already allows that (it stores into open
//! hot units without a fault at any time; only stores before its submission
//! are for this one, and they came before this read).
//!
//! **W42-1** (run `2346-m1-intro-1440p-dlaa-w41-quiet`: the pre-judge alone
//! was 1,738 ms/10 s on `vk-pipe-submit`, up to 1.83 M units, 7.5 GB):
//! - `VICTORY_VK_HOT_PREJUDGE_PAR` (on; `=0` off): with a runner lent by the
//!   backend ([`ParRun`]) and at least [`PAR_MIN`] runs, the runs are hashed
//!   on the release's pool, split by bytes. Each run's page index is found
//!   once, before the bytes are lent. The verdicts are the serial ones: a
//!   run's hash depends only on its own bytes.
//! - `VICTORY_VK_HOT_PREJUDGE_LEAN` (on; `=0` the old effects): the kept
//!   runs' effects, the same answer for less work. That is the drain's own
//!   Wave 23B/28B cuts: flat alias lists, one arena look-up per home, and
//!   alias ranges listed for the texture look-up only where a watched
//!   texture touches their 64 KiB region (`TextureIndex::any_at`).
//!
//! **Why the kept runs' textures are still marked** (the W42-1 audit). A
//! kept run's bytes match its last push's hash, but the textures over them
//! need not hold those bytes. The release hook (`vk_tex`) reads a texture's
//! source bytes after the release's judge read them. An open hot unit has
//! no guard, so a store between the two reads is not logged. If the title
//! then puts the old bytes back (a clear-and-refill, a revert), the next
//! pre-judge finds the run unchanged while the texture holds the store's
//! bytes. The old path pushes every hot unit at every release, so the drain
//! marks the texture again and the upload's content hash heals it within a
//! frame. Skipping the mark would leave it stale until the bytes changed
//! again. Armed units have no such gap: the protect comes before both reads,
//! so a store after it is logged for the next release. The arena's written
//! bytes (`note_written`) are statistics only (no reader outside tests);
//! the lean effects keep them anyway, at one look-up per home.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

use super::{Engine, SubmissionPlan, locked};
use crate::guard::{GuardTable, PrehashedRun, Prejudged};
use crate::log::{TEXTURE_GAP, union_ranges};
use crate::{PAGE, PhysPage, PhysRange, Range, TextureId};

/// 0: the environment decides; 1: off; 2: on (the backend's in-run A/B).
static SET: AtomicU8 = AtomicU8::new(0);

fn env_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_HOT_PREJUDGE").map_or(true, |v| v.trim() != "0"))
}

/// Whether the pre-judge is on now (`VICTORY_VK_HOT_PREJUDGE`, default on).
#[inline]
pub fn hot_prejudge_on() -> bool {
    match SET.load(Relaxed) {
        1 => false,
        2 => true,
        _ => env_on(),
    }
}

/// Sets [`hot_prejudge_on`] (the backend's in-run A/B).
pub fn set_hot_prejudge(on: bool) {
    SET.store(if on { 2 } else { 1 }, Relaxed);
}

/// W42-1: a fork-join runner the backend lends the engine for one call.
/// `par(items, f)` calls `f(share, shares)` once for every `share` in
/// `0..shares` (`shares >= 1`, on any threads, the caller's included) and
/// returns only after every call has returned. `items` is a hint for how
/// many shares are worth cutting.
pub type ParRun<'a> = &'a (dyn Fn(usize, &(dyn Fn(usize, usize) + Sync)) + Sync);

/// The fewest hot runs hashed on a lent runner (fewer: on the caller).
pub const PAR_MIN: usize = 32;

/// 0: the environment decides; 1: off; 2: on (the backend's in-run A/B).
static SET_PAR: AtomicU8 = AtomicU8::new(0);
static SET_LEAN: AtomicU8 = AtomicU8::new(0);

fn switch(set: &AtomicU8, env: &std::sync::OnceLock<bool>, name: &str) -> bool {
    match set.load(Relaxed) {
        1 => false,
        2 => true,
        _ => *env.get_or_init(|| std::env::var(name).map_or(true, |v| v.trim() != "0")),
    }
}

/// Whether the hot runs are hashed on a lent runner
/// (`VICTORY_VK_HOT_PREJUDGE_PAR`, default on).
#[inline]
pub fn hot_prejudge_par_on() -> bool {
    static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    switch(&SET_PAR, &ENV, "VICTORY_VK_HOT_PREJUDGE_PAR")
}

/// Sets [`hot_prejudge_par_on`] (the backend's in-run A/B).
pub fn set_hot_prejudge_par(on: bool) {
    SET_PAR.store(if on { 2 } else { 1 }, Relaxed);
}

/// Whether the kept runs' effects take the lean path
/// (`VICTORY_VK_HOT_PREJUDGE_LEAN`, default on).
#[inline]
pub fn hot_prejudge_lean_on() -> bool {
    static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    switch(&SET_LEAN, &ENV, "VICTORY_VK_HOT_PREJUDGE_LEAN")
}

/// Sets [`hot_prejudge_lean_on`] (the backend's in-run A/B).
pub fn set_hot_prejudge_lean(on: bool) {
    SET_LEAN.store(if on { 2 } else { 1 }, Relaxed);
}

static SET_MEMO: AtomicU8 = AtomicU8::new(0);

/// H20 (`VICTORY_VK_HOT_FX_MEMO`, default on; `=0` off): the lean kept
/// effects read the kept pages' aliases from the engine's
/// [`crate::page::AliasMemo`] (one short hold of the page table's lock, a
/// look-up only for pages new to it or whose aliases changed) instead of
/// probing the page table's alias map for every kept page under its lock
/// (`PageTable::filter_aliases`; run 2418: `fx_ms` 292 ms/10 s for ~700
/// pages a release, nearly all with no watched texture). The same alias
/// lists, so the same texture look-up and answer.
#[inline]
pub fn hot_fx_memo_on() -> bool {
    static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    switch(&SET_MEMO, &ENV, "VICTORY_VK_HOT_FX_MEMO")
}

/// Sets [`hot_fx_memo_on`] (the backend's in-run A/B).
pub fn set_hot_fx_memo(on: bool) {
    SET_MEMO.store(if on { 2 } else { 1 }, Relaxed);
}

/// H20: since the last report, the alias memo's `[from the memo, looked
/// up, started again]`, the pre-judge verdicts' ns
/// (`GuardTable::prejudge_hot_into` with its lock wait), and the hash
/// time's parts in ns: `[setup (page index, slots, `PageBytes::with` until
/// it lends the bytes), hashing, give-back (after the last share)]`.
static M: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Since the last report: runs kept, their units, runs found changed,
/// runs not of the kind (the old path), kept runs pushed after all, the ns
/// of the pre-judge, of its hash and of the kept runs' effects, the calls
/// hashed on a lent runner, and the alias ranges the lean effects left out
/// of the texture look-up.
static C: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
const KEPT: usize = 0;
const KEPT_UNITS: usize = 1;
const CHANGED: usize = 2;
const OTHER: usize = 3;
const UNKEPT: usize = 4;
const NS: usize = 5;
const HASH_NS: usize = 6;
const FX_NS: usize = 7;
const PAR_CALLS: usize = 8;
const TEX_SKIPPED: usize = 9;

/// The counters since the last call, for `vk w28b rel (10 s)`.
pub fn take_hot_prejudge_report() -> String {
    let c: [u64; 10] = std::array::from_fn(|i| C[i].swap(0, Relaxed));
    // H18b-C: units the streak re-arm sent to their re-check, and aging
    // passes that hit its cap (`crate::guard::hot_rearm_on`).
    let [rearmed, capped] = crate::guard::take_hot_rearm_counts();
    // H20: the verdicts' time, its lock wait and hold, and the alias memo.
    let m: [u64; 7] = std::array::from_fn(|i| M[i].swap(0, Relaxed));
    let [_, judge_wait, judge_held] = crate::guard::take_hot_judge_counts();
    format!(
        "hot_prejudge[on={} kept={} kept_units={} changed={} other={} unkept={} ms={:.1} \
         par={} lean={} hash_ms={:.1} fx_ms={:.1} par_calls={} tex_skipped={} \
         rearm={} rearm_streak={} rearmed={} rearm_capped={} \
         judge_ms={:.1} judge_wait_ms={:.1} judge_held_ms={:.1} pf={} \
         memo={} memo_hit={} memo_look={} memo_reset={} \
         hash_setup_ms={:.1} hash_run_ms={:.1} hash_give_ms={:.1}]",
        u8::from(hot_prejudge_on()),
        c[KEPT],
        c[KEPT_UNITS],
        c[CHANGED],
        c[OTHER],
        c[UNKEPT],
        c[NS] as f64 / 1e6,
        u8::from(hot_prejudge_par_on()),
        u8::from(hot_prejudge_lean_on()),
        c[HASH_NS] as f64 / 1e6,
        c[FX_NS] as f64 / 1e6,
        c[PAR_CALLS],
        c[TEX_SKIPPED],
        u8::from(crate::guard::hot_rearm_on()),
        crate::guard::hot_rearm_streak(),
        rearmed,
        capped,
        m[3] as f64 / 1e6,
        judge_wait as f64 / 1e6,
        judge_held as f64 / 1e6,
        u8::from(crate::guard::hot_pf_on()),
        u8::from(hot_fx_memo_on()),
        m[0],
        m[1],
        m[2],
        m[4] as f64 / 1e6,
        m[5] as f64 / 1e6,
        m[6] as f64 / 1e6,
    )
}

/// Wave H8b + H10a: reusable thread-local scratch buffers for
/// [`Engine::prejudge_hot`] and [`Engine::kept_effects_lean`] so the 1,500+
/// releases per 10 s do zero `mi_malloc_aligned`/`mi_free` calls.
#[derive(Default)]
struct PrejudgeScratch {
    pages: Vec<PhysPage>,
    idx: Vec<usize>,
    base: Vec<usize>,
    ends: Vec<u64>,
    pre: Vec<Option<PrehashedRun>>,
    verdicts: Vec<Prejudged>,
    fx_runs: Vec<PhysRange>,
    fx_groups: Vec<(usize, usize)>,
    fx_pages: Vec<PhysPage>,
    fx_hits: Vec<(usize, u64)>,
    fx_spans: Vec<Range>,
    fx_tex: Vec<Range>,
}

thread_local! {
    static PREJUDGE_SCRATCH: std::cell::RefCell<PrejudgeScratch> =
        std::cell::RefCell::new(PrejudgeScratch::default());
}

/// Fills `pages` (ascending, once each) and `idx` (each run's index in `pages`).
/// The carry's runs come in page order (one pass); any other order is sorted
/// once and searched once per run, outside the hash.
fn fill_page_index(runs: &[PhysRange], pages: &mut Vec<PhysPage>, idx: &mut Vec<usize>) {
    pages.clear();
    idx.clear();
    idx.reserve(runs.len());
    if runs.windows(2).all(|w| w[0].page <= w[1].page) {
        for r in runs {
            if pages.last() != Some(&r.page) {
                pages.push(r.page);
            }
            idx.push(pages.len() - 1);
        }
        return;
    }
    pages.extend(runs.iter().map(|r| r.page));
    pages.sort_unstable();
    pages.dedup();
    for r in runs {
        idx.push(pages.binary_search(&r.page).expect("a listed page"));
    }
}

/// Wave H8b: prefetch up to `lines` cache lines at the start of run `k` (never
/// past the run's end or page boundary) to hide cross-4K DTLB + DRAM miss
/// latency in `hash_unit_vaes` (which otherwise stalls at IPC 0.10).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn prefetch_run_head(
    runs: &[PhysRange],
    idx: &[usize],
    base: &[usize],
    k: usize,
    lines: usize,
) {
    use std::arch::x86_64::{_MM_HINT_T1, _mm_prefetch};
    let r = runs[k];
    let p = base[idx[k]];
    if p == 0 || r.len == 0 || u64::from(r.offset) + u64::from(r.len) > PAGE {
        return;
    }
    let ptr = (p as *const i8).wrapping_add(r.offset as usize);
    let max_off = (r.len as usize).min(lines * 64);
    let mut off = 0usize;
    while off < max_off {
        // SAFETY: `prefetcht1` is an L2 cache hint that never faults and avoids
        // evicting active lines of the current run from the 32 KiB L1D cache.
        unsafe { _mm_prefetch::<_MM_HINT_T1>(ptr.wrapping_add(off)) };
        off += 64;
    }
}

/// Hashes `runs[lo..lo + out.len()]` into `out`: `None` for a run on a gone
/// page (`base[idx[i]] == 0`) or outside its page.
///
/// H20 audit (`h20_bench_hash_runs`): one thread hashes the city-drive
/// carry's ~9.6 MiB at ~19 GB/s from DRAM and ~80 GB/s from L3 on the
/// 5600X, so the pre-judge's ~15 GB/s on up to 7 threads in game is not the
/// hash loop's speed. A whole unit prefetched ahead across runs was 7%
/// slower there (12% on t3's Zen 1) and was dropped.
///
/// # Safety
/// Every nonzero `base[k]` is the first of `PAGE` readable bytes of page
/// `k` for the whole call.
unsafe fn hash_runs(
    runs: &[PhysRange],
    idx: &[usize],
    base: &[usize],
    lo: usize,
    out: &mut [Option<PrehashedRun>],
) {
    let hi = lo + out.len();
    #[cfg(target_arch = "x86_64")]
    {
        if lo < hi {
            // SAFETY: `lo < hi <= runs.len()`.
            unsafe { prefetch_run_head(runs, idx, base, lo, 4) };
        }
        if lo + 1 < hi {
            // SAFETY: `lo + 1 < hi <= runs.len()`.
            unsafe { prefetch_run_head(runs, idx, base, lo + 1, 2) };
        }
    }
    for (j, slot) in out.iter_mut().enumerate() {
        let cur = lo + j;
        #[cfg(target_arch = "x86_64")]
        {
            if cur + 1 < hi {
                // SAFETY: `cur + 1 < hi <= runs.len()`.
                unsafe { prefetch_run_head(runs, idx, base, cur + 1, 4) };
            }
            if cur + 2 < hi {
                // SAFETY: `cur + 2 < hi <= runs.len()`.
                unsafe { prefetch_run_head(runs, idx, base, cur + 2, 2) };
            }
        }
        let r = runs[cur];
        let p = base[idx[cur]];
        *slot = if p == 0 || r.len == 0 || u64::from(r.offset) + u64::from(r.len) > PAGE {
            None
        } else {
            // SAFETY: the caller's contract, and `offset + len <= PAGE`.
            let b = unsafe {
                std::slice::from_raw_parts((p as *const u8).add(r.offset as usize), r.len as usize)
            };
            Some(GuardTable::hash_run(r, b))
        };
    }
}

fn units(runs: &[PhysRange]) -> u64 {
    runs.iter()
        .map(|r| u64::from(crate::guard::unit_mask(r.offset, r.len).count_ones()))
        .sum()
}

impl Engine {
    /// The pre-judge of `hot` (the carry's runs): the runs to record as
    /// before, the kept ones, and the textures the drain would have marked
    /// from the kept ones' bytes.
    ///
    /// `par` (W42-1): a runner to hash the runs on, used with
    /// [`hot_prejudge_par_on`] and at least [`PAR_MIN`] runs.
    #[allow(clippy::type_complexity)]
    pub(super) fn prejudge_hot(
        &self,
        hot: Vec<PhysRange>,
        par: Option<ParRun<'_>>,
    ) -> (Vec<PhysRange>, Vec<PhysRange>, Vec<(TextureId, Range)>) {
        let Some(bytes) = self.page_bytes.get() else {
            return (hot, Vec::new(), Vec::new());
        };
        let t = std::time::Instant::now();
        let n = hot.len();
        let par = par.filter(|_| n >= PAR_MIN && hot_prejudge_par_on());
        let mut ran_par = false;
        let (push, kept, changed, other) = PREJUDGE_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            let PrejudgeScratch {
                pages,
                idx,
                base,
                ends,
                pre,
                verdicts,
                ..
            } = &mut *sc;
            fill_page_index(&hot, pages, idx);
            pre.clear();
            pre.resize(n, None);
            // H20: when the bytes were lent and when the hash ended (the
            // hash time's setup, hashing and give-back parts).
            let (mut t_in, mut t_out) = (t, t);
            // No engine lock is held here, and `f` calls nothing of the engine
            // (nor does the runner's work: it only reads the lent bytes).
            bytes.with(pages, &mut |ptrs| {
                t_in = std::time::Instant::now();
                // As addresses, so the runner's threads can read them; every
                // share returns before the runner does, inside this call.
                base.clear();
                base.extend(ptrs.iter().map(|p| p.map_or(0, |nn| nn.as_ptr() as usize)));
                match par {
                    Some(run) => {
                        ran_par = true;
                        // Shares cut by bytes (a run is 4 to 64 KiB).
                        ends.clear();
                        let mut acc = 0u64;
                        ends.extend(hot.iter().map(|r| {
                            acc += u64::from(r.len);
                            acc
                        }));
                        let total = acc;
                        let out = pre.as_mut_ptr() as usize;
                        let (hot, idx, base, ends) = (&hot[..], &idx[..], &base[..], &ends[..]);
                        run(n, &|share, shares| {
                            // Every slot of `0..n` is in exactly one share: the
                            // first starts at 0, the last ends at `n`, and the
                            // cuts only go up.
                            let cut = |s: usize| -> usize {
                                if s == 0 {
                                    0
                                } else if s >= shares {
                                    n
                                } else {
                                    let want = total * s as u64 / shares as u64;
                                    ends.partition_point(|&e| e <= want)
                                }
                            };
                            let (lo, hi) = (cut(share), cut(share + 1));
                            if lo >= hi {
                                return;
                            }
                            // SAFETY: `pre` outlives the runner's call (it waits
                            // for every share), and the shares' slices are
                            // disjoint (above).
                            let slots = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (out as *mut Option<PrehashedRun>).add(lo),
                                    hi - lo,
                                )
                            };
                            // SAFETY: `PageBytes::with` lends `PAGE` bytes at
                            // every nonzero `base[k]` for this call, and the
                            // runner returns inside it.
                            unsafe { hash_runs(hot, idx, base, lo, slots) };
                        });
                    }
                    // SAFETY: as above, on this thread.
                    None => unsafe { hash_runs(&hot, idx, base, 0, pre) },
                }
                t_out = std::time::Instant::now();
            });
            let t_end = std::time::Instant::now();
            let hash_ns = (t_end - t).as_nanos() as u64;
            C[HASH_NS].fetch_add(hash_ns, Relaxed);
            if t_in > t {
                M[4].fetch_add((t_in - t).as_nanos() as u64, Relaxed);
                M[5].fetch_add((t_out - t_in).as_nanos() as u64, Relaxed);
                M[6].fetch_add((t_end - t_out).as_nanos() as u64, Relaxed);
            }
            let t_judge = std::time::Instant::now();
            self.guards.prejudge_hot_into(pre, verdicts);
            M[3].fetch_add(t_judge.elapsed().as_nanos() as u64, Relaxed);
            // ~97% of hot runs stay kept; pre-size `kept` rather than `push`.
            let (mut push, mut kept) = (Vec::new(), Vec::with_capacity(hot.len()));
            let (mut changed, mut other) = (0u64, 0u64);
            for (r, &v) in hot.into_iter().zip(verdicts.iter()) {
                match v {
                    Prejudged::Kept => kept.push(r),
                    Prejudged::Changed => {
                        changed += 1;
                        push.push(r);
                    }
                    Prejudged::Other => {
                        other += 1;
                        push.push(r);
                    }
                }
            }
            (push, kept, changed, other)
        });
        let t_fx = std::time::Instant::now();
        let textures = if hot_prejudge_lean_on() {
            self.kept_effects_lean(&kept)
        } else {
            self.kept_effects(&kept)
        };
        C[FX_NS].fetch_add(t_fx.elapsed().as_nanos() as u64, Relaxed);
        C[PAR_CALLS].fetch_add(u64::from(ran_par), Relaxed);
        C[KEPT].fetch_add(kept.len() as u64, Relaxed);
        C[KEPT_UNITS].fetch_add(units(&kept), Relaxed);
        C[CHANGED].fetch_add(changed, Relaxed);
        C[OTHER].fetch_add(other, Relaxed);
        C[NS].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        (push, kept, textures)
    }

    /// The kept runs by page: sorted (by page and offset) and the `(lo,
    /// hi)` of each page's group in them.
    #[cfg(test)]
    fn kept_groups(kept: &[PhysRange]) -> (Vec<PhysRange>, Vec<(usize, usize)>, Vec<PhysPage>) {
        let mut runs = kept.to_vec();
        if !runs
            .windows(2)
            .all(|w| (w[0].page, w[0].offset) <= (w[1].page, w[1].offset))
        {
            runs.sort_unstable_by_key(|r| (r.page, r.offset));
        }
        let (mut groups, mut pages) = (Vec::new(), Vec::new());
        let mut i = 0;
        while i < runs.len() {
            let page = runs[i].page;
            let mut j = i + 1;
            while j < runs.len() && runs[j].page == page {
                j += 1;
            }
            groups.push((i, j));
            pages.push(page);
            i = j;
        }
        (runs, groups, pages)
    }

    /// The found textures, sorted and united per texture as the drain does.
    fn united_textures(mut found: Vec<(TextureId, Range)>) -> Vec<(TextureId, Range)> {
        found.sort_unstable_by_key(|(id, r)| (*id, r.start, r.end));
        let mut out: Vec<(TextureId, Range)> = Vec::new();
        for (id, r) in found {
            match out.last_mut() {
                Some((last_id, last)) if *last_id == id && r.start < last.end + TEXTURE_GAP => {
                    last.end = last.end.max(r.end);
                }
                _ => out.push((id, r)),
            }
        }
        out
    }

    /// W42-1 ([`hot_prejudge_lean_on`]): [`kept_effects`](Self::kept_effects)'
    /// answer and arena counts, exactly, as the drain's fast path finds them
    /// (`WriteLog::drain_fast` with Wave 28B): the pages' backing and
    /// aliases into flat vectors in one hold of the page table's lock, the
    /// arena looked up once per home (neighbouring pages share one), and a
    /// page's written spans listed for the texture look-up only at the
    /// aliases whose 64 KiB region a watched texture touches. A span lies in
    /// its alias' page, one region, so a span left out could only have
    /// found textures in a region that has none: the look-up's answer is
    /// the same (as the drain's, `w28b` module doc).
    /// Wave H10a: production fast path for [`kept_effects_lean`](Self::kept_effects_lean).
    /// Reuses thread-local scratch buffers, borrows `kept` in place when already
    /// sorted, and scans aliases via [`crate::page::PageTable::filter_aliases`]
    /// so `inner.backed` is never probed and the 99.99%+ of aliases without a
    /// watched texture allocate or copy nothing.
    ///
    /// H20 (`memo`, [`hot_fx_memo_on`]): the aliases come from the engine's
    /// alias memo instead of `filter_aliases`; the same lists, the same
    /// `any_at` test of each, in the same order.
    fn kept_effects_lean_prod(&self, kept: &[PhysRange], memo: bool) -> Vec<(TextureId, Range)> {
        PREJUDGE_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            let PrejudgeScratch {
                fx_runs,
                fx_groups,
                fx_pages,
                fx_hits,
                fx_spans,
                fx_tex,
                ..
            } = &mut *sc;
            let runs: &[PhysRange] = if kept
                .windows(2)
                .all(|w| (w[0].page, w[0].offset) <= (w[1].page, w[1].offset))
            {
                kept
            } else {
                fx_runs.clear();
                fx_runs.extend_from_slice(kept);
                fx_runs.sort_unstable_by_key(|r| (r.page, r.offset));
                fx_runs.as_slice()
            };
            fx_groups.clear();
            fx_pages.clear();
            let mut i = 0;
            while i < runs.len() {
                let page = runs[i].page;
                let mut j = i + 1;
                while j < runs.len() && runs[j].page == page {
                    j += 1;
                }
                fx_groups.push((i, j));
                fx_pages.push(page);
                i = j;
            }
            let skipped = if memo {
                let mut m = locked(&self.hot_fx_memo);
                self.pages.refresh_alias_memo(&mut m, fx_pages);
                fx_hits.clear();
                let mut skipped = 0u64;
                for k in 0..fx_pages.len() {
                    for &va in m.aliases(k) {
                        if self.textures.any_at(va) {
                            fx_hits.push((k, va));
                        } else {
                            skipped += 1;
                        }
                    }
                }
                let s = m.take_stats();
                drop(m);
                for (i, n) in s.into_iter().enumerate() {
                    if n != 0 {
                        M[i].fetch_add(n, Relaxed);
                    }
                }
                skipped
            } else {
                self.pages
                    .filter_aliases(fx_pages, |va| self.textures.any_at(va), fx_hits)
            };
            C[TEX_SKIPPED].fetch_add(skipped, Relaxed);
            if fx_hits.is_empty() {
                return Vec::new();
            }
            fx_tex.clear();
            let mut h = 0;
            while h < fx_hits.len() {
                let k = fx_hits[h].0;
                let (lo, hi) = fx_groups[k];
                fx_spans.clear();
                fx_spans.extend(runs[lo..hi].iter().map(|r| Range {
                    start: u64::from(r.offset),
                    end: u64::from(r.offset) + u64::from(r.len),
                }));
                if fx_spans.len() > 1 {
                    union_ranges(fx_spans);
                }
                while h < fx_hits.len() && fx_hits[h].0 == k {
                    let va = fx_hits[h].1;
                    fx_tex.extend(fx_spans.iter().map(|s| Range {
                        start: va + s.start,
                        end: va + s.end,
                    }));
                    h += 1;
                }
            }
            if fx_tex.is_empty() {
                return Vec::new();
            }
            union_ranges(fx_tex);
            Self::united_textures(self.textures.over_many_sorted(fx_tex))
        })
    }

    fn kept_effects_lean(&self, kept: &[PhysRange]) -> Vec<(TextureId, Range)> {
        if kept.is_empty() {
            return Vec::new();
        }
        let want_tex = !self.textures.is_empty();
        // `note_written` is statistics-only (no reader outside tests): skip
        // the page-table and range locks completely in production when no
        // textures are watched, and skip the range lock even when they are.
        if !want_tex && !cfg!(test) {
            return Vec::new();
        }
        #[cfg(not(test))]
        {
            return self.kept_effects_lean_prod(kept, hot_fx_memo_on());
        }
        #[cfg(test)]
        {
            let (runs, groups, group_pages) = Self::kept_groups(kept);
            let need: Vec<bool> = vec![true; groups.len()];
            let (mut backed, mut aliases, mut ends) = (Vec::new(), Vec::new(), Vec::new());
            self.pages.backed_and_aliases_flat(
                &group_pages,
                &need,
                &mut backed,
                &mut aliases,
                &mut ends,
            );
            let mut tex: Vec<Range> = Vec::new();
            let mut spans: Vec<Range> = Vec::new();
            let mut skipped = 0u64;
            let mut written: Vec<(crate::ArenaId, u64)> = Vec::new();
            self.with_ranges(|t| {
                let mut home: Option<(Range, crate::ArenaId)> = None;
                let mut arena_of = |va: u64| -> Option<crate::ArenaId> {
                    if let Some((r, a)) = home
                        && r.contains(va)
                    {
                        return Some(a);
                    }
                    let (r, h) = t.lookup(va)?;
                    home = Some((r, h.arena));
                    Some(h.arena)
                };
                let mut start = 0usize;
                for (k, &(lo, hi)) in groups.iter().enumerate() {
                    let group = &runs[lo..hi];
                    let end = ends[k] as usize;
                    let list = &aliases[start..end];
                    start = end;
                    if backed[k] {
                        let n: u64 = group.iter().map(|r| u64::from(r.len)).sum();
                        if let Some(a) = list.iter().find_map(|&va| arena_of(va)) {
                            match written.iter_mut().find(|(id, _)| *id == a) {
                                Some((_, b)) => *b += n,
                                None => written.push((a, n)),
                            }
                        }
                    }
                }
                for (arena, n) in written {
                    t.note_written(arena, n);
                }
            });
            if want_tex {
                let mut start = 0usize;
                for (k, &(lo, hi)) in groups.iter().enumerate() {
                    let group = &runs[lo..hi];
                    let end = ends[k] as usize;
                    let list = &aliases[start..end];
                    start = end;
                    if list.is_empty() {
                        continue;
                    }
                    if !list.iter().any(|&va| self.textures.any_at(va)) {
                        skipped += list.len() as u64;
                        continue;
                    }
                    spans.clear();
                    spans.extend(group.iter().map(|r| Range {
                        start: u64::from(r.offset),
                        end: u64::from(r.offset) + u64::from(r.len),
                    }));
                    if spans.len() > 1 {
                        union_ranges(&mut spans);
                    }
                    for &va in list {
                        if !self.textures.any_at(va) {
                            skipped += 1;
                            continue;
                        }
                        tex.extend(spans.iter().map(|s| Range {
                            start: va + s.start,
                            end: va + s.end,
                        }));
                    }
                }
            }
            C[TEX_SKIPPED].fetch_add(skipped, Relaxed);
            if tex.is_empty() {
                return Vec::new();
            }
            union_ranges(&mut tex);
            Self::united_textures(self.textures.over_many_sorted(&tex))
        }
    }

    /// What the drain does with a run's bytes besides pushing them, for the
    /// kept runs: their arena's written bytes counted, and the textures over
    /// them at every alias of their pages returned, to be marked dirty.
    fn kept_effects(&self, kept: &[PhysRange]) -> Vec<(TextureId, Range)> {
        if kept.is_empty() {
            return Vec::new();
        }
        // The page groups (the carry's runs are in page order; sorted here
        // to be sure).
        let mut runs = kept.to_vec();
        runs.sort_unstable_by_key(|r| (r.page, r.offset));
        let mut groups: Vec<(usize, usize, PhysPage)> = Vec::new();
        let mut i = 0;
        while i < runs.len() {
            let page = runs[i].page;
            let n = runs[i..].iter().take_while(|r| r.page == page).count();
            groups.push((i, i + n, page));
            i += n;
        }
        let want_tex = !self.textures.is_empty();
        let group_pages: Vec<PhysPage> = groups.iter().map(|g| g.2).collect();
        let need: Vec<bool> = vec![true; groups.len()];
        let info = self.pages.backed_and_aliases(&group_pages, &need);
        let mut tex: Vec<Range> = Vec::new();
        let mut spans: Vec<Range> = Vec::new();
        let mut written: Vec<(crate::ArenaId, u64)> = Vec::new();
        self.with_ranges(|t| {
            for (&(lo, hi, _), (backed, list)) in groups.iter().zip(info.iter()) {
                let group = &runs[lo..hi];
                if *backed {
                    let n: u64 = group.iter().map(|r| u64::from(r.len)).sum();
                    if let Some(a) = list
                        .iter()
                        .find_map(|&va| t.lookup(va).map(|(_, h)| h.arena))
                    {
                        match written.iter_mut().find(|(id, _)| *id == a) {
                            Some((_, b)) => *b += n,
                            None => written.push((a, n)),
                        }
                    }
                }
                if want_tex && !list.is_empty() {
                    spans.clear();
                    spans.extend(group.iter().map(|r| Range {
                        start: u64::from(r.offset),
                        end: u64::from(r.offset) + u64::from(r.len),
                    }));
                    union_ranges(&mut spans);
                    for &va in list.iter() {
                        tex.extend(spans.iter().map(|s| Range {
                            start: va + s.start,
                            end: va + s.end,
                        }));
                    }
                }
            }
            for (arena, n) in written {
                t.note_written(arena, n);
            }
        });
        if tex.is_empty() {
            return Vec::new();
        }
        union_ranges(&mut tex);
        Self::united_textures(self.textures.over_many(&tex))
    }

    /// Kept runs on pages `gone` names leave `kept` (as a push on them
    /// leaves the plan); their drops are uncounted.
    pub(super) fn drop_kept(&self, kept: &mut Vec<PhysRange>, gone: impl Fn(PhysPage) -> bool) {
        let before = units(kept);
        kept.retain(|r| !gone(r.page));
        let n = before - units(kept);
        if n != 0 {
            self.guards.uncount_drops(n);
        }
    }

    /// W40-3: after the arm (`arm`, `arm_split`) and before any push run is
    /// read, the kept runs it found armed or no longer hot move from
    /// `plan.hot_kept` into `plan.push.runs` (at their place in page order),
    /// to be pushed and judged as before. A no-op with nothing kept.
    pub fn take_unkept(&self, plan: &mut SubmissionPlan) {
        let unkept = std::mem::take(&mut locked(&self.carry).unkept);
        if unkept.is_empty() || plan.hot_kept.is_empty() {
            return;
        }
        let mut back: Vec<PhysRange> = Vec::new();
        plan.hot_kept.retain(|r| {
            let out = unkept.contains(r);
            if out {
                back.push(*r);
            }
            !out
        });
        if back.is_empty() {
            return;
        }
        self.guards.uncount_drops(units(&back));
        C[UNKEPT].fetch_add(back.len() as u64, Relaxed);
        for r in back {
            let at = plan
                .push
                .runs
                .partition_point(|p| (p.page, p.offset) < (r.page, r.offset));
            plan.push.runs.insert(at, r);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{PageBytes, Protector};
    use crate::guard::{GuardOp, UNIT};
    use crate::{Backing, SectionId};
    use std::collections::HashMap;

    const BASE: u64 = 1 << 34;
    const PAGES: u32 = 4;

    struct NoOs;
    impl Protector for NoOs {
        fn protect(&self, _: &[GuardOp]) {}
    }

    /// Section 1's pages, in memory of the test's.
    struct Bytes(usize);
    impl PageBytes for Bytes {
        fn with(&self, pages: &[PhysPage], f: &mut dyn FnMut(&[Option<std::ptr::NonNull<u8>>])) {
            let v: Vec<_> = pages
                .iter()
                .map(|p| {
                    (p.section == SectionId(1) && p.page < PAGES).then(|| {
                        std::ptr::NonNull::new(
                            (self.0 + p.page as usize * PAGE as usize) as *mut u8,
                        )
                        .unwrap()
                    })
                })
                .collect();
            f(&v)
        }
    }

    fn pg(n: u32) -> PhysPage {
        PhysPage {
            section: SectionId(1),
            page: n,
        }
    }

    /// An engine over `PAGES` pages of its own memory, the card's copy of
    /// them as the release would leave it, and whether it pre-judges.
    struct Side {
        e: Engine,
        mem: Box<[u8]>,
        card: HashMap<PhysPage, Vec<u8>>,
        prejudge: bool,
        /// W42-1: the pre-judge hashes on [`scoped_runner`].
        par: bool,
        /// Units the release found changed and uploaded, per submission.
        uploaded: Vec<(PhysPage, u16)>,
        /// Kept runs the last arm sent back into the pushes.
        unkept: usize,
    }

    /// Calls of [`scoped_runner`] (only the W42-1 test lends it).
    static RUNNER_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    /// A [`ParRun`] on scoped threads: 5 shares (fewer for fewer items), an
    /// odd count so the byte cuts fall mid-page.
    fn scoped_runner(items: usize, f: &(dyn Fn(usize, usize) + Sync)) {
        RUNNER_CALLS.fetch_add(1, Relaxed);
        let shares = items.clamp(1, 5);
        std::thread::scope(|s| {
            for share in 1..shares {
                s.spawn(move || f(share, shares));
            }
            f(0, shares);
        });
    }

    impl Side {
        fn new(prejudge: bool) -> Side {
            let e = Engine::new(Range::new(BASE, 64 * PAGE));
            e.set_protector(Box::new(NoOs));
            let mut mem = vec![0u8; (PAGES as u64 * PAGE) as usize].into_boxed_slice();
            e.set_page_bytes(Box::new(Bytes(mem.as_mut_ptr() as usize)));
            for p in 0..PAGES {
                e.map(BASE + u64::from(p) * PAGE, pg(p));
            }
            Side {
                e,
                mem,
                card: HashMap::new(),
                prejudge,
                par: false,
                uploaded: Vec::new(),
                unkept: 0,
            }
        }

        /// The title stores `v` over unit `u` of page `p`: a fault first if
        /// the unit is armed.
        fn store(&mut self, p: u32, u: u32, v: u8) {
            if let Some((_, armed)) = self.e.guards.tracked_units(pg(p))
                && armed & (1 << u) != 0
            {
                self.e.on_touch(pg(p), u * UNIT, true);
            }
            let at = (p as u64 * PAGE + u64::from(u * UNIT)) as usize;
            self.mem[at..at + 64].fill(v);
        }

        /// One release: begin, back, arm, the kept runs it re-armed, then
        /// the judge and copy of each push run (the release's).
        fn release(&mut self, frame: u32) -> SubmissionPlan {
            let all = [Range::new(BASE, u64::from(PAGES) * PAGE)];
            let par: Option<ParRun<'_>> = if self.par { Some(&scoped_runner) } else { None };
            let mut plan = self
                .e
                .begin_submission_par(frame, &all, false, self.prejudge, par);
            let backed: Vec<(PhysPage, Backing)> = plan
                .back
                .iter()
                .enumerate()
                .map(|(i, &p)| {
                    (
                        p,
                        Backing {
                            block: 1,
                            page: i as u32,
                        },
                    )
                })
                .collect();
            self.e.backed_many(&backed);
            self.e.arm(&plan);
            let kept = plan.hot_kept.len();
            self.e.take_unkept(&mut plan);
            self.unkept = kept - plan.hot_kept.len();
            for &(p, _) in &backed {
                let at = (p.page as u64 * PAGE) as usize;
                self.card
                    .insert(p, self.mem[at..at + PAGE as usize].to_vec());
            }
            self.uploaded.clear();
            for r in &plan.push.runs {
                let at = (r.page.page as u64 * PAGE) as usize + r.offset as usize;
                let bytes = &self.mem[at..at + r.len as usize];
                let pre = GuardTable::hash_run(*r, bytes);
                if self.e.guards.judge_prehashed(&[pre])[0] {
                    let card = self.card.get_mut(&r.page).expect("a backed page");
                    card[r.offset as usize..(r.offset + r.len) as usize].copy_from_slice(bytes);
                    self.uploaded
                        .push((r.page, crate::guard::unit_mask(r.offset, r.len)));
                }
            }
            plan
        }
    }

    /// The pre-judge against the old path, driven alike over enough
    /// submissions for units to turn hot, be re-checked and go cold: after
    /// every release the card holds the same bytes, every page's hot,
    /// probing and armed units and its recorded hashes are the same, and the
    /// carry's hot runs are the same. Unchanged hot runs never reach the log
    /// (the kept runs), changed ones are pushed and uploaded, and runs the
    /// arm re-armed (the re-check's probes) come back into the pushes.
    #[test]
    fn hot_prejudge_is_the_old_path_with_unchanged_hot_units_left_out() {
        let (mut a, mut b) = (Side::new(false), Side::new(true));
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let (mut kept, mut unkept_seen, mut changed_pushed) = (0usize, 0usize, 0usize);
        for frame in 1..400u32 {
            // Busy units: stored every frame (they turn hot), now and then
            // with a new value; a few other stores anywhere.
            for (p, u) in [(0u32, 1u32), (0, 2), (1, 5), (2, 0), (2, 15)] {
                let v = if next() % 5 == 0 {
                    (next() % 251) as u8
                } else {
                    7
                };
                a.store(p, u, v);
                b.store(p, u, v);
            }
            if frame % 3 == 0 {
                let (p, u, v) = (
                    (next() % u64::from(PAGES)) as u32,
                    (next() % 16) as u32,
                    (next() % 251) as u8,
                );
                a.store(p, u, v);
                b.store(p, u, v);
            }
            // A busy unit left alone for a while: it goes cold through the
            // re-check.
            if !(200..300).contains(&frame) {
                a.store(3, 9, 3);
                b.store(3, 9, 3);
            }
            let pa = a.release(frame);
            let pb = b.release(frame);
            assert!(pa.hot_kept.is_empty());
            kept += pb.hot_kept.len();
            for r in &pb.hot_kept {
                assert!(
                    !pb.push.runs.contains(r),
                    "frame {frame}: a kept run is not pushed"
                );
            }
            changed_pushed += b.uploaded.len();
            unkept_seen += b.unkept;
            assert_eq!(a.card, b.card, "frame {frame}: the card's bytes");
            for p in 0..PAGES {
                assert_eq!(
                    a.e.guards.hot_state(pg(p)),
                    b.e.guards.hot_state(pg(p)),
                    "frame {frame}: page {p}'s hot, probe, armed units and hashes"
                );
            }
            assert_eq!(
                locked(&a.e.carry).hot,
                locked(&b.e.carry).hot,
                "frame {frame}: the carried hot runs"
            );
            // The units the release uploaded on the old path, the
            // pre-judge uploads too (it may upload fewer bytes of a run
            // that merged an unchanged hot unit).
            let units = |s: &Side| -> HashMap<PhysPage, u16> {
                let mut m = HashMap::new();
                for &(p, u) in &s.uploaded {
                    *m.entry(p).or_insert(0) |= u;
                }
                m
            };
            let (ua, ub) = (units(&a), units(&b));
            for (p, &ub_units) in &ub {
                assert_eq!(
                    ua.get(p).copied().unwrap_or(0) & ub_units,
                    ub_units,
                    "frame {frame}: the pre-judge uploads only what the old path does"
                );
            }
        }
        let (ca, cb) = (a.e.guards.counters(), b.e.guards.counters());
        assert_eq!(ca.hot_units, cb.hot_units);
        assert!(cb.same_value_drops >= ca.same_value_drops);
        assert!(kept > 300, "unchanged hot runs were kept: {kept}");
        assert!(changed_pushed > 0, "changed hot runs were pushed");
        assert!(
            unkept_seen > 0,
            "re-checked hot runs came back into the pushes"
        );
    }

    /// A kept run with no hot unit left (a page given back drops it) is
    /// uncounted; a run of a probing unit is never kept; a changed one is
    /// recorded for the drain.
    #[test]
    fn hot_prejudge_keeps_only_unchanged_open_hot_runs() {
        let mut s = Side::new(true);
        // Unit 4 of page 0 turns hot.
        for frame in 1..6 {
            s.store(0, 4, 1);
            s.release(frame);
        }
        let (hot, probe, armed, _, _) = s.e.guards.hot_state(pg(0)).expect("tracked");
        assert!(hot & 1 << 4 != 0 && probe & 1 << 4 == 0 && armed & 1 << 4 == 0);
        let run = PhysRange {
            page: pg(0),
            offset: 4 * UNIT,
            len: UNIT,
        };
        // Unchanged: kept, and nothing in the log for it.
        let plan = s.release(6);
        assert_eq!(plan.hot_kept, vec![run]);
        assert!(!plan.push.runs.contains(&run));
        // Changed: pushed and uploaded.
        s.store(0, 4, 9);
        let plan = s.release(7);
        assert!(plan.hot_kept.is_empty());
        assert!(plan.push.runs.contains(&run));
        assert_eq!(s.uploaded, vec![(pg(0), 1 << 4)]);
        // `drop_kept` uncounts what it drops.
        let drops = s.e.guards.counters().same_value_drops;
        let mut kept = vec![run];
        s.e.drop_kept(&mut kept, |p| p == pg(0));
        assert!(kept.is_empty());
        assert_eq!(s.e.guards.counters().same_value_drops, drops - 1);
    }

    /// H18b-C: unit 4 of page 0 made hot (stored at frames 1..=5, the
    /// streak re-arm off, so no streak is counted yet), then the streak
    /// re-arm forced at `(streak, max)` (off with `None`); the run and bit.
    fn hot_rearm_side(rearm: Option<(u8, u32)>) -> (Side, PhysRange, u16) {
        let mut s = Side::new(true);
        s.e.guards.force_hot_rearm(false, 1, 0);
        for frame in 1..6 {
            s.store(0, 4, 1);
            s.release(frame);
        }
        if let Some((streak, max)) = rearm {
            s.e.guards.force_hot_rearm(true, streak, max);
        }
        let bit = 1u16 << 4;
        let (hot, probe, armed, _, _) = s.e.guards.hot_state(pg(0)).expect("tracked");
        assert!(hot & bit != 0 && probe & bit == 0 && armed & bit == 0);
        let run = PhysRange {
            page: pg(0),
            offset: 4 * UNIT,
            len: UNIT,
        };
        (s, run, bit)
    }

    /// The unit's (hot, probe, armed) bits.
    fn hot_bits(s: &Side, bit: u16) -> (bool, bool, bool) {
        let (hot, probe, armed, _, _) = s.e.guards.hot_state(pg(0)).expect("tracked");
        (hot & bit != 0, probe & bit != 0, armed & bit != 0)
    }

    /// H18b-C: a hot unit the pre-judge kept at `streak` releases in a row
    /// is re-armed for its re-check at that release's arm (its kept run
    /// goes back into the pushes, read after the protect), long before its
    /// countdown (`HOT_RECHECK` submissions in tests) would; off, or with
    /// no budget, it stays open and kept.
    #[test]
    fn hot_rearm_unchanged_streak_rearms_at_the_threshold() {
        let (mut s, run, bit) = hot_rearm_side(Some((4, 512)));
        for frame in 6..9 {
            let plan = s.release(frame);
            assert_eq!(plan.hot_kept, vec![run], "frame {frame}: kept");
            assert_eq!(hot_bits(&s, bit), (true, false, false), "frame {frame}");
        }
        // The 4th kept release: re-armed (probing), its run unkept.
        let plan = s.release(9);
        assert!(
            plan.hot_kept.is_empty(),
            "the re-armed run is pushed after all"
        );
        assert_eq!(s.unkept, 1);
        assert_eq!(hot_bits(&s, bit), (true, true, true), "re-armed to probe");
        // Off, and on with no budget: the same releases leave it kept.
        for side in [None, Some((4, 0))] {
            let (mut s, run, bit) = hot_rearm_side(side);
            for frame in 6..14 {
                let plan = s.release(frame);
                assert_eq!(plan.hot_kept, vec![run], "{side:?} frame {frame}");
                assert_eq!(hot_bits(&s, bit), (true, false, false));
            }
        }
    }

    /// H18b-C: a change resets the streak: the threshold counts kept
    /// releases after it again.
    #[test]
    fn hot_rearm_a_change_resets_the_streak() {
        let (mut s, run, bit) = hot_rearm_side(Some((4, 512)));
        for frame in 6..9 {
            assert_eq!(s.release(frame).hot_kept, vec![run]);
        }
        // Changed at the 4th: pushed and uploaded, not re-armed.
        s.store(0, 4, 2);
        let plan = s.release(9);
        assert!(plan.push.runs.contains(&run));
        assert_eq!(s.uploaded, vec![(pg(0), bit)]);
        assert_eq!(hot_bits(&s, bit), (true, false, false));
        // Three kept releases after the change: still open.
        for frame in 10..13 {
            assert_eq!(s.release(frame).hot_kept, vec![run], "frame {frame}");
            assert_eq!(hot_bits(&s, bit), (true, false, false), "frame {frame}");
        }
        // The 4th: re-armed.
        assert!(s.release(13).hot_kept.is_empty());
        assert_eq!(hot_bits(&s, bit), (true, true, true));
    }

    /// H18b-C: a re-armed unit is not pre-judged again until a store
    /// faults on it: with none it cools out of the hot set (never kept or
    /// pushed after); with one it stays hot and is kept again, its streak
    /// counted from 0.
    #[test]
    fn hot_rearm_rearmed_units_are_not_prejudged_until_they_fault() {
        // No store after the re-arm: the verdict cools it.
        let (mut s, run, bit) = hot_rearm_side(Some((4, 512)));
        for frame in 6..10 {
            s.release(frame);
        }
        assert_eq!(hot_bits(&s, bit), (true, true, true));
        for frame in 10..20 {
            let plan = s.release(frame);
            assert!(plan.hot_kept.is_empty(), "frame {frame}");
            assert!(!plan.push.runs.contains(&run), "frame {frame}");
            assert_eq!(hot_bits(&s, bit), (false, false, true), "frame {frame}");
        }
        // A store after the re-arm faults: still hot, kept again, and
        // re-armed only after a full new streak.
        let (mut s, run, bit) = hot_rearm_side(Some((4, 512)));
        for frame in 6..10 {
            s.release(frame);
        }
        s.store(0, 4, 1);
        let plan = s.release(10);
        assert!(plan.hot_kept.is_empty(), "probing: pushed, not kept");
        assert_eq!(
            hot_bits(&s, bit),
            (true, false, false),
            "faulted: still hot"
        );
        for frame in 11..14 {
            assert_eq!(s.release(frame).hot_kept, vec![run], "frame {frame}");
            assert_eq!(hot_bits(&s, bit), (true, false, false), "frame {frame}");
        }
        assert!(s.release(14).hot_kept.is_empty());
        assert_eq!(hot_bits(&s, bit), (true, true, true));
    }

    /// W42-1: the pre-judge hashing on a lent runner is the serial one,
    /// driven alike for 300 submissions with at least `PAR_MIN` hot runs
    /// (every other unit of every page stored every frame, now and then
    /// with a new value, some left alone for a while so the re-check turns
    /// them cold): the same pushes, kept runs, dirty textures, card bytes,
    /// guard state, carried hot runs and counters.
    #[test]
    fn hot_prejudge_par_hash_is_the_serial_one_exactly() {
        let (mut a, mut b) = (Side::new(true), Side::new(true));
        b.par = true;
        for s in [&a, &b] {
            s.e.textures
                .watch(TextureId(7), Range::new(BASE + PAGE + 0x2000, PAGE));
        }
        let calls = RUNNER_CALLS.load(Relaxed);
        let mut rng = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let (mut kept, mut pushed, mut widest) = (0usize, 0usize, 0usize);
        for frame in 1..300u32 {
            for p in 0..PAGES {
                for u in (0..16u32).step_by(2) {
                    if (120..180).contains(&frame) && p == 3 && u < 8 {
                        continue;
                    }
                    let v = if next() % 7 == 0 {
                        (next() % 251) as u8
                    } else {
                        5
                    };
                    a.store(p, u, v);
                    b.store(p, u, v);
                }
            }
            let carried = locked(&b.e.carry).hot.len();
            widest = widest.max(carried);
            let pa = a.release(frame);
            let pb = b.release(frame);
            assert_eq!(pa.push.runs, pb.push.runs, "frame {frame}: the pushes");
            assert_eq!(pa.hot_kept, pb.hot_kept, "frame {frame}: the kept runs");
            assert_eq!(
                pa.dirty_textures, pb.dirty_textures,
                "frame {frame}: the dirty textures"
            );
            assert_eq!(a.unkept, b.unkept, "frame {frame}: the unkept runs");
            assert_eq!(a.uploaded, b.uploaded, "frame {frame}: the uploads");
            assert_eq!(a.card, b.card, "frame {frame}: the card's bytes");
            for p in 0..PAGES {
                assert_eq!(
                    a.e.guards.hot_state(pg(p)),
                    b.e.guards.hot_state(pg(p)),
                    "frame {frame}: page {p}'s guard state"
                );
            }
            assert_eq!(locked(&a.e.carry).hot, locked(&b.e.carry).hot);
            kept += pb.hot_kept.len();
            pushed += pb.push.runs.len();
        }
        let (ca, cb) = (a.e.guards.counters(), b.e.guards.counters());
        assert_eq!(ca.hot_units, cb.hot_units);
        assert_eq!(ca.same_value_drops, cb.same_value_drops);
        assert!(
            widest >= PAR_MIN,
            "enough hot runs to hash in parallel: {widest}"
        );
        assert!(
            RUNNER_CALLS.load(Relaxed) > calls,
            "the runner was lent and used"
        );
        assert!(kept > 1000 && pushed > 100, "kept {kept}, pushed {pushed}");
    }

    /// W42-1: the lean kept effects are the old ones exactly (the dirty
    /// textures and the arenas' written bytes), over random kept sets on
    /// pages backed or not, with second aliases in another home, textures
    /// over either alias (one across two pages, two overlapping, one over a
    /// page's both aliases) and pages no texture touches.
    #[test]
    fn hot_prejudge_lean_effects_are_the_old_ones_exactly() {
        use crate::{ArenaId, Class, Home, Kind};
        const N: u32 = 8;
        let build = || {
            let e = Engine::new(Range::new(BASE, 64 * PAGE));
            e.edit_ranges(|t| {
                for (k, arena) in [(0u64, 1u32), (1, 2)] {
                    t.insert(
                        Range::new(BASE + k * u64::from(N) * PAGE, u64::from(N) * PAGE),
                        Home {
                            class: Class::Section,
                            kind: Kind::CardOnly,
                            arena: ArenaId(arena),
                            offset: 0,
                        },
                    )
                    .unwrap();
                }
            });
            for p in 0..N {
                e.map(BASE + u64::from(p) * PAGE, pg(p));
                if p % 2 == 0 {
                    e.map(BASE + u64::from(N + p) * PAGE, pg(p));
                }
            }
            let plan = e.begin_submission(1, &[Range::new(BASE, 2 * u64::from(N) * PAGE)]);
            let backed: Vec<(PhysPage, Backing)> = plan
                .back
                .iter()
                .filter(|p| p.page % 3 != 2)
                .enumerate()
                .map(|(i, &p)| {
                    (
                        p,
                        Backing {
                            block: 1,
                            page: i as u32,
                        },
                    )
                })
                .collect();
            e.backed_many(&backed);
            let watch =
                |id: u32, at: u64, len: u64| e.textures.watch(TextureId(id), Range::new(at, len));
            watch(1, BASE + 0x8000, PAGE);
            watch(2, BASE + u64::from(N + 2) * PAGE, PAGE / 2);
            watch(3, BASE + 4 * PAGE + 0x1000, 0x3000);
            watch(4, BASE + u64::from(N + 4) * PAGE, 3 * PAGE);
            watch(5, BASE + 4 * PAGE, 2 * PAGE);
            watch(6, BASE + 6 * PAGE + 0x4000, 0x100);
            e
        };
        let (ea, eb) = (build(), build());
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let (mut found, mut none) = (0usize, 0usize);
        for round in 0..400 {
            // Disjoint runs: each picked page's units as contiguous runs.
            let mut kept: Vec<PhysRange> = Vec::new();
            for p in 0..N {
                if next() % 3 == 0 {
                    continue;
                }
                let mask = (next() & 0xffff) as u16;
                let mut u = 0u32;
                while u < 16 {
                    if mask & (1 << u) == 0 {
                        u += 1;
                        continue;
                    }
                    let s = u;
                    while u < 16 && mask & (1 << u) != 0 {
                        u += 1;
                    }
                    kept.push(PhysRange {
                        page: pg(p),
                        offset: s * UNIT,
                        len: (u - s) * UNIT,
                    });
                }
            }
            // Now and then out of order (the effects sort them).
            if round % 5 == 0 {
                kept.reverse();
            }
            let (old, lean) = (ea.kept_effects(&kept), eb.kept_effects_lean(&kept));
            assert_eq!(old, lean, "round {round}: the dirty textures");
            assert_eq!(
                old,
                eb.kept_effects_lean_prod(&kept, false),
                "round {round}: prod lean dirty textures"
            );
            assert_eq!(
                old,
                eb.kept_effects_lean_prod(&kept, true),
                "round {round}: prod lean dirty textures (H20 alias memo)"
            );
            if old.is_empty() {
                none += 1;
            } else {
                found += 1;
            }
        }
        assert_eq!(
            ea.ranges().all_counters(),
            eb.ranges().all_counters(),
            "the arenas' written bytes"
        );
        assert!(found > 100 && none > 0, "found {found}, none {none}");
        assert!(
            ea.ranges()
                .all_counters()
                .iter()
                .any(|(_, c)| c.written > 0),
            "written bytes were counted"
        );
    }

    /// H20 (`VICTORY_VK_HOT_PF`): the pre-judge and arm with the guard
    /// table's prefetching walks are the old ones exactly, driven alike for
    /// 300 submissions (as the W42-1 test, with a watched texture): the
    /// same pushes, kept runs, dirty textures, uploads, card bytes, guard
    /// state, carried hot runs and counters.
    #[test]
    fn h20_pf_is_the_old_path_exactly() {
        let (mut a, mut b) = (Side::new(true), Side::new(true));
        a.e.guards.force_hot_pf(false);
        b.e.guards.force_hot_pf(true);
        for s in [&a, &b] {
            s.e.textures
                .watch(TextureId(7), Range::new(BASE + PAGE + 0x2000, PAGE));
        }
        let mut rng = 0x0bad_5eed_1234_5678u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut kept = 0usize;
        for frame in 1..300u32 {
            for p in 0..PAGES {
                for u in (0..16u32).step_by(3) {
                    if (100..170).contains(&frame) && p == 2 && u < 9 {
                        continue;
                    }
                    let v = if next() % 6 == 0 {
                        (next() % 251) as u8
                    } else {
                        3
                    };
                    a.store(p, u, v);
                    b.store(p, u, v);
                }
            }
            let pa = a.release(frame);
            let pb = b.release(frame);
            assert_eq!(pa.push.runs, pb.push.runs, "frame {frame}: the pushes");
            assert_eq!(pa.hot_kept, pb.hot_kept, "frame {frame}: the kept runs");
            assert_eq!(pa.dirty_textures, pb.dirty_textures, "frame {frame}");
            assert_eq!(a.uploaded, b.uploaded, "frame {frame}: the uploads");
            assert_eq!(a.card, b.card, "frame {frame}: the card's bytes");
            for p in 0..PAGES {
                assert_eq!(a.e.guards.hot_state(pg(p)), b.e.guards.hot_state(pg(p)));
            }
            assert_eq!(locked(&a.e.carry).hot, locked(&b.e.carry).hot);
            kept += pb.hot_kept.len();
        }
        let (ca, cb) = (a.e.guards.counters(), b.e.guards.counters());
        assert_eq!(ca.hot_units, cb.hot_units);
        assert_eq!(ca.same_value_drops, cb.same_value_drops);
        assert!(kept > 1000, "kept {kept}");
    }

    /// An engine over `n` pages of section 1 at `BASE` (page `p` at
    /// `BASE + p * PAGE`), the even ones also at a second alias
    /// `BASE + (n + p) * PAGE`.
    fn fx_engine(n: u32) -> Engine {
        let e = Engine::new(Range::new(BASE, u64::from(4 * n) * PAGE));
        for p in 0..n {
            e.map(BASE + u64::from(p) * PAGE, pg(p));
            if p % 2 == 0 {
                e.map(BASE + u64::from(n + p) * PAGE, pg(p));
            }
        }
        e
    }

    /// Each picked page's units as contiguous runs, ascending.
    fn fx_kept(n: u32, next: &mut impl FnMut() -> u64) -> Vec<PhysRange> {
        let mut kept: Vec<PhysRange> = Vec::new();
        for p in 0..n {
            if next() % 3 == 0 {
                continue;
            }
            let mask = (next() & 0xffff) as u16;
            let mut u = 0u32;
            while u < 16 {
                if mask & (1 << u) == 0 {
                    u += 1;
                    continue;
                }
                let s = u;
                while u < 16 && mask & (1 << u) != 0 {
                    u += 1;
                }
                kept.push(PhysRange {
                    page: pg(p),
                    offset: s * UNIT,
                    len: (u - s) * UNIT,
                });
            }
        }
        kept
    }

    /// H20 (`VICTORY_VK_HOT_FX_MEMO`): the memo's lean effects are the old
    /// effects exactly while the aliases change between releases (pages
    /// mapped at new addresses, remapped, unmapped, a section dropped and
    /// mapped again) and textures come and go.
    #[test]
    fn h20_fx_memo_follows_alias_changes() {
        const N: u32 = 24;
        let e = fx_engine(N);
        let mut rng = 0x1357_9bdf_2468_ace0u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let (mut found, mut tex_id) = (0usize, 100u32);
        for round in 0..600 {
            // A few changes of the aliases and textures.
            for _ in 0..next() % 4 {
                let va = BASE + (next() % u64::from(4 * N)) * PAGE;
                match next() % 10 {
                    0..=4 => {
                        e.map(va, pg((next() % u64::from(N)) as u32));
                    }
                    5..=7 => {
                        e.unmap(va);
                    }
                    8 => {
                        tex_id += 1;
                        e.textures
                            .watch(TextureId(tex_id), Range::new(va + 0x1000, 0x4000));
                    }
                    _ => {
                        if tex_id > 100 {
                            e.textures
                                .forget(TextureId(100 + (next() % u64::from(tex_id - 99)) as u32));
                        }
                    }
                }
            }
            if round % 150 == 149 {
                e.pages.drop_section(SectionId(1));
                for p in 0..N {
                    e.map(BASE + u64::from(p) * PAGE, pg(p));
                }
            }
            let kept = fx_kept(N, &mut next);
            let old = e.kept_effects(&kept);
            assert_eq!(
                old,
                e.kept_effects_lean_prod(&kept, true),
                "round {round}: memo"
            );
            assert_eq!(old, e.kept_effects_lean_prod(&kept, false), "round {round}");
            found += usize::from(!old.is_empty());
        }
        assert!(found > 100, "textures found in {found} rounds");
    }

    /// H20 microbenchmark: the kept runs' effects (`kept_effects_lean_prod`)
    /// over ~700 kept pages (~2,300 units) in a 200k-page table with two
    /// aliases a page and a few watched textures, the alias memo off and
    /// on, caches cold (64 MiB pushed through between calls) and warm.
    /// Release build: `h20_bench_ --ignored --nocapture --test-threads=1`.
    #[test]
    #[ignore]
    fn h20_bench_kept_effects() {
        const N: u32 = 100_000;
        let e = fx_engine(N);
        for k in 0..64u64 {
            e.textures.watch(
                TextureId(k as u32 + 1),
                Range::new(BASE + (k * 1543 % u64::from(N)) * PAGE, 3 * PAGE),
            );
        }
        let mut rng = 0x2545_f491_4f6c_dd1du64;
        let mut kept: Vec<PhysRange> = Vec::new();
        for i in 0..700u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let p = ((i * 139 + rng % 97) % u64::from(N)) as u32;
            for u in [2u32, 6, 11] {
                kept.push(PhysRange {
                    page: pg(p),
                    offset: u * UNIT,
                    len: UNIT + (rng % 2) as u32 * UNIT,
                });
            }
        }
        kept.sort_unstable_by_key(|r| (r.page, r.offset));
        kept.dedup_by_key(|r| (r.page, r.offset));
        let mut buf = vec![0u8; 64 << 20];
        let median = |mut v: Vec<u64>| {
            v.sort_unstable();
            v[v.len() / 2]
        };
        let want = e.kept_effects_lean_prod(&kept, false);
        assert_eq!(want, e.kept_effects_lean_prod(&kept, true));
        for cold in [true, false] {
            let mut ns = [Vec::new(), Vec::new()];
            for i in 0..60 {
                let memo = i % 2 == 1;
                if cold {
                    for j in (0..buf.len()).step_by(64) {
                        buf[j] = buf[j].wrapping_add(1);
                    }
                    std::hint::black_box(&buf);
                } else {
                    std::hint::black_box(e.kept_effects_lean_prod(&kept, memo));
                }
                let t0 = std::time::Instant::now();
                let got = e.kept_effects_lean_prod(&kept, memo);
                ns[usize::from(memo)].push(t0.elapsed().as_nanos() as u64);
                assert_eq!(got, want);
            }
            let (off, on) = (median(ns[0].clone()), median(ns[1].clone()));
            println!(
                "h20 kept_effects_lean {}: {} runs, {} textures found: memo off {:.1} us, \
                 on {:.1} us, {:.2}x",
                if cold { "cold" } else { "warm" },
                kept.len(),
                want.len(),
                off as f64 / 1e3,
                on as f64 / 1e3,
                off as f64 / on as f64
            );
        }
    }

    /// H20 audit microbenchmark: `hash_runs` on one thread over the
    /// city-drive carry's shape (~2,300 whole 4 KiB units in ~700 runs on
    /// 700 pages of a 44 MiB buffer), from DRAM (64 MiB pushed through
    /// first) and from cache, in GB/s.
    #[test]
    #[ignore]
    fn h20_bench_hash_runs() {
        const NP: usize = 700;
        let mut mem = vec![0u8; NP * PAGE as usize];
        for (i, b) in mem.iter_mut().enumerate() {
            *b = (i * 31 % 251) as u8;
        }
        let mut runs: Vec<PhysRange> = Vec::new();
        for p in 0..NP as u32 {
            let (first, n) = (p % 12, 3 + p % 2);
            runs.push(PhysRange {
                page: pg(p),
                offset: first * UNIT,
                len: n * UNIT,
            });
        }
        let idx: Vec<usize> = (0..NP).collect();
        let base: Vec<usize> = (0..NP)
            .map(|k| mem.as_ptr() as usize + k * PAGE as usize)
            .collect();
        let bytes: u64 = runs.iter().map(|r| u64::from(r.len)).sum();
        let mut out = vec![None; runs.len()];
        let mut buf = vec![0u8; 64 << 20];
        for cold in [true, false] {
            let mut ns = Vec::new();
            for _ in 0..40 {
                if cold {
                    for j in (0..buf.len()).step_by(64) {
                        buf[j] = buf[j].wrapping_add(1);
                    }
                    std::hint::black_box(&buf);
                }
                let t0 = std::time::Instant::now();
                // SAFETY: every `base[k]` is page `k` of `mem`, alive here.
                unsafe { hash_runs(&runs, &idx, &base, 0, &mut out) };
                ns.push(t0.elapsed().as_nanos() as u64);
                std::hint::black_box(&out);
            }
            ns.sort_unstable();
            let med = ns[ns.len() / 2];
            println!(
                "h20 hash_runs {}: {} runs {:.1} MiB in {:.1} us: {:.1} GB/s on one thread",
                if cold { "cold" } else { "warm" },
                runs.len(),
                bytes as f64 / (1 << 20) as f64,
                med as f64 / 1e3,
                bytes as f64 / med as f64
            );
        }
        assert!(out.iter().all(Option::is_some));
    }

    /// The W42-1 switches: 1 is off, 2 is on, and with nothing set (and no
    /// such variable) on.
    #[test]
    fn hot_prejudge_w42_switches_read_their_setting() {
        let env = std::sync::OnceLock::new();
        let name = "VICTORY_VK_HOT_PREJUDGE_W42_TEST_UNSET";
        assert!(switch(&AtomicU8::new(0), &env, name));
        assert!(!switch(&AtomicU8::new(1), &env, name));
        assert!(switch(&AtomicU8::new(2), &env, name));
        let off = std::sync::OnceLock::new();
        off.set(false).unwrap();
        assert!(!switch(&AtomicU8::new(0), &off, name), "`=0` read off");
        assert!(switch(&AtomicU8::new(2), &off, name), "the A/B's on wins");
    }
}
