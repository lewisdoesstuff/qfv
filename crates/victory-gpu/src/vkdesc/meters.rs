//! The sync's meters: records by path, cycles by stage (diagnostic, behind
//! `VICTORY_VK_SYNC_PATH_CYC`) and their parts of the 10 s line.

use super::*;

/// M6: changed-record paths of [`sync_page_fast`] (counts only).
pub(crate) const CHG_PATHS: [&str; N_PATHS] = [
    "unch",
    "empty",
    "card",
    "inline_cbv",
    "xlat",
    "xlat2",
    "slow_cbv",
    "slow_buf",
    "slow_tex",
    "null",
    "not_ours",
    "sampler",
    "unclaimed",
    "vt",
    "lazy",
];
const N_PATHS: usize = 15;
pub(super) const P_UNCH: usize = 0;
pub(super) const P_EMPTY: usize = 1;
pub(super) const P_CARD: usize = 2;
pub(super) const P_INLINE_CBV: usize = 3;
// 4: `xlat`, the per-thread cache XLAT-2 took over from (always 0).
pub(super) const P_XLAT2: usize = 5;
pub(super) const P_SLOW_CBV: usize = 6;
pub(super) const P_NULL: usize = 9;
pub(super) const P_NOT_OURS: usize = 10;
pub(super) const P_SAMPLER: usize = 11;
pub(super) const P_UNCLAIMED: usize = 12;
/// T3.1: kind-0 records the view table holds (`VICTORY_VK_BINDLESS_VIEWS=1`
/// with `t251` bound to the records): skipped, a 12-byte header check.
pub(super) const P_VT: usize = 13;
/// vk-desc-micro-opt: a nonzero record not of ours over a slot that holds
/// a descriptor, left holding it ([`desc_lazy_not_ours_on`]).
pub(super) const P_LAZY: usize = 14;

/// Since the last split line: records by [`CHG_PATHS`] (M6).
pub(crate) static CHG_PATH_COUNTS: [AtomicU64; N_PATHS] = [const { AtomicU64::new(0) }; N_PATHS];

/// A page's meters, summed per thread and added to the shared ones every
/// ~64K records (no shared line written per page).
#[derive(Clone, Copy, Default)]
pub(super) struct SyncMeters {
    pub(super) paths: [u64; N_PATHS],
    pub(super) x2: [u64; xlat2::N_COUNTS],
    /// vk-desc-micro-opt (`VICTORY_VK_SYNC_PATH_CYC=1`): TSC cycles of each
    /// path's records, from the top of the record's iteration to its path,
    /// and their count, by A/B variant (`VICTORY_VK_SYNC_AB`; 0 without).
    pub(super) cyc: [[u64; N_PATHS]; 2],
    pub(super) cyc_n: [[u64; N_PATHS]; 2],
    /// `[pages, whole call, prologue, write-combined settle + card close]`
    /// cycles of the pages (the same switch), by variant.
    pub(super) page: [[u64; PAGE_CYC_N]; 2],
    /// The current record's start (TSC), while metering.
    pub(super) t0: u64,
    pub(super) cyc_on: bool,
    /// This page's A/B variant (1: the mask's switches off).
    pub(super) variant: usize,
    /// vk-desc-micro-opt: why slow-path records did not use or fill XLAT-2
    /// ([`WHY_NAMES`]).
    pub(super) why: [u64; WHY_N],
}

const WHY_N: usize = 9;
/// `[skip: the slot held a texel / pinned title / image / other, unkept: a
/// constant view / buffer with a texel / pinned / other buffer, a null]`.
const WHY_NAMES: [&str; WHY_N] = [
    "skip_texel",
    "skip_title",
    "skip_image",
    "skip_other",
    "unkept_cbv",
    "unkept_texel",
    "unkept_pinned",
    "unkept_buf",
    "unkept_null",
];
/// Since the last split line: [`SyncMeters::why`] summed.
static WHY: [AtomicU64; WHY_N] = [const { AtomicU64::new(0) }; WHY_N];

/// Why a slot of kind byte `before_raw` did not ask the buffer cache.
#[inline]
pub(super) fn why_skip(before_raw: u8) -> usize {
    if before_raw & HAS_TITLE != 0 {
        1
    } else if matches!(before_raw & 0x07, 1 | 2) {
        2
    } else if before_raw & HAS_TEXEL != 0 {
        0
    } else {
        3
    }
}

/// Why the full path's outcome (`bucket`, kind byte `raw` after) was not
/// kept.
#[inline]
pub(super) fn why_unkept(bucket: usize, raw: u8) -> usize {
    match bucket {
        0 if raw & HAS_TITLE == 0 => 4,
        _ if bucket > 1 => 8,
        _ if raw & HAS_TITLE != 0 => 6,
        _ if raw & HAS_TEXEL != 0 => 5,
        _ => 7,
    }
}

/// The why line (nothing while all are 0).
pub(crate) fn sync_why_line() -> Option<String> {
    let v: [u64; WHY_N] = std::array::from_fn(|i| WHY[i].swap(0, Relaxed));
    (v.iter().any(|&x| x != 0)).then(|| {
        WHY_NAMES
            .iter()
            .zip(v)
            .map(|(n, x)| format!("{n}={x}"))
            .collect::<Vec<_>>()
            .join(" ")
    })
}

impl SyncMeters {
    /// The record went path `p`: counted, and its cycles while metering.
    #[inline(always)]
    pub(super) fn hit(&mut self, p: usize) {
        self.paths[p] += 1;
        if self.cyc_on {
            self.cyc[self.variant][p] += tsc().wrapping_sub(self.t0);
            self.cyc_n[self.variant][p] += 1;
        }
    }
}

/// The time stamp counter (0 off x86-64): the path meter's clock.
#[inline(always)]
pub(super) fn tsc() -> u64 {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `rdtsc` has no preconditions.
    unsafe {
        std::arch::x86_64::_rdtsc()
    }
    #[cfg(not(target_arch = "x86_64"))]
    0
}

/// `VICTORY_VK_SYNC_PATH_CYC=1` (default off): [`sync_page_fast`] meters
/// each record's TSC cycles by path and its pages' parts (a `sync_cyc` line
/// after the 10 s split). Two `rdtsc`s a record (~50 cycles) while on.
pub(super) fn sync_cyc_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_SYNC_PATH_CYC").as_deref() == Ok("1"))
}

// ---- vk-xlat2-1200cyc: the sub-stage meter ---------------------------------
//
// With the path meter (`VICTORY_VK_SYNC_PATH_CYC=1`) the changed-record
// paths' parts are metered too (TSC cycles and counts by [`STAGES`], summed
// per thread and added to the shared ones with the path meter's), and the
// `sync_cyc` line gets a `stages=[...]` part. Nothing while the meter is off
// (one `OnceLock` read a stage).

/// The metered parts: XLAT-2 buffer hits (`x2b_*`, their apply `ap_*`),
/// texture hits (`x2t_ask`, their apply `tx_*`), the slow paths (`slow_*`),
/// `write_view_out`'s parts (`wv_*`, `nl_*`) and `texture_view_fast`'s
/// (`tv_*`).
pub(crate) const STAGES: [&str; ST_N] = [
    "x2b_pre",
    "x2b_lookup",
    "x2b_names",
    "x2b_apply_plain",
    "x2b_apply_pin",
    "x2b_apply_img",
    "ap_leave",
    "ap_write",
    "ap_pin",
    "ap_side",
    "x2b_tail",
    "x2t_ask",
    "tx_view",
    "tx_lookup",
    "tx_use",
    "tx_lock",
    "tx_note",
    "tx_write",
    "tx_name",
    "tx_finish",
    "slow_pre_ask",
    "slow_view",
    "slow_cbv_w",
    "slow_buf_w",
    "slow_tex_w",
    "slow_null_w",
    "slow_keep",
    "tv_source",
    "tv_texture",
    "tv_pre",
    "tv_locked",
    "tv_finish",
    "nl_leave",
    "nl_write",
    "wv_plan",
    "wv_put",
    "wv_tail",
    "x2_miss_ask",
    "rev_wait",
    "rev_locks",
    "lv_lock",
    "lv_remove",
    "lv_cleared",
];
const ST_N: usize = 43;
/// A reverse-map shard lock that was held by another thread: the cycles
/// until it was taken (counts: the contended takes).
pub(super) const S_REV_WAIT: usize = 38;
/// Every reverse-map shard lock taken (counts only).
pub(super) const S_REV_LOCKS: usize = 39;
pub(super) const S_LV_LOCK: usize = 40;
pub(super) const S_LV_REMOVE: usize = 41;
pub(super) const S_LV_CLEARED: usize = 42;
pub(super) const S_X2B_PRE: usize = 0;
pub(super) const S_X2B_LOOKUP: usize = 1;
pub(super) const S_X2B_NAMES: usize = 2;
pub(super) const S_X2B_APPLY: usize = 3;
pub(super) const S_AP_LEAVE: usize = 6;
pub(super) const S_AP_WRITE: usize = 7;
pub(super) const S_AP_PIN: usize = 8;
pub(super) const S_AP_SIDE: usize = 9;
pub(super) const S_X2B_TAIL: usize = 10;
pub(super) const S_X2T_ASK: usize = 11;
pub(super) const S_TX_VIEW: usize = 12;
pub(super) const S_TX_LOOKUP: usize = 13;
pub(super) const S_TX_USE: usize = 14;
pub(super) const S_TX_LOCK: usize = 15;
pub(super) const S_TX_NOTE: usize = 16;
pub(super) const S_TX_WRITE: usize = 17;
pub(super) const S_TX_NAME: usize = 18;
pub(super) const S_TX_FINISH: usize = 19;
pub(super) const S_SLOW_PRE: usize = 20;
pub(super) const S_SLOW_VIEW: usize = 21;
pub(super) const S_SLOW_W: usize = 22;
pub(super) const S_SLOW_KEEP: usize = 26;
pub(super) const S_TV_SOURCE: usize = 27;
pub(super) const S_TV_TEXTURE: usize = 28;
pub(super) const S_TV_PRE: usize = 29;
pub(super) const S_TV_LOCKED: usize = 30;
pub(super) const S_TV_FINISH: usize = 31;
pub(super) const S_NL_LEAVE: usize = 32;
pub(super) const S_NL_WRITE: usize = 33;
pub(super) const S_WV_PLAN: usize = 34;
pub(super) const S_WV_PUT: usize = 35;
pub(super) const S_WV_TAIL: usize = 36;
pub(super) const S_X2_MISS_ASK: usize = 37;

std::thread_local! {
    /// By A/B variant (`VICTORY_VK_SYNC_AB`): cycles, then counts.
    static ST_TL: std::cell::UnsafeCell<[u64; 4 * ST_N]> =
        const { std::cell::UnsafeCell::new([0; 4 * ST_N]) };
}
/// Since the last split line: [`ST_TL`] summed.
static ST_G: [AtomicU64; 4 * ST_N] = [const { AtomicU64::new(0) }; 4 * ST_N];

/// The TSC now while the meter is on (0 off).
#[inline(always)]
pub(super) fn st_now() -> u64 {
    if sync_cyc_on() { tsc() } else { 0 }
}

/// Adds `d` cycles (one count) to stage `i` (no check of the switch).
#[inline(always)]
pub(super) fn st_add(i: usize, d: u64) {
    let bank = if ab_off() != 0 { 2 * ST_N } else { 0 };
    let _ = ST_TL.try_with(|c| {
        // SAFETY: this thread's own array; no reference to it outlives this
        // closure and nothing here re-enters it.
        let a = unsafe { &mut *c.get() };
        a[bank + i] += d;
        a[bank + ST_N + i] += 1;
    });
}

/// Stage `i` ran from `t0` (an [`st_now`]) until now: metered; the TSC now
/// (0 with the meter off).
#[inline(always)]
pub(super) fn st(i: usize, t0: u64) -> u64 {
    if !sync_cyc_on() {
        return 0;
    }
    let now = tsc();
    st_add(i, now.wrapping_sub(t0));
    now
}

/// Meters stage `.0` from `.1` (an [`st_now`]) to its drop.
pub(super) struct StEnd(pub(super) usize, pub(super) u64);

impl Drop for StEnd {
    #[inline(always)]
    fn drop(&mut self) {
        st(self.0, self.1);
    }
}

/// This thread's stages to the shared ones.
fn st_flush() {
    let _ = ST_TL.try_with(|c| {
        // SAFETY: as in `st_add`.
        let a = unsafe { &mut *c.get() };
        for bank in [0, 2 * ST_N] {
            for i in bank..bank + ST_N {
                if a[ST_N + i] != 0 {
                    ST_G[i].fetch_add(std::mem::take(&mut a[i]), Relaxed);
                    ST_G[ST_N + i].fetch_add(std::mem::take(&mut a[ST_N + i]), Relaxed);
                }
            }
        }
    });
}

/// The stages' part of the `sync_cyc` line: `name=mean/count` of each
/// stage that ran (by A/B variant when the A/B is on).
fn st_line() -> String {
    let v: [u64; 4 * ST_N] = std::array::from_fn(|i| ST_G[i].swap(0, Relaxed));
    let mut out = String::new();
    for (bank, name) in [(0, "stages"), (2 * ST_N, "stages_ab_off")] {
        let parts: Vec<String> = (0..ST_N)
            .filter(|&i| v[bank + ST_N + i] != 0)
            .map(|i| {
                let n = v[bank + ST_N + i];
                format!("{}={}/{}", STAGES[i], v[bank + i] / n, n)
            })
            .collect();
        if !parts.is_empty() || bank == 0 {
            out.push_str(&format!(" {name}=[{}]", parts.join(" ")));
        }
    }
    out
}

const PAGE_CYC_N: usize = 4;
/// Since the last split line: TSC cycles by [`CHG_PATHS`].
pub(crate) static CHG_PATH_CYC: [[AtomicU64; N_PATHS]; 2] =
    [const { [const { AtomicU64::new(0) }; N_PATHS] }; 2];
/// Since the last split line: [`SyncMeters::page`] summed.
pub(crate) static PAGE_CYC: [[AtomicU64; PAGE_CYC_N]; 2] =
    [const { [const { AtomicU64::new(0) }; PAGE_CYC_N] }; 2];

/// The path meter's line (`VICTORY_VK_SYNC_PATH_CYC=1`; nothing while off):
/// mean TSC cycles a record of each path (with the counts the meter saw),
/// and the pages' mean parts.
pub(crate) fn sync_cyc_line() -> Option<String> {
    let mut out = Vec::new();
    for v in 0..2 {
        let cyc: [u64; N_PATHS] = std::array::from_fn(|i| CHG_PATH_CYC[v][i].swap(0, Relaxed));
        let page: [u64; PAGE_CYC_N] = std::array::from_fn(|i| PAGE_CYC[v][i].swap(0, Relaxed));
        let n: [u64; N_PATHS] = std::array::from_fn(|i| CYC_PATH_N[v][i].swap(0, Relaxed));
        let run = RUN_SETTLE_CYC[v].swap(0, Relaxed);
        if page[0] == 0 {
            continue;
        }
        let parts: Vec<String> = CHG_PATHS
            .iter()
            .enumerate()
            .map(|(i, name)| format!("{name}={}/{}", cyc[i] / n[i].max(1), n[i]))
            .collect();
        let slots: u64 = n.iter().sum();
        let loop_cyc: u64 = cyc.iter().sum();
        out.push(format!(
            "{}per_record=[{}] pages={} per_page=whole+run:{} whole:{} prologue:{} settle:{} run_settle:{} records:{} slots_per_page={:.1} total_mcyc={}",
            if sync_ab_mask() == 0 {
                ""
            } else if v == 0 {
                "AB on: "
            } else {
                "AB off: "
            },
            parts.join(" "),
            page[0],
            (page[1] + run) / page[0],
            page[1] / page[0],
            page[2] / page[0],
            page[3] / page[0],
            run / page[0],
            loop_cyc / page[0],
            slots as f64 / page[0] as f64,
            (page[1] + run) / 1_000_000,
        ));
    }
    if out.is_empty() {
        return None;
    }
    let mut line = out.join(" | ");
    line.push_str(&st_line());
    Some(line)
}

/// The record counts the cycle meter saw (its own: [`CHG_PATH_COUNTS`]
/// counts with the meter off too).
static CYC_PATH_N: [[AtomicU64; N_PATHS]; 2] =
    [const { [const { AtomicU64::new(0) }; N_PATHS] }; 2];

std::thread_local! {
    /// This thread's meters not flushed yet, and their records.
    static SYNC_METERS: std::cell::RefCell<(SyncMeters, u64)> =
        std::cell::RefCell::new((SyncMeters::default(), 0));
}

pub(super) fn flush_meters(m: &SyncMeters) {
    let n: u64 = m.paths.iter().sum();
    let _ = SYNC_METERS.try_with(|c| {
        // Added to in place: the meters are ~1 KB, and a page ends here.
        let (acc, since) = &mut *c.borrow_mut();
        for (a, v) in acc.paths.iter_mut().zip(m.paths) {
            *a += v;
        }
        for (a, v) in acc.x2.iter_mut().zip(m.x2) {
            *a += v;
        }
        for (a, v) in acc.why.iter_mut().zip(m.why) {
            *a += v;
        }
        if m.cyc_on {
            for v in 0..2 {
                for (a, x) in acc.cyc[v].iter_mut().zip(m.cyc[v]) {
                    *a += x;
                }
                for (a, x) in acc.cyc_n[v].iter_mut().zip(m.cyc_n[v]) {
                    *a += x;
                }
                for (a, x) in acc.page[v].iter_mut().zip(m.page[v]) {
                    *a += x;
                }
            }
            acc.cyc_on = true;
        }
        *since += n.max(1);
        if *since >= 1 << 16 {
            if acc.cyc_on {
                st_flush();
                for v in 0..2 {
                    for (g, a) in CHG_PATH_CYC[v].iter().zip(&mut acc.cyc[v]) {
                        g.fetch_add(std::mem::take(a), Relaxed);
                    }
                    for (g, a) in CYC_PATH_N[v].iter().zip(&mut acc.cyc_n[v]) {
                        g.fetch_add(std::mem::take(a), Relaxed);
                    }
                    for (g, a) in PAGE_CYC[v].iter().zip(&mut acc.page[v]) {
                        g.fetch_add(std::mem::take(a), Relaxed);
                    }
                }
            }
            for (g, a) in CHG_PATH_COUNTS.iter().zip(&mut acc.paths) {
                let v = std::mem::take(a);
                if v != 0 {
                    g.fetch_add(v, Relaxed);
                }
            }
            for (g, a) in WHY.iter().zip(&mut acc.why) {
                let v = std::mem::take(a);
                if v != 0 {
                    g.fetch_add(v, Relaxed);
                }
            }
            for (g, a) in xlat2::COUNTS.iter().zip(&mut acc.x2) {
                let v = std::mem::take(a);
                if v != 0 {
                    g.fetch_add(v, Relaxed);
                }
            }
            *since = 0;
        }
    });
}

/// The XLAT-2 line of the 10 s split (nothing while it was never on).
pub(crate) fn xlat2_line() -> Option<String> {
    let c: [u64; xlat2::N_COUNTS] = std::array::from_fn(|i| xlat2::COUNTS[i].swap(0, Relaxed));
    (c.iter().any(|&v| v != 0)).then(|| {
        format!(
            "hits={} fills={} misses={} check_ok={} check_bad={} bad=[cbv={} storage={} texel={} none={} tex={}] \
             miss=[absent={} stale={} busy={} gone={}] unkept=[none={} other={}] \
             tex=[hits={} fills={} stale={} gone={} busy={} refused={} unkept={} check_ok={} check_bad={}] \
             opt={} ways={} miss_split=[dense_miss={} hashed_empty={} hashed_conflict={}] evict={} \
             ring=[fast={} skip={}]",
            c[xlat2::HITS],
            c[xlat2::FILLS],
            c[xlat2::MISSES],
            c[xlat2::CHECK_OK],
            c[xlat2::CHECK_BAD],
            c[xlat2::BAD_BY_KIND],
            c[xlat2::BAD_BY_KIND + 1],
            c[xlat2::BAD_BY_KIND + 2],
            c[xlat2::BAD_BY_KIND + 3],
            c[xlat2::TEX_CHECK_BAD],
            c[xlat2::MISS_BY_WHY],
            c[xlat2::MISS_BY_WHY + 1],
            c[xlat2::MISS_BY_WHY + 2],
            c[xlat2::MISS_GONE],
            c[xlat2::UNKEPT_NONE],
            c[xlat2::UNKEPT_OTHER],
            c[xlat2::TEX_HITS],
            c[xlat2::TEX_FILLS],
            c[xlat2::TEX_STALE],
            c[xlat2::TEX_GONE],
            c[xlat2::TEX_BUSY],
            c[xlat2::TEX_REFUSED],
            c[xlat2::TEX_UNKEPT],
            c[xlat2::TEX_CHECK_OK],
            c[xlat2::TEX_CHECK_BAD],
            u8::from(xlat2::xlat2_opt_on()),
            XLAT2.ways(),
            c[xlat2::DENSE_MISS],
            c[xlat2::HASHED_EMPTY],
            c[xlat2::HASHED_CONFLICT],
            c[xlat2::EVICT],
            c[xlat2::RING_FAST],
            c[xlat2::RING_SKIP],
        )
    })
}

/// M6's field of the 10 s split: `[name=count ...]`.
pub(crate) fn chg_paths_line() -> String {
    let parts: Vec<String> = CHG_PATHS
        .iter()
        .zip(&CHG_PATH_COUNTS)
        .map(|(name, c)| format!("{name}={}", c.swap(0, Relaxed)))
        .collect();
    format!("[{}]", parts.join(" "))
}
