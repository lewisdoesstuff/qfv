//! H31: the texture walk on `vk-pipe-submit` (the release hook's
//! `tex_ms` / `hook(tex+ring)`), its switches and its 10 s line
//! (`vk h31 tex_hook:`).
//!
//! **Switches** (each flippable in an in-run A/B):
//! - `VICTORY_VK_TEX_POOL` (H32: **off** unless `=1`/`on`; off: the shared
//!   `vk-par` pool's `run_parallel`): the batched walk's turns run on the
//!   texture claim pool ([`victory_vk::tex::pool`]): the caller starts at
//!   once and waits only for turns under way, not for every `vk-par` worker
//!   to wake and check in. Run on `7265c4170` at 4K: on cost 1.3-2.2 ms a
//!   frame (`hook_ms` 1,155 -> 1,728-1,846, `ring_ww_wait_ms` 79 ->
//!   394-524): its 5 more `vk-texp-*` threads contend with the title's ~80
//!   on 6 cores, and they re-armed (`VirtualProtect`) at once.
//! - `VICTORY_VK_TEX_REARM_OPT` (H32, on; `=0` off; the engine's): each
//!   batch's re-arms at once before its turns (`Textures::prearm_batch`,
//!   `Engine::rearm_texture_sources`); the line's `rearms`/`rearm_ms` count
//!   them (`rearm_ms` is then the walk thread's wall), and `rb=` says how
//!   the engine did them.
//! - `VICTORY_VK_TEX_BUDGET_MID` (on; `=0` off): the frame's upload budget
//!   ([`super::tex_budget_us`], W42-2) is also looked at before each turn
//!   of a batch, not only between batches, so one batch (up to
//!   `VICTORY_VK_TEX_BATCH` = 64 textures, the frame's first always whole
//!   before) can no longer hold the release for tens of ms. Turns not
//!   started leave as a full ring's do (`unstart`: deferred whole, their
//!   source guarded again) and go first at the next walk (the cursor).
//!
//! **The line**, every 10 s: the walk's calls and wall (`ms`), the slowest
//! single call (`max_single_ms`) with what it did (`max=[...]`), how many
//! calls took 4 / 8 / 16 ms or more, and the parts: the wait for the
//! texture table's lock (`lock_wait_ms`), the source re-arms (engine
//! protect locks and `VirtualProtect`; `rearm_ms` summed over threads,
//! `rearm_max_ms` the slowest one), the batches' wall on the pool
//! (`prep_ms`) and of it the caller's wait for helpers after its last turn
//! (`join_wait_ms`), the prepares' commit query / detile / hash / ring
//! steps (`*_cpu_ms`, summed over threads), the card halves (`emit_ms`), the
//! taking of items (`collect_ms`), uploads and MB staged, the budget's
//! mid-batch stops and what they deferred, and the pool's own counts.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// `VICTORY_VK_TEX_POOL` (module docs).
pub(super) fn tex_pool_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEX_POOL_TEST.with(std::cell::Cell::get) {
        return on;
    }
    // H32: off by default (module docs).
    crate::toggled!("VICTORY_VK_TEX_POOL")
}

/// `VICTORY_VK_TEX_BUDGET_MID` (module docs).
pub(super) fn budget_mid_on() -> bool {
    crate::toggled!("VICTORY_VK_TEX_BUDGET_MID", on)
}

#[cfg(test)]
thread_local! {
    /// A test's choice of pool (`None`: the env's).
    pub(super) static TEX_POOL_TEST: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// The counters, monotonic (never reset): the 10 s line and each call's
/// breakdown read differences.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(super) enum C {
    /// Walk calls (`on_release_with` with a card).
    Calls,
    /// Their wall.
    WalkNs,
    /// Waiting for `table`'s lock on the walk's thread.
    TableWaitNs,
    /// `rearm_source` calls and their time (summed over threads).
    Rearms,
    RearmNs,
    /// Batches, and their wall on the pool (the turns, with the lead's
    /// emit when it overlaps).
    Batches,
    PoolNs,
    /// The card halves recorded (`emit_grouped`), on the walk's thread.
    EmitNs,
    /// Taking items from `pending` and the dirty list.
    CollectNs,
    /// Uploads that staged bytes, and the bytes.
    Uploads,
    Bytes,
    /// Mid-batch budget stops, and the turns they left unstarted.
    MidStops,
    MidDeferred,
    /// Turns started on the pool.
    Turns,
}

const N: usize = C::Turns as usize + 1;

static TOTAL: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
/// The slowest `rearm_source` since the last line (ns).
static REARM_MAX: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(super) fn add(c: C, v: u64) {
    TOTAL[c as usize].fetch_add(v, Relaxed);
}

/// One re-arm took `ns`.
pub(super) fn note_rearm(ns: u64) {
    add(C::Rearms, 1);
    add(C::RearmNs, ns);
    REARM_MAX.fetch_max(ns, Relaxed);
}

/// H32: one batch's re-arm of `n` textures took `ns`
/// (`Textures::prearm_batch`).
pub(super) fn note_rearm_batch(n: u64, ns: u64) {
    add(C::Rearms, n);
    add(C::RearmNs, ns);
    REARM_MAX.fetch_max(ns, Relaxed);
}

/// `lock(m)`, its wait counted as the walk's `lock_wait_ms`.
pub(super) fn lock_timed<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    if let Ok(g) = m.try_lock() {
        return g;
    }
    let t0 = std::time::Instant::now();
    let g = super::lock(m);
    add(C::TableWaitNs, t0.elapsed().as_nanos() as u64);
    g
}

/// Everything one reading needs: our counters, the prepares' step totals
/// (`victory_vk::tex::prep_totals`) and the pool's.
#[derive(Clone, Copy)]
struct Snap {
    c: [u64; N],
    prep: [u64; 6],
    pool: [u64; 5],
    /// H32: `victory_mem::engine::rearm_batch_totals`.
    rb: [u64; 8],
    /// H32: `victory_mem::committed::cache_totals`.
    qc: [u64; 7],
    /// H33: `victory_mem::committed::live_block_totals`.
    lb: [u64; 3],
}

impl Snap {
    fn now() -> Snap {
        Snap {
            c: std::array::from_fn(|i| TOTAL[i].load(Relaxed)),
            prep: victory_vk::tex::prep_totals(),
            pool: victory_vk::tex::pool::totals(),
            rb: victory_mem::engine::rearm_batch_totals(),
            qc: victory_mem::committed::cache_totals(),
            lb: victory_mem::committed::live_block_totals(),
        }
    }

    /// `self - before`, element by element.
    fn since(&self, before: &Snap) -> Snap {
        Snap {
            c: std::array::from_fn(|i| self.c[i].wrapping_sub(before.c[i])),
            prep: std::array::from_fn(|i| self.prep[i].wrapping_sub(before.prep[i])),
            pool: std::array::from_fn(|i| self.pool[i].wrapping_sub(before.pool[i])),
            rb: std::array::from_fn(|i| self.rb[i].wrapping_sub(before.rb[i])),
            qc: std::array::from_fn(|i| self.qc[i].wrapping_sub(before.qc[i])),
            lb: std::array::from_fn(|i| self.lb[i].wrapping_sub(before.lb[i])),
        }
    }

    fn get(&self, c: C) -> u64 {
        self.c[c as usize]
    }
}

/// The slowest call since the last line, with its own differences.
struct Max {
    ns: u64,
    d: Option<Snap>,
}

static MAX: Mutex<Max> = Mutex::new(Max { ns: 0, d: None });
/// Calls of at least 4 / 8 / 16 ms since the last line.
static SLOW: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// One walk call: begun at its start, ended (counted) when dropped.
pub(super) struct Call {
    t0: std::time::Instant,
    before: Snap,
}

impl Call {
    pub(super) fn begin() -> Call {
        Call {
            t0: std::time::Instant::now(),
            before: Snap::now(),
        }
    }
}

impl Drop for Call {
    fn drop(&mut self) {
        let ns = self.t0.elapsed().as_nanos() as u64;
        add(C::Calls, 1);
        add(C::WalkNs, ns);
        for (i, ms) in [4u64, 8, 16].into_iter().enumerate() {
            if ns >= ms * 1_000_000 {
                SLOW[i].fetch_add(1, Relaxed);
            }
        }
        {
            let mut m = super::lock(&MAX);
            if ns > m.ns {
                m.ns = ns;
                m.d = Some(Snap::now().since(&self.before));
            }
        }
        maybe_report();
    }
}

fn ms(ns: u64) -> f64 {
    ns as f64 / 1e6
}

/// The 10 s line (module docs).
fn maybe_report() {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    static LAST_MS: AtomicU64 = AtomicU64::new(0);
    static LAST: Mutex<Option<Snap>> = Mutex::new(None);
    let now = START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64
        + 1;
    let prev = LAST_MS.load(Relaxed);
    if now.saturating_sub(prev) < 10_000 {
        return;
    }
    if LAST_MS
        .compare_exchange(prev, now, Relaxed, Relaxed)
        .is_err()
    {
        return;
    }
    let snap = Snap::now();
    let d = {
        let mut last = super::lock(&LAST);
        let d = match last.as_ref() {
            Some(l) => snap.since(l),
            None => snap,
        };
        *last = Some(snap);
        d
    };
    let (max_ns, max_d) = {
        let mut m = super::lock(&MAX);
        let out = (m.ns, m.d.take());
        m.ns = 0;
        out
    };
    let slow: [u64; 3] = std::array::from_fn(|i| SLOW[i].swap(0, Relaxed));
    let rearm_max = REARM_MAX.swap(0, Relaxed);
    let max = match max_d {
        Some(m) => format!(
            "[items={} mb={:.1} batches={} turns={} rearms={} rearm_ms={:.2} prep_ms={:.2} join_wait_ms={:.2} emit_ms={:.2} collect_ms={:.2} lock_wait_ms={:.2} commit_cpu_ms={:.2} detile_cpu_ms={:.2} hash_cpu_ms={:.2} ring_cpu_ms={:.2} mid_stop={} mid_deferred={} pool_inline={}]",
            m.get(C::Uploads),
            m.get(C::Bytes) as f64 / (1u64 << 20) as f64,
            m.get(C::Batches),
            m.get(C::Turns),
            m.get(C::Rearms),
            ms(m.get(C::RearmNs)),
            ms(m.get(C::PoolNs)),
            ms(m.pool[4]),
            ms(m.get(C::EmitNs)),
            ms(m.get(C::CollectNs)),
            ms(m.get(C::TableWaitNs)),
            ms(m.prep[5]),
            ms(m.prep[4]),
            ms(m.prep[2]),
            ms(m.prep[3]),
            m.get(C::MidStops),
            m.get(C::MidDeferred),
            m.pool[3],
        ),
        None => "-".to_string(),
    };
    tracing::info!(
        calls = d.get(C::Calls),
        ms = %format_args!("{:.0}", ms(d.get(C::WalkNs))),
        max_single_ms = %format_args!("{:.2}", ms(max_ns)),
        over_4_8_16ms = %format_args!("{}/{}/{}", slow[0], slow[1], slow[2]),
        lock_wait_ms = %format_args!("{:.1}", ms(d.get(C::TableWaitNs))),
        rearms = d.get(C::Rearms),
        rearm_ms = %format_args!("{:.0}", ms(d.get(C::RearmNs))),
        rearm_max_ms = %format_args!("{:.2}", ms(rearm_max)),
        batches = d.get(C::Batches),
        turns = d.get(C::Turns),
        prep_ms = %format_args!("{:.0}", ms(d.get(C::PoolNs))),
        join_wait_ms = %format_args!("{:.1}", ms(d.pool[4])),
        commit_cpu_ms = %format_args!("{:.0}", ms(d.prep[5])),
        detile_cpu_ms = %format_args!("{:.0}", ms(d.prep[4])),
        hash_cpu_ms = %format_args!("{:.0}", ms(d.prep[2])),
        ring_cpu_ms = %format_args!("{:.0}", ms(d.prep[3])),
        emit_ms = %format_args!("{:.0}", ms(d.get(C::EmitNs))),
        collect_ms = %format_args!("{:.1}", ms(d.get(C::CollectNs))),
        n_uploads = d.get(C::Uploads),
        mb = d.get(C::Bytes) >> 20,
        mid_stops = d.get(C::MidStops),
        mid_deferred = d.get(C::MidDeferred),
        pool = %format_args!(
            "on={} calls={} shares={} by_helpers={} inline={}",
            u8::from(tex_pool_on()),
            d.pool[0],
            d.pool[1],
            d.pool[2],
            d.pool[3]
        ),
        budget_mid = budget_mid_on(),
        rb = %format_args!(
            "calls={} ids={} no_protect={} try_ok={} busy_deferred={} waited={} wait_ms={:.1} ops={}",
            d.rb[0],
            d.rb[1],
            d.rb[2],
            d.rb[3],
            d.rb[4],
            d.rb[5],
            ms(d.rb[6]),
            d.rb[7]
        ),
        qc = %format_args!(
            "on={} hits={} admitted={} refused_gen={} refused_inflight={} refused_untracked={} refused_unbracketed={} invalidations={} spans={}",
            u8::from(victory_mem::committed::cache_enabled()),
            d.qc[0],
            d.qc[1],
            d.qc[2],
            d.qc[3],
            d.qc[4],
            d.qc[5],
            d.qc[6],
            victory_mem::committed::verified_spans()
        ),
        // H33: `XMemAllocDefault`'s Rust-heap blocks noted live (table hits).
        live = %format_args!(
            "on={} noted={} mb={} forgotten={}",
            u8::from(victory_mem::committed::live_blocks_enabled()),
            d.lb[0],
            d.lb[1] >> 20,
            d.lb[2]
        ),
        max = %max,
        "vk h31 tex_hook: the texture walk on vk-pipe-submit (10 s; *_cpu_ms summed over threads; max = the slowest call's parts)"
    );
}
