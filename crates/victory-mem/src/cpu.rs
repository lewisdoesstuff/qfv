//! Dynamic CPU thread-pool sizing: one [`Topology`] of the host, and one
//! formula per scaled pool ([`Pool`]) from it.
//!
//! Every pool that used to be a constant sized for a 6-core/12-thread
//! Ryzen 5 5600X is sized here from the host's shape. On `L <= 12` (<= 6
//! physical cores), high-priority fork-join burst pools ([`Pool::VkPar`],
//! [`Pool::Sync`], [`Pool::TexPar`], [`Pool::Push`]) are capped at `4`
//! threads so 6 workers cannot simultaneously preempt all 6 physical cores
//! (`#3243`); `L >= 16` stays unchanged, and explicit env overrides always win.
//!
//! **Inputs** ([`Topology`]): `L` process-visible logical processors, `C`
//! physical cores of the best class, `H` of those under the home cache
//! domain, the number of cache domains, whether they are unequal (an X3D
//! part: one big-cache CCD), and `BG` the logical processors the background
//! may use. `victory-gpu::cores` [`publish`]es it once at start (the
//! topology model lives there); a process that never does gets
//! [`Topology::fallback`] from `available_parallelism`.
//!
//! **Derived**: `stream = C.clamp(burst_min, burst_max)` (3..=12 by default;
//! on an asymmetric host also at most `H + 2`: the threads past the home
//! domain's cores run on the slow side) and `home = stream.min(H)`.
//!
//! | pool | formula |
//! |---|---|
//! | [`Pool::VkPar`] | `(stream + 1).min(4)` on `L <= 12`, else `stream + 1` |
//! | [`Pool::Sync`] | `home.min(4)` on `L <= 12`, else `home` |
//! | [`Pool::SyncJoin`] | `(Sync - 1).clamp(1, 15)` |
//! | [`Pool::HeapSync`] | `(Sync / 3).clamp(2, 4)` |
//! | [`Pool::TexPar`] | `stream.min(4)` on `L <= 12`, else `stream` |
//! | [`Pool::Push`] | `stream.min(4)` on `L <= 12`, else `stream` |
//! | [`Pool::ReleaseHelpers`] | `(Push - 1).clamp(1, 31)` |
//! | [`Pool::MipStage`] | `(stream / 2).clamp(2, 4)` |
//! | [`Pool::Compile`] | `(BG - 2).clamp(4, 16)` |
//! | [`Pool::WarmCompile`] | `L.clamp(4, 24)` |
//! | [`Pool::DstorageWorkers`] | `BG.min(C.max(L/2)).clamp(4, 6)` on `L <= 12`, else `BG.clamp(4, 16)` |
//! | [`Pool::DstorageActiveMax`] | `((2C + 1) / 3).clamp(3, 8)` |
//!
//! A pool's own environment switch ([`Pool::env`]) wins over its formula.
//! `VICTORY_CPU_TOPOLOGY=lps=32,cores=16,home=8,domains=2,asym=1[,bg=16]`
//! overrides the host's shape (keys left out keep the host's), for trying a
//! bigger machine's sizes on this one; `VICTORY_CPU_BURST_MIN` /
//! `VICTORY_CPU_BURST_MAX` move the `stream` bounds.
//!
//! The formulas are pure ([`compute`]): the tests run them over every
//! topology without touching global state.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

/// The shape of the host, as far as the pools care.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Topology {
    /// Logical processors the process may run on (`L`).
    pub lps: usize,
    /// Physical cores of the best efficiency class (`C`).
    pub fast_cores: usize,
    /// Of those, the cores under the home cache domain (`H`).
    pub home_cores: usize,
    /// Last-level cache domains.
    pub domains: usize,
    /// More than one domain, with unequal caches (an X3D part).
    pub asym: bool,
    /// Logical processors the background roles may run on (`BG`).
    pub bg_lps: usize,
}

impl Topology {
    /// What a process that never published knows: `available_parallelism`
    /// logical processors, half of them cores from 8 up (SMT), one domain.
    pub fn fallback() -> Topology {
        let lps = std::thread::available_parallelism().map_or(8, |n| n.get());
        Topology::from_lps(lps)
    }

    /// The fallback shape for `lps` logical processors.
    pub fn from_lps(lps: usize) -> Topology {
        let lps = lps.max(1);
        let cores = if lps >= 8 { lps / 2 } else { lps };
        Topology {
            lps,
            fast_cores: cores,
            home_cores: cores,
            domains: 1,
            asym: false,
            bg_lps: lps,
        }
    }

    /// Every count at least 1, cores within logical processors, home within
    /// cores, background within logical processors.
    pub fn normalized(mut self) -> Topology {
        self.lps = self.lps.max(1);
        self.fast_cores = self.fast_cores.clamp(1, self.lps);
        self.home_cores = self.home_cores.clamp(1, self.fast_cores);
        self.domains = self.domains.max(1);
        self.bg_lps = self.bg_lps.clamp(1, self.lps);
        self
    }

    /// `base` with the keys of `s` replaced. `s` is
    /// `key=value[,key=value...]` with keys `lps`, `cores`, `home`,
    /// `domains`, `asym` (`0`/`1`) and `bg`; `bg` left out follows `lps`
    /// when that is given (else stays the host's). An unknown key, a value
    /// that is not a number, or a zero count is an error and nothing of `s`
    /// is applied.
    pub fn with_override(base: &Topology, s: &str) -> Result<Topology, String> {
        let mut t = *base;
        let (mut saw_lps, mut saw_bg) = (false, false);
        let mut any = false;
        for part in s.split(',') {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }
            let Some((k, v)) = part.split_once('=') else {
                return Err(format!("`{part}`: not key=value"));
            };
            let (k, v) = (k.trim(), v.trim());
            let n: usize = v.parse().map_err(|_| format!("`{k}={v}`: not a number"))?;
            let count = |n: usize| {
                if n == 0 {
                    Err(format!("`{k}=0`: must be at least 1"))
                } else {
                    Ok(n)
                }
            };
            match k {
                "lps" => {
                    t.lps = count(n)?;
                    saw_lps = true;
                }
                "cores" => t.fast_cores = count(n)?,
                "home" => t.home_cores = count(n)?,
                "domains" => t.domains = count(n)?,
                "asym" => match n {
                    0 => t.asym = false,
                    1 => t.asym = true,
                    _ => return Err(format!("`asym={v}`: 0 or 1")),
                },
                "bg" => {
                    t.bg_lps = count(n)?;
                    saw_bg = true;
                }
                _ => return Err(format!("`{k}`: unknown key")),
            }
            any = true;
        }
        if !any {
            return Err("empty".to_string());
        }
        if saw_lps && !saw_bg {
            t.bg_lps = t.lps;
        }
        Ok(t.normalized())
    }
}

/// A pool whose width is sized here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pool {
    /// `vk-par` workers (`release::run_parallel`), the fork-join of the
    /// release's hash, fills, copies and the texture prepare.
    VkPar,
    /// Threads of the descriptor sync (the submit thread and its helpers).
    Sync,
    /// Workers of the sync's join pool (`vk-sync-join`).
    SyncJoin,
    /// Background descriptor-sync threads (`vk-heap-sync`).
    HeapSync,
    /// Threads preparing a texture batch, and the nested detile/hash.
    TexPar,
    /// Threads of the release's push (hash, copy).
    Push,
    /// Helpers of the release's claimed fork-join (`vk-rel`).
    ReleaseHelpers,
    /// Residency's mip staging workers (`vk-mip-stage`).
    MipStage,
    /// Pipeline compile workers (`vk-pipeline`).
    Compile,
    /// The pipeline warm's compile workers.
    WarmCompile,
    /// DirectStorage workers.
    DstorageWorkers,
    /// DirectStorage workers reading and decoding at once (`0`: no bound).
    DstorageActiveMax,
}

impl Pool {
    /// Every pool, in the order of the enum.
    pub const ALL: [Pool; 12] = [
        Pool::VkPar,
        Pool::Sync,
        Pool::SyncJoin,
        Pool::HeapSync,
        Pool::TexPar,
        Pool::Push,
        Pool::ReleaseHelpers,
        Pool::MipStage,
        Pool::Compile,
        Pool::WarmCompile,
        Pool::DstorageWorkers,
        Pool::DstorageActiveMax,
    ];

    /// The environment switch that sets this pool's width (`None`: only the
    /// formula, or the pool it follows).
    pub fn env(&self) -> Option<&'static str> {
        Some(match self {
            Pool::VkPar => "VICTORY_VK_PAR_THREADS",
            Pool::Sync => "VICTORY_VK_SYNC_THREADS",
            Pool::SyncJoin => return None,
            Pool::HeapSync => "VICTORY_VK_SYNC_BG_THREADS",
            Pool::TexPar => "VICTORY_VK_TEX_PAR_THREADS",
            Pool::Push => "VICTORY_VK_PUSH_THREADS",
            Pool::ReleaseHelpers => "VICTORY_VK_W28B_HELPERS",
            Pool::MipStage => "VICTORY_VK_MIP_STAGE_THREADS",
            Pool::Compile => "VICTORY_VK_COMPILE_THREADS",
            // The warm shares the compile switch (`victory warm` sets it
            // from `--jobs`).
            Pool::WarmCompile => "VICTORY_VK_COMPILE_THREADS",
            Pool::DstorageWorkers => "VICTORY_DSTORAGE_WORKERS",
            Pool::DstorageActiveMax => "VICTORY_DSTORAGE_ACTIVE_MAX",
        })
    }

    /// A short name, for the log.
    pub fn name(&self) -> &'static str {
        match self {
            Pool::VkPar => "vk_par",
            Pool::Sync => "sync",
            Pool::SyncJoin => "sync_join",
            Pool::HeapSync => "heap_sync",
            Pool::TexPar => "tex_par",
            Pool::Push => "push",
            Pool::ReleaseHelpers => "release_helpers",
            Pool::MipStage => "mip_stage",
            Pool::Compile => "compile",
            Pool::WarmCompile => "warm_compile",
            Pool::DstorageWorkers => "dstorage_workers",
            Pool::DstorageActiveMax => "dstorage_active_max",
        }
    }

    /// What the environment switch's value `v` means for this pool, as each
    /// switch always read it (`None`: the value is refused, the formula
    /// stands).
    pub fn accept_env(&self, v: usize) -> Option<usize> {
        match self {
            Pool::VkPar => Some(v.clamp(1, 64)),
            Pool::Sync => (v >= 1).then_some(v),
            Pool::SyncJoin => None,
            Pool::HeapSync => Some(v.min(4)),
            Pool::TexPar => Some(v.max(1)),
            Pool::Push => Some(v.max(1)),
            Pool::ReleaseHelpers => Some(v.clamp(1, 31)),
            Pool::MipStage => Some(v.clamp(1, 16)),
            Pool::Compile => (v > 0).then_some(v),
            Pool::WarmCompile => Some(v.max(1)),
            Pool::DstorageWorkers => (1..=64).contains(&v).then_some(v),
            Pool::DstorageActiveMax => Some(v),
        }
    }
}

/// The default `stream` bounds.
pub const BURST_DEFAULT: (usize, usize) = (3, 12);

/// `(min, max)` of `stream` (`VICTORY_CPU_BURST_MIN` / `VICTORY_CPU_BURST_MAX`;
/// default `3..=12`; a max below the min is the min).
pub fn burst_bounds() -> (usize, usize) {
    static B: OnceLock<(usize, usize)> = OnceLock::new();
    *B.get_or_init(|| {
        let get = |name: &str, default: usize| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .filter(|&n| n >= 1)
                .unwrap_or(default)
        };
        let min = get("VICTORY_CPU_BURST_MIN", BURST_DEFAULT.0);
        let max = get("VICTORY_CPU_BURST_MAX", BURST_DEFAULT.1).max(min);
        (min, max)
    })
}

/// `stream`: the width of a burst of fork-join work.
fn stream(t: &Topology, b: (usize, usize)) -> usize {
    let s = t.fast_cores.max(1).clamp(b.0.max(1), b.1.max(b.0.max(1)));
    if t.asym {
        s.min(t.home_cores.max(1) + 2)
    } else {
        s
    }
}

/// `pool`'s width from the formula at topology `t` and `stream` bounds `b`;
/// `dep` gives the width of the pool `pool` follows (`Sync`, `Push`), which
/// an environment switch may have moved.
fn formula(t: &Topology, b: (usize, usize), pool: Pool, dep: &dyn Fn(Pool) -> usize) -> usize {
    let stream = stream(t, b);
    let home = stream.min(t.home_cores.max(1));
    // On <= 12 LPs (6c/12t and smaller), cap high-priority fork-join burst
    // pools to 4 threads so 6 workers cannot simultaneously preempt all 6
    // physical cores (#3243). Larger CPUs (>= 16 LPs) stay unchanged, and
    // explicit env overrides are applied before `formula` in `threads()`.
    let cap_small = |n: usize| if t.lps <= 12 { n.min(4) } else { n };
    match pool {
        Pool::VkPar => cap_small(stream + 1),
        Pool::Sync => cap_small(home),
        Pool::SyncJoin => dep(Pool::Sync).saturating_sub(1).clamp(1, 15),
        Pool::HeapSync => (dep(Pool::Sync) / 3).clamp(2, 4),
        Pool::TexPar => cap_small(stream),
        Pool::Push => cap_small(stream),
        Pool::ReleaseHelpers => dep(Pool::Push).saturating_sub(1).clamp(1, 31),
        Pool::MipStage => (stream / 2).clamp(2, 4),
        Pool::Compile => t.bg_lps.saturating_sub(2).clamp(4, 16),
        Pool::WarmCompile => t.lps.clamp(4, 24),
        Pool::DstorageWorkers => {
            if t.lps <= 12 {
                t.bg_lps.min(t.fast_cores.max(t.lps / 2)).clamp(4, 6)
            } else {
                t.bg_lps.clamp(4, 16)
            }
        }
        Pool::DstorageActiveMax => ((2 * t.fast_cores + 1) / 3).clamp(3, 8),
    }
}

/// `pool`'s width at topology `t` with the default `stream` bounds, from the
/// formulas alone (no environment, no global state).
pub fn compute(t: &Topology, pool: Pool) -> usize {
    compute_with(t, pool, BURST_DEFAULT)
}

/// [`compute`] with `stream` bounds `b`.
pub fn compute_with(t: &Topology, pool: Pool, b: (usize, usize)) -> usize {
    formula(t, b, pool, &|p| compute_with(t, p, b))
}

static TOPO: OnceLock<Topology> = OnceLock::new();
/// Set once something read the topology before [`publish`] (a pool sized
/// from the fallback).
static EARLY: AtomicBool = AtomicBool::new(false);

/// `VICTORY_CPU_TOPOLOGY` applied to `t` (a bad value is said once and
/// ignored).
fn with_env(t: Topology) -> Topology {
    let t = t.normalized();
    let Ok(v) = std::env::var("VICTORY_CPU_TOPOLOGY") else {
        return t;
    };
    match Topology::with_override(&t, &v) {
        Ok(over) => over,
        Err(e) => {
            eprintln!("victory-mem: VICTORY_CPU_TOPOLOGY ignored: {e}");
            t
        }
    }
}

/// Sets the host's topology; the first caller wins (`false`: already set,
/// by an earlier `publish` or by a pool sized before it). `VICTORY_CPU_TOPOLOGY`
/// overrides what is published.
pub fn publish(t: Topology) -> bool {
    TOPO.set(with_env(t)).is_ok()
}

/// The host's topology: what was published, else (and fixed from then on)
/// the fallback, with `VICTORY_CPU_TOPOLOGY` applied either way.
pub fn topology() -> &'static Topology {
    TOPO.get_or_init(|| {
        EARLY.store(true, Ordering::Relaxed);
        with_env(Topology::fallback())
    })
}

/// Whether the topology was read before [`publish`] (an init-order mistake:
/// pools sized from the fallback). The pools sized so are the ones to move
/// behind `victory_gpu::cores`'s init.
pub fn sized_before_publish() -> bool {
    EARLY.load(Ordering::Relaxed)
}

/// `pool`'s memo.
fn cell(pool: Pool) -> &'static OnceLock<usize> {
    static CELLS: [OnceLock<usize>; Pool::ALL.len()] = [const { OnceLock::new() }; Pool::ALL.len()];
    &CELLS[Pool::ALL.iter().position(|&p| p == pool).unwrap_or(0)]
}

fn env_value(pool: Pool) -> Option<usize> {
    let name = pool.env()?;
    let v = std::env::var(name).ok()?;
    pool.accept_env(v.trim().parse().ok()?)
}

/// `pool`'s width: its environment switch if set, else its formula at the
/// host's topology. Fixed at the first call.
pub fn threads(pool: Pool) -> usize {
    *cell(pool).get_or_init(|| {
        if let Some(n) = env_value(pool) {
            return n;
        }
        let t = topology();
        if !cfg!(test) && sized_before_publish() {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Ordering::Relaxed) {
                eprintln!(
                    "victory-mem: cpu::threads({}) sized before cpu::publish: the host's \
                     topology was not known yet (fallback {} logical processors)",
                    pool.name(),
                    t.lps
                );
            }
        }
        formula(t, burst_bounds(), pool, &threads)
    })
}

/// Threads for `items` units of work in a fork-join of at most `width`
/// threads: every unit up to 6 gets its own thread (as the constant 6 pools
/// always did), and past that one more thread per `grain` units. At
/// `width <= 6` this is `width.min(items)`, whatever the grain.
pub fn par_threads(items: usize, grain: usize, width: usize) -> usize {
    width.min(items.min(6).max(items / grain.max(1)))
}

/// Pages a parallel descriptor sync's thread takes at once from the shared
/// cursor (`VICTORY_VK_SYNC_CHUNK` wins): `32 / sync_threads`, 1 to 4, so
/// that `threads * chunk` stays within the 32 page-pairs the 64 shard locks
/// of `vkdesc` stripe over (6 threads: 4 pages, 12 threads: 2).
pub fn shard_chunk(sync_threads: usize) -> usize {
    let env = std::env::var("VICTORY_VK_SYNC_CHUNK").ok();
    shard_chunk_with(sync_threads, env.as_deref())
}

/// [`shard_chunk`] with the switch's value given.
pub fn shard_chunk_with(sync_threads: usize, env: Option<&str>) -> usize {
    if let Some(n) = env.and_then(|v| v.trim().parse::<usize>().ok()) {
        return n.clamp(1, 64);
    }
    (32 / sync_threads.max(1)).clamp(1, 4)
}

/// What [`threads`] gives (or will give, if the environment stays as it is)
/// for `pool`, without fixing it: the startup line must not size a pool
/// before its own switch is set (`victory warm` sets the compile threads
/// after the logs start).
fn preview(pool: Pool) -> usize {
    if let Some(n) = cell(pool).get() {
        return *n;
    }
    env_value(pool).unwrap_or_else(|| formula(topology(), burst_bounds(), pool, &preview))
}

/// One line for the log: the topology and every pool's width and where it
/// came from (`env`, or `formula`). Fixes no pool.
pub fn startup_line() -> String {
    use std::fmt::Write as _;
    let t = topology();
    let b = burst_bounds();
    let mut s = format!(
        "cpu pools: lps {} cores {} home {} domains {} asym {} bg {} burst {}..{}{}{} |",
        t.lps,
        t.fast_cores,
        t.home_cores,
        t.domains,
        u8::from(t.asym),
        t.bg_lps,
        b.0,
        b.1,
        if std::env::var_os("VICTORY_CPU_TOPOLOGY").is_some() {
            " (VICTORY_CPU_TOPOLOGY)"
        } else {
            ""
        },
        if sized_before_publish() {
            " (fallback: not published)"
        } else {
            ""
        },
    );
    for p in Pool::ALL {
        let src = if env_value(p).is_some() {
            "env"
        } else {
            "formula"
        };
        let _ = write!(s, " {} {} ({src})", p.name(), preview(p));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn topo(
        lps: usize,
        cores: usize,
        home: usize,
        domains: usize,
        asym: bool,
        bg: usize,
    ) -> Topology {
        Topology {
            lps,
            fast_cores: cores,
            home_cores: home,
            domains,
            asym,
            bg_lps: bg,
        }
    }

    /// Widths in [`Pool::ALL`] order.
    fn row(t: &Topology) -> [usize; 12] {
        std::array::from_fn(|i| compute(t, Pool::ALL[i]))
    }

    // Order: VkPar, Sync, SyncJoin, HeapSync, TexPar, Push, ReleaseHelpers,
    // MipStage, Compile, WarmCompile, DstorageWorkers, DstorageActiveMax.

    #[test]
    fn every_pool_at_12t_is_capped_for_six_cores() {
        let t = topo(12, 6, 6, 1, false, 12);
        assert_eq!(compute(&t, Pool::VkPar), 4, "vk-par capped to 4 on <= 12T");
        assert_eq!(compute(&t, Pool::Sync), 4, "VICTORY_VK_SYNC_THREADS 4");
        assert_eq!(compute(&t, Pool::SyncJoin), 3, "sync-join: 4 - 1");
        assert_eq!(
            compute(&t, Pool::HeapSync),
            2,
            "VICTORY_VK_SYNC_BG_THREADS 2"
        );
        assert_eq!(compute(&t, Pool::TexPar), 4, "VICTORY_VK_TEX_PAR_THREADS 4");
        assert_eq!(compute(&t, Pool::Push), 4, "VICTORY_VK_PUSH_THREADS 4");
        assert_eq!(
            compute(&t, Pool::ReleaseHelpers),
            3,
            "VICTORY_VK_W28B_HELPERS 3"
        );
        assert_eq!(compute(&t, Pool::MipStage), 3, "3 mip stage workers");
        assert_eq!(compute(&t, Pool::Compile), 10, "available - 2");
        assert_eq!(compute(&t, Pool::WarmCompile), 12, "available");
        assert_eq!(
            compute(&t, Pool::DstorageWorkers),
            6,
            "capped to physical cores on 6c/12t to prevent oversubscription"
        );
        assert_eq!(compute(&t, Pool::DstorageActiveMax), 4, "ACTIVE_MAX 4");
    }

    #[test]
    fn fork_join_pools_capped_at_4_on_small_cpus_and_unchanged_above_12() {
        // <= 12 LPs: VkPar, Sync, TexPar, Push capped at 4 (and home < 4 still respected).
        let six_core = topo(12, 6, 6, 1, false, 12);
        for p in [Pool::VkPar, Pool::Sync, Pool::TexPar, Pool::Push] {
            assert_eq!(compute(&six_core, p), 4, "12T: {p:?}");
        }
        assert_eq!(compute(&six_core, Pool::SyncJoin), 3);
        assert_eq!(compute(&six_core, Pool::ReleaseHelpers), 3);

        // 2x3-core CCX (Ryzen 5 2600): Sync stays at home=3, Push/VkPar/TexPar cap at 4.
        let ccx = topo(12, 6, 3, 2, false, 6);
        assert_eq!(compute(&ccx, Pool::Sync), 3);
        assert_eq!(compute(&ccx, Pool::SyncJoin), 2);
        assert_eq!(compute(&ccx, Pool::Push), 4);
        assert_eq!(compute(&ccx, Pool::VkPar), 4);
        assert_eq!(compute(&ccx, Pool::TexPar), 4);

        // >= 16 LPs: unchanged.
        let eight_core = topo(16, 8, 8, 1, false, 14);
        assert_eq!(compute(&eight_core, Pool::VkPar), 9);
        assert_eq!(compute(&eight_core, Pool::Sync), 8);
        assert_eq!(compute(&eight_core, Pool::SyncJoin), 7);
        assert_eq!(compute(&eight_core, Pool::TexPar), 8);
        assert_eq!(compute(&eight_core, Pool::Push), 8);
        assert_eq!(compute(&eight_core, Pool::ReleaseHelpers), 7);

        // Explicit env overrides above 4 remain accepted on all pools.
        assert_eq!(Pool::VkPar.accept_env(7), Some(7));
        assert_eq!(Pool::Sync.accept_env(6), Some(6));
        assert_eq!(Pool::Push.accept_env(6), Some(6));
        assert_eq!(Pool::TexPar.accept_env(6), Some(6));
    }

    #[test]
    fn the_tables() {
        let rows: [(&str, Topology, usize, usize, [usize; 12]); 8] = [
            // (name, topology, stream, home, widths)
            (
                "8T",
                topo(8, 4, 4, 1, false, 8),
                4,
                4,
                [4, 4, 3, 2, 4, 4, 3, 2, 6, 8, 4, 3],
            ),
            (
                "12T",
                topo(12, 6, 6, 1, false, 12),
                6,
                6,
                [4, 4, 3, 2, 4, 4, 3, 3, 10, 12, 6, 4],
            ),
            (
                "16T",
                topo(16, 8, 8, 1, false, 14),
                8,
                8,
                [9, 8, 7, 2, 8, 8, 7, 4, 12, 16, 14, 5],
            ),
            (
                "24T two alike CCDs",
                topo(24, 12, 6, 2, false, 12),
                12,
                6,
                [13, 6, 5, 2, 12, 12, 11, 4, 10, 24, 12, 8],
            ),
            (
                "32T X3D",
                topo(32, 16, 8, 2, true, 16),
                10,
                8,
                [11, 8, 7, 2, 10, 10, 9, 4, 14, 24, 16, 8],
            ),
            // A 12900K: 8 P cores (SMT) + 8 E cores, one cache; the
            // background goes to the E cores.
            (
                "24T hybrid P/E",
                topo(24, 8, 8, 1, false, 8),
                8,
                8,
                [9, 8, 7, 2, 8, 8, 7, 4, 6, 24, 8, 5],
            ),
            // Small hosts.
            (
                "4T",
                topo(4, 4, 4, 1, false, 4),
                4,
                4,
                [4, 4, 3, 2, 4, 4, 3, 2, 4, 4, 4, 3],
            ),
            (
                "6T",
                topo(6, 6, 6, 1, false, 6),
                6,
                6,
                [4, 4, 3, 2, 4, 4, 3, 3, 4, 6, 6, 4],
            ),
        ];
        for (name, t, stream_w, home_w, want) in rows {
            assert_eq!(stream(&t, BURST_DEFAULT), stream_w, "{name}: stream");
            assert_eq!(
                stream(&t, BURST_DEFAULT).min(t.home_cores),
                home_w,
                "{name}: home"
            );
            assert_eq!(row(&t), want, "{name}");
        }
    }

    #[test]
    fn stream_and_home_follow_the_bounds() {
        let t = topo(32, 16, 8, 2, true, 16);
        // Burst bounds move stream; the asymmetric cap (home + 2) still holds.
        assert_eq!(stream(&t, (3, 12)), 10);
        assert_eq!(stream(&t, (3, 8)), 8);
        assert_eq!(stream(&t, (12, 16)), 10);
        // Symmetric: the bounds alone.
        let t = topo(32, 16, 16, 1, false, 32);
        assert_eq!(stream(&t, (3, 12)), 12);
        assert_eq!(stream(&t, (3, 16)), 16);
        assert_eq!(stream(&t, (20, 24)), 20);
        // A min above the max (bad environment) is the min.
        assert_eq!(stream(&t, (9, 4)), 9);
        // compute_with passes the bounds through every dependent pool.
        assert_eq!(compute_with(&t, Pool::Push, (3, 16)), 16);
        assert_eq!(compute_with(&t, Pool::ReleaseHelpers, (3, 16)), 15);
        let wide = topo(128, 64, 64, 1, false, 128);
        assert_eq!(compute_with(&wide, Pool::Push, (3, 40)), 40);
        assert_eq!(compute_with(&wide, Pool::ReleaseHelpers, (3, 40)), 31);
    }

    #[test]
    fn dependent_pools_follow_what_they_depend_on() {
        for lps in [2usize, 4, 6, 8, 12, 16, 24, 32, 48, 64, 128] {
            let t = Topology::from_lps(lps).normalized();
            assert_eq!(
                compute(&t, Pool::SyncJoin),
                compute(&t, Pool::Sync).saturating_sub(1).clamp(1, 15),
                "{lps}"
            );
            assert_eq!(
                compute(&t, Pool::ReleaseHelpers),
                compute(&t, Pool::Push).saturating_sub(1).clamp(1, 31),
                "{lps}"
            );
            for p in Pool::ALL {
                assert!(compute(&t, p) >= 1, "{lps}: {p:?}");
            }
            // The widths never pass what the formulas bound them by.
            assert!(compute(&t, Pool::VkPar) <= 13, "{lps}");
            assert!(compute(&t, Pool::Push) <= 12, "{lps}");
            assert!(compute(&t, Pool::Compile) <= 16, "{lps}");
            assert!(compute(&t, Pool::DstorageWorkers) <= 16, "{lps}");
            assert!(compute(&t, Pool::DstorageActiveMax) <= 8, "{lps}");
        }
    }

    #[test]
    fn dstorage_workers_capped_on_six_core_and_smaller_cpus() {
        // 4c/8t (e.g. i3 / Ryzen 3): 4 workers (matches physical cores).
        assert_eq!(
            compute(&topo(8, 4, 4, 1, false, 8), Pool::DstorageWorkers),
            4
        );
        // 6c/12t 1-CCD (Ryzen 5 5600X): 6 workers instead of 12.
        assert_eq!(
            compute(&topo(12, 6, 6, 1, false, 12), Pool::DstorageWorkers),
            6
        );
        // 6c/12t 2-CCX (Ryzen 5 2600, bg on CCX1): 6 workers.
        assert_eq!(
            compute(&topo(12, 6, 3, 2, false, 6), Pool::DstorageWorkers),
            6
        );
        // 2P+8E hybrid (12 LPs, bg on 8 E-cores): capped at 6.
        assert_eq!(
            compute(&topo(12, 2, 2, 1, false, 8), Pool::DstorageWorkers),
            6
        );
        // 8c/16t+ unchanged (uses bg_lps clamped to 4..=16).
        assert_eq!(
            compute(&topo(16, 8, 8, 1, false, 14), Pool::DstorageWorkers),
            14
        );
        assert_eq!(
            compute(&topo(24, 12, 6, 2, false, 12), Pool::DstorageWorkers),
            12
        );
        assert_eq!(
            compute(&topo(32, 16, 8, 2, true, 16), Pool::DstorageWorkers),
            16
        );
    }

    #[test]
    fn fallback_shape() {
        assert_eq!(Topology::from_lps(12), topo(12, 6, 6, 1, false, 12));
        assert_eq!(Topology::from_lps(8), topo(8, 4, 4, 1, false, 8));
        assert_eq!(Topology::from_lps(6), topo(6, 6, 6, 1, false, 6));
        assert_eq!(Topology::from_lps(4), topo(4, 4, 4, 1, false, 4));
        assert_eq!(Topology::from_lps(0), topo(1, 1, 1, 1, false, 1));
        let t = Topology::fallback();
        assert!(t.lps >= 1 && t.fast_cores >= 1 && t.home_cores == t.fast_cores);
    }

    #[test]
    fn env_names() {
        assert_eq!(Pool::VkPar.env(), Some("VICTORY_VK_PAR_THREADS"));
        assert_eq!(Pool::Sync.env(), Some("VICTORY_VK_SYNC_THREADS"));
        assert_eq!(Pool::SyncJoin.env(), None);
        assert_eq!(Pool::HeapSync.env(), Some("VICTORY_VK_SYNC_BG_THREADS"));
        assert_eq!(Pool::TexPar.env(), Some("VICTORY_VK_TEX_PAR_THREADS"));
        assert_eq!(Pool::Push.env(), Some("VICTORY_VK_PUSH_THREADS"));
        assert_eq!(Pool::ReleaseHelpers.env(), Some("VICTORY_VK_W28B_HELPERS"));
        assert_eq!(Pool::MipStage.env(), Some("VICTORY_VK_MIP_STAGE_THREADS"));
        assert_eq!(Pool::Compile.env(), Some("VICTORY_VK_COMPILE_THREADS"));
        assert_eq!(Pool::WarmCompile.env(), Some("VICTORY_VK_COMPILE_THREADS"));
        assert_eq!(
            Pool::DstorageWorkers.env(),
            Some("VICTORY_DSTORAGE_WORKERS")
        );
        assert_eq!(
            Pool::DstorageActiveMax.env(),
            Some("VICTORY_DSTORAGE_ACTIVE_MAX")
        );
    }

    #[test]
    fn env_values_read_as_each_switch_always_did() {
        // Sync: at least 1, else refused.
        assert_eq!(Pool::Sync.accept_env(0), None);
        assert_eq!(Pool::Sync.accept_env(12), Some(12));
        // Heap sync: 0 turns it off, at most 4.
        assert_eq!(Pool::HeapSync.accept_env(0), Some(0));
        assert_eq!(Pool::HeapSync.accept_env(9), Some(4));
        // Compile: refused at 0; the warm reads 0 as 1.
        assert_eq!(Pool::Compile.accept_env(0), None);
        assert_eq!(Pool::WarmCompile.accept_env(0), Some(1));
        // Dstorage workers: 1 to 64, else refused; the active bound: 0 allowed.
        assert_eq!(Pool::DstorageWorkers.accept_env(0), None);
        assert_eq!(Pool::DstorageWorkers.accept_env(65), None);
        assert_eq!(Pool::DstorageWorkers.accept_env(64), Some(64));
        assert_eq!(Pool::DstorageActiveMax.accept_env(0), Some(0));
        assert_eq!(Pool::SyncJoin.accept_env(3), None);
    }

    #[test]
    fn override_full_and_partial() {
        let base = topo(12, 6, 6, 1, false, 12);
        let t = Topology::with_override(&base, "lps=32,cores=16,home=8,domains=2,asym=1").unwrap();
        assert_eq!(
            t,
            topo(32, 16, 8, 2, true, 32),
            "bg follows lps when not given"
        );
        let t = Topology::with_override(&base, "lps=32,cores=16,home=8,domains=2,asym=1,bg=16")
            .unwrap();
        assert_eq!(t, topo(32, 16, 8, 2, true, 16));
        // Partial: the rest is the host's.
        let t = Topology::with_override(&base, "cores=4").unwrap();
        assert_eq!(t, topo(12, 4, 4, 1, false, 12), "home clamped to cores");
        let t = Topology::with_override(&base, "bg=6, domains=2").unwrap();
        assert_eq!(t, topo(12, 6, 6, 2, false, 6));
        let t = Topology::with_override(&base, " home = 3 ,").unwrap();
        assert_eq!(t.home_cores, 3);
        // Cores above lps and bg above lps are pulled in.
        let t = Topology::with_override(&base, "lps=4,cores=9,bg=20").unwrap();
        assert_eq!(t, topo(4, 4, 4, 1, false, 4));
        // The 32T override gives the table's X3D row.
        let t = Topology::with_override(&base, "lps=32,cores=16,home=8,domains=2,asym=1,bg=16")
            .unwrap();
        assert_eq!(row(&t), [11, 8, 7, 2, 10, 10, 9, 4, 14, 24, 16, 8]);
    }

    #[test]
    fn override_invalid_is_refused_whole() {
        let base = topo(12, 6, 6, 1, false, 12);
        for bad in [
            "",
            " , ",
            "lps",
            "lps=",
            "lps=x",
            "lps=-1",
            "lps=0",
            "cores=0",
            "home=0",
            "domains=0",
            "bg=0",
            "asym=2",
            "asym=yes",
            "threads=4",
            "lps=16,bogus=1",
            "lps=16;cores=8",
        ] {
            assert!(Topology::with_override(&base, bad).is_err(), "{bad:?}");
        }
        // A bad key after a good one applies nothing (the caller keeps the
        // host's).
        assert!(Topology::with_override(&base, "lps=16,bogus=1").is_err());
    }

    #[test]
    fn par_threads_at_6_or_fewer_is_width_min_items() {
        for width in 0..=6usize {
            for items in [0usize, 1, 2, 3, 5, 6, 7, 11, 12, 13, 64, 1000, 1 << 20] {
                for grain in [0usize, 1, 2, 4, 8, 256, 1 << 19] {
                    assert_eq!(
                        par_threads(items, grain, width),
                        width.min(items),
                        "items {items} grain {grain} width {width}"
                    );
                }
            }
        }
    }

    #[test]
    fn par_threads_past_6_wants_a_grain_each() {
        // 4 stripes an extra thread, width 12.
        assert_eq!(par_threads(0, 4, 12), 0);
        assert_eq!(par_threads(3, 4, 12), 3);
        assert_eq!(par_threads(6, 4, 12), 6);
        assert_eq!(par_threads(16, 4, 12), 6, "16/4 = 4 < 6");
        assert_eq!(par_threads(32, 4, 12), 8);
        assert_eq!(par_threads(48, 4, 12), 12);
        assert_eq!(par_threads(4000, 4, 12), 12, "never past the width");
        // Grain 1: every item its own thread, up to the width.
        assert_eq!(par_threads(9, 1, 12), 9);
        assert_eq!(par_threads(40, 1, 12), 12);
        // Bytes: 512 KiB an extra thread.
        let mib = 1 << 20;
        assert_eq!(par_threads(2 * mib, 512 << 10, 12), 6);
        assert_eq!(par_threads(5 * mib, 512 << 10, 12), 10);
        assert_eq!(par_threads(8 * mib, 512 << 10, 12), 12);
        // Width 0 is 0; a zero grain is 1.
        assert_eq!(par_threads(100, 4, 0), 0);
        assert_eq!(par_threads(100, 0, 12), 12);
    }

    #[test]
    fn shard_chunk_keeps_threads_times_chunk_within_32() {
        for (sync, want) in [(4, 4), (6, 4), (8, 4), (12, 2), (16, 2)] {
            assert_eq!(shard_chunk_with(sync, None), want, "sync {sync}");
        }
        assert_eq!(shard_chunk_with(1, None), 4);
        assert_eq!(shard_chunk_with(0, None), 4);
        assert_eq!(shard_chunk_with(32, None), 1);
        assert_eq!(shard_chunk_with(64, None), 1);
        for sync in 1..=32usize {
            assert!(sync * shard_chunk_with(sync, None) <= 32 || shard_chunk_with(sync, None) == 1);
        }
        // The switch wins, clamped as it always was.
        assert_eq!(shard_chunk_with(12, Some("8")), 8);
        assert_eq!(shard_chunk_with(12, Some(" 3 ")), 3);
        assert_eq!(shard_chunk_with(12, Some("0")), 1);
        assert_eq!(shard_chunk_with(12, Some("500")), 64);
        assert_eq!(
            shard_chunk_with(12, Some("x")),
            2,
            "not a number: the formula"
        );
    }
}
