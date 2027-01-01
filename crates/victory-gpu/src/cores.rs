//! Wave 29 (`VICTORY_VK_W29_CORES`, `1` by default): one CPU topology model
//! and one placement plan for the title's threads and ours.
//!
//! **Model** ([`Machine`]): the logical processors of group 0 the process
//! may run on (`GetSystemCpuSetInformation`, limited to the process's
//! affinity mask), each with its physical core, efficiency class (higher is
//! faster), scheduling class, and the last-level cache it is under
//! (`GetLogicalProcessorInformationEx`; none for a low-power core outside
//! it). The *home* domain is the largest cache the fastest cores are under
//! (a 9950X3D's V-Cache CCD; on two alike, a 5900X/7950X, the first).
//!
//! **Plan** ([`plan`]), by mode:
//! - `0`: nothing is placed and no priority is changed (the baseline: not
//!   one placement call is made).
//! - `1` (default): a whole fast core of the home domain (its last one) is
//!   kept for the submitting thread (`vk-pipe-submit`, `vk-present`); every
//!   other thread is kept off it: the title's (the process default and each
//!   unnamed thread) on every other processor, our frame helpers
//!   (`vk-heap-sync`, `vk-sync-join`, `vk-rel`, `vk-par`, ...) too (on a
//!   hybrid, the fast ones only; `VICTORY_VK_W29_HELPERS_HOME=1`: the home
//!   domain only), the background (DirectStorage, pipeline compiles, mips,
//!   texture read-back, arena resets, watchers, logs) on the other domains
//!   (a 5900X's second CCD), else the slower cores, else every processor
//!   but the submitting one. The title is not narrowed to one CCD: it needs
//!   8-10 logical processors of time at 33 ms a frame. This is
//!   sandbar 1fc813246/b869b725b's free submit core (-4.8 ms median there).
//! - `2` (experiment): a strict split where there are two cache domains or
//!   more: the title on the home domain, all of ours on the others (the
//!   submitting thread on the last core there, alone). With one domain it
//!   is mode `1`.
//!
//! In modes 1 and 2 `vk-pipe-submit`, `vk-present` and `vk-heap-sync` run
//! at `THREAD_PRIORITY_ABOVE_NORMAL` at least. Under 16 logical processors
//! no core is kept and no thread narrowed (only the background moved to
//! slower cores where there are any, and the priorities); no mask is ever
//! empty: a set that would be empty or every processor is left as it was.
//!
//! **Placement**: threads are placed by name (`SetThreadSelectedCpuSets`)
//! from the process thread list (`cpu_groups::line`, every second, a list
//! at most 30 s old) and at once for `vk-pipe-submit` (`place_current`); new
//! title threads get the process default (`SetProcessDefaultCpuSets`). What
//! each thread had (its selected sets, its priority) is kept in a registry
//! and given back when the mode goes to 0.
//!
//! **Flipping**: the mode is read at start; with
//! `VICTORY_BENCH_AB=VICTORY_VK_W29_CORES` (or `VICTORY_AB`) it flips by
//! lap: on is `VICTORY_VK_W29_CORES`'s mode (`2`, else `1`), off is `0`; a
//! thread (`victory-cores`) polls the bit every 100 ms and places every
//! registered thread again on a change. `VICTORY_CPU_PLACEMENT=reserve1`
//! (T3.6) turns this off.

use std::fmt::Write as _;

/// Below this many logical processors nothing is kept for one thread.
const SMALL: usize = 16;

/// A logical processor of group 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Lp {
    /// The CPU set id.
    pub id: u32,
    /// The logical processor number (its bit in a mask).
    pub lp: u8,
    /// The physical core (SMT siblings share it).
    pub core: u8,
    /// Efficiency class (higher is faster).
    pub class: u8,
    /// Scheduling class (higher is preferred; 0 where Windows does not say).
    pub sched: u8,
    /// The last-level cache it is under (an index into the caches).
    pub cache: Option<usize>,
}

impl Lp {
    fn bit(&self) -> u64 {
        if self.lp < 64 { 1 << self.lp } else { 0 }
    }
}

/// The machine: its logical processors and its last-level caches (the
/// processors under each, a bit each, and their bytes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Machine {
    lps: Vec<Lp>,
    caches: Vec<(u64, u32)>,
}

impl Machine {
    /// From `(id, lp, core, class, sched)` records and `(mask, bytes)`
    /// caches. With no cache known, all are under one of no size.
    pub(crate) fn of(sets: &[(u32, u8, u8, u8, u8)], caches: &[(u64, u32)]) -> Machine {
        let mut caches = caches.to_vec();
        if caches.is_empty() {
            let all = sets
                .iter()
                .filter(|s| s.1 < 64)
                .fold(0, |m, s| m | 1 << s.1);
            caches.push((all, 0));
        }
        let lps = sets
            .iter()
            .map(|&(id, lp, core, class, sched)| Lp {
                id,
                lp,
                core,
                class,
                sched,
                cache: caches.iter().position(|c| lp < 64 && c.0 >> lp & 1 != 0),
            })
            .collect();
        Machine { lps, caches }
    }

    /// Only the processors of `mask` (0, or none of them here: all).
    pub(crate) fn within(mut self, mask: u64) -> Machine {
        if mask != 0 && self.lps.iter().any(|l| l.bit() & mask != 0) {
            self.lps.retain(|l| l.bit() & mask != 0);
            for c in &mut self.caches {
                c.0 &= mask;
            }
        }
        self
    }

    fn mask(&self, keep: impl Fn(&Lp) -> bool) -> u64 {
        self.lps
            .iter()
            .filter(|l| keep(l))
            .fold(0, |m, l| m | l.bit())
    }

    pub(crate) fn all(&self) -> u64 {
        self.mask(|_| true)
    }

    fn best(&self) -> u8 {
        self.lps.iter().map(|l| l.class).max().unwrap_or(0)
    }

    /// The fastest class's processors (all where they are alike).
    fn fast(&self) -> u64 {
        let best = self.best();
        self.mask(|l| l.class == best)
    }

    fn hybrid(&self) -> bool {
        self.fast() != self.all()
    }

    fn core(&self, core: u8) -> u64 {
        self.mask(|l| l.core == core)
    }

    fn under(&self, cache: usize) -> u64 {
        self.mask(|l| l.cache == Some(cache))
    }

    /// Processors under no last-level cache (low-power cores).
    fn bare(&self) -> u64 {
        self.mask(|l| l.cache.is_none())
    }

    fn bytes(&self, cache: usize) -> u32 {
        self.caches.get(cache).map_or(0, |c| c.1)
    }

    /// The caches some processor here is under.
    fn domains(&self) -> Vec<usize> {
        let mut d: Vec<usize> = self.lps.iter().filter_map(|l| l.cache).collect();
        d.sort_unstable();
        d.dedup();
        d
    }

    fn small(&self) -> bool {
        self.lps.len() < SMALL
    }

    /// The cores all of whose processors are in `mask`.
    fn cores_in(&self, mask: u64) -> Vec<u8> {
        let mut cores: Vec<u8> = self
            .lps
            .iter()
            .filter(|l| l.bit() & mask != 0)
            .map(|l| l.core)
            .filter(|&c| self.core(c) & !mask == 0)
            .collect();
        cores.sort_unstable();
        cores.dedup();
        cores
    }

    fn first_lp(&self, cache: usize) -> u8 {
        self.lps
            .iter()
            .filter(|l| l.cache == Some(cache))
            .map(|l| l.lp)
            .min()
            .unwrap_or(0)
    }

    /// The home domain: of the caches the fastest cores are under, the
    /// largest; among those alike, the first.
    pub(crate) fn home(&self) -> Option<usize> {
        let best = self.best();
        self.domains()
            .into_iter()
            .filter(|&c| {
                self.lps
                    .iter()
                    .any(|l| l.cache == Some(c) && l.class == best)
            })
            .max_by_key(|&c| (self.bytes(c), std::cmp::Reverse(self.first_lp(c))))
    }

    /// The home domain's processors (all where there is none).
    fn home_bits(&self) -> u64 {
        self.home().map_or(self.all(), |c| self.under(c))
    }

    /// The best whole core of `mask`, fastest kind first, then the higher
    /// scheduling class, then the last (core 0 takes most interrupts).
    fn last_core(&self, mask: u64) -> Option<u8> {
        let cores = self.cores_in(mask);
        self.lps
            .iter()
            .filter(|l| cores.contains(&l.core))
            .max_by_key(|l| (l.class, l.sched, l.lp))
            .map(|l| l.core)
    }

    /// For the log: "24 logical processors on 12 cores (SMT), one class,
    /// caches 0-11 32 MB, 12-23 32 MB".
    pub(crate) fn describe(&self) -> String {
        let mut cores: Vec<u8> = self.lps.iter().map(|l| l.core).collect();
        cores.sort_unstable();
        cores.dedup();
        let smt = if self.lps.len() > cores.len() {
            "SMT"
        } else {
            "no SMT"
        };
        let kinds = if self.hybrid() {
            format!(
                "fast {} slow {}",
                processors(self.fast()),
                processors(self.all() & !self.fast())
            )
        } else {
            "one class".to_string()
        };
        let mut caches: Vec<String> = self
            .caches
            .iter()
            .filter(|c| c.0 & self.all() != 0)
            .map(|c| format!("{} {} MB", processors(c.0 & self.all()), c.1 >> 20))
            .collect();
        if self.bare() != 0 {
            caches.push(format!("{} none", processors(self.bare())));
        }
        format!(
            "{} logical processors on {} cores ({smt}), {kinds}, caches {}",
            self.lps.len(),
            cores.len(),
            caches.join(", ")
        )
    }

    /// The set ids of `mask`.
    pub(crate) fn ids(&self, mask: u64) -> Vec<u32> {
        self.lps
            .iter()
            .filter(|l| l.bit() & mask != 0)
            .map(|l| l.id)
            .collect()
    }
}

/// Logical processors as "0-9,12-23" ("none" for none).
pub(crate) fn processors(mask: u64) -> String {
    let mut out = String::new();
    let mut i = 0u32;
    while i < 64 {
        if mask >> i & 1 == 0 {
            i += 1;
            continue;
        }
        let from = i;
        while i < 64 && mask >> i & 1 != 0 {
            i += 1;
        }
        if !out.is_empty() {
            out.push(',');
        }
        if i - 1 == from {
            let _ = write!(out, "{from}");
        } else {
            let _ = write!(out, "{from}-{}", i - 1);
        }
    }
    if out.is_empty() { "none".into() } else { out }
}

/// What kind of thread, for its place.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Role {
    /// The title's (and any other unnamed thread).
    Title,
    /// The submitting thread and the presenter: the kept core.
    Submit,
    /// Threads a frame waits for.
    Helper,
    /// Frame helpers that share what the submitting thread and the title
    /// touch (the descriptor sync's: `vk-sync-join`, `vk-heap-sync`): on a
    /// host with two cache domains or more, the home domain only, so the
    /// records they read stay in its cache. Elsewhere as [`Role::Helper`].
    SharedHelper,
    /// Work no frame waits for.
    Background,
    /// Ours that are neither (audio): placed in mode 2 only.
    Host,
}

/// A thread's role by its name, and whether it runs above normal at least.
/// `None`: left where it is (a named thread of the title's, the driver's or
/// the runtime's; the window and input threads).
pub(crate) fn role_of(name: &str) -> Option<(Role, bool)> {
    const SHARED_HELPERS: &[&str] = &["vk-heap-sync", "vk-sync-join"];
    const HELPERS: &[&str] = &[
        "vk-rel-",
        "vk-par-",
        "vk-texp-",
        "vk-ring-ww",
        "vk-arm",
        "vk-pipeline-urgent",
        "victory-submit",
        "victory-ecl",
        "victory-defer",
    ];
    const BACKGROUND: &[&str] = &[
        "dstorage",
        "vk-pipeline-",
        "vk-mips",
        "vk-mip-stage-",
        "vk-texback",
        "vk-arena-reset",
        "vk-scratch",
        "vk-dead-drain",
        "vk-eager-stale",
        "vk-tex-audit",
        "vk-heap-sweep",
        "vk-alias-watch",
        "vk-warm-record",
        "vk-hostmem-loss",
        "vk-slot-audit",
        "vk-pipe-watch",
        "vk-pipe-dump",
        "vk-submit-watch",
        "vk-reclaim-scan",
        "vk-ecl-stall",
        "vk-sparse-spare",
        "vk-staging",
        "vk-spill-watch",
        "vk-spirv-zip",
        "victory-drvcache",
        "victory-stats",
        "victory-budget-sampler",
        "victory-threads",
        "victory-profile",
        "victory-caption",
        "victory-hang-watch",
        "victory-alloc-profile",
        "victory-memory-map",
        "victory-sites-line",
        "victory-clwb-line",
        "victory-cores",
        "victory-affinity-ab",
    ];
    const HOST: &[&str] = &["victory apu", "victory XMA decoder", "victory timing probe"];
    if name.is_empty() {
        return Some((Role::Title, false));
    }
    // H24: `vk-qsub` makes the submitting thread's `vkQueueSubmit2` calls.
    if name == "vk-pipe-submit" || name == "vk-present" || name == "vk-qsub" {
        return Some((Role::Submit, true));
    }
    if SHARED_HELPERS.iter().any(|p| name.starts_with(p)) {
        return Some((Role::SharedHelper, name.starts_with("vk-heap-sync")));
    }
    if HELPERS.iter().any(|p| name.starts_with(p)) {
        return Some((Role::Helper, false));
    }
    if BACKGROUND.iter().any(|p| name.starts_with(p)) {
        return Some((Role::Background, false));
    }
    if HOST.iter().any(|p| name.starts_with(p)) {
        return Some((Role::Host, false));
    }
    None
}

/// The mode: 0 off, 1 kept submit core and background off home, 2 strict
/// domain split.
pub(crate) fn parse_mode(v: Option<&str>) -> u8 {
    match v.map(str::trim) {
        Some("0") => 0,
        Some("2") => 2,
        _ => 1,
    }
}

/// Where each role goes (`None`: left as it was; never an empty mask).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Plan {
    /// The mode planned (2 that fell back is 1).
    pub mode: u8,
    pub title: Option<u64>,
    pub submit: Option<u64>,
    pub helpers: Option<u64>,
    /// [`Role::SharedHelper`]: `helpers`, narrowed to the home domain in
    /// mode 1 on a host with two cache domains or more.
    pub shared: Option<u64>,
    pub background: Option<u64>,
    pub host: Option<u64>,
    /// Whether priorities are raised.
    pub raise: bool,
    pub home: Option<usize>,
    /// Mode 2 asked for, with only one domain.
    pub fell_back: bool,
}

impl Plan {
    pub(crate) fn of(&self, role: Role) -> Option<u64> {
        match role {
            Role::Title => self.title,
            Role::Submit => self.submit,
            Role::Helper => self.helpers,
            Role::SharedHelper => self.shared,
            Role::Background => self.background,
            Role::Host => self.host,
        }
    }
}

/// `mask` within `all`, unless that is empty or every processor (left as
/// it was).
fn keep(mask: u64, all: u64) -> Option<u64> {
    let m = mask & all;
    (m != 0 && m != all).then_some(m)
}

/// The plan for `m` in `mode` (`helpers_home`: frame helpers on the home
/// domain only, in mode 1).
pub(crate) fn plan(m: &Machine, mode: u8, helpers_home: bool) -> Plan {
    let home = m.home();
    let mut p = Plan {
        mode,
        home,
        ..Plan::default()
    };
    if mode == 0 || m.lps.is_empty() {
        p.mode = 0;
        return p;
    }
    p.raise = true;
    let all = m.all();
    let fast = m.fast();
    let slower = all & !fast;
    if m.small() {
        // Under 16 logical processors we never reserve a core away from the
        // title or narrow the title's own threads (the title needs 8-10 LPs).
        // However, on 2-CCX 6-core chips (e.g. Ryzen 5 1600/2600/3600: two
        // domains of >= 3 cores each), keeping hot submit + shared sync on the
        // home CCX and background I/O (dstorage, mips, compile, logs) on the
        // other CCX avoids cross-CCX L3 cache thrash without starving the title.
        p.mode = 1;
        p.fell_back = mode == 2;
        if m.domains().len() >= 2 {
            let hb = m.home_bits();
            let hf = hb & fast;
            let others = all & !hb & !m.bare();
            if m.cores_in(hf).len() >= 3 && m.cores_in(others).len() >= 3 {
                p.submit = keep(hf, all);
                p.shared = keep(hf, all);
                p.background = keep(others | m.bare(), all);
                return p;
            }
        }
        p.background = keep(slower, all);
        return p;
    }
    let hb = m.home_bits();
    // Mode 2: the other domains (their processors, not the bare ones) have
    // two whole cores at least: one for the submitting thread, one more.
    if mode == 2 {
        let others = all & !hb & !m.bare();
        if m.cores_in(others).len() >= 2
            && let Some(core) = m.last_core(others)
        {
            let submit = m.core(core);
            let rest = (others | m.bare()) & !submit;
            p.title = keep(hb, all);
            p.submit = keep(submit, all);
            p.helpers = keep(others & !submit, all);
            p.shared = p.helpers;
            p.background = keep(rest, all);
            p.host = keep(rest, all);
            return p;
        }
        p.fell_back = true;
    }
    p.mode = 1;
    // Mode 1: the last fast core of home, where home has four or more.
    let hf = hb & fast;
    let submit = if m.cores_in(hf).len() >= 4 {
        m.last_core(hf).map_or(0, |c| m.core(c))
    } else {
        0
    };
    let rest = all & !submit;
    p.submit = keep(submit, all);
    p.title = keep(rest, all);
    let base = if helpers_home { hb & rest } else { rest };
    // On a hybrid, the frame helpers on the fast cores.
    p.helpers = if m.hybrid() && base & fast != 0 {
        keep(base & fast, all)
    } else {
        keep(base, all)
    };
    // The descriptor sync's helpers: the home domain's processors of the
    // helpers' set, where there are two domains (a 24-thread 5900X, a
    // 32-thread X3D part; never under 16 logical processors, which return
    // above); else as the helpers.
    p.shared = if m.domains().len() >= 2 {
        let narrowed = hb & base & if m.hybrid() { fast } else { all };
        keep(narrowed, all).or(p.helpers)
    } else {
        p.helpers
    };
    let others = all & !hb & !m.bare();
    let background = if others != 0 {
        others | m.bare()
    } else if slower != 0 {
        slower
    } else {
        rest
    };
    p.background = keep(background & !submit, all).or(p.title);
    p
}

/// One line of the plan for the log.
pub(crate) fn plan_line(m: &Machine, p: &Plan) -> String {
    let show = |v: Option<u64>| v.map_or_else(|| "as before".into(), processors);
    format!(
        "mode {}{}: home {}, submit {}, title {}, helpers {}, background {}, host {}, priorities {}",
        p.mode,
        if p.fell_back {
            " (2 asked: one domain)"
        } else {
            ""
        },
        p.home
            .map_or_else(|| "none".into(), |c| processors(m.under(c))),
        show(p.submit),
        show(p.title),
        show(p.helpers),
        show(p.background),
        show(p.host),
        if p.raise { "raised" } else { "as before" }
    )
}

/// The host's shape for [`victory_mem::cpu`]'s pool sizes, from `m` less its
/// `parked` processors (cores Windows has parked cannot run a thread now:
/// not counted) and the background `p` plans: the processors of the best
/// class (`C` cores), those of them under the home domain (`H`), the cache
/// domains, whether they differ in size where fast cores are, and the
/// processors of the background's mask (`BG`; every one where nothing is
/// narrowed).
pub(crate) fn topology(m: &Machine, p: &Plan, parked: u64) -> victory_mem::cpu::Topology {
    let live = m.clone().within(!parked);
    let lps = live.lps.len().max(1);
    let best = live.best();
    let cores_of = |keep: &dyn Fn(&Lp) -> bool| -> usize {
        let mut c: Vec<u8> = live
            .lps
            .iter()
            .filter(|l| l.class == best && keep(l))
            .map(|l| l.core)
            .collect();
        c.sort_unstable();
        c.dedup();
        c.len()
    };
    let fast_cores = cores_of(&|_| true).max(1);
    let home = live.home();
    let home_cores = home.map_or(fast_cores, |c| cores_of(&|l| l.cache == Some(c)).max(1));
    let domains = live.domains();
    // The domains the fast cores are under, and their sizes.
    let mut fast_caches: Vec<usize> = live
        .lps
        .iter()
        .filter(|l| l.class == best)
        .filter_map(|l| l.cache)
        .collect();
    fast_caches.sort_unstable();
    fast_caches.dedup();
    let sizes: Vec<u32> = fast_caches.iter().map(|&c| live.bytes(c)).collect();
    let asym = sizes.len() >= 2 && sizes.iter().any(|&s| s != sizes[0]);
    let bg_lps = p
        .background
        .map(|mask| (mask & live.all()).count_ones() as usize)
        .filter(|&n| n > 0)
        .unwrap_or(lps);
    victory_mem::cpu::Topology {
        lps,
        fast_cores,
        home_cores,
        domains: domains.len().max(1),
        asym,
        bg_lps,
    }
    .normalized()
}

/// Publishes the host's topology to [`victory_mem::cpu`] (once; the first
/// call wins) and logs it with the pool sizes it gives. Every pool is sized
/// from it, so this runs before the first one is: at the top of the
/// backend's first use ([`crate::backend::vk`]), and through [`threads`].
pub(crate) fn init() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let m = sys::here();
        let p = plan(m, sys::configured().max(1), sys::helpers_home());
        let published = victory_mem::cpu::publish(topology(m, &p, sys::parked()));
        if published {
            tracing::info!("{}", victory_mem::cpu::startup_line());
        } else {
            tracing::warn!(
                "cpu topology was read before cores::init: pools sized from the fallback ({})",
                victory_mem::cpu::startup_line()
            );
        }
    });
}

/// `pool`'s width ([`victory_mem::cpu::threads`]) with the topology
/// published first.
pub(crate) fn threads(pool: victory_mem::cpu::Pool) -> usize {
    init();
    victory_mem::cpu::threads(pool)
}

#[cfg(windows)]
pub(crate) use sys::{place_current, tick};

#[cfg(windows)]
mod sys {
    use std::collections::{HashMap, HashSet};
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    use std::sync::{Arc, Mutex, OnceLock};

    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetCurrentThreadId, GetProcessDefaultCpuSets, GetThreadPriority,
        GetThreadSelectedCpuSets, OpenThread, SetProcessDefaultCpuSets, SetThreadPriority,
        SetThreadSelectedCpuSets, THREAD_PRIORITY_ABOVE_NORMAL, THREAD_QUERY_INFORMATION,
        THREAD_QUERY_LIMITED_INFORMATION, THREAD_SET_INFORMATION, THREAD_SET_LIMITED_INFORMATION,
    };

    use super::{Machine, Plan, Role, plan, plan_line, role_of};

    const SWITCH: &str = "VICTORY_VK_W29_CORES";

    /// `(id, lp, core, class, sched)` of group 0's CPU sets, and the mask
    /// of those Windows has parked (they stay in the model: a placement may
    /// name them, they run again when unparked; the pool sizes leave them
    /// out).
    fn cpu_sets() -> (Vec<(u32, u8, u8, u8, u8)>, u64) {
        use windows_sys::Win32::System::SystemInformation::{
            GetSystemCpuSetInformation, SYSTEM_CPU_SET_INFORMATION,
        };
        let mut bytes = 0u32;
        // SAFETY: a size query, then the call into a buffer of that size.
        unsafe {
            GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut bytes, GetCurrentProcess(), 0)
        };
        let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
        // SAFETY: as above; the buffer holds `bytes` bytes, aligned for the records.
        let ok = unsafe {
            GetSystemCpuSetInformation(
                buffer.as_mut_ptr().cast(),
                bytes,
                &mut bytes,
                GetCurrentProcess(),
                0,
            )
        };
        let mut sets = Vec::new();
        let mut parked = 0u64;
        let mut at = 0usize;
        while ok != 0 && at + size_of::<SYSTEM_CPU_SET_INFORMATION>() <= bytes as usize {
            // SAFETY: a record inside the buffer; each says its own size.
            let info = unsafe {
                &*(buffer
                    .as_ptr()
                    .cast::<u8>()
                    .add(at)
                    .cast::<SYSTEM_CPU_SET_INFORMATION>())
            };
            if info.Size == 0 {
                break;
            }
            // SAFETY: the record's type is CpuSet (the only one there is);
            // the scheduling class is a byte that is 0 where not filled.
            let (set, sched) = unsafe {
                (
                    &info.Anonymous.CpuSet,
                    info.Anonymous.CpuSet.Anonymous2.SchedulingClass,
                )
            };
            if set.Group == 0 {
                sets.push((
                    set.Id,
                    set.LogicalProcessorIndex,
                    set.CoreIndex,
                    set.EfficiencyClass,
                    sched,
                ));
                // SAFETY: the flags byte (bit 0: parked) of a CpuSet record.
                let flags = unsafe { set.Anonymous1.AllFlags };
                if flags & 1 != 0 && set.LogicalProcessorIndex < 64 {
                    parked |= 1 << set.LogicalProcessorIndex;
                }
            }
            at += info.Size as usize;
        }
        (sets, parked)
    }

    /// Group 0's last-level caches: `(mask, bytes)`.
    fn last_level_caches() -> Vec<(u64, u32)> {
        use windows_sys::Win32::System::SystemInformation::{
            CACHE_RELATIONSHIP, GetLogicalProcessorInformationEx, RelationCache,
            SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
        };
        let mut bytes = 0u32;
        // SAFETY: a size query, then the call into a buffer of that size.
        unsafe {
            GetLogicalProcessorInformationEx(RelationCache, std::ptr::null_mut(), &mut bytes)
        };
        let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
        // SAFETY: as above; the buffer holds `bytes` bytes, aligned for the records.
        let ok = unsafe {
            GetLogicalProcessorInformationEx(RelationCache, buffer.as_mut_ptr().cast(), &mut bytes)
        };
        let (start, bytes) = (buffer.as_ptr().cast::<u8>(), bytes as usize);
        // A record is shorter than its type (a union): read field by field.
        let body = std::mem::offset_of!(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Anonymous);
        let mut caches: Vec<(u8, u64, u32)> = Vec::new();
        let mut at = 0usize;
        while ok != 0 && at + body <= bytes {
            // SAFETY: a record's relationship and size, inside the buffer.
            let (relationship, size) = unsafe {
                (
                    start.add(at).cast::<i32>().read_unaligned(),
                    start.add(at + 4).cast::<u32>().read_unaligned() as usize,
                )
            };
            if size == 0 || at + size > bytes {
                break;
            }
            if relationship == RelationCache && size >= body + size_of::<CACHE_RELATIONSHIP>() {
                // SAFETY: a cache's record, whole inside the buffer; its first mask.
                let (cache, mask) = unsafe {
                    let cache = start
                        .add(at + body)
                        .cast::<CACHE_RELATIONSHIP>()
                        .read_unaligned();
                    (cache, cache.Anonymous.GroupMask)
                };
                if mask.Group == 0 {
                    caches.push((cache.Level, mask.Mask as u64, cache.CacheSize));
                }
            }
            at += size;
        }
        let last = caches.iter().map(|c| c.0).max().unwrap_or(0);
        caches
            .into_iter()
            .filter(|c| c.0 == last)
            .map(|c| (c.1, c.2))
            .collect()
    }

    fn process_mask() -> u64 {
        use windows_sys::Win32::System::Threading::GetProcessAffinityMask;
        let (mut ours, mut all) = (0usize, 0usize);
        // SAFETY: this process's own masks.
        if unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut ours, &mut all) } == 0 {
            return 0;
        }
        ours as u64
    }

    /// This PC, read once.
    pub(super) fn here() -> &'static Machine {
        &read().0
    }

    /// The processors of [`here`] Windows had parked when it was read.
    pub(super) fn parked() -> u64 {
        read().1
    }

    fn read() -> &'static (Machine, u64) {
        static HERE: OnceLock<(Machine, u64)> = OnceLock::new();
        HERE.get_or_init(|| {
            let (sets, parked) = cpu_sets();
            let m = Machine::of(&sets, &last_level_caches()).within(process_mask());
            let parked = parked & m.all();
            (m, parked)
        })
    }

    /// The mode `VICTORY_VK_W29_CORES` asks for (0 with T3.6 placement on).
    pub(super) fn configured() -> u8 {
        static MODE: OnceLock<u8> = OnceLock::new();
        *MODE.get_or_init(|| {
            let v = std::env::var(SWITCH).ok();
            let mode = super::parse_mode(v.as_deref());
            if let Some(v) = v.as_deref().map(str::trim)
                && !matches!(v, "0" | "1" | "2")
            {
                tracing::warn!(value = v, "{SWITCH}: 0, 1 or 2; taken as 1");
            }
            let t36 = std::env::var("VICTORY_CPU_PLACEMENT")
                .is_ok_and(|v| matches!(v.trim(), "reserve1"));
            if t36 && mode != 0 {
                tracing::warn!("{SWITCH}: off, VICTORY_CPU_PLACEMENT=reserve1 places threads");
                return 0;
            }
            mode
        })
    }

    /// The A/B bit flipping the switch, if a run flips it.
    fn ab_bit() -> Option<u32> {
        static BIT: OnceLock<Option<u32>> = OnceLock::new();
        *BIT.get_or_init(|| crate::ab::bit(SWITCH))
    }

    /// The mode now.
    fn mode_now() -> u8 {
        match ab_bit() {
            Some(bit) if crate::ab::on(bit) => configured().max(1),
            Some(_) => 0,
            None => configured(),
        }
    }

    pub(super) fn helpers_home() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var("VICTORY_VK_W29_HELPERS_HOME").is_ok_and(|v| v == "1"))
    }

    /// One registered thread.
    struct Placed {
        handle: usize,
        role: Role,
        raise: bool,
        /// What it had before: its selected sets and priority.
        sets: Vec<u32>,
        priority: i32,
    }

    #[derive(Default)]
    struct State {
        /// The mode last applied (0: nothing of ours in place).
        applied: u8,
        logged: bool,
        placed: HashMap<u32, Placed>,
        /// Named threads that are not ours to place.
        others: HashSet<u32>,
        /// The process default before ours, once set.
        process: Option<Vec<u32>>,
        last_list: Option<Arc<Vec<u32>>>,
    }

    static STATE: Mutex<Option<State>> = Mutex::new(None);

    fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
        let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
        f(g.get_or_insert_with(State::default))
    }

    fn open(id: u32) -> Option<HANDLE> {
        // SAFETY: a thread of our own process, for these rights only.
        let h = unsafe {
            OpenThread(
                THREAD_QUERY_INFORMATION
                    | THREAD_QUERY_LIMITED_INFORMATION
                    | THREAD_SET_INFORMATION
                    | THREAD_SET_LIMITED_INFORMATION,
                0,
                id,
            )
        };
        (!h.is_null()).then_some(h)
    }

    fn close(h: HANDLE) {
        // SAFETY: a handle we opened, closed once.
        unsafe { CloseHandle(h) };
    }

    fn name_of(h: HANDLE) -> String {
        use windows_sys::Win32::Foundation::LocalFree;
        use windows_sys::Win32::System::Threading::GetThreadDescription;
        let mut name = std::ptr::null_mut();
        // SAFETY: the system allocates the string; we free it with LocalFree.
        unsafe {
            if GetThreadDescription(h, &mut name) < 0 || name.is_null() {
                return String::new();
            }
            let len = (0..).take_while(|&i| *name.add(i) != 0).count();
            let text = String::from_utf16_lossy(std::slice::from_raw_parts(name, len));
            LocalFree(name.cast());
            text
        }
    }

    fn selected(h: HANDLE) -> Vec<u32> {
        let mut ids = vec![0u32; 256];
        let mut n = 0u32;
        // SAFETY: a buffer of `ids.len()` ids.
        if unsafe { GetThreadSelectedCpuSets(h, ids.as_mut_ptr(), ids.len() as u32, &mut n) } == 0 {
            return Vec::new();
        }
        ids.truncate(n as usize);
        ids
    }

    fn select(h: HANDLE, ids: &[u32]) -> bool {
        let ptr = if ids.is_empty() {
            std::ptr::null()
        } else {
            ids.as_ptr()
        };
        // SAFETY: an open thread handle and the system's own set ids (none:
        // the selection is cleared).
        unsafe { SetThreadSelectedCpuSets(h, ptr, ids.len() as u32) != 0 }
    }

    fn process_default() -> Vec<u32> {
        let mut ids = vec![0u32; 256];
        let mut n = 0u32;
        // SAFETY: a buffer of `ids.len()` ids, for this process.
        let ok = unsafe {
            GetProcessDefaultCpuSets(
                GetCurrentProcess(),
                ids.as_mut_ptr(),
                ids.len() as u32,
                &mut n,
            )
        };
        if ok == 0 {
            return Vec::new();
        }
        ids.truncate(n as usize);
        ids
    }

    fn set_process_default(ids: &[u32]) -> bool {
        let ptr = if ids.is_empty() {
            std::ptr::null()
        } else {
            ids.as_ptr()
        };
        // SAFETY: this process and the system's own set ids (none: cleared).
        unsafe { SetProcessDefaultCpuSets(GetCurrentProcess(), ptr, ids.len() as u32) != 0 }
    }

    /// Places one thread for `p` (`None` for its role: what it had).
    fn apply_one(m: &Machine, p: &Plan, t: &Placed) {
        let h = t.handle as HANDLE;
        match p.of(t.role) {
            Some(mask) => select(h, &m.ids(mask)),
            None => select(h, &t.sets),
        };
        // Only the threads raised are ever given a priority (others may
        // change their own: the texture audit does).
        if t.raise {
            // The submitting threads at the gating chain's level
            // (`VICTORY_VK_SUBMIT_PRIO`, default HIGHEST), the rest above
            // normal at least.
            let floor = if t.role == Role::Submit {
                victory_vk::submit_thread_priority().max(THREAD_PRIORITY_ABOVE_NORMAL)
            } else {
                THREAD_PRIORITY_ABOVE_NORMAL
            };
            let prio = if p.raise {
                t.priority.max(floor)
            } else {
                t.priority
            };
            // SAFETY: an open handle with THREAD_(QUERY|SET)_INFORMATION.
            if unsafe { GetThreadPriority(h) } != prio {
                // SAFETY: as above.
                unsafe { SetThreadPriority(h, prio) };
            }
        }
    }

    /// Registers thread `id` (opened as `h`) if it is ours to place.
    fn register(st: &mut State, id: u32, h: HANDLE) -> bool {
        let Some((role, raise)) = role_of(&name_of(h)) else {
            close(h);
            st.others.insert(id);
            return false;
        };
        let placed = Placed {
            handle: h as usize,
            role,
            raise,
            sets: selected(h),
            // SAFETY: an open handle with THREAD_QUERY_INFORMATION.
            priority: unsafe { GetThreadPriority(h) },
        };
        st.placed.insert(id, placed);
        true
    }

    /// Applies `mode` to the process default and every registered thread
    /// (or only `only`).
    fn apply(st: &mut State, mode: u8, only: Option<u32>) {
        let m = here();
        let p = plan(m, mode, helpers_home());
        if !st.logged {
            st.logged = true;
            tracing::info!(
                "W29 cores ({SWITCH}={}, {}): {}; {}",
                configured(),
                if ab_bit().is_some() {
                    "flips by A/B lap"
                } else {
                    "startup"
                },
                m.describe(),
                plan_line(m, &plan(m, configured().max(1), helpers_home()))
            );
        }
        if p.mode == 0 && st.applied == 0 {
            return;
        }
        if only.is_none() {
            match p.title {
                Some(mask) => {
                    if st.process.is_none() {
                        st.process = Some(process_default());
                    }
                    set_process_default(&m.ids(mask));
                }
                _ => {
                    if let Some(before) = st.process.take() {
                        set_process_default(&before);
                    }
                }
            }
        }
        let mut counts: HashMap<Role, u32> = HashMap::new();
        for (id, t) in &st.placed {
            if only.is_some_and(|o| o != *id) {
                continue;
            }
            apply_one(m, &p, t);
            *counts.entry(t.role).or_default() += 1;
        }
        if only.is_none() && st.applied != mode {
            tracing::info!(
                "W29 cores: placed for {} ({} title, {} submit, {} helper, {} shared helper, {} background, {} host threads)",
                plan_line(m, &p),
                counts.get(&Role::Title).unwrap_or(&0),
                counts.get(&Role::Submit).unwrap_or(&0),
                counts.get(&Role::Helper).unwrap_or(&0),
                counts.get(&Role::SharedHelper).unwrap_or(&0),
                counts.get(&Role::Background).unwrap_or(&0),
                counts.get(&Role::Host).unwrap_or(&0),
            );
        }
        if only.is_none() {
            st.applied = mode;
        }
    }

    /// Whether anything is to be done at all (mode on now, or flipping, or
    /// something of ours still in place).
    fn active(st: &State) -> bool {
        st.applied != 0 || ab_bit().is_some() || configured() != 0
    }

    /// The calling thread, placed now by its name (`vk-pipe-submit`).
    pub(crate) fn place_current() {
        start_poll();
        with(|st| {
            if !active(st) {
                // The topology line, once, even with the mode off.
                apply(st, 0, Some(0));
                return;
            }
            // SAFETY: plain query.
            let id = unsafe { GetCurrentThreadId() };
            if st.placed.contains_key(&id) {
                return;
            }
            let Some(h) = open(id) else { return };
            if register(st, id, h) {
                let mode = mode_now();
                if st.applied == 0 && mode != 0 {
                    apply(st, mode, None);
                } else {
                    apply(st, st.applied, Some(id));
                }
            }
        });
    }

    /// `VICTORY_THREAD_PRIO_FLOOR=<n>` (-1 by default; `off`: nothing): every tick, each
    /// thread of the process that is not one of ours to place and runs
    /// below the Win32 thread priority `n` (-15 idle, -2 lowest, -1 below
    /// normal, 0 normal) is set to `n`, and named once in the log. The
    /// title puts threads of its own at idle priority; with every
    /// processor busy they wait ready most of the time (12-19 trace: one
    /// ran 21 ms a second and waited 794).
    fn raise_low(seen: &[u32]) {
        static FLOOR: OnceLock<Option<i32>> = OnceLock::new();
        static NAMED: Mutex<Option<HashSet<u32>>> = Mutex::new(None);
        let Some(floor) = *FLOOR.get_or_init(|| match std::env::var("VICTORY_THREAD_PRIO_FLOOR") {
            Ok(v) => v.trim().parse().ok(),
            Err(_) => Some(-1),
        }) else {
            return;
        };
        let ours: HashSet<u32> = with(|st| st.placed.keys().copied().collect());
        let mut named = NAMED.lock().unwrap_or_else(|e| e.into_inner());
        let named = named.get_or_insert_with(HashSet::new);
        for &id in seen {
            if ours.contains(&id) {
                continue;
            }
            let Some(h) = open(id) else { continue };
            // SAFETY: an open handle with THREAD_QUERY_INFORMATION.
            let was = unsafe { GetThreadPriority(h) };
            // `THREAD_PRIORITY_ERROR_RETURN` is i32::MAX: never below.
            if was < floor {
                // SAFETY: an open handle with THREAD_SET_INFORMATION.
                let ok = unsafe { SetThreadPriority(h, floor) } != 0;
                if named.insert(id) {
                    tracing::info!(
                        id,
                        name = %name_of(h),
                        was,
                        floor,
                        ok,
                        "a thread below the priority floor was raised (VICTORY_THREAD_PRIO_FLOOR)"
                    );
                }
            }
            close(h);
        }
    }

    /// Pure decision for `VICTORY_JOB_PRIORITY_SEPARATE`: lowers non-protected
    /// threads running at `THREAD_PRIORITY_HIGHEST` (`2`) to
    /// `THREAD_PRIORITY_ABOVE_NORMAL` (`1`), leaving `5RT` / submit / render
    /// threads at `+2` and leaving higher/lower priorities untouched.
    pub(crate) fn job_priority_target(own: i32, protected: bool, separate_on: bool) -> Option<i32> {
        if !separate_on || protected {
            return None;
        }
        (own == 2).then_some(1)
    }

    /// Whether `name` identifies a protected host/render/audio thread that
    /// `VICTORY_JOB_PRIORITY_SEPARATE` should not lower from `+2` to `+1`.
    pub(crate) fn is_protected_thread_name(name: &str) -> bool {
        let lower = name.to_ascii_lowercase();
        lower.starts_with("vk-")
            || lower.starts_with("rt-")
            || lower.starts_with("dstorage")
            || lower.contains("render")
            || lower.contains("audio")
    }

    /// `VICTORY_JOB_PRIORITY_SEPARATE` (default OFF; `=1` / `on` opts in):
    /// lowers non-render title job workers from `THREAD_PRIORITY_HIGHEST` (+2)
    /// to `THREAD_PRIORITY_ABOVE_NORMAL` (+1). Defaulted OFF after #3314 proved
    /// unnamed Windows title threads (19 threads with `name=""`) were all
    /// lowered to +1, starving main/update/visibility threads.
    fn separate_job_priorities(seen: &[u32]) {
        static ON: OnceLock<bool> = OnceLock::new();
        static NAMED: Mutex<Option<HashSet<u32>>> = Mutex::new(None);
        let on = *ON.get_or_init(|| {
            std::env::var_os("VICTORY_JOB_PRIORITY_SEPARATE").is_some_and(|v| {
                let v = v.to_string_lossy();
                let v = v.trim();
                v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
            })
        });
        if !on {
            return;
        }
        let ours: HashSet<u32> = with(|st| st.placed.keys().copied().collect());
        let mut named = NAMED.lock().unwrap_or_else(|e| e.into_inner());
        let named = named.get_or_insert_with(HashSet::new);
        for &id in seen {
            if ours.contains(&id) || crate::record_priority::is_protected_tid(id) {
                continue;
            }
            let Some(h) = open(id) else { continue };
            // SAFETY: an open handle with THREAD_QUERY_INFORMATION.
            let was = unsafe { GetThreadPriority(h) };
            let name = name_of(h);
            let protected = is_protected_thread_name(&name);
            if let Some(to) = job_priority_target(was, protected, on) {
                // SAFETY: an open handle with THREAD_SET_INFORMATION.
                let ok = unsafe { SetThreadPriority(h, to) } != 0;
                if named.insert(id) {
                    tracing::info!(
                        id,
                        name = %name,
                        was,
                        to,
                        ok,
                        "job worker lowered for 5RT priority separation (VICTORY_JOB_PRIORITY_SEPARATE)"
                    );
                }
            }
            close(h);
        }
    }

    /// From `cpu_groups::line` (every ~2 s): `seen` is the process's
    /// threads (a list at most 30 s old, the same `Arc` until renewed).
    pub(crate) fn tick(seen: &Arc<Vec<u32>>) {
        start_poll();
        raise_low(seen);
        separate_job_priorities(seen);
        with(|st| {
            let mode = mode_now();
            if !active(st) {
                apply(st, 0, Some(0));
                return;
            }
            let fresh = !st.last_list.as_ref().is_some_and(|l| Arc::ptr_eq(l, seen));
            let mut new = Vec::new();
            if fresh {
                st.last_list = Some(seen.clone());
                let gone: Vec<u32> = st
                    .placed
                    .keys()
                    .copied()
                    .filter(|id| !seen.contains(id))
                    .collect();
                for id in gone {
                    if let Some(t) = st.placed.remove(&id) {
                        close(t.handle as HANDLE);
                    }
                }
                st.others.retain(|id| seen.contains(id));
                for &id in seen.iter() {
                    if st.placed.contains_key(&id) || st.others.contains(&id) {
                        continue;
                    }
                    if let Some(h) = open(id)
                        && register(st, id, h)
                    {
                        new.push(id);
                    }
                }
            }
            if mode != st.applied {
                apply(st, mode, None);
            } else if mode != 0 {
                for id in new {
                    apply(st, mode, Some(id));
                }
            }
        });
    }

    /// With the switch flipped by A/B: a thread that places everything
    /// again within 100 ms of a flip.
    fn start_poll() {
        static STARTED: OnceLock<()> = OnceLock::new();
        if ab_bit().is_none() {
            return;
        }
        STARTED.get_or_init(|| {
            static LAST: AtomicU8 = AtomicU8::new(u8::MAX);
            let _ = std::thread::Builder::new()
                .name("victory-cores".into())
                .spawn(|| {
                    loop {
                        std::thread::sleep(std::time::Duration::from_millis(100));
                        let now = mode_now();
                        if LAST.swap(now, Relaxed) != now {
                            with(|st| {
                                if st.applied != now {
                                    apply(st, now, None);
                                }
                            });
                        }
                    }
                });
        });
    }

    #[cfg(test)]
    pub(super) mod test_hooks {
        use super::*;

        pub(crate) fn select_current(ids: &[u32]) -> (bool, Vec<u32>) {
            // SAFETY: plain query.
            let h = open(unsafe { GetCurrentThreadId() }).expect("this thread");
            let ok = select(h, ids);
            let now = selected(h);
            close(h);
            (ok, now)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB: u32 = 1 << 20;

    /// `cores` cores of `smt` logical processors each, numbered as Windows
    /// does (siblings next to each other); `class` and `cache` per core.
    fn machine(
        cores: u8,
        smt: u8,
        class: impl Fn(u8) -> u8,
        cache: impl Fn(u8) -> usize,
        caches: &[u32],
    ) -> Machine {
        let mut sets = Vec::new();
        let mut lp = 0u8;
        for core in 0..cores {
            for _ in 0..smt {
                sets.push((256 + u32::from(lp), lp, core, class(core), 0));
                lp += 1;
            }
        }
        let masks: Vec<(u64, u32)> = caches
            .iter()
            .enumerate()
            .map(|(c, &bytes)| {
                let under = sets
                    .iter()
                    .filter(|s| cache(s.2) == c)
                    .fold(0u64, |m, s| m | 1 << s.1);
                (under, bytes)
            })
            .collect();
        Machine::of(&sets, &masks)
    }

    /// Parts of `(cores, smt, class, cache)`, one after another.
    fn chip(parts: &[(u8, u8, u8, Option<usize>)], caches: &[u32]) -> Machine {
        let mut sets = Vec::new();
        let mut under = vec![0u64; caches.len()];
        let (mut lp, mut core) = (0u8, 0u8);
        for &(cores, smt, class, cache) in parts {
            for _ in 0..cores {
                for _ in 0..smt {
                    sets.push((256 + u32::from(lp), lp, core, class, 0));
                    if let Some(c) = cache {
                        under[c] |= 1 << lp;
                    }
                    lp += 1;
                }
                core += 1;
            }
        }
        let masks: Vec<(u64, u32)> = under.into_iter().zip(caches.iter().copied()).collect();
        Machine::of(&sets, &masks)
    }

    /// (submit, title, helpers, background, host) as processor lists.
    fn placed(m: &Machine, mode: u8, home: bool) -> [String; 5] {
        let p = plan(m, mode, home);
        check(m, &p);
        let s = |v: Option<u64>| v.map_or_else(|| "-".to_string(), processors);
        [
            s(p.submit),
            s(p.title),
            s(p.helpers),
            s(p.background),
            s(p.host),
        ]
    }

    /// No plan has an empty mask, one outside the machine, or one of every
    /// processor; nothing but the submitting thread is on the kept core.
    fn check(m: &Machine, p: &Plan) {
        let all = m.all();
        for v in [p.title, p.submit, p.helpers, p.shared, p.background, p.host]
            .into_iter()
            .flatten()
        {
            assert!(v != 0 && v & !all == 0 && v != all, "{v:#x} of {all:#x}");
        }
        if let Some(s) = p.submit {
            if m.small() {
                // On small 2-CCX chips (e.g. 2x3c Ryzen 5 2600), submit and
                // shared sync share the home CCX while background goes to the
                // other CCX, and the title is never narrowed.
                assert_eq!(p.title, None, "title must never be narrowed on small CPUs");
                assert_eq!(p.shared, Some(s), "shared sync stays on submit's CCX");
                if let Some(bg) = p.background {
                    assert_eq!(bg & s, 0, "background must be off submit's CCX");
                }
            } else {
                for v in [p.title, p.helpers, p.shared, p.background, p.host]
                    .into_iter()
                    .flatten()
                {
                    assert_eq!(v & s, 0, "{} on the submit core", processors(v));
                }
                assert_eq!(m.cores_in(s).len(), 1, "one whole core");
            }
        }
    }

    fn strs<const N: usize>(a: [&str; N]) -> [String; N] {
        a.map(String::from)
    }

    /// Ryzen 9 5900X: two CCDs of six cores with SMT, 32 MB each.
    #[test]
    fn ryzen_5900x_two_ccds_alike() {
        let m = machine(12, 2, |_| 0, |c| usize::from(c >= 6), &[32 * MB, 32 * MB]);
        assert!(!m.small());
        assert_eq!(m.home(), Some(0));
        assert_eq!(
            m.describe(),
            "24 logical processors on 12 cores (SMT), one class, caches 0-11 32 MB, 12-23 32 MB"
        );
        assert_eq!(placed(&m, 0, false), strs(["-"; 5]));
        assert!(!plan(&m, 0, false).raise);
        assert_eq!(
            placed(&m, 1, false),
            strs(["10-11", "0-9,12-23", "0-9,12-23", "12-23", "-"])
        );
        assert_eq!(
            placed(&m, 1, true),
            strs(["10-11", "0-9,12-23", "0-9", "12-23", "-"])
        );
        assert_eq!(
            placed(&m, 2, false),
            strs(["22-23", "0-11", "12-21", "12-21", "12-21"])
        );
        let p = plan(&m, 2, false);
        assert_eq!((p.mode, p.fell_back, p.raise), (2, false, true));
        // Started on one CCD only (`start /affinity fff`): one domain of
        // twelve, small: priorities only.
        let one = m.clone().within(0xfff);
        assert!(one.small());
        assert_eq!(placed(&one, 1, false), strs(["-"; 5]));
        assert!(plan(&one, 2, false).fell_back);
    }

    /// Ryzen 7 9800X3D: eight cores with SMT under one 96 MB cache.
    #[test]
    fn ryzen_9800x3d_one_cache() {
        let m = machine(8, 2, |_| 0, |_| 0, &[96 * MB]);
        assert_eq!(m.home(), Some(0));
        assert_eq!(
            placed(&m, 1, false),
            strs(["14-15", "0-13", "0-13", "0-13", "-"])
        );
        // Mode 2 needs a second domain: as mode 1.
        let p = plan(&m, 2, false);
        assert_eq!((p.mode, p.fell_back), (1, true));
        assert_eq!(placed(&m, 2, false), placed(&m, 1, false));
    }

    /// Ryzen 9 9950X3D: 96 MB on the first CCD, 32 MB on the second; and
    /// numbered the other way round, home follows the larger cache.
    #[test]
    fn ryzen_9950x3d_asymmetric() {
        let m = machine(16, 2, |_| 0, |c| usize::from(c >= 8), &[96 * MB, 32 * MB]);
        assert_eq!(m.home(), Some(0));
        assert_eq!(
            placed(&m, 1, false),
            strs(["14-15", "0-13,16-31", "0-13,16-31", "16-31", "-"])
        );
        assert_eq!(
            placed(&m, 2, false),
            strs(["30-31", "0-15", "16-29", "16-29", "16-29"])
        );
        let m = machine(16, 2, |_| 0, |c| usize::from(c >= 8), &[32 * MB, 96 * MB]);
        assert_eq!(m.home(), Some(1));
        assert_eq!(
            placed(&m, 1, false),
            strs(["30-31", "0-29", "0-29", "0-15", "-"])
        );
        assert_eq!(
            placed(&m, 2, false),
            strs(["14-15", "16-31", "0-13", "0-13", "0-13"])
        );
    }

    /// Intel hybrids: 4P+8E (i7-1260P) and 8P+16E (i9-13900K) under one
    /// cache; the kept core is the last P-core, the helpers on the P-cores,
    /// the background on the E-cores. 2P+8E (i5-1235U) is small.
    #[test]
    fn intel_hybrid() {
        let m = chip(&[(4, 2, 1, Some(0)), (8, 1, 0, Some(0))], &[18 * MB]);
        assert!(m.describe().contains("fast 0-7 slow 8-15"));
        assert_eq!(
            placed(&m, 1, false),
            strs(["6-7", "0-5,8-15", "0-5", "8-15", "-"])
        );
        assert!(plan(&m, 2, false).fell_back);
        let m = chip(&[(8, 2, 1, Some(0)), (16, 1, 0, Some(0))], &[36 * MB]);
        assert_eq!(
            placed(&m, 1, false),
            strs(["14-15", "0-13,16-31", "0-13", "16-31", "-"])
        );
        let m = chip(&[(2, 2, 1, Some(0)), (8, 1, 0, Some(0))], &[12 * MB]);
        assert!(m.small());
        assert_eq!(placed(&m, 1, false), strs(["-", "-", "-", "4-11", "-"]));
        // Meteor Lake: six P with SMT, eight E, two low-power E under none.
        let m = chip(
            &[(6, 2, 2, Some(0)), (8, 1, 1, Some(0)), (2, 1, 0, None)],
            &[24 * MB],
        );
        assert_eq!(
            placed(&m, 1, false),
            strs(["10-11", "0-9,12-21", "0-9", "12-21", "-"])
        );
    }

    /// AMD hybrids: Ryzen AI 9 HX 370 (four Zen 5 on 16 MB, eight Zen 5c
    /// on 8 MB, SMT): home is the Zen 5 cache; mode 2 puts ours on Zen 5c.
    #[test]
    fn amd_hybrid() {
        let m = machine(
            12,
            2,
            |c| u8::from(c < 4),
            |c| usize::from(c >= 4),
            &[16 * MB, 8 * MB],
        );
        assert_eq!(m.home(), Some(0));
        assert_eq!(
            placed(&m, 1, false),
            strs(["6-7", "0-5,8-23", "0-5", "8-23", "-"])
        );
        assert_eq!(
            placed(&m, 2, false),
            strs(["22-23", "0-7", "8-21", "8-21", "8-21"])
        );
    }

    /// Small machines: 4C/8T, 4C/4T, 6C/12T: nothing kept or narrowed,
    /// priorities raised; never an empty mask.
    #[test]
    fn small_machines() {
        for (cores, smt) in [(4, 2), (4, 1), (6, 2), (2, 2), (1, 1)] {
            let m = machine(cores, smt, |_| 0, |_| 0, &[8 * MB]);
            assert!(m.small());
            for mode in [1, 2] {
                assert_eq!(placed(&m, mode, false), strs(["-"; 5]));
                assert!(plan(&m, mode, false).raise);
            }
        }
        // Nothing known: nothing planned.
        let m = Machine::of(&[], &[]);
        assert_eq!(plan(&m, 1, false), Plan::default());
    }

    /// Mode 2 with a second domain of only one core: as mode 1.
    #[test]
    fn split_needs_two_cores_elsewhere() {
        let m = machine(12, 2, |_| 0, |c| usize::from(c >= 6), &[32 * MB, 32 * MB]);
        // Twelve of CCD0 and two cores of CCD1: 16.
        let m16 = m.clone().within(0xf_ffff & !0xf000);
        assert_eq!(m16.all().count_ones(), 16);
        assert_eq!(
            placed(&m16, 2, false),
            strs(["18-19", "0-11", "16-17", "16-17", "16-17"])
        );
        // Seven cores under one cache and one under another: falls back.
        let m = Machine::of(
            &(0..16u8)
                .map(|lp| (256 + u32::from(lp), lp, lp / 2, 0, 0))
                .collect::<Vec<_>>(),
            &[(0x3fff, 32 * MB), (0xc000, 32 * MB)],
        );
        let p = plan(&m, 2, false);
        assert_eq!((p.mode, p.fell_back), (1, true));
        assert_eq!(
            placed(&m, 2, false),
            strs(["12-13", "0-11,14-15", "0-11,14-15", "14-15", "-"])
        );
    }

    fn shape(m: &Machine, parked: u64) -> victory_mem::cpu::Topology {
        topology(m, &plan(m, 1, false), parked)
    }

    fn topo(
        lps: usize,
        fast_cores: usize,
        home_cores: usize,
        domains: usize,
        asym: bool,
        bg_lps: usize,
    ) -> victory_mem::cpu::Topology {
        victory_mem::cpu::Topology {
            lps,
            fast_cores,
            home_cores,
            domains,
            asym,
            bg_lps,
        }
    }

    /// The pool sizes' inputs, for the hosts the pools are tabled for.
    #[test]
    fn topology_of_each_host() {
        use victory_mem::cpu::{Pool, compute};
        // The development PC: Ryzen 5 5600X, 6 cores with SMT under 32 MB.
        let m = machine(6, 2, |_| 0, |_| 0, &[32 * MB]);
        let t = shape(&m, 0);
        assert_eq!(t, topo(12, 6, 6, 1, false, 12));
        assert_eq!(compute(&t, Pool::Push), 4);
        assert_eq!(compute(&t, Pool::Sync), 4);
        // 4C/8T and 8C/16T (one cache): the kept core is not in the
        // background's 14 on the larger one.
        let m = machine(4, 2, |_| 0, |_| 0, &[8 * MB]);
        assert_eq!(shape(&m, 0), topo(8, 4, 4, 1, false, 8));
        let m = machine(8, 2, |_| 0, |_| 0, &[32 * MB]);
        assert_eq!(shape(&m, 0), topo(16, 8, 8, 1, false, 14));
        // 5900X: two alike CCDs, the background on the second.
        let m = machine(12, 2, |_| 0, |c| usize::from(c >= 6), &[32 * MB, 32 * MB]);
        assert_eq!(shape(&m, 0), topo(24, 12, 6, 2, false, 12));
        // 9950X3D: unequal caches.
        let m = machine(16, 2, |_| 0, |c| usize::from(c >= 8), &[96 * MB, 32 * MB]);
        let t = shape(&m, 0);
        assert_eq!(t, topo(32, 16, 8, 2, true, 16));
        assert_eq!(compute(&t, Pool::Push), 10);
        // 8P(SMT)+8E under one cache: the cores of the best class only; the
        // background on the E cores.
        let m = chip(&[(8, 2, 1, Some(0)), (8, 1, 0, Some(0))], &[30 * MB]);
        assert_eq!(shape(&m, 0), topo(24, 8, 8, 1, false, 8));
        // Two cores parked: not counted (and the plan's masks stay as they
        // were).
        let m = machine(6, 2, |_| 0, |_| 0, &[32 * MB]);
        assert_eq!(shape(&m, 0xc00), topo(10, 5, 5, 1, false, 10));
        // Nothing known, or every processor parked: not empty.
        assert_eq!(shape(&Machine::of(&[], &[]), 0).lps, 1);
        assert_eq!(shape(&m, m.all()), topo(12, 6, 6, 1, false, 12));
    }

    /// `vk-sync-join` and `vk-heap-sync` stay in the home domain where there
    /// are two; everywhere else they go where every other helper goes.
    #[test]
    fn shared_helpers_stay_home_on_two_domains() {
        let shared = |m: &Machine, mode| {
            let p = plan(m, mode, false);
            check(m, &p);
            (p.shared, p.helpers)
        };
        // 12T: nothing narrowed, so nothing to say.
        let m = machine(6, 2, |_| 0, |_| 0, &[32 * MB]);
        assert_eq!(shared(&m, 1), (None, None));
        // One cache (9800X3D, 8C/16T): as the helpers.
        let m = machine(8, 2, |_| 0, |_| 0, &[96 * MB]);
        let (s, h) = shared(&m, 1);
        assert_eq!(s, h);
        assert_eq!(s.map(processors).as_deref(), Some("0-13"));
        // 5900X: CCD0 less the kept core; the helpers also use CCD1.
        let m = machine(12, 2, |_| 0, |c| usize::from(c >= 6), &[32 * MB, 32 * MB]);
        let (s, h) = shared(&m, 1);
        assert_eq!(s.map(processors).as_deref(), Some("0-9"));
        assert_eq!(h.map(processors).as_deref(), Some("0-9,12-23"));
        // 9950X3D.
        let m = machine(16, 2, |_| 0, |c| usize::from(c >= 8), &[96 * MB, 32 * MB]);
        let (s, _) = shared(&m, 1);
        assert_eq!(s.map(processors).as_deref(), Some("0-13"));
        // Numbered the other way round: the home is the second.
        let m = machine(16, 2, |_| 0, |c| usize::from(c >= 8), &[32 * MB, 96 * MB]);
        let (s, _) = shared(&m, 1);
        assert_eq!(s.map(processors).as_deref(), Some("16-29"));
        // Mode 2 (a strict split): as the helpers; mode 0: none.
        let (s, h) = shared(&m, 2);
        assert_eq!(s, h);
        assert_eq!(shared(&m, 0), (None, None));
        // `HELPERS_HOME` narrows the helpers already: the same.
        let p = plan(&m, 1, true);
        assert_eq!(p.shared, p.helpers);
        // Two small domains under 16 logical processors:
        // - 2x2-core CCX (4c/8t): left alone so 2-core CCXs aren't cramped.
        let m = machine(4, 2, |_| 0, |c| usize::from(c >= 2), &[8 * MB, 8 * MB]);
        assert_eq!(placed(&m, 1, false), strs(["-"; 5]));
        assert_eq!(plan(&m, 1, false).shared, None);
        // - 2x3-core CCX (Ryzen 5 2600, 6c/12t): hot submit + shared sync on
        //   CCX0 (0-5), background I/O on CCX1 (6-11), title & helpers across
        //   all 12 LPs so the game is never starved on 3 cores.
        let m = machine(6, 2, |_| 0, |c| usize::from(c >= 3), &[8 * MB, 8 * MB]);
        assert!(m.small());
        assert_eq!(m.home(), Some(0));
        assert_eq!(placed(&m, 1, false), strs(["0-5", "-", "-", "6-11", "-"]));
        let p = plan(&m, 1, false);
        assert_eq!(p.shared.map(processors).as_deref(), Some("0-5"));
        assert!(p.raise);
        // Mode 2 still falls back to mode 1 on 2x3c (never pins title to 3 cores).
        let p2 = plan(&m, 2, false);
        assert_eq!((p2.mode, p2.fell_back, p2.title), (1, true, None));
        assert_eq!(placed(&m, 2, false), placed(&m, 1, false));
        // Topology published for 2600 sizes Sync=3 (home CCX), bg_lps=6 (CCX1),
        // DstorageWorkers=6, Compile=4.
        let t = shape(&m, 0);
        assert_eq!(t, topo(12, 6, 3, 2, false, 6));
        assert_eq!(
            victory_mem::cpu::compute(&t, victory_mem::cpu::Pool::Sync),
            3
        );
        assert_eq!(
            victory_mem::cpu::compute(&t, victory_mem::cpu::Pool::SyncJoin),
            2
        );
        assert_eq!(
            victory_mem::cpu::compute(&t, victory_mem::cpu::Pool::DstorageWorkers),
            6
        );
        assert_eq!(
            victory_mem::cpu::compute(&t, victory_mem::cpu::Pool::Compile),
            4
        );
    }

    #[test]
    fn roles_by_name() {
        assert_eq!(role_of(""), Some((Role::Title, false)));
        assert_eq!(role_of("vk-pipe-submit"), Some((Role::Submit, true)));
        assert_eq!(role_of("vk-present"), Some((Role::Submit, true)));
        assert_eq!(role_of("vk-qsub"), Some((Role::Submit, true)));
        assert_eq!(role_of("vk-ring-ww"), Some((Role::Helper, false)));
        assert_eq!(role_of("vk-heap-sync-1"), Some((Role::SharedHelper, true)));
        assert_eq!(role_of("vk-sync-join-4"), Some((Role::SharedHelper, false)));
        assert_eq!(role_of("vk-rel-0"), Some((Role::Helper, false)));
        assert_eq!(role_of("vk-texp-0"), Some((Role::Helper, false)));
        assert_eq!(role_of("vk-pipeline-urgent"), Some((Role::Helper, false)));
        assert_eq!(role_of("vk-pipeline-3"), Some((Role::Background, false)));
        assert_eq!(role_of("dstorage 11"), Some((Role::Background, false)));
        assert_eq!(
            role_of("dstorage gpu done"),
            Some((Role::Background, false))
        );
        assert_eq!(role_of("vk-mips"), Some((Role::Background, false)));
        assert_eq!(role_of("vk-texback"), Some((Role::Background, false)));
        assert_eq!(role_of("vk-arena-reset"), Some((Role::Background, false)));
        assert_eq!(role_of("vk-sparse-spare"), Some((Role::Background, false)));
        assert_eq!(role_of("vk-staging"), Some((Role::Background, false)));
        assert_eq!(role_of("vk-spill-watch"), Some((Role::Background, false)));
        assert_eq!(role_of("vk-spirv-zip"), Some((Role::Background, false)));
        assert_eq!(role_of("victory-drvcache"), Some((Role::Background, false)));
        assert_eq!(role_of("victory apu 2"), Some((Role::Host, false)));
        assert_eq!(role_of("vk-pipe-watch"), Some((Role::Background, false)));
        for left in [
            "victory-window",
            "victory-input-latency",
            "nvwgf2umx",
            "Render",
        ] {
            assert_eq!(role_of(left), None, "{left}");
        }
    }

    #[test]
    fn modes_parse() {
        assert_eq!(parse_mode(None), 1);
        assert_eq!(parse_mode(Some("1")), 1);
        assert_eq!(parse_mode(Some(" 0 ")), 0);
        assert_eq!(parse_mode(Some("2")), 2);
        assert_eq!(parse_mode(Some("yes")), 1);
    }

    #[test]
    fn processor_lists() {
        assert_eq!(processors(0), "none");
        assert_eq!(processors(0xc00), "10-11");
        assert_eq!(processors(0xff_f3ff), "0-9,12-23");
        assert_eq!(processors(1 << 63 | 1), "0,63");
    }

    /// This PC: a model with processors, a plan that is valid in each mode,
    /// and a thread whose selection is set and cleared again.
    #[cfg(windows)]
    #[test]
    fn this_pc() {
        let m = sys::here();
        assert!(m.all() != 0, "{}", m.describe());
        for mode in 0..=2 {
            check(m, &plan(m, mode, false));
        }
        std::thread::spawn(move || {
            let ids = m.ids(m.all() & m.all().wrapping_neg());
            let (ok, now) = sys::test_hooks::select_current(&ids);
            assert!(ok);
            assert_eq!(now, ids);
            let (ok, now) = sys::test_hooks::select_current(&[]);
            assert!(ok);
            assert!(now.is_empty());
        })
        .join()
        .expect("the thread");
    }
}

#[cfg(test)]
mod wave_i_a_tests {
    use super::sys::{is_protected_thread_name, job_priority_target};

    #[test]
    fn job_priority_separation_lowers_only_unprotected_highest() {
        assert_eq!(job_priority_target(2, false, true), Some(1));
        assert_eq!(job_priority_target(2, true, true), None);
        assert_eq!(job_priority_target(2, false, false), None);
        assert_eq!(job_priority_target(1, false, true), None);
        assert_eq!(job_priority_target(0, false, true), None);
        assert_eq!(job_priority_target(15, false, true), None);
        assert!(is_protected_thread_name("vk-pipe-submit"));
        assert!(is_protected_thread_name("vk-qsub"));
        assert!(is_protected_thread_name("rt-gather-0"));
        assert!(is_protected_thread_name("dstorage-batch"));
        assert!(is_protected_thread_name("RenderThread"));
        assert!(is_protected_thread_name("AudioMixer"));
        assert!(!is_protected_thread_name("JobWorker3"));
        assert!(!is_protected_thread_name(""));
    }
}
