//! CPU-set placement (T3.6, `VICTORY_CPU_PLACEMENT`, default off).
//!
//! The title's hottest submitting thread gets one physical core R to itself
//! as a preference, and our pool threads are steered to every core but R,
//! so none of them runs on R's SMT sibling beside it. A selected CPU set is
//! a preference: the scheduler keeps it unless nothing in it is free
//! (`framelog::keep_on_fast_cores`).
//!
//! - `VICTORY_CPU_PLACEMENT=reserve1`: sample and steer.
//! - `VICTORY_CPU_PLACEMENT=meter`: sample and print the line only (the
//!   baseline for an A/B).
//!
//! **Sampling.** `note_submit` runs on every `ExecuteCommandLists` entry
//! (the title's thread): it counts calls per OS thread and the logical
//! processor each call ran on (`GetCurrentProcessorNumber`), in atomics the
//! thread owns. Nothing is spawned and no spawn site is edited.
//!
//! **Steering.** `tick` runs from the process thread-group line
//! (`cpu_groups::line`, every ~2 s), which already lists the process's
//! threads. The top submitting thread is the one with the most calls since
//! the last tick; another thread takes over only after it has been on top
//! for 3 ticks in a row. R is the core the top thread ran on most in the
//! last 10 s. The top thread's selected set becomes R's logical processors;
//! every thread whose name starts with one of the pool prefixes
//! (`VICTORY_CPU_PLACEMENT_POOLS=a,b,...` replaces the list) gets its own
//! earlier set (or all) minus R. New pool threads are steered on the tick
//! that first sees them; all are re-applied every 10 s and whenever the top
//! thread or R changes. A thread that stops being the top gets its earlier
//! set back.
//!
//! **Verifier** (the `cpu placement` line, every 10 s): of the top thread's
//! calls, how many ran on R and how many on another core, where our pools
//! may run beside it ("submit off its core": user mode cannot see what runs
//! on a sibling at a given moment, so this is the measurable side of
//! "the submit thread found sharing a core with one of ours"); and how many
//! of our pool threads are still allowed on R (read back with
//! `GetThreadSelectedCpuSets`; 0 when the steering held).

#![cfg(windows)]

use std::cell::OnceCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Off,
    Meter,
    Reserve1,
}

fn parse_mode(v: Option<&str>) -> Mode {
    match v.map(str::trim) {
        Some("reserve1") => Mode::Reserve1,
        Some("meter") => Mode::Meter,
        _ => Mode::Off,
    }
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse_mode(std::env::var("VICTORY_CPU_PLACEMENT").ok().as_deref());
        if mode != Mode::Off {
            tracing::info!(?mode, pools = ?pools(), "cpu placement on (VICTORY_CPU_PLACEMENT)");
        }
        mode
    })
}

/// The thread-name prefixes of our pools.
const POOLS: &[&str] = &[
    "vk-par",
    "vk-heap-sync",
    "dstorage",
    "vk-pipeline",
    "vk-pipe-submit",
    "vk-submit-watch",
    "vk-present",
    "vk-qsub",
    "vk-ring-ww",
    "vk-ecl-stall",
    "victory apu",
];

fn pools() -> &'static [String] {
    static LIST: OnceLock<Vec<String>> = OnceLock::new();
    LIST.get_or_init(|| match std::env::var("VICTORY_CPU_PLACEMENT_POOLS") {
        Ok(v) if !v.trim().is_empty() => v
            .split(',')
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty())
            .collect(),
        _ => POOLS.iter().map(|p| p.to_string()).collect(),
    })
}

fn is_pool(name: &str, pools: &[String]) -> bool {
    pools.iter().any(|p| name.starts_with(p.as_str()))
}

// ---- the sampler (the title's ECL entry) ----

/// Logical processors counted (group 0; the rest go to the last slot).
const LPS: usize = 64;

/// One submitting thread's counts; only that thread adds to them.
struct Seen {
    tid: u32,
    calls: AtomicU64,
    on: [AtomicU32; LPS],
}

/// Every thread that called, at most `MAX_SEEN` (later ones are not
/// counted).
static SEEN: Mutex<Vec<Arc<Seen>>> = Mutex::new(Vec::new());
const MAX_SEEN: usize = 64;

thread_local! {
    static ME: OnceCell<Option<Arc<Seen>>> = const { OnceCell::new() };
}

/// The calling thread is submitting (`ExecuteCommandLists`): a call and the
/// logical processor it runs on. One load when placement is off.
pub(crate) fn note_submit() {
    if mode() == Mode::Off {
        return;
    }
    ME.with(|me| {
        let Some(seen) = me.get_or_init(|| {
            let mut all = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            if all.len() >= MAX_SEEN {
                return None;
            }
            let seen = Arc::new(Seen {
                // SAFETY: no arguments.
                tid: unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() },
                calls: AtomicU64::new(0),
                on: [const { AtomicU32::new(0) }; LPS],
            });
            all.push(Arc::clone(&seen));
            Some(seen)
        }) else {
            return;
        };
        seen.calls.fetch_add(1, Relaxed);
        // SAFETY: no arguments.
        let lp = unsafe { windows_sys::Win32::System::Threading::GetCurrentProcessorNumber() };
        seen.on[(lp as usize).min(LPS - 1)].fetch_add(1, Relaxed);
    });
}

// ---- the tick (from the thread-group line) ----

/// A thread whose set we changed (or may change): its handle and the set it
/// had before (empty: any processor).
struct Held {
    handle: usize,
    before: Vec<u32>,
    name: String,
}

impl Drop for Held {
    fn drop(&mut self) {
        // SAFETY: we opened it.
        unsafe { CloseHandle(self.handle as HANDLE) };
    }
}

#[derive(Default)]
struct Window {
    /// The top thread's calls on R, and on another core.
    on_r: u64,
    off_r: u64,
    /// All submitting calls.
    calls: u64,
    /// Steering calls made, and refused.
    steered: u32,
    failed: u32,
    /// The top thread changed.
    switches: u32,
}

struct State {
    /// (set id, logical processor, efficiency class, core).
    sets: Vec<(u32, u8, u8, u8)>,
    /// Calls and per-processor counts at the last tick, by thread id.
    last: HashMap<u32, (u64, [u32; LPS])>,
    top: Option<u32>,
    /// A thread on top that is not `top`, and how many ticks in a row.
    challenger: Option<(u32, u32)>,
    /// Calls of the top thread per core in this 10 s window.
    by_core: HashMap<u8, u64>,
    core: Option<u8>,
    /// The top thread, opened to set its set.
    title: Option<(u32, Held)>,
    /// Our pool threads, by id.
    ours: HashMap<u32, Held>,
    /// Threads looked at that are not ours (named; unnamed ones are looked
    /// at again).
    others: std::collections::HashSet<u32>,
    /// The core and top our threads were last steered for, and when.
    applied: Option<(u8, u32, Instant)>,
    window: Window,
    line_at: Instant,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

const APPLY_EVERY: Duration = Duration::from_secs(10);
const LINE_EVERY: Duration = Duration::from_secs(10);
/// Ticks in a row a new thread must be on top before it takes over.
const HYSTERESIS: u32 = 3;

fn name_of(handle: HANDLE) -> String {
    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::System::Threading::GetThreadDescription;
    let mut name = std::ptr::null_mut();
    // SAFETY: the system allocates the string; we free it with LocalFree.
    unsafe {
        if GetThreadDescription(handle, &mut name) < 0 || name.is_null() {
            return String::new();
        }
        let len = (0..).take_while(|&i| *name.add(i) != 0).count();
        let text = String::from_utf16_lossy(std::slice::from_raw_parts(name, len));
        LocalFree(name.cast());
        text
    }
}

fn open(tid: u32) -> Option<HANDLE> {
    use windows_sys::Win32::System::Threading::{
        OpenThread, THREAD_QUERY_LIMITED_INFORMATION, THREAD_SET_LIMITED_INFORMATION,
    };
    // SAFETY: a thread of our own process, for these two rights only.
    let handle = unsafe {
        OpenThread(
            THREAD_QUERY_LIMITED_INFORMATION | THREAD_SET_LIMITED_INFORMATION,
            0,
            tid,
        )
    };
    (!handle.is_null()).then_some(handle)
}

/// The thread's selected sets (empty: none selected, any processor).
fn selected(handle: HANDLE) -> Vec<u32> {
    use windows_sys::Win32::System::Threading::GetThreadSelectedCpuSets;
    let mut ids = vec![0u32; 256];
    let mut n = 0u32;
    // SAFETY: a buffer of `ids.len()` ids.
    if unsafe { GetThreadSelectedCpuSets(handle, ids.as_mut_ptr(), ids.len() as u32, &mut n) } == 0
    {
        return Vec::new();
    }
    ids.truncate(n as usize);
    ids
}

fn select(handle: HANDLE, ids: &[u32]) -> bool {
    use windows_sys::Win32::System::Threading::SetThreadSelectedCpuSets;
    // SAFETY: an open thread handle and the system's own set ids (none:
    // the selection is cleared).
    unsafe { SetThreadSelectedCpuSets(handle, ids.as_ptr(), ids.len() as u32) != 0 }
}

/// Logical processors of core `core`, as set ids.
fn ids_of_core(sets: &[(u32, u8, u8, u8)], core: u8) -> Vec<u32> {
    sets.iter().filter(|s| s.3 == core).map(|s| s.0).collect()
}

/// `before` (or every set when empty) without core `core`.
fn without_core(sets: &[(u32, u8, u8, u8)], before: &[u32], core: u8) -> Vec<u32> {
    let r = ids_of_core(sets, core);
    let base: Vec<u32> = if before.is_empty() {
        sets.iter().map(|s| s.0).collect()
    } else {
        before.to_vec()
    };
    base.into_iter().filter(|id| !r.contains(id)).collect()
}

/// Picks the next top thread from this tick's call counts, with
/// hysteresis. Returns the new top when it changed.
fn next_top(
    top: Option<u32>,
    challenger: &mut Option<(u32, u32)>,
    this_tick: Option<u32>,
) -> Option<u32> {
    let leader = this_tick?;
    match top {
        None => {
            *challenger = None;
            Some(leader)
        }
        Some(t) if t == leader => {
            *challenger = None;
            None
        }
        Some(_) => {
            let streak = match *challenger {
                Some((c, n)) if c == leader => n + 1,
                _ => 1,
            };
            if streak >= HYSTERESIS {
                *challenger = None;
                Some(leader)
            } else {
                *challenger = Some((leader, streak));
                None
            }
        }
    }
}

/// From `cpu_groups::line` (every ~2 s): `seen` is the process's threads.
pub(crate) fn tick(seen: &[u32]) {
    let mode = mode();
    if mode == Mode::Off {
        return;
    }
    let now = Instant::now();
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let st = guard.get_or_insert_with(|| State {
        sets: crate::framelog::cpu_sets(),
        last: HashMap::new(),
        top: None,
        challenger: None,
        by_core: HashMap::new(),
        core: None,
        title: None,
        ours: HashMap::new(),
        others: Default::default(),
        applied: None,
        window: Window::default(),
        line_at: now,
    });
    let core_of = |sets: &[(u32, u8, u8, u8)], lp: usize| {
        sets.iter().find(|s| s.1 as usize == lp).map(|s| s.3)
    };

    // The calls since the last tick, per thread.
    let all: Vec<Arc<Seen>> = SEEN.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let mut leader: Option<(u32, u64)> = None;
    let mut deltas: HashMap<u32, [u32; LPS]> = HashMap::new();
    for s in &all {
        let calls = s.calls.load(Relaxed);
        let on: [u32; LPS] = std::array::from_fn(|i| s.on[i].load(Relaxed));
        let (c0, on0) = st.last.insert(s.tid, (calls, on)).unwrap_or((0, [0; LPS]));
        let d = calls - c0;
        st.window.calls += d;
        deltas.insert(s.tid, std::array::from_fn(|i| on[i].wrapping_sub(on0[i])));
        if d > 0 && leader.is_none_or(|l| d > l.1) {
            leader = Some((s.tid, d));
        }
    }
    if let Some(new) = next_top(st.top, &mut st.challenger, leader.map(|l| l.0)) {
        if st.top.is_some() {
            st.window.switches += 1;
        }
        st.top = Some(new);
        st.by_core.clear();
        st.core = None;
    }

    // Where the top thread ran, and against R.
    if let Some(top) = st.top
        && let Some(d) = deltas.get(&top)
    {
        for (lp, &n) in d.iter().enumerate() {
            if n == 0 {
                continue;
            }
            let Some(core) = core_of(&st.sets, lp) else {
                continue;
            };
            *st.by_core.entry(core).or_default() += u64::from(n);
            match st.core {
                Some(r) if r == core => st.window.on_r += u64::from(n),
                Some(_) => st.window.off_r += u64::from(n),
                None => {}
            }
        }
    }
    // R: the top thread's most-seen core, chosen when there is none, and
    // looked at again on each 10 s apply.
    let due = st
        .applied
        .is_none_or(|(_, _, at)| now.duration_since(at) >= APPLY_EVERY);
    if (st.core.is_none() || due)
        && let Some((&core, _)) = st.by_core.iter().max_by_key(|(c, n)| (**n, u8::MAX - **c))
    {
        st.core = Some(core);
    }

    // Our pool threads: forget gone ones, look at new ones.
    st.ours.retain(|id, _| seen.contains(id));
    st.others.retain(|id| seen.contains(id));
    let pools = pools();
    for &id in seen {
        if st.ours.contains_key(&id) || st.others.contains(&id) {
            continue;
        }
        let Some(handle) = open(id) else {
            continue;
        };
        let name = name_of(handle);
        if is_pool(&name, pools) {
            let before = selected(handle);
            st.ours.insert(
                id,
                Held {
                    handle: handle as usize,
                    before,
                    name,
                },
            );
        } else {
            // SAFETY: opened above.
            unsafe { CloseHandle(handle) };
            if !name.is_empty() {
                st.others.insert(id);
            }
        }
    }

    if mode == Mode::Reserve1
        && let (Some(top), Some(core)) = (st.top, st.core)
    {
        let changed = st.applied.is_none_or(|(c, t, _)| c != core || t != top);
        // The top thread: R's logical processors; a former top gets its
        // earlier set back.
        if st.title.as_ref().is_none_or(|(t, _)| *t != top) {
            if let Some((_, old)) = st.title.take() {
                select(old.handle as HANDLE, &old.before);
            }
            if let Some(handle) = open(top) {
                let before = selected(handle);
                let name = name_of(handle);
                st.title = Some((
                    top,
                    Held {
                        handle: handle as usize,
                        before,
                        name,
                    },
                ));
            }
        }
        let sets = st.sets.clone();
        let steer = |h: &Held, ids: &[u32], w: &mut Window| {
            if ids.is_empty() {
                return;
            }
            if select(h.handle as HANDLE, ids) {
                w.steered += 1;
            } else {
                w.failed += 1;
            }
        };
        if changed || due {
            if let Some((_, h)) = &st.title {
                steer(h, &ids_of_core(&sets, core), &mut st.window);
            }
            for h in st.ours.values() {
                steer(h, &without_core(&sets, &h.before, core), &mut st.window);
            }
            st.applied = Some((core, top, now));
        } else {
            // Threads first seen this tick.
            for h in st.ours.values() {
                let now_set = selected(h.handle as HANDLE);
                if now_set == h.before {
                    steer(h, &without_core(&sets, &h.before, core), &mut st.window);
                }
            }
        }
    }

    if now.duration_since(st.line_at) >= LINE_EVERY {
        line(st, mode, now);
    }
}

fn line(st: &mut State, mode: Mode, now: Instant) {
    let secs = now.duration_since(st.line_at).as_secs_f64().max(0.001);
    st.line_at = now;
    let w = std::mem::take(&mut st.window);
    let r_ids = st
        .core
        .map(|c| ids_of_core(&st.sets, c))
        .unwrap_or_default();
    let lps: Vec<u8> = st
        .core
        .map(|c| st.sets.iter().filter(|s| s.3 == c).map(|s| s.1).collect())
        .unwrap_or_default();
    // Our pool threads still allowed on R (read back).
    let allowed_on_r = st
        .ours
        .values()
        .filter(|h| {
            let s = selected(h.handle as HANDLE);
            s.is_empty() || s.iter().any(|id| r_ids.contains(id))
        })
        .count();
    let mut by_pool: HashMap<&str, u32> = HashMap::new();
    for h in st.ours.values() {
        let p = pools()
            .iter()
            .find(|p| h.name.starts_with(p.as_str()))
            .map_or("?", |p| p.as_str());
        *by_pool.entry(p).or_default() += 1;
    }
    let mut by_pool: Vec<String> = by_pool.iter().map(|(p, n)| format!("{p}:{n}")).collect();
    by_pool.sort();
    let top_name = st.title.as_ref().map_or("", |(_, h)| h.name.as_str());
    let sampled = w.on_r + w.off_r;
    tracing::info!(
        ?mode,
        top_tid = st.top.unwrap_or(0),
        top_name,
        core_r = st.core.map_or(-1, i32::from),
        core_r_lps = ?lps,
        ecl_calls_per_s = format!("{:.0}", w.calls as f64 / secs),
        submit_on_core = w.on_r,
        submit_off_core = w.off_r,
        submit_off_core_pct = format!("{:.1}", 100.0 * w.off_r as f64 / sampled.max(1) as f64),
        ours = st.ours.len(),
        ours_allowed_on_core = allowed_on_r,
        pools = format!("[{}]", by_pool.join(" ")),
        steered = w.steered,
        refused = w.failed,
        switches = w.switches,
        "cpu placement (10 s): the top submitting thread and its core R; submit_off_core = its calls on another core, \
         where our pools may run beside it; ours_allowed_on_core = our pool threads still allowed on R"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modes_parse() {
        assert_eq!(parse_mode(None), Mode::Off);
        assert_eq!(parse_mode(Some("reserve1")), Mode::Reserve1);
        assert_eq!(parse_mode(Some(" meter ")), Mode::Meter);
        assert_eq!(parse_mode(Some("1")), Mode::Off);
    }

    #[test]
    fn pool_names_match_by_prefix() {
        let pools: Vec<String> = POOLS.iter().map(|p| p.to_string()).collect();
        for name in [
            "vk-par-3",
            "vk-heap-sync-1",
            "dstorage 11",
            "dstorage gpu",
            "vk-pipeline-9",
            "vk-pipe-submit",
            "vk-submit-watch",
            "vk-present",
            "vk-ecl-stall",
            "victory apu 1",
        ] {
            assert!(is_pool(name, &pools), "{name}");
        }
        for name in ["victory-submit", "victory-defer-2", "", "GameThread"] {
            assert!(!is_pool(name, &pools), "{name}");
        }
    }

    #[test]
    fn a_new_top_needs_three_ticks() {
        let mut ch = None;
        assert_eq!(next_top(None, &mut ch, Some(7)), Some(7));
        assert_eq!(next_top(Some(7), &mut ch, Some(7)), None);
        assert_eq!(next_top(Some(7), &mut ch, Some(9)), None);
        assert_eq!(next_top(Some(7), &mut ch, Some(9)), None);
        assert_eq!(next_top(Some(7), &mut ch, Some(9)), Some(9));
        // A streak broken by the old top starts again.
        assert_eq!(next_top(Some(9), &mut ch, Some(4)), None);
        assert_eq!(next_top(Some(9), &mut ch, Some(9)), None);
        assert_eq!(next_top(Some(9), &mut ch, Some(4)), None);
        assert_eq!(next_top(Some(9), &mut ch, None), None);
    }

    /// This machine's sets: every logical processor once, and a core holds
    /// one or two of them (SMT siblings share the core index).
    #[test]
    fn this_machines_cores_hold_their_siblings() {
        let sets = crate::framelog::cpu_sets();
        assert!(!sets.is_empty());
        let mut by_core: HashMap<u8, u32> = HashMap::new();
        for s in &sets {
            *by_core.entry(s.3).or_default() += 1;
        }
        assert!(
            by_core.values().all(|&n| (1..=2).contains(&n)),
            "{by_core:?}"
        );
        let lps = std::thread::available_parallelism().map_or(0, |n| n.get());
        assert_eq!(sets.len(), lps);
    }

    #[test]
    fn sets_without_the_reserved_core() {
        // Six cores, two siblings each (as on a 5600X).
        let sets: Vec<(u32, u8, u8, u8)> = (0..12u8)
            .map(|lp| (256 + lp as u32, lp, 0, lp & !1))
            .collect();
        assert_eq!(ids_of_core(&sets, 4), vec![260, 261]);
        let rest = without_core(&sets, &[], 4);
        assert_eq!(rest.len(), 10);
        assert!(!rest.contains(&260) && !rest.contains(&261));
        // A thread that had its own set keeps it, less R.
        assert_eq!(without_core(&sets, &[256, 257, 260], 4), vec![256, 257]);
    }
}
