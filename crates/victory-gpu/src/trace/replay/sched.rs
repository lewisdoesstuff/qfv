//! The loops: one thread per capture thread, each running its calls in
//! seq order; a call waits for
//! - the last call before it on the same object (a list, a queue, a fence;
//!   an `ExecuteCommandLists` also for each of its lists), wrapping to the
//!   loop before for an object's first call;
//! - the last creation before it (an object made by another thread);
//! - every call before it, if it submits, signals, waits, presents,
//!   creates, releases or changes title memory's shape (`barrier`).
//!
//! Completions are counted per call (the loop that last ran it) and as a
//! watermark over the loops' calls in order (every call before it is done).
//! A waiter spins, yields, then sleeps on the address (`WaitOnAddress`, 2 ms
//! at most); completers wake sleepers only when there are any.
//!
//! A watchdog stops the replay if nothing completes for 20 s (a hang must
//! not hold the card's lock for minutes): it names the oldest call left.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed, Ordering::SeqCst};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::{
    Call, Ctx, Loaded, Options, Summary, apply_desc, apply_frame, restore_start, run_call, set_loop,
};
use crate::trace::methods as m;

/// Per call: what it waits for.
struct Plan {
    /// `(call index, from the loop before)`.
    deps: Vec<(u32, bool)>,
    barrier: bool,
    /// The frame a present ends (1-based), or 0.
    frame: u32,
}

/// The objects a call orders against: its own (not the device: its
/// methods are descriptor writes and creations on any thread) and an
/// Execute's lists.
fn objects(c: &Call, args: &[u8]) -> Vec<u32> {
    let mut v = Vec::new();
    if c.this > 1 {
        v.push(c.this);
    }
    if matches!(c.method, m::Q_EXECUTE | m::Q_EXECUTE_X) {
        let mut d = crate::trace::format::Dec::new(args);
        if let (Ok(_count), Ok(1)) = (d.u32(), d.u8())
            && let Ok(n) = d.var()
        {
            for _ in 0..n {
                match d.u32() {
                    Ok(id) if id > 1 => v.push(id),
                    _ => break,
                }
            }
        }
    }
    v
}

fn is_barrier(method: u16) -> bool {
    matches!(
        method,
        m::Q_EXECUTE
            | m::Q_EXECUTE_X
            | m::Q_SIGNAL
            | m::Q_SIGNAL2
            | m::Q_WAIT
            | m::Q_PRESENT
            | m::Q_COPY_PAGES
            | m::F_SIGNAL
            | m::D_COPY_DESCRIPTORS
            | m::D_COPY_DESCRIPTORS_SIMPLE
            | m::XMEM_EVENT
            | m::HEAP_EVENT
            | m::COUNTER_WRITE
            | m::DESC_SYNC
    ) || m::creates(method)
        || m::releases(method)
}

static SLEEPERS: AtomicU32 = AtomicU32::new(0);

fn wake(addr: *const std::ffi::c_void) {
    if SLEEPERS.load(SeqCst) > 0 {
        // SAFETY: an address of ours.
        unsafe { windows_sys::Win32::System::Threading::WakeByAddressAll(addr) };
    }
}

/// Waits until `ready`, sleeping on `addr` (`size` bytes) when it takes
/// long.
fn wait_for(addr: *const std::ffi::c_void, size: usize, ready: impl Fn() -> bool) {
    for _ in 0..512 {
        if ready() {
            return;
        }
        std::hint::spin_loop();
    }
    for _ in 0..64 {
        if ready() {
            return;
        }
        std::thread::yield_now();
    }
    loop {
        if ready() {
            return;
        }
        SLEEPERS.fetch_add(1, SeqCst);
        let mut now = [0u8; 8];
        // SAFETY: `addr` holds `size` (4 or 8) readable bytes.
        unsafe { std::ptr::copy_nonoverlapping(addr.cast::<u8>(), now.as_mut_ptr(), size) };
        if !ready() {
            // SAFETY: as above; `now` holds what was there.
            unsafe {
                windows_sys::Win32::System::Threading::WaitOnAddress(
                    addr,
                    now.as_ptr().cast(),
                    size,
                    2,
                )
            };
        }
        SLEEPERS.fetch_sub(1, SeqCst);
    }
}

/// Runs the loops; returns the measured loops' numbers.
pub(crate) fn run_loops(cx: &Arc<Ctx>, l: &Loaded, opts: &Options) -> Summary {
    let mut calls: Vec<Call> = l
        .calls
        .iter()
        .copied()
        .filter(|c| c.seq <= l.end_seq)
        .collect();
    calls.sort_by_key(|c| c.seq);
    let n = calls.len();
    if n == 0 {
        tracing::error!("replay: the trace holds no calls");
        return Summary::default();
    }
    let frame_of: HashMap<u64, u32> = l.frames.iter().map(|(&k, &s)| (s, k)).collect();
    let window_frames = l.frames.keys().copied().max().unwrap_or(0);
    // Per object: its last call in the stream (the loop before's).
    let mut last_in_stream: HashMap<u32, u32> = HashMap::new();
    let mut last_creation: Option<u32> = None;
    for (i, c) in calls.iter().enumerate() {
        for o in objects(c, &l.bytes[c.at..c.at + c.len]) {
            last_in_stream.insert(o, i as u32);
        }
        if m::creates(c.method) {
            last_creation = Some(i as u32);
        }
    }
    let mut seen: HashMap<u32, u32> = HashMap::new();
    let mut creation: Option<u32> = None;
    let plans: Vec<Plan> = calls
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let mut deps = Vec::new();
            for o in objects(c, &l.bytes[c.at..c.at + c.len]) {
                match seen.insert(o, i as u32) {
                    Some(j) => deps.push((j, false)),
                    None => {
                        if let Some(&j) = last_in_stream.get(&o)
                            && j as usize != i
                        {
                            deps.push((j, true));
                        }
                    }
                }
            }
            match creation {
                Some(j) => deps.push((j, false)),
                None => {
                    if let Some(j) = last_creation
                        && j as usize != i
                    {
                        deps.push((j, true));
                    }
                }
            }
            if m::creates(c.method) {
                creation = Some(i as u32);
            }
            Plan {
                deps,
                barrier: is_barrier(c.method),
                frame: if c.method == m::Q_PRESENT {
                    frame_of.get(&c.seq).copied().unwrap_or(0)
                } else {
                    0
                },
            }
        })
        .collect();
    // The threads' calls.
    let mut by_tid: BTreeMap<u16, Vec<u32>> = BTreeMap::new();
    for (i, c) in calls.iter().enumerate() {
        by_tid.entry(c.tid).or_default().push(i as u32);
    }
    // `loops` passes over the window; the first `warm` presents are not
    // measured (textures, pipelines and the staging rings warm up there).
    let loops = u64::from(opts.loops.max(1));
    let warm = opts.warm as usize;
    tracing::info!(
        calls = n,
        threads = by_tid.len(),
        window_frames,
        loops,
        barriers = plans.iter().filter(|p| p.barrier).count(),
        "replay: the loops start"
    );
    let done: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
    // Per worker: what it is at, `phase << 56 | (index + 1)` (the watchdog's
    // report): 1 waiting for a call before it, 2 for every call before it,
    // 3 running the call, 4 writing a frame's memory changes.
    let at: Vec<AtomicU64> = (0..by_tid.len()).map(|_| AtomicU64::new(0)).collect();
    let wm = AtomicU64::new(0);
    let wrapped = AtomicU64::new(0);
    let stop = AtomicBool::new(false);
    // Per present: loop, frame, when, the card's idle clock (ns).
    let presents: Mutex<Vec<(u64, u32, Instant, u64)>> = Mutex::new(Vec::new());
    cx.looping.store(true, Relaxed);
    super::saving_start(true);
    // Frame 1's changes, before the first loop.
    apply_frame(cx, l, 1, 0);
    let n64 = n as u64;
    let advance = || {
        loop {
            let w = wm.load(SeqCst);
            let (lw, iw) = (w / n64, (w % n64) as usize);
            if lw >= loops || u64::from(done[iw].load(SeqCst)) < lw + 1 {
                return;
            }
            if wm.compare_exchange(w, w + 1, SeqCst, SeqCst).is_ok() {
                wake((&raw const wm).cast());
            }
        }
    };
    std::thread::scope(|s| {
        // The watchdog.
        s.spawn(|| {
            let mut last = (wm.load(SeqCst), Instant::now());
            while wm.load(SeqCst) < loops * n64 && !stop.load(Relaxed) {
                std::thread::sleep(Duration::from_millis(250));
                let w = wm.load(SeqCst);
                if w != last.0 {
                    last = (w, Instant::now());
                } else if last.1.elapsed() > Duration::from_secs(20) {
                    let i = (w % n64) as usize;
                    let c = calls[i];
                    tracing::error!(
                        loop_ = w / n64,
                        index = i,
                        seq = c.seq,
                        method = c.method,
                        tid = c.tid,
                        "replay: HANG: nothing completed for 20 s; the oldest call left is named (the replay stops)"
                    );
                    for (w, a) in at.iter().enumerate() {
                        let v = a.load(SeqCst);
                        let (phase, idx) = (v >> 56, (v & ((1 << 56) - 1)).saturating_sub(1) as usize);
                        if let Some(c) = calls.get(idx) {
                            tracing::error!(
                                worker = w,
                                tid = c.tid,
                                phase = ["idle", "waits for an earlier call", "waits for every earlier call", "runs", "writes a frame's memory"][phase as usize % 5],
                                index = idx,
                                seq = c.seq,
                                method = c.method,
                                "replay: HANG: a worker"
                            );
                        }
                    }
                    eprintln!("replay: HANG at call {i} (method {}, seq {}); stopping", c.method, c.seq);
                    std::process::exit(3);
                }
            }
        });
        for (w, (_, mine)) in by_tid.into_iter().enumerate() {
            let (calls, plans, done, wm, presents, wrapped) =
                (&calls, &plans, &done, &wm, &presents, &wrapped);
            let me = &at[w];
            let advance = &advance;
            s.spawn(move || {
                for lp in 0..loops {
                    // A loop starts once the last one's wrap is done (its
                    // lists recorded as at the window's start).
                    if lp > 0 {
                        wait_for((wrapped as *const AtomicU64).cast(), 8, || {
                            wrapped.load(SeqCst) >= lp
                        });
                    }
                    set_loop(lp);
                    for &i in &mine {
                        let i = i as usize;
                        let p = &plans[i];
                        let mark = |phase: u64| me.store(phase << 56 | (i as u64 + 1), SeqCst);
                        mark(1);
                        for &(j, wrap) in &p.deps {
                            let want = if wrap { lp } else { lp + 1 };
                            if want == 0 {
                                continue;
                            }
                            let cell = &done[j as usize];
                            wait_for((cell as *const AtomicU32).cast(), 4, || {
                                u64::from(cell.load(SeqCst)) >= want
                            });
                        }
                        if p.barrier {
                            mark(2);
                            let want = lp * n64 + i as u64;
                            wait_for((wm as *const AtomicU64).cast(), 8, || {
                                wm.load(SeqCst) >= want
                            });
                        }
                        let c = &calls[i];
                        // A CPU wait for a fence: done for the others at
                        // once (the title's thread blocks; the signal may
                        // come from a later call of another thread), then
                        // this thread waits.
                        let early = c.method == m::F_SET_EVENT;
                        if early {
                            done[i].store((lp + 1) as u32, SeqCst);
                            wake((&raw const done[i]).cast());
                            advance();
                        }
                        mark(3);
                        let args = &l.bytes[c.at..c.at + c.len];
                        if c.method == m::DESC_SYNC {
                            if let Some(b) = args.get(..4) {
                                let k = u32::from_le_bytes(b.try_into().expect("4 bytes"));
                                apply_desc(cx, l, k);
                            }
                        } else {
                            let _ = run_call(cx, c, args);
                        }
                        if p.frame != 0 {
                            cx.pace();
                            if cx.serial() {
                                cx.drain_queues(l);
                            }
                            mark(4);
                            let now = Instant::now();
                            {
                                let mut ps = presents.lock().unwrap_or_else(|e| e.into_inner());
                                let since = ps.last().map_or(0.0, |x| {
                                    now.duration_since(x.2).as_secs_f64() * 1000.0
                                });
                                ps.push((lp, p.frame, now, victory_vk::submit::card_idle_ns()));
                                if ps.len() == warm.max(1) {
                                    // The measured frames start: the vk
                                    // counters' totals from here.
                                    victory_vk::bump_stats_epoch();
                                }
                                tracing::info!(
                                    loop_ = lp,
                                    frame = p.frame,
                                    ms = %format_args!("{since:.1}"),
                                    "replay: present"
                                );
                            }
                            if p.frame == window_frames {
                                if lp + 1 == loops {
                                    // The measured frames end.
                                    victory_vk::bump_stats_epoch();
                                }
                                if lp + 1 < loops {
                                    // The next loop starts from the
                                    // window's start: the card done with
                                    // this loop, the lists closed at the
                                    // window's start recorded as then (the
                                    // title records a frame ahead: frame
                                    // 1 runs lists recorded before the
                                    // window), what the deltas changed back.
                                    cx.wait_all_signaled();
                                    cx.drain_queues(l);
                                    restore_start(cx, l);
                                    set_loop(lp + 1);
                                    for c in &l.restart {
                                        let _ = run_call(cx, c, &l.bytes[c.at..c.at + c.len]);
                                    }
                                    set_loop(lp);
                                    apply_frame(cx, l, 1, lp + 1);
                                    wrapped.store(lp + 1, SeqCst);
                                    wake((wrapped as *const AtomicU64).cast());
                                }
                            } else {
                                apply_frame(cx, l, p.frame + 1, lp);
                            }
                        }
                        if !early {
                            done[i].store((lp + 1) as u32, SeqCst);
                            wake((&raw const done[i]).cast());
                            advance();
                        }
                    }
                }
            });
        }
    });
    stop.store(true, Relaxed);
    summarize(
        &presents.into_inner().unwrap_or_else(|e| e.into_inner()),
        warm,
    )
}

/// The measured frames' times (present to present) and card idle: every
/// present after the first `warm`, but a later loop's first frame (it holds
/// the write-back of the window's start, `restore_start`, not the title's).
fn summarize(presents: &[(u64, u32, Instant, u64)], warm: usize) -> Summary {
    let mut p: Vec<(u64, u32, Instant, u64)> = presents.to_vec();
    p.sort_by_key(|x| x.2);
    let mut ms: Vec<f64> = Vec::new();
    let mut idle_ns = 0u64;
    for (i, w) in p.windows(2).enumerate() {
        let (lp, frame, t, idle) = w[1];
        if i + 1 >= warm && !(lp > 0 && frame == 1) {
            ms.push(t.duration_since(w[0].2).as_secs_f64() * 1000.0);
            idle_ns += idle.saturating_sub(w[0].3);
        }
    }
    if ms.is_empty() {
        return Summary::default();
    }
    let total: f64 = ms.iter().sum();
    let mut sorted = ms.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let q = |f: f64| sorted[((sorted.len() as f64 - 1.0) * f).round() as usize];
    let card_idle_ms = idle_ns as f64 / 1e6 / ms.len() as f64;
    Summary {
        frames: ms.len(),
        mean_ms: total / ms.len() as f64,
        p50_ms: q(0.5),
        p90_ms: q(0.9),
        p99_ms: q(0.99),
        card_idle_ms,
        device_lost: victory_vk::sync::is_lost(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    /// The first `warm` presents and a later pass's first frame are left
    /// out; card idle is per measured frame.
    #[test]
    fn summary_leaves_out_warm_up_and_wraps() {
        let t0 = Instant::now();
        let ms = |n: u64| t0 + Duration::from_millis(n);
        // Pass 0: frames 1..=3 at 0, 100, 130, 160 ms; pass 1: frame 1 at
        // 1160 (the write-back), frames 2, 3 at 1190, 1230.
        let presents = [
            (0, 1, ms(0), 0),
            (0, 2, ms(100), 0),
            (0, 3, ms(130), 5_000_000),
            (1, 1, ms(1160), 5_000_000),
            (1, 2, ms(1190), 7_000_000),
            (1, 3, ms(1230), 7_000_000),
        ];
        let s = summarize(&presents, 2);
        // Measured: pass 0 frame 3 (30), pass 1 frames 2 (30) and 3 (40).
        assert_eq!(s.frames, 3);
        assert!((s.mean_ms - 100.0 / 3.0).abs() < 0.5, "{}", s.mean_ms);
        assert!((s.p50_ms - 30.0).abs() < 0.5);
        assert!(
            (s.card_idle_ms - 7.0 / 3.0).abs() < 0.01,
            "{}",
            s.card_idle_ms
        );
        assert_eq!(summarize(&presents, 10).frames, 0);
    }
}
