//! The sampled split of recording time (diagnostic lines): which calls are
//! timed, their parts, and the shared sums.

use super::*;

/// Wave 13: outside-ECL recording CPU ns totals (10 s, summed across recording
/// threads): `[reset_ns, close_ns, draw_dispatch_ns]`.
pub(crate) static REC_CPU_NS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// `VICTORY_VK_REC_TIME_EVERY` (default 8; `1` times every call): one draw
/// or dispatch in this many is timed for `REC_CPU_NS[2]`, its time counted
/// that many times. WPR 1958 (house-pan): the two `Instant::now` a call
/// (QueryPerformanceCounter) were 3.7% of the render workers' time in the
/// list calls, for a 10 s log line's total.
pub(super) fn rec_time_every() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_VK_REC_TIME_EVERY")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(128)
    })
}

/// `VICTORY_REC_TIMER_SAMPLE` (default ON; `=0` / `off` times every reset
/// and close): sample 1-in-64 `Reset`/`Close` calls with a thread-local
/// counter (zero QPC syscalls and zero atomics on the 63/64 fast path).
pub(super) fn rec_timer_sample() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_REC_TIMER_SAMPLE").is_none_or(|v| {
            let v = v.to_string_lossy();
            let v = v.trim();
            v != "0" && !v.eq_ignore_ascii_case("off")
        })
    })
}

pub(super) struct RecTimer(
    pub(super) usize,
    pub(super) std::time::Instant,
    pub(super) u64,
);

impl RecTimer {
    #[inline]
    pub(super) fn start(slot: usize) -> Option<Self> {
        if !rec_timer_sample() {
            return Some(Self(slot, std::time::Instant::now(), 1));
        }
        std::thread_local! {
            static TICK: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
        }
        let sample = TICK
            .try_with(|c| {
                let n = c.get();
                c.set(n.wrapping_add(1));
                n & 63 == 0
            })
            .unwrap_or(false);
        sample.then(|| Self(slot, std::time::Instant::now(), 64))
    }
}

impl Drop for RecTimer {
    fn drop(&mut self) {
        REC_CPU_NS[self.0].fetch_add(
            self.1.elapsed().as_nanos() as u64 * self.2,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
}

// ---- H23: where `rec_draw` goes (the `vk h23 rec split (10 s)` line) ----

/// H23: a draw's parts, in order (each a [`REC_SPLIT`] sum of time-stamp
/// counter ticks of the split's samples, times their weight): the pipeline
/// found (and the checks before it), the stages' arguments (`bind_stage`),
/// the vertex and index buffers, the claims and notes after them, the
/// recorder's draw (its state and the Vulkan calls), what is left.
pub(super) const SP_PIPE: usize = 0;
const SP_BIND: usize = 1;
const SP_IA: usize = 2;
const SP_CLAIM: usize = 3;
const SP_VK: usize = 4;
const SP_TAIL: usize = 5;
/// The sampled draws' whole ticks (weighted) and their count.
pub(super) const SP_DRAW: usize = 6;
pub(super) const SP_DRAW_N: usize = 7;
/// The sampled dispatches' ticks (weighted) and their count.
pub(super) const SP_DISP: usize = 8;
pub(super) const SP_DISP_N: usize = 9;
/// On-processor samples: the thread's cycles (`QueryThreadCycleTime`, less
/// the query's own) against time-stamp ticks over the same calls.
pub(super) const SP_CPU_CYC: usize = 10;
pub(super) const SP_CPU_TSC: usize = 11;
pub(super) const SP_CPU_N: usize = 12;
/// Stage binds kept by [`BindMemo::stage_keeps`] (across pipelines).
pub(super) const SP_KEPT_X: usize = 13;
/// Graphics pipelines found by the 1-entry path, the list's cache, and
/// those asked of `vkpipe::graphics` (with its wait).
pub(super) const SP_PIPE_FAST: usize = 14;
pub(super) const SP_PIPE_CACHE: usize = 15;
pub(super) const SP_PIPE_ASKED: usize = 16;
/// Vertex slots and index buffers resolved; vertex and index sets that
/// changed nothing (the bound views kept).
pub(super) const SP_VB_SLOTS: usize = 17;
pub(super) const SP_IB: usize = 18;
pub(super) const SP_VB_SAME: usize = 19;
pub(super) const SP_IB_SAME: usize = 20;
/// A dispatch's parts, as a draw's: the pipeline found, the twins and pooled
/// images before it, the stage's arguments, the recorder's dispatch, and what
/// follows it (the twins' copies back, the claims, the notes).
pub(super) const SP_D_PIPE: usize = 21;
pub(super) const SP_N: usize = 26;

/// H23: the split's shared sums (10 s, every recording thread's, added once
/// a recording).
pub(super) static REC_SPLIT: [AtomicU64; SP_N] = [const { AtomicU64::new(0) }; SP_N];

/// The processor's time-stamp counter (a few cycles, no system call).
#[inline]
pub(super) fn tsc() -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: RDTSC has no preconditions on x86-64.
        unsafe { core::arch::x86_64::_rdtsc() }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        static BASE: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
        BASE.get_or_init(Instant::now).elapsed().as_nanos() as u64
    }
}

/// The calling thread's cycles so far (`QueryThreadCycleTime`).
pub(super) fn thread_cycles() -> u64 {
    use windows_sys::Win32::System::Threading::GetCurrentThread;
    use windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime;
    let mut c = 0u64;
    // SAFETY: the pseudo-handle of the calling thread; `c` is a valid out.
    unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut c) };
    c
}

/// H23: which sample a call is ([`Side::split_this`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Sampling {
    None,
    /// The split's, of this weight.
    Split(u32),
    /// The on-processor sample.
    Cpu,
}

/// H23: a draw's split marks (`tsc` at each part's end; `[0]` its start),
/// taken on the split's sample only.
#[derive(Clone, Copy, Default)]
pub(super) struct SplitMarks {
    pub(super) on: bool,
    pub(super) at: [u64; 7],
}

impl SplitMarks {
    #[inline]
    pub(super) fn mark(&mut self, i: usize) {
        if self.on {
            self.at[i] = tsc();
        }
    }
}

/// H23: when the split's line is next due (time-stamp ticks; 0: not yet
/// started), and the (clock, ticks) it was last said at.
static SPLIT_DUE: AtomicU64 = AtomicU64::new(0);
static SPLIT_LAST: std::sync::Mutex<Option<(Instant, u64)>> = std::sync::Mutex::new(None);

/// The dispatches' parts of `s`.
pub(super) fn dispatch_parts(s: &[u64; SP_N]) -> [u64; 5] {
    std::array::from_fn(|i| s[SP_D_PIPE + i])
}

/// H23: says the split's line when 10 s have passed (or a replay's stats
/// epoch moved). One relaxed load and a counter read when not due.
pub(super) fn split_log_maybe() {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    let now = tsc();
    let due = now >= SPLIT_DUE.load(Relaxed);
    // A replay's new stats epoch says the line now (`victory_vk::stats_due`).
    let forced = !due && victory_vk::stats_due(&SEEN);
    if !due && !forced {
        return;
    }
    let Ok(mut last) = SPLIT_LAST.try_lock() else {
        return;
    };
    let clock = Instant::now();
    let Some((then, then_tsc)) = *last else {
        *last = Some((clock, now));
        // Looked at again in ~1 s of a ≥1 GHz counter, then timed properly.
        SPLIT_DUE.store(now.saturating_add(1 << 30), Relaxed);
        return;
    };
    let ns = clock.duration_since(then).as_nanos() as f64;
    let ticks = now.saturating_sub(then_tsc) as f64;
    if ns <= 0.0 || ticks <= 0.0 {
        return;
    }
    let per_ns = ticks / ns;
    if ns < 10e9 && !forced {
        let left = ((10e9 - ns) * per_ns) as u64;
        SPLIT_DUE.store(now.saturating_add(left.max(1)), Relaxed);
        return;
    }
    *last = Some((clock, now));
    SPLIT_DUE.store(now.saturating_add((10e9 * per_ns) as u64), Relaxed);
    drop(last);
    let s: [u64; SP_N] = std::array::from_fn(|i| REC_SPLIT[i].swap(0, Relaxed));
    let ms = |t: u64| t as f64 / per_ns / 1e6;
    // A sample's weight is `rec_time_every` (fixed for the run): the
    // weighted sums stand for every call, and a sampled call's mean is the
    // sum over the weight and the samples.
    let every = f64::from(rec_time_every());
    let per = |t: u64, n: u64| {
        if n == 0 {
            0.0
        } else {
            t as f64 / per_ns / every / n as f64
        }
    };
    let draw_w = s[SP_DRAW];
    let disp_w = s[SP_DISP];
    let oncpu = if s[SP_CPU_TSC] == 0 {
        0.0
    } else {
        100.0 * s[SP_CPU_CYC] as f64 / s[SP_CPU_TSC] as f64
    };
    tracing::info!(
        on = u8::from(crate::vkpipe::rec_opt_on()),
        tsc_ghz = %format_args!("{per_ns:.2}"),
        draw_ms = %format_args!("{:.0}", ms(draw_w)),
        dispatch_ms = %format_args!("{:.0}", ms(disp_w)),
        draw_split_ms = %format_args!(
            "pipe={:.0} bind={:.0} ia={:.0} claim={:.0} vk={:.0} tail={:.0}",
            ms(s[SP_PIPE]),
            ms(s[SP_BIND]),
            ms(s[SP_IA]),
            ms(s[SP_CLAIM]),
            ms(s[SP_VK]),
            ms(s[SP_TAIL]),
        ),
        dispatch_split_ms = %dispatch_parts(&s).map(ms).map(|v| format!("{v:.0}")).join("/"),
        // Per sampled call (ns): the samples' unweighted means.
        per_call_ns = %format_args!(
            "draw={:.0} dispatch={:.0}",
            per(draw_w, s[SP_DRAW_N]),
            per(disp_w, s[SP_DISP_N]),
        ),
        samples = %format_args!("draws={} dispatches={} oncpu={}", s[SP_DRAW_N], s[SP_DISP_N], s[SP_CPU_N]),
        oncpu_pct = %format_args!("{oncpu:.0}"),
        stage_binds = %format_args!("kept_across_pipelines={}", s[SP_KEPT_X]),
        pipes = %format_args!(
            "fast={} list_cache={} asked={}",
            s[SP_PIPE_FAST], s[SP_PIPE_CACHE], s[SP_PIPE_ASKED]
        ),
        ia = %format_args!(
            "vb_slots_resolved={} ib_resolved={} vb_sets_same={} ib_sets_same={}",
            s[SP_VB_SLOTS], s[SP_IB], s[SP_VB_SAME], s[SP_IB_SAME]
        ),
        "vk h23 rec split (10 s) (dispatch_split_ms: pipe/twins/bind/vk/tail)"
    );
}
