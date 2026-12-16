//! H35a: a line for every slow frame (`VICTORY_VK_SLOW_FRAME_MS`, default
//! 40; `0` off), so the right tail of `city-drive` (p90 36-41 ms, p99
//! 53-70 ms, max 170+ ms on a69f0f0ee while p50 sat at 25.8 ms) names its
//! own cause frame by frame instead of through 10 s totals.
//!
//! At each present (`frame_line::vk_presented`, on the presenting thread)
//! the running totals are read: victory-vk's [`victory_vk::pace`] totals
//! (the flip's waits, `vkQueuePresentKHR`, `vkQueueSubmit2`, the release
//! hook, the cold-page reclaim, the pipeline pool's frame step), the
//! pipelined submit's waits ([`crate::vkq::pipe_stats`]), the coalesced
//! flush's title side ([`crate::vkq::TITLE_SIDE_NS`]: entry, `sync_heaps`),
//! the card's idle clock, draws and draws dropped without a pipeline; and
//! the release's host intervals of the frame are taken
//! ([`victory_vk::list::card_gap::take_frame_host`]: the release, its
//! memory half, its hook, sparse binds, queue locks and calls, waits for a
//! pending list; each with its total, longest and count). A frame past the
//! threshold gets one line with the frame's share of each and the longest
//! single interval of each kind, and the process's commit, the PC's free
//! memory and the card's memory read then (those three only on such a
//! frame). Every other frame costs the loads and swaps above: no lock but
//! the pipe's stats and this module's, no allocation, no line.
//!
//! The lines start once the world has settled ([`SETTLE_FRAMES`] frames
//! and [`SETTLE_S`] s after the first present) and are rate limited to
//! [`LINES_PER_WINDOW`] per [`WINDOW_S`] s (the frames left out are
//! counted on the next line).

use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

use victory_vk::list::card_gap::{self as cg, FrameHost, Host};
use victory_vk::pace::{self, P};

/// Frames before the first line.
const SETTLE_FRAMES: u64 = 300;
/// Seconds after the first present before the first line.
const SETTLE_S: f64 = 20.0;
/// At most this many lines a window.
const LINES_PER_WINDOW: u32 = 20;
const WINDOW_S: f64 = 10.0;

/// `VICTORY_VK_SLOW_FRAME_MS` (default 40; `0` off): the threshold in ms.
/// The first call turns victory-vk's per-frame host totals on.
pub(crate) fn threshold_ms() -> f64 {
    static MS: OnceLock<f64> = OnceLock::new();
    *MS.get_or_init(|| {
        let ms = parse_threshold(std::env::var("VICTORY_VK_SLOW_FRAME_MS").ok().as_deref());
        if ms > 0.0 {
            cg::set_frame_host(true);
        }
        tracing::info!(
            threshold_ms = ms,
            settle_frames = SETTLE_FRAMES,
            settle_s = SETTLE_S,
            lines_per_10s = LINES_PER_WINDOW,
            "vk slow-frame line (H35a, VICTORY_VK_SLOW_FRAME_MS; 0 = off)"
        );
        ms
    })
}

/// The switch's value: unset or unreadable 40, else the number (negative
/// is off).
fn parse_threshold(v: Option<&str>) -> f64 {
    match v.map(str::trim) {
        None | Some("") => 40.0,
        Some(s) => s.parse::<f64>().map_or(40.0, |ms| ms.max(0.0)),
    }
}

/// The running totals at a present.
#[derive(Clone, Copy)]
struct Snap {
    at: Instant,
    pace: [u64; pace::COUNT],
    /// The pipe's push waits, present-job waits, drains, worker time (ns).
    pipe: [u64; 4],
    /// The coalesced flush's title entry and `sync_heaps` (ns).
    title: [u64; 2],
    card_idle_ns: u64,
    draws: u64,
    not_ready: u64,
}

fn snap() -> Snap {
    let pipe = crate::vkq::pipe_stats().map_or([0; 4], |s| {
        [s.wait_ns, s.done_wait_ns, s.drain_ns, s.worker_ns]
    });
    Snap {
        at: Instant::now(),
        pace: pace::snapshot(),
        pipe,
        title: [
            crate::vkq::TITLE_SIDE_NS[crate::vkq::TS_ENTRY].load(Relaxed),
            crate::vkq::TITLE_SIDE_NS[crate::vkq::TS_SYNC].load(Relaxed),
        ],
        card_idle_ns: victory_vk::submit::card_idle_ns(),
        draws: crate::draw::drawn(),
        not_ready: crate::vklist::not_ready_skips(),
    }
}

struct State {
    last: Snap,
    first: Instant,
    frames: u64,
    window: Instant,
    lines: u32,
    /// Slow frames not given a line since the last line (rate limit).
    left_out: u64,
    /// Since the start: slow frames, and of them with a line.
    slow: u64,
    said: u64,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// The frame's longest single intervals and other figures that are not
/// running totals.
struct Peaks {
    host: FrameHost,
    /// `[ring_ww_wait, ring_sync, tex_walk]` (ns).
    hook: [u64; 3],
    sync_max_ns: u64,
}

/// A present: the frame since the last one, and its line if it was slow.
pub(crate) fn presented() {
    let threshold = threshold_ms();
    if threshold <= 0.0 {
        return;
    }
    let now = snap();
    // Taken every frame so a slow frame's peaks are its own.
    let peaks = Peaks {
        host: cg::take_frame_host(),
        hook: victory_vk::submit::take_hook_frame_max(),
        sync_max_ns: crate::vkq::TITLE_SIDE_NS[crate::vkq::TS_SYNC_MAX].swap(0, Relaxed),
    };
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = guard.as_mut() else {
        *guard = Some(State {
            last: now,
            first: now.at,
            frames: 0,
            window: now.at,
            lines: 0,
            left_out: 0,
            slow: 0,
            said: 0,
        });
        return;
    };
    let prev = std::mem::replace(&mut s.last, now);
    s.frames += 1;
    let ms = (now.at - prev.at).as_secs_f64() * 1e3;
    if ms < threshold || s.frames < SETTLE_FRAMES || (now.at - s.first).as_secs_f64() < SETTLE_S {
        return;
    }
    s.slow += 1;
    if (now.at - s.window).as_secs_f64() >= WINDOW_S {
        s.window = now.at;
        s.lines = 0;
    }
    if s.lines >= LINES_PER_WINDOW {
        s.left_out += 1;
        return;
    }
    s.lines += 1;
    s.said += 1;
    let left_out = std::mem::take(&mut s.left_out);
    let (frame_no, slow, said) = (s.frames, s.slow, s.said);
    drop(guard);
    let mem = memory_now();
    tracing::info!(
        target: "victory_gpu::host::slow_frame",
        "{}",
        text(&prev, &now, &peaks, ms, mem, [frame_no, slow, said, left_out])
    );
}

/// The process's commit, the PC's free physical memory, the card's memory
/// in use and the PC's shared with it (MB). Read only on a slow frame.
fn memory_now() -> [u64; 4] {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: plain data the call fills in.
    let mut c: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
    c.cb = size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    unsafe { GlobalMemoryStatusEx(&mut m) };
    let [_, used, _, shared] = crate::stats::video_memory();
    [
        (c.PagefileUsage as u64) >> 20,
        m.ullAvailPhys >> 20,
        used >> 20,
        shared >> 20,
    ]
}

fn text(a: &Snap, b: &Snap, pk: &Peaks, ms: f64, mem: [u64; 4], n: [u64; 4]) -> String {
    let pm = |p: P| b.pace[p as usize].wrapping_sub(a.pace[p as usize]) as f64 / 1e6;
    let pc = |p: P| b.pace[p as usize].wrapping_sub(a.pace[p as usize]);
    let pipe = |i: usize| b.pipe[i].wrapping_sub(a.pipe[i]) as f64 / 1e6;
    let title = |i: usize| b.title[i].wrapping_sub(a.title[i]) as f64 / 1e6;
    let card_idle = b.card_idle_ns.wrapping_sub(a.card_idle_ns) as f64 / 1e6;
    let h = |k: Host| {
        let i = k as usize;
        (
            pk.host.n[i],
            pk.host.ns[i] as f64 / 1e6,
            pk.host.max_ns[i] as f64 / 1e6,
        )
    };
    let hs = |k: Host| {
        let (n, sum, max) = h(k);
        format!("{}={n}/{sum:.1}/{max:.1}", cg::host_name(k))
    };
    // The release phase with the longest single interval (the culprit of a
    // single spike): of the memory half, the hook, its ring and texture
    // parts, sparse binds, the queue lock and call, pending waits.
    let phases = [
        ("mem_before", h(Host::MemBefore).2),
        ("tex_hook", pk.hook[2] as f64 / 1e6),
        ("ring_ww", pk.hook[0] as f64 / 1e6),
        ("ring_sync", pk.hook[1] as f64 / 1e6),
        ("hook", h(Host::Hook).2),
        ("bind_sparse", h(Host::BindSparse).2),
        ("qsub_lock", h(Host::QsubLock).2),
        ("qsub_call", h(Host::QsubCall).2),
        ("wait_pending", h(Host::WaitPending).2),
    ];
    let top = phases
        .iter()
        .copied()
        .max_by(|x, y| x.1.total_cmp(&y.1))
        .unwrap_or(("none", 0.0));
    let (rel_n, rel_ms, rel_max) = h(Host::Release);
    format!(
        "vk slow frame: ms={ms:.1} frame={} card_idle_ms={card_idle:.1} card_busy_ms={:.1} \
         | title: pipe_wait_ms={:.1} (push={:.1} present_job={:.1} drain={:.1}) entry_ms={:.1} \
         sync_heaps_ms={:.1} sync_max_ms={:.1} \
         | release: n={rel_n} ms={rel_ms:.1} max={rel_max:.1} top={}:{:.1} \
         [{} {} {} {} {} {}] ring_ww_max={:.1} ring_sync_max={:.1} tex_hook_max={:.1} \
         pipe_worker_ms={:.1} release_hook_ms={:.1} \
         | present: handoff_ms={:.1} pres_khr_ms={:.1}/{} gate_ms={:.1} n2_wait_ms={:.1} \
         acquire_ms={:.1} skipped={} \
         | other: reclaim_ms={:.1}/{} pipe_on_frame_ms={:.1} evicted={} recreated={} \
         submit_pace_ms={:.1} \
         | draws={} not_ready={} \
         | mem: commit_mb={} avail_mb={} vram_mb={} shared_mb={} \
         | slow={} said={} left_out={} (host phases: name=count/sum_ms/max_ms)",
        n[0],
        (ms - card_idle).max(0.0),
        pipe(0) + pipe(1) + pipe(2),
        pipe(0),
        pipe(1),
        pipe(2),
        title(0),
        title(1),
        pk.sync_max_ns as f64 / 1e6,
        top.0,
        top.1,
        hs(Host::MemBefore),
        hs(Host::Hook),
        hs(Host::BindSparse),
        hs(Host::QsubLock),
        hs(Host::QsubCall),
        hs(Host::WaitPending),
        pk.hook[0] as f64 / 1e6,
        pk.hook[1] as f64 / 1e6,
        pk.hook[2] as f64 / 1e6,
        pipe(3),
        pm(P::ReleaseHookNs),
        pm(P::FlipHandoffNs),
        pm(P::PresKhrNs),
        pc(P::PresKhrCalls),
        pm(P::PresentGateNs),
        pm(P::FlipN2WaitNs),
        pm(P::FlipAcquireNs),
        pc(P::FlipsSkipped),
        pm(P::MemReclaimNs),
        pc(P::MemReclaims),
        pm(P::PipeOnFrameNs),
        pc(P::PipeEvicted),
        pc(P::PipeRecreated),
        pm(P::SubmitPaceNs),
        b.draws.wrapping_sub(a.draws),
        b.not_ready.wrapping_sub(a.not_ready),
        mem[0],
        mem[1],
        mem[2],
        mem[3],
        n[1],
        n[2],
        n[3],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slow_frame_threshold_defaults_to_40_and_0_is_off() {
        assert_eq!(parse_threshold(None), 40.0);
        assert_eq!(parse_threshold(Some("")), 40.0);
        assert_eq!(parse_threshold(Some(" 55 ")), 55.0);
        assert_eq!(parse_threshold(Some("0")), 0.0);
        assert_eq!(parse_threshold(Some("-3")), 0.0);
        assert_eq!(parse_threshold(Some("junk")), 40.0);
    }

    #[test]
    fn slow_frame_text_names_the_longest_release_phase() {
        let at = Instant::now();
        let a = Snap {
            at,
            pace: [0; pace::COUNT],
            pipe: [0; 4],
            title: [0; 2],
            card_idle_ns: 0,
            draws: 100,
            not_ready: 0,
        };
        let mut b = a;
        b.pace[P::PresKhrNs as usize] = 7_000_000;
        b.pace[P::PresKhrCalls as usize] = 1;
        b.card_idle_ns = 30_000_000;
        b.draws = 6658;
        let mut host = FrameHost::default();
        let rel = Host::Release as usize;
        let mb = Host::MemBefore as usize;
        let bs = Host::BindSparse as usize;
        host.n[rel] = 12;
        host.ns[rel] = 40_000_000;
        host.max_ns[rel] = 25_680_000;
        host.n[mb] = 12;
        host.ns[mb] = 22_000_000;
        host.max_ns[mb] = 21_000_000;
        host.n[bs] = 1;
        host.ns[bs] = 5_000_000;
        host.max_ns[bs] = 5_000_000;
        let pk = Peaks {
            host,
            hook: [1_000_000, 2_000_000, 3_000_000],
            sync_max_ns: 0,
        };
        let t = text(
            &a,
            &b,
            &pk,
            53.0,
            [30_000, 2_900, 13_000, 2_800],
            [9, 1, 1, 0],
        );
        assert!(t.contains("ms=53.0"), "{t}");
        assert!(t.contains("top=mem_before:21.0"), "{t}");
        assert!(t.contains("release: n=12 ms=40.0 max=25.7"), "{t}");
        assert!(t.contains("bind_sparse=1/5.0/5.0"), "{t}");
        assert!(t.contains("pres_khr_ms=7.0/1"), "{t}");
        assert!(t.contains("card_idle_ms=30.0 card_busy_ms=23.0"), "{t}");
        assert!(t.contains("draws=6558"), "{t}");
        assert!(t.contains("commit_mb=30000 avail_mb=2900"), "{t}");
    }
}
