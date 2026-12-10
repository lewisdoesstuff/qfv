//! `VICTORY_VK_FRAME_TRACE=1` (default off): every frame's length at the
//! title's present, and what the long ones were made of, for the frame
//! pacing hunt (12-09 playtest: "fps read decent, but felt bad; a very
//! regular pacing to the long frames"; p99 sat at 63-73 ms while the mean
//! was 25-37 ms).
//!
//! At the end of each of the title's present calls (the point the bench
//! measures frames at) the running totals are read: victory-vk's
//! [`victory_vk::pace`] totals (the flip's parts on whichever thread runs
//! it, `vkQueuePresentKHR`, `vkQueueSubmit2`, the release hook, the pipeline
//! pool's frame step, the cold-page reclaim), this crate's [`G`] totals (the
//! title's calls, the housekeeping passes), the pipelined submit's stats,
//! the card's idle clock, the presenting thread's and the process's
//! processor time. The differences since the present before are that
//! frame's.
//!
//! - **Spikes**: a frame over [`SPIKE_MS`] or over 1.5x the median of the
//!   last [`MEDIAN_OF`] frames gets a line of its own: how far it was from
//!   the last spike (frames, ms), and every part above beside the median
//!   frame's.
//! - **Cadence**, every [`WINDOW_S`] s: the window's frames (p50, p90, p99,
//!   max), how many fell in each 60 Hz tick bucket, the spikes and the gaps
//!   between them, the card's own flip-to-flip gaps, how often each
//!   housekeeping pass coincided with a spike against how often it ran,
//!   and every frame's length with the letters of what ran in it.
//!
//! The counters are plain atomic adds in every build; the reads, the
//! per-frame record and the lines only with the switch on.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use vkp::P;

/// victory-vk's totals (all zero without the vk backend).
#[cfg(feature = "vk")]
mod vkp {
    pub(super) use victory_vk::pace::{
        COUNT, P, set_flip_times, snapshot, take_flip_times, take_shown,
    };

    pub(super) fn card_idle_ns() -> u64 {
        victory_vk::submit::card_idle_ns()
    }
}

#[cfg(not(feature = "vk"))]
#[allow(dead_code)]
mod vkp {
    /// `victory_vk::pace::P`'s names.
    #[derive(Clone, Copy)]
    #[repr(usize)]
    pub(super) enum P {
        FlipN2WaitNs,
        FlipHandoffNs,
        FlipAcquireNs,
        FlipNs,
        Flips,
        FlipsSkipped,
        PresKhrNs,
        PresKhrCalls,
        PresentGateNs,
        QsubLockNs,
        QsubCallNs,
        ReleaseHookNs,
        PipeOnFrameNs,
        PipeDestroyed,
        PipeEvicted,
        PipeRecreated,
        MemReclaimNs,
        MemReclaims,
        SubmitPaceNs,
        SubmitPaces,
        Count,
    }

    pub(super) const COUNT: usize = P::Count as usize;

    pub(super) fn snapshot() -> [u64; COUNT] {
        [0; COUNT]
    }

    pub(super) fn set_flip_times(_: bool) {}

    pub(super) fn take_flip_times(_: &mut Vec<u64>) {}

    pub(super) fn take_shown(_: &mut Vec<u64>) {}

    pub(super) fn card_idle_ns() -> u64 {
        0
    }
}

/// This crate's totals (ns unless said otherwise).
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum G {
    /// The title's present call (all of it), on the presenting thread.
    TitlePresentNs,
    /// The title's `ExecuteCommandLists` calls, every thread, and how many.
    TitleEclNs,
    TitleEcls,
    /// The title's blocking fence waits that run through us (a null event).
    TitleFenceBlockNs,
    /// The title entry's housekeeping steps (`vk_tex::entry_steps`), of
    /// them the residency step.
    EntryStepsNs,
    ResidencyNs,
    /// `descriptor::sync_heaps` (vk: `sync_heaps_vk`).
    SyncHeapsNs,
    /// The vk texture budget audit pass (`vk-tex-audit`), and how many.
    TexAuditNs,
    TexAudits,
    /// The once-a-second frame line burst on the presenting thread.
    FrameLinesNs,
    FrameLines,
    Count,
}

const GN: usize = G::Count as usize;
static GTOT: [AtomicU64; GN] = [const { AtomicU64::new(0) }; GN];

/// Adds to a total.
#[inline]
pub(crate) fn add(g: G, n: u64) {
    GTOT[g as usize].fetch_add(n, Relaxed);
}

/// Adds the ns since `t0`.
#[inline]
pub(crate) fn add_since(g: G, t0: Instant) {
    add(g, t0.elapsed().as_nanos() as u64);
}

/// Times a scope into `g` with the trace on (nothing read without it).
pub(crate) struct Timer(Option<(G, Instant)>);

impl Timer {
    #[inline]
    pub(crate) fn new(g: G) -> Timer {
        Timer(on().then(|| (g, Instant::now())))
    }
}

impl Drop for Timer {
    #[inline]
    fn drop(&mut self) {
        if let Some((g, t0)) = self.0 {
            add_since(g, t0);
        }
    }
}

thread_local! {
    /// The frame waits' sleep on this thread (µs), read at its presents.
    static PACE_HERE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// A frame wait slept `us` on this thread.
pub(crate) fn paced_here(us: u64) {
    PACE_HERE.with(|c| c.set(c.get() + us));
}

/// `VICTORY_VK_FRAME_TRACE=1`.
pub(crate) fn on() -> bool {
    level() > 0
}

/// `VICTORY_VK_FRAME_TRACE`: 0 off, 1 spikes and cadence, 2 also a short
/// line for every frame.
fn level() -> u8 {
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| {
        let level = match std::env::var("VICTORY_VK_FRAME_TRACE").as_deref().map(str::trim) {
            Ok("1") => 1,
            Ok("2") => 2,
            _ => 0,
        };
        if level > 0 {
            vkp::set_flip_times(true);
            tracing::info!(
                level,
                spike_ms = SPIKE_MS,
                window_s = WINDOW_S,
                "vk frame trace on (VICTORY_VK_FRAME_TRACE): a line per spike, a cadence line every window (2: and a line per frame)"
            );
        }
        level
    })
}

/// A frame over this is a spike (also any over 1.5x the recent median).
const SPIKE_MS: f64 = 45.0;
const SPIKE_RATIO: f64 = 1.5;
/// Frames in the rolling median.
const MEDIAN_OF: usize = 31;
/// Seconds per cadence line.
const WINDOW_S: f64 = 5.0;

/// The per-frame columns, all differences over the frame, ms unless said.
#[derive(Clone, Copy, Default)]
struct Cols {
    present_call: f64,
    paced_here: f64,
    thread_cpu: f64,
    process_cpu: f64,
    ecl: f64,
    ecls: f64,
    fence_block: f64,
    pipe_push_wait: f64,
    pipe_present_wait: f64,
    pipe_drain: f64,
    pipe_worker: f64,
    flip: f64,
    flip_n2: f64,
    flip_handoff: f64,
    flip_acquire: f64,
    flips_skipped: f64,
    pres_khr: f64,
    pres_khr_calls: f64,
    present_gate: f64,
    qsub_lock: f64,
    qsub_call: f64,
    hook: f64,
    card_idle: f64,
    pipe_on_frame: f64,
    pipe_destroyed: f64,
    pipe_evicted: f64,
    pipe_recreated: f64,
    reclaim: f64,
    reclaims: f64,
    entry_steps: f64,
    residency: f64,
    sync_heaps: f64,
    tex_audit: f64,
    tex_audits: f64,
    frame_lines: f64,
}

/// Tags: what ran in a frame (a letter each in the cadence line).
const TAGS: [(char, &str); 8] = [
    ('E', "pipeline evict"),
    ('D', "pipeline destroy"),
    ('R', "pipeline re-make"),
    ('M', "cold-page reclaim"),
    ('A', "texture audit"),
    ('L', "frame line"),
    ('W', "present wait > 8 ms"),
    ('K', "vkQueuePresentKHR > 8 ms"),
];

fn tags_of(c: &Cols) -> u8 {
    let mut t = 0u8;
    let bits = [
        c.pipe_evicted > 0.0,
        c.pipe_destroyed > 0.0,
        c.pipe_recreated > 0.0,
        c.reclaims > 0.0,
        c.tex_audits > 0.0,
        c.frame_lines > 0.0,
        c.pipe_present_wait + c.flip_n2 > 8.0,
        c.pres_khr > 8.0,
    ];
    for (i, b) in bits.iter().enumerate() {
        if *b {
            t |= 1 << i;
        }
    }
    t
}

#[derive(Clone, Copy)]
struct Snap {
    at: Instant,
    vk: [u64; vkp::COUNT],
    g: [u64; GN],
    card_idle_ns: u64,
    thread_us: u64,
    process_us: u64,
    pipe: [u64; 4],
}

fn snap() -> Snap {
    let (tu, tk) = crate::framelog::thread_times();
    let (pu, pk) = crate::framelog::process_times();
    #[cfg(feature = "vk")]
    let pipe = crate::vkq::pipe_stats().map_or([0; 4], |s| {
        [s.wait_ns, s.done_wait_ns, s.drain_ns, s.worker_ns]
    });
    #[cfg(not(feature = "vk"))]
    let pipe = [0; 4];
    Snap {
        at: Instant::now(),
        vk: vkp::snapshot(),
        g: std::array::from_fn(|i| GTOT[i].load(Relaxed)),
        card_idle_ns: vkp::card_idle_ns(),
        thread_us: tu + tk,
        process_us: pu + pk,
        pipe,
    }
}

fn cols(a: &Snap, b: &Snap, paced_us: u64) -> Cols {
    let v = |p: P| b.vk[p as usize].wrapping_sub(a.vk[p as usize]) as f64;
    let vm = |p: P| v(p) / 1e6;
    let g = |x: G| b.g[x as usize].wrapping_sub(a.g[x as usize]) as f64;
    let gm = |x: G| g(x) / 1e6;
    let pm = |i: usize| b.pipe[i].wrapping_sub(a.pipe[i]) as f64 / 1e6;
    Cols {
        present_call: gm(G::TitlePresentNs),
        paced_here: paced_us as f64 / 1e3,
        thread_cpu: b.thread_us.wrapping_sub(a.thread_us) as f64 / 1e3,
        process_cpu: b.process_us.wrapping_sub(a.process_us) as f64 / 1e3,
        ecl: gm(G::TitleEclNs),
        ecls: g(G::TitleEcls),
        fence_block: gm(G::TitleFenceBlockNs),
        pipe_push_wait: pm(0),
        pipe_present_wait: pm(1),
        pipe_drain: pm(2),
        pipe_worker: pm(3),
        flip: vm(P::FlipNs),
        flip_n2: vm(P::FlipN2WaitNs),
        flip_handoff: vm(P::FlipHandoffNs),
        flip_acquire: vm(P::FlipAcquireNs),
        flips_skipped: v(P::FlipsSkipped),
        pres_khr: vm(P::PresKhrNs),
        pres_khr_calls: v(P::PresKhrCalls),
        present_gate: vm(P::PresentGateNs),
        qsub_lock: vm(P::QsubLockNs),
        qsub_call: vm(P::QsubCallNs),
        hook: vm(P::ReleaseHookNs),
        card_idle: b.card_idle_ns.wrapping_sub(a.card_idle_ns) as f64 / 1e6,
        pipe_on_frame: vm(P::PipeOnFrameNs),
        pipe_destroyed: v(P::PipeDestroyed),
        pipe_evicted: v(P::PipeEvicted),
        pipe_recreated: v(P::PipeRecreated),
        reclaim: vm(P::MemReclaimNs),
        reclaims: v(P::MemReclaims),
        entry_steps: gm(G::EntryStepsNs),
        residency: gm(G::ResidencyNs),
        sync_heaps: gm(G::SyncHeapsNs),
        tex_audit: gm(G::TexAuditNs),
        tex_audits: g(G::TexAudits),
        frame_lines: g(G::FrameLines),
    }
}

fn text(c: &Cols, dt: f64) -> String {
    format!(
        "title: present call {:.1} (pipe: present-job wait {:.1}, push wait {:.1}, drain {:.1}), paced {:.1}, \
         render thread cpu {:.1}, {:.0} ECLs {:.1}, fence block {:.1} | flip {:.1} (N-2 wait {:.1}, handoff {:.1}, \
         acquire {:.1}) | present gate {:.1}, QueuePresentKHR {:.1} in {:.0} | submit: qsub lock {:.1} call {:.1}, release hook {:.1}, \
         pipe worker busy {:.1} | card busy {:.1} idle {:.1} | process cpu {:.0} ({:.1} cores) | pipelines: on_frame \
         {:.2}, evicted {:.0}, destroyed {:.0}, re-made {:.0} | reclaim {:.0} runs {:.1} | entry steps {:.1} (residency \
         {:.1}), sync heaps {:.1} | texture audit {:.0} runs {:.0} ms | frame lines {:.0}",
        c.present_call,
        c.pipe_present_wait,
        c.pipe_push_wait,
        c.pipe_drain,
        c.paced_here,
        c.thread_cpu,
        c.ecls,
        c.ecl,
        c.fence_block,
        c.flip,
        c.flip_n2,
        c.flip_handoff,
        c.flip_acquire,
        c.present_gate,
        c.pres_khr,
        c.pres_khr_calls,
        c.qsub_lock,
        c.qsub_call,
        c.hook,
        c.pipe_worker,
        (dt - c.card_idle).max(0.0),
        c.card_idle,
        c.process_cpu,
        if dt > 0.0 { c.process_cpu / dt } else { 0.0 },
        c.pipe_on_frame,
        c.pipe_evicted,
        c.pipe_destroyed,
        c.pipe_recreated,
        c.reclaims,
        c.reclaim,
        c.entry_steps,
        c.residency,
        c.sync_heaps,
        c.tex_audits,
        c.tex_audit,
        c.frame_lines,
    )
}

/// One frame of the window.
#[derive(Clone, Copy)]
struct Row {
    n: u64,
    at_ms: f64,
    dt: f64,
    tags: u8,
    spike: bool,
}

struct State {
    last: Snap,
    n: u64,
    first: Instant,
    recent: std::collections::VecDeque<f64>,
    rows: Vec<Row>,
    since: Instant,
    /// The window's sums of the frames' columns (for the usual frame).
    sum: Cols,
    sum_n: u64,
    last_spike: Option<(u64, f64)>,
    /// Since the start: frames, spikes, and per tag (frames with it,
    /// spikes with it); gaps between spikes in frames (index = gap, capped).
    frames_all: u64,
    spikes_all: u64,
    tag_frames: [u64; TAGS.len()],
    tag_spikes: [u64; TAGS.len()],
    gap_hist: [u64; 64],
    card_flips: Vec<u64>,
    /// When presents left the driver (the shown frames), and the window's
    /// flips skipped (`VICTORY_VK_PRESENT_SKIP`).
    shown: Vec<u64>,
    win_skipped: f64,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn pct(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let i = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[i.min(sorted.len() - 1)]
}

fn add_cols(a: &mut Cols, b: &Cols) {
    macro_rules! sum {
        ($($f:ident),*) => { $( a.$f += b.$f; )* };
    }
    sum!(
        present_call,
        paced_here,
        thread_cpu,
        process_cpu,
        ecl,
        ecls,
        fence_block,
        pipe_push_wait,
        pipe_present_wait,
        pipe_drain,
        pipe_worker,
        flip,
        flip_n2,
        flip_handoff,
        flip_acquire,
        flips_skipped,
        pres_khr,
        pres_khr_calls,
        present_gate,
        qsub_lock,
        qsub_call,
        hook,
        card_idle,
        pipe_on_frame,
        pipe_destroyed,
        pipe_evicted,
        pipe_recreated,
        reclaim,
        reclaims,
        entry_steps,
        residency,
        sync_heaps,
        tex_audit,
        tex_audits,
        frame_lines
    );
}

fn scale_cols(a: &Cols, k: f64) -> Cols {
    let mut out = *a;
    macro_rules! scale {
        ($($f:ident),*) => { $( out.$f *= k; )* };
    }
    scale!(
        present_call,
        paced_here,
        thread_cpu,
        process_cpu,
        ecl,
        ecls,
        fence_block,
        pipe_push_wait,
        pipe_present_wait,
        pipe_drain,
        pipe_worker,
        flip,
        flip_n2,
        flip_handoff,
        flip_acquire,
        flips_skipped,
        pres_khr,
        pres_khr_calls,
        present_gate,
        qsub_lock,
        qsub_call,
        hook,
        card_idle,
        pipe_on_frame,
        pipe_destroyed,
        pipe_evicted,
        pipe_recreated,
        reclaim,
        reclaims,
        entry_steps,
        residency,
        sync_heaps,
        tex_audit,
        tex_audits,
        frame_lines
    );
    out
}

/// The title's present call is over (`present_ns` of it): the frame's
/// record, a spike's line, the window's cadence line.
pub(crate) fn presented(present_ns: u64) {
    if !on() {
        return;
    }
    add(G::TitlePresentNs, present_ns);
    let paced_us = PACE_HERE.with(|c| c.replace(0));
    let now = snap();
    let mut flips = Vec::new();
    vkp::take_flip_times(&mut flips);
    let mut shown = Vec::new();
    vkp::take_shown(&mut shown);
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = guard.as_mut() else {
        *guard = Some(State {
            last: now,
            n: 0,
            first: now.at,
            recent: std::collections::VecDeque::with_capacity(MEDIAN_OF + 1),
            rows: Vec::with_capacity(512),
            since: now.at,
            sum: Cols::default(),
            sum_n: 0,
            last_spike: None,
            frames_all: 0,
            spikes_all: 0,
            tag_frames: [0; TAGS.len()],
            tag_spikes: [0; TAGS.len()],
            gap_hist: [0; 64],
            card_flips: flips,
            shown,
            win_skipped: 0.0,
        });
        return;
    };
    s.n += 1;
    s.card_flips.extend(flips);
    s.shown.extend(shown);
    let dt = (now.at - s.last.at).as_secs_f64() * 1e3;
    let c = cols(&s.last, &now, paced_us);
    s.last = now;
    s.win_skipped += c.flips_skipped;
    let median = {
        let mut v: Vec<f64> = s.recent.iter().copied().collect();
        v.sort_by(f64::total_cmp);
        pct(&v, 0.5)
    };
    let spike = dt > SPIKE_MS || (s.recent.len() >= MEDIAN_OF / 2 && dt > SPIKE_RATIO * median);
    s.recent.push_back(dt);
    if s.recent.len() > MEDIAN_OF {
        s.recent.pop_front();
    }
    let tags = tags_of(&c);
    let at_ms = (now.at - s.first).as_secs_f64() * 1e3;
    s.frames_all += 1;
    for (i, f) in s.tag_frames.iter_mut().enumerate() {
        if tags & (1 << i) != 0 {
            *f += 1;
        }
    }
    if spike {
        s.spikes_all += 1;
        for (i, f) in s.tag_spikes.iter_mut().enumerate() {
            if tags & (1 << i) != 0 {
                *f += 1;
            }
        }
        let (gap_frames, gap_ms) = s
            .last_spike
            .map_or((0, 0.0), |(n, at)| (s.n - n, at_ms - at));
        if s.last_spike.is_some() {
            s.gap_hist[(gap_frames as usize).min(63)] += 1;
        }
        s.last_spike = Some((s.n, at_ms));
        let usual = if s.sum_n > 0 {
            scale_cols(&s.sum, 1.0 / s.sum_n as f64)
        } else {
            Cols::default()
        };
        let usual_dt = median;
        tracing::info!(
            frame = s.n,
            dt = %format_args!("{dt:.1}"),
            median = %format_args!("{median:.1}"),
            gap_frames,
            gap_ms = %format_args!("{gap_ms:.0}"),
            tags = %tag_letters(tags),
            "vk frame trace SPIKE: {} || usual: {}",
            text(&c, dt),
            text(&usual, usual_dt)
        );
    } else {
        add_cols(&mut s.sum, &c);
        s.sum_n += 1;
    }
    if level() >= 2 {
        tracing::info!(
            "vk frame trace frame: n={} dt={:.1} busy={:.1} idle={:.1} skip={:.0} gate={:.1} khr={:.1} flip={:.1} hook={:.1} worker={:.1} qsub={:.1} ecl={:.1}/{:.0} resid={:.1} sync={:.1} cpu={:.0} tags={}",
            s.n,
            dt,
            (dt - c.card_idle).max(0.0),
            c.card_idle,
            c.flips_skipped,
            c.present_gate,
            c.pres_khr,
            c.flip,
            c.hook,
            c.pipe_worker,
            c.qsub_call,
            c.ecl,
            c.ecls,
            c.residency,
            c.sync_heaps,
            c.process_cpu,
            tag_letters(tags)
        );
    }
    s.rows.push(Row {
        n: s.n,
        at_ms,
        dt,
        tags,
        spike,
    });
    if (now.at - s.since).as_secs_f64() >= WINDOW_S {
        window_line(s);
        s.rows.clear();
        s.since = now.at;
        s.sum = Cols::default();
        s.sum_n = 0;
    }
}

fn tag_letters(tags: u8) -> String {
    let s: String = TAGS
        .iter()
        .enumerate()
        .filter(|(i, _)| tags & (1 << i) != 0)
        .map(|(_, (c, _))| *c)
        .collect();
    if s.is_empty() { "-".into() } else { s }
}

fn window_line(s: &mut State) {
    let mut v: Vec<f64> = s.rows.iter().map(|r| r.dt).collect();
    if v.is_empty() {
        return;
    }
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    v.sort_by(f64::total_cmp);
    // 60 Hz tick buckets: up to 1, 2, 3, 4 ticks and over.
    let mut buckets = [0u32; 5];
    for d in &v {
        let i = ((d / 16.667) - 0.15).ceil().clamp(1.0, 5.0) as usize - 1;
        buckets[i] += 1;
    }
    let spikes: Vec<&Row> = s.rows.iter().filter(|r| r.spike).collect();
    let first_n = s.rows.first().map_or(0, |r| r.n);
    let spike_at: Vec<String> = spikes
        .iter()
        .map(|r| format!("{}:{:.0}", r.n - first_n, r.dt))
        .collect();
    let gaps: Vec<String> = spikes
        .windows(2)
        .map(|w| format!("{}f/{:.0}ms", w[1].n - w[0].n, w[1].at_ms - w[0].at_ms))
        .collect();
    // The card's flip-to-flip gaps over the window (its own completions).
    let mut card: Vec<f64> = s
        .card_flips
        .windows(2)
        .map(|w| w[1].saturating_sub(w[0]) as f64 / 1e6)
        .collect();
    if let Some(&last) = s.card_flips.last() {
        s.card_flips.clear();
        s.card_flips.push(last);
    }
    card.sort_by(f64::total_cmp);
    // What the screen was handed: present-to-present gaps as they left the
    // driver.
    let mut shown: Vec<f64> = s
        .shown
        .windows(2)
        .map(|w| w[1].saturating_sub(w[0]) as f64 / 1e6)
        .collect();
    if let Some(&last) = s.shown.last() {
        s.shown.clear();
        s.shown.push(last);
    }
    shown.sort_by(f64::total_cmp);
    let skipped = std::mem::take(&mut s.win_skipped);
    let co: Vec<String> = TAGS
        .iter()
        .enumerate()
        .map(|(i, (c, _))| format!("{c}={}/{}", s.tag_spikes[i], s.tag_frames[i]))
        .collect();
    let hist: Vec<String> = s
        .gap_hist
        .iter()
        .enumerate()
        .filter(|(_, n)| **n > 0)
        .map(|(g, n)| format!("{g}:{n}"))
        .collect();
    let dts: Vec<String> = s
        .rows
        .iter()
        .map(|r| {
            if r.tags == 0 {
                format!("{:.0}", r.dt)
            } else {
                format!("{:.0}{}", r.dt, tag_letters(r.tags))
            }
        })
        .collect();
    tracing::info!(
        frames = v.len(),
        mean = %format_args!("{mean:.1}"),
        p50 = %format_args!("{:.1}", pct(&v, 0.5)),
        p90 = %format_args!("{:.1}", pct(&v, 0.9)),
        p99 = %format_args!("{:.1}", pct(&v, 0.99)),
        max = %format_args!("{:.1}", v[v.len() - 1]),
        ticks = %format_args!("1:{} 2:{} 3:{} 4:{} 5+:{}", buckets[0], buckets[1], buckets[2], buckets[3], buckets[4]),
        spikes = spikes.len(),
        shown_gaps = %format_args!(
            "n={} p50={:.1} p90={:.1} p99={:.1} max={:.1} skipped={:.0}",
            shown.len(),
            pct(&shown, 0.5),
            pct(&shown, 0.9),
            pct(&shown, 0.99),
            shown.last().copied().unwrap_or(0.0),
            skipped
        ),
        card_flip_gaps = %format_args!(
            "n={} p50={:.1} p90={:.1} p99={:.1} max={:.1}",
            card.len(),
            pct(&card, 0.5),
            pct(&card, 0.9),
            pct(&card, 0.99),
            card.last().copied().unwrap_or(0.0)
        ),
        "vk frame trace window: spikes at [{}] gaps [{}] | since start: {} spikes in {} frames, gap histogram (frames:count) [{}], \
         tag spikes/frames [{}] ({}) | dts [{}]",
        spike_at.join(" "),
        gaps.join(" "),
        s.spikes_all,
        s.frames_all,
        hist.join(" "),
        co.join(" "),
        TAGS.iter().map(|(c, n)| format!("{c} {n}")).collect::<Vec<_>>().join(", "),
        dts.join(" ")
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tags_name_what_ran() {
        let c = Cols {
            pipe_evicted: 3.0,
            reclaims: 1.0,
            pres_khr: 9.0,
            ..Cols::default()
        };
        assert_eq!(tag_letters(tags_of(&c)), "EMK");
        assert_eq!(tag_letters(tags_of(&Cols::default())), "-");
    }

    #[test]
    fn percentiles_of_sorted() {
        let v: Vec<f64> = (1..=100).map(f64::from).collect();
        assert_eq!(pct(&v, 0.5), 51.0);
        assert_eq!(pct(&v, 0.99), 99.0);
        assert_eq!(pct(&[], 0.5), 0.0);
    }
}
