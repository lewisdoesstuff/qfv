//! The in-game benchmark (`VICTORY_BENCH=<route file>`, off without it):
//! a route of pad input held from a script ([`route`]), and per-segment
//! frame numbers taken at the title's presents ([`record`]).
//!
//! - **World:** 10 presents in a row with at least 300 draws each (the
//!   measure.py rule, per frame). The keepalive taps start from here.
//! - **Start:** `start world+<s> [steady] [max=<s>]`: at least that long
//!   after the world and, with `steady`, the last six 5-second windows'
//!   mean frame within 10% of their median (measure.py's STEADY rule);
//!   `max` seconds after the world it starts anyway.
//! - **Route:** a warm-up lap 0, then `laps` scored laps
//!   (`VICTORY_BENCH_LAPS` overrides the file). The pad is read by
//!   gameinput's poll thread from [`route_pad`], by wall time since the start.
//! - **A/B by lap** (`VICTORY_BENCH_AB=<switch>[+<switch>]`): the switch is
//!   off in lap 0, then off, on, on, off, ... (`ab.rs`'s order for one bit).
//! - **Engine clock:** every 5 s from the world, the title's timers
//!   (`BENCH_CLOCK`), to see whether its time step is clamped at low frame
//!   rates. The offsets are the sandbar fork's (`frame_rate.rs` TIMERS and
//!   FRAME_US, sandbar/main 79ae87cc0, GPL-3.0), read as plain words of the
//!   title's image; nothing is written.
//!
//! Log lines (INFO, release too; read by tools/runq/bench.py, keep stable):
//! `BENCH_WORLD`, `BENCH_START`, `BENCH_MARK`, `BENCH_SEG`, `BENCH_HITCH`,
//! `BENCH_CLOCK`, `BENCH_DONE`, `BENCH_ERROR`; fields are `key=value`.
//! (`BENCH_CHAOS` and `BENCH_EXPLODE`, only for routes with `hold-invincible`,
//! `hold-wanted` or `explode=`: see [`route`].)
//! (`BENCH_FLY` is a warning: a `fly=` path longer than its segment.)
//! A `fly=<path>` segment ([`route`]) moves the title's script camera along
//! the path by the route clock, every present, and counts as `moving=1`.

pub mod fly;
pub mod record;
pub mod route;
#[cfg(windows)]
pub mod title;

pub use route::{Pad, buttons};

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

struct Bench {
    route: route::Route,
    laps: u32,
    /// `VICTORY_BENCH_AB`: the switch flipped by lap.
    ab: Option<String>,
    /// `VICTORY_BENCH_CAPTURE=1` (with `VICTORY_CAPTURE`): one frame half
    /// way through each segment, to compare laps' pictures.
    capture: bool,
}

fn bench() -> Option<&'static Bench> {
    static BENCH: OnceLock<Option<Bench>> = OnceLock::new();
    BENCH
        .get_or_init(|| {
            let path = std::env::var("VICTORY_BENCH").ok()?;
            let text = match std::fs::read_to_string(&path) {
                Ok(t) => t,
                Err(e) => {
                    tracing::error!("BENCH_ERROR route file {path}: {e}");
                    return None;
                }
            };
            let route = match route::parse(&text) {
                Ok(r) => r,
                Err(e) => {
                    tracing::error!("BENCH_ERROR route file {path}: {e}");
                    return None;
                }
            };
            let laps = std::env::var("VICTORY_BENCH_LAPS")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(route.laps);
            let ab = std::env::var("VICTORY_BENCH_AB")
                .ok()
                .filter(|v| !v.trim().is_empty());
            tracing::info!(
                "bench: route {} ({path}), {} segments, {:.0} s a lap, warm-up + {laps} laps; A/B by lap: {}",
                route.name,
                route.segs.len(),
                route.lap_s(),
                ab.as_deref().unwrap_or("none")
            );
            let capture = std::env::var("VICTORY_BENCH_CAPTURE").is_ok_and(|v| v.trim() == "1");
            Some(Bench {
                route,
                laps,
                ab,
                capture,
            })
        })
        .as_ref()
}

/// Route recorder output path (`VICTORY_BENCH_RECORD=<file.route>`, off when
/// unset): press F9 in game to start/stop recording a driving/camera route.
/// Strips matching surrounding quotes (`"..."` / `'...'`) so launcher
/// `extra_env` entries like `VICTORY_BENCH_RECORD="D:\...\foo.route"` work.
pub fn record_path() -> Option<&'static Path> {
    static PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
    PATH.get_or_init(|| {
        let raw = std::env::var("VICTORY_BENCH_RECORD").ok()?;
        let s = raw.trim();
        let s = s
            .strip_prefix('"')
            .and_then(|t| t.strip_suffix('"'))
            .or_else(|| s.strip_prefix('\'').and_then(|t| t.strip_suffix('\'')))
            .unwrap_or(s)
            .trim();
        (!s.is_empty()).then(|| PathBuf::from(s))
    })
    .as_deref()
}

/// Whether `VICTORY_BENCH_RECORD` is set.
pub fn recording_enabled() -> bool {
    record_path().is_some()
}

/// Toggle live route recording (F9 hotkey when `VICTORY_BENCH_RECORD` is set).
pub fn toggle_record() {
    #[cfg(windows)]
    title::toggle_record();
}

/// Current route recorder status for the stats overlay:
/// `Some((is_recording, saved_segments, elapsed_seconds, waypoints))`.
pub fn record_status() -> Option<(bool, usize, u32, usize)> {
    #[cfg(windows)]
    {
        title::record_status()
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// Whether the route holds the clock or the weather, keeps the player
/// unhurt, sets off explosions, or records a route (then run.rs puts
/// [`title::after_script`] behind the title's script runs).
pub fn wants_title() -> bool {
    recording_enabled()
        || bench().is_some_and(|b| {
            b.route.hold_clock.is_some()
                || b.route.hold_weather.is_some()
                || b.route.hold_invincible
                || b.route.hold_wanted.is_some()
                || b.route.segs.iter().any(|s| s.explode.is_some())
                || b.route
                    .segs
                    .iter()
                    .any(|s| s.go.is_some() || s.cam.is_some() || s.fly.is_some())
        })
}

/// Whether `VICTORY_BENCH` names a route that was read.
pub fn on() -> bool {
    bench().is_some()
}

fn epoch() -> Instant {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    *EPOCH.get_or_init(Instant::now)
}

fn micros(at: Instant) -> u64 {
    at.saturating_duration_since(epoch()).as_micros() as u64 + 1
}

/// The world's first present and the route's start, microseconds since
/// [`epoch`] plus one (0: not yet); the route's end likewise.
static WORLD_US: AtomicU64 = AtomicU64::new(0);
static START_US: AtomicU64 = AtomicU64::new(0);
static DONE_US: AtomicU64 = AtomicU64::new(0);
/// The engine clock at the route's start, ms plus one (0: wall clock).
static START_ENGINE: AtomicU64 = AtomicU64::new(0);

/// Route seconds held back while the player was put somewhere (P2: the
/// route clock waits for a teleport), as f64 bits.
static PAUSED: AtomicU64 = AtomicU64::new(0);
/// A teleport is under way: the route holds nothing on the pad.
static IN_GAP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The segment the present thread has open ([`fly::open_code`]; 0: none).
/// The title's thread flies only that one (`fly::may_fly`): the route clock
/// moves into the next lap's segment before the present thread sees it.
static OPEN_SEG: AtomicU64 = AtomicU64::new(0);

/// The title's engine frame and clock (ms), read together; none off the
/// title's build.
#[cfg(windows)]
fn engine_clock() -> Option<(u32, u32)> {
    Some((
        title_u32(TIMERS[ENGINE_TIMER] + 4)?,
        title_u32(TIMERS[ENGINE_TIMER])?,
    ))
}

/// Seconds since the route's start on its clock: wall seconds, or with
/// `clock sim` the title's engine clock; teleports not taken out.
fn raw_route_s(wall_s: f64) -> f64 {
    let start = START_ENGINE.load(Relaxed);
    match (start, title_u32(TIMERS[ENGINE_TIMER])) {
        (0, _) | (_, None) => wall_s,
        (start, Some(now)) => f64::from(now.wrapping_sub((start - 1) as u32)) / 1000.0,
    }
}

/// Seconds into the route: [`raw_route_s`] less the teleports' time.
fn route_s(wall_s: f64) -> f64 {
    raw_route_s(wall_s) - f64::from_bits(PAUSED.load(Relaxed))
}

/// What the route holds on the pad now, for gameinput's poll: the route's
/// sticks and buttons while it runs, keepalive taps from the world on.
/// None before the world and without `VICTORY_BENCH`.
pub fn route_pad() -> Option<Pad> {
    let b = bench()?;
    let world = WORLD_US.load(Relaxed);
    if world == 0 {
        return None;
    }
    let now = micros(Instant::now());
    let start = START_US.load(Relaxed);
    let since = |at: u64| now.saturating_sub(at) as f64 / 1e6;
    let mut pad = Pad::default();
    // Keepalive taps are timed from the start once the route runs, so
    // they fall at the same route times in every run.
    let anchor = if start != 0 { start } else { world };
    if start != 0
        && DONE_US.load(Relaxed) == 0
        && !IN_GAP.load(Relaxed)
        && let Some(p) = b.route.pad(route_s(since(start)), b.laps)
    {
        pad = p;
    }
    pad.buttons |= b.route.keepalive(since(anchor));
    Some(pad)
}

/// The title's image, for the clock reads ([`run.rs`] sets it before the
/// title runs).
static IMAGE: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];

/// Our runtime has mapped the title's image at `base`, `size` bytes.
pub fn title_image(base: usize, size: usize) {
    IMAGE[1].store(size, Relaxed);
    IMAGE[0].store(base, Relaxed);
}

/// `(base, size)` of the title's image (0s before [`title_image`]).
#[cfg(windows)]
pub(crate) fn title_image_range() -> (usize, usize) {
    (IMAGE[0].load(Relaxed), IMAGE[1].load(Relaxed))
}

/// The sandbar fork's reading of 1.0.2.1 (see the module comment): the
/// title's frame time and its timers (+0 time in ms, +4 frames, +0x10 step
/// in ms).
const FRAME_US: usize = 0x98f84ac;
const TIMERS: [usize; 7] = [
    0xa943788, 0x856c6b4, 0xabbef40, 0xa958358, 0xa958380, 0x74fa558, 0xa943768,
];
/// The timer the scoping note names as the engine's millisecond clock.
const ENGINE_TIMER: usize = 2;

fn title_u32(rva: usize) -> Option<u32> {
    let (base, size) = (IMAGE[0].load(Relaxed), IMAGE[1].load(Relaxed));
    if base == 0 || rva + 4 > size {
        return None;
    }
    // SAFETY: inside the title's mapped image (checked above), plain data
    // the title writes; read only.
    Some(unsafe { ((base + rva) as *const u32).read_volatile() })
}

fn engine_ms() -> String {
    title_u32(TIMERS[ENGINE_TIMER]).map_or("-".into(), |v| v.to_string())
}

fn clock_line(world_s: f64, presents: u64) {
    if IMAGE[0].load(Relaxed) == 0 {
        return;
    }
    let get = |rva| title_u32(rva).map_or("-".into(), |v| v.to_string());
    let timers: Vec<String> = TIMERS
        .iter()
        .map(|&t| format!("{}/{}/{}", get(t), get(t + 4), get(t + 0x10)))
        .collect();
    tracing::info!(
        "BENCH_CLOCK world_s={world_s:.3} presents={presents} frame_us={} engine_ms={} timers={}",
        get(FRAME_US),
        engine_ms(),
        timers.join(",")
    );
}

/// The framelog totals a segment reports per frame, in this order.
const COUNTERS: [crate::framelog::T; 7] = {
    use crate::framelog::T;
    [
        T::RefreshUs,
        T::Uploads,
        T::CopyBytes,
        T::PipelineWaitUs,
        T::DiskReads,
        T::DiskBytes,
        T::GuardFaults,
    ]
};

fn counters() -> [u64; COUNTERS.len()] {
    COUNTERS.map(crate::framelog::total)
}

/// Memory now: the card's own memory in use and the PC's shared with it,
/// and the process's commit, MB.
#[cfg(windows)]
fn memory() -> [u64; 3] {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // (Under Vulkan victory-vk's budget look, as the stats overlay's.)
    let [_, used, _, shared] = crate::stats::video_memory();
    // SAFETY: plain data the call fills in.
    let mut c: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
    c.cb = size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    [used >> 20, shared >> 20, (c.PagefileUsage as u64) >> 20]
}

#[cfg(not(windows))]
fn memory() -> [u64; 3] {
    [0; 3]
}

/// The segment under way.
struct Segment {
    at: route::At,
    began: Instant,
    /// Counted frames (after the trim): seconds into the segment, ms.
    frames: Vec<(f32, f32)>,
    /// Every frame, and the draws of the counted ones.
    all: u64,
    draws: u64,
    counters: [u64; COUNTERS.len()],
    /// [vram used, shared, commit]: max, and vram at the last look.
    mem_max: [u64; 3],
    vram_end: u64,
    last_look: Instant,
    /// Captures asked so far in the segment (of [`capture_at`]'s points).
    captured: usize,
    /// Explosion bursts set off so far in the segment (`explode=`).
    bursts: u32,
}

enum Stage {
    Boot {
        run: u32,
    },
    Settle {
        window: (Instant, f64, u32),
        means: Vec<f64>,
    },
    Route(Option<Segment>),
    Done,
}

struct State {
    stage: Stage,
    last: Instant,
    drawn: u64,
    presents: u64,
    world: Option<Instant>,
    start: Option<Instant>,
    last_clock: Option<Instant>,
    /// P2: a teleport before segment `at`, the route clock held at `t`.
    gap: Option<Gap>,
}

struct Gap {
    at: route::At,
    t: f64,
    began: Instant,
    /// When the teleport ended (then `settle` seconds more).
    landed: Option<Instant>,
}

/// A teleport given up after this long (the title's own stops at 60 s).
const GAP_MAX_S: f64 = 100.0;

/// Presents in a row with at least this many draws: the world.
const WORLD_DRAWS: u64 = 300;
const WORLD_RUN: u32 = 10;
/// The steady rule (measure.py's STEADY_N, STEADY_TOL; 5-second windows).
const STEADY_WINDOW_S: f64 = 5.0;
const STEADY_N: usize = 6;
const STEADY_TOL: f64 = 0.10;
const CLOCK_EVERY_S: f64 = 5.0;

/// Whether the last [`STEADY_N`] window means sit within the tolerance of
/// their median.
fn steady(means: &[f64]) -> bool {
    if means.len() < STEADY_N {
        return false;
    }
    let mut last = means[means.len() - STEADY_N..].to_vec();
    last.sort_by(f64::total_cmp);
    let med = last[STEADY_N / 2];
    last[0] >= (1.0 - STEADY_TOL) * med && last[STEADY_N - 1] <= (1.0 + STEADY_TOL) * med
}

/// The bits of scored lap `lap` (lap 0 is the warm-up: off): `ab.rs`'s
/// order for one switch, off on on off ...
fn lap_bits(lap: u32) -> u32 {
    if lap == 0 {
        0
    } else {
        let n = u64::from(lap - 1);
        ((n % 2) ^ (n / 2 % 2)) as u32
    }
}

/// A monotonic count of the title's draws, for world detection (B01). On
/// D3D12 the draws the host executed; under vk (P8, vk-lead 12-02) the draws
/// recorded (`vklist::counts().draws`: nothing runs on a D3D12 host there).
fn drawn_so_far() -> u64 {
    #[cfg(all(windows, feature = "vk"))]
    if crate::backend::selected() == crate::backend::Backend::Vk {
        return crate::vklist::counts().draws;
    }
    crate::draw::drawn()
}

/// The title's present is over (one at a time, under the present lock).
pub(crate) fn presented() {
    let Some(b) = bench() else {
        return;
    };
    static STATE: Mutex<Option<State>> = Mutex::new(None);
    let now = Instant::now();
    let drawn = drawn_so_far();
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let s = guard.get_or_insert_with(|| State {
        stage: Stage::Boot { run: 0 },
        last: now,
        drawn,
        presents: 0,
        world: None,
        start: None,
        last_clock: None,
        gap: None,
    });
    let ms = (now - s.last).as_secs_f64() * 1000.0;
    let draws = drawn.saturating_sub(s.drawn);
    (s.last, s.drawn) = (now, drawn);
    s.presents += 1;
    if let Some(world) = s.world
        && s.last_clock
            .is_none_or(|c| (now - c).as_secs_f64() >= CLOCK_EVERY_S)
    {
        s.last_clock = Some(now);
        clock_line((now - world).as_secs_f64(), s.presents);
    }
    let presents = s.presents;
    match &mut s.stage {
        Stage::Boot { run } => {
            *run = if draws >= WORLD_DRAWS { *run + 1 } else { 0 };
            if *run >= WORLD_RUN {
                s.world = Some(now);
                WORLD_US.store(micros(now), Relaxed);
                #[cfg(windows)]
                crate::va_snapshot::start(now);
                tracing::info!(
                    "BENCH_WORLD present={presents} draws={draws} engine_ms={}",
                    engine_ms()
                );
                s.stage = Stage::Settle {
                    window: (now, 0.0, 0),
                    means: Vec::new(),
                };
            }
        }
        Stage::Settle { window, means } => {
            let world = s.world.unwrap_or(now);
            window.1 += ms;
            window.2 += 1;
            if (now - window.0).as_secs_f64() >= STEADY_WINDOW_S {
                means.push(window.1 / f64::from(window.2.max(1)));
                *window = (now, 0.0, 0);
            }
            let since = (now - world).as_secs_f64();
            let r = &b.route;
            let ready = since >= r.start_s && (!r.steady || steady(means));
            if ready || since >= r.max_s {
                s.start = Some(now);
                if b.route.clock == route::Clock::Sim
                    && let Some(e) = title_u32(TIMERS[ENGINE_TIMER])
                {
                    START_ENGINE.store(u64::from(e) + 1, Relaxed);
                }
                START_US.store(micros(now), Relaxed);
                tracing::info!(
                    "BENCH_START route={} hash={:016x} save={} clock={} laps={} lap_s={:.1} ab={} present={presents} world_s={since:.1} steady={} engine_ms={}",
                    r.name,
                    r.hash,
                    r.save,
                    if START_ENGINE.load(Relaxed) != 0 {
                        "sim"
                    } else {
                        "wall"
                    },
                    b.laps,
                    r.lap_s(),
                    b.ab.as_deref().unwrap_or("-"),
                    if ready { "yes" } else { "no" },
                    engine_ms()
                );
                s.stage = Stage::Route(None);
            }
        }
        Stage::Route(seg) => {
            let start = s.start.unwrap_or(now);
            let wall_s = (now - start).as_secs_f64();
            // P2: a teleport under way holds the route clock.
            if let Some(gap) = &mut s.gap {
                PAUSED.store((raw_route_s(wall_s) - gap.t).to_bits(), Relaxed);
                #[cfg(windows)]
                if gap.landed.is_none()
                    && let Some((ok, what)) = title::go_result()
                {
                    tracing::info!(
                        "BENCH_GO state=done ok={} lap={} seg={} {what} gap_s={:.1}",
                        u8::from(ok),
                        gap.at.lap,
                        gap.at.seg,
                        (now - gap.began).as_secs_f64()
                    );
                    gap.landed = Some(now);
                }
                let settle = b.route.segs[gap.at.seg].settle;
                let over = gap
                    .landed
                    .is_some_and(|l| (now - l).as_secs_f64() >= settle);
                let late = (now - gap.began).as_secs_f64() >= GAP_MAX_S;
                if !over && !late {
                    return;
                }
                if late && !over {
                    tracing::warn!(
                        "BENCH_GO state=FAILED why=\"no answer in {GAP_MAX_S} s\"; the route goes on"
                    );
                }
                let at = gap.at;
                s.gap = None;
                IN_GAP.store(false, Relaxed);
                *seg = Some(open(b, at, now, start, presents));
                return;
            }
            let t = route_s(wall_s);
            let at = b.route.at(t, b.laps);
            let same =
                matches!((&*seg, at), (Some(g), Some(a)) if g.at.lap == a.lap && g.at.seg == a.seg);
            if !same {
                OPEN_SEG.store(0, Relaxed);
                if let Some(done) = seg.take() {
                    close(b, done, now, start, presents);
                }
                match at {
                    Some(at) if b.route.segs[at.seg].go.is_some() && title_ready() => {
                        let place = &b.route.places[b.route.segs[at.seg].go.unwrap_or(0)];
                        #[cfg(windows)]
                        {
                            title::want_camera(None);
                            match resolve(place.rel, place.at) {
                                Some(to) => title::ask_go(to, place.heading, place.land),
                                None => tracing::warn!(
                                    "BENCH_GO state=FAILED why=\"relative place {} but no origin\"",
                                    place.name
                                ),
                            }
                        }
                        tracing::info!(
                            "BENCH_GO state=asked lap={} seg={} place={} present={presents}",
                            at.lap,
                            at.seg,
                            place.name
                        );
                        IN_GAP.store(true, Relaxed);
                        s.gap = Some(Gap {
                            at,
                            t,
                            began: now,
                            landed: None,
                        });
                        return;
                    }
                    Some(at) => *seg = Some(open(b, at, now, start, presents)),
                    None => {
                        // The script camera goes back to the game's own, or
                        // with `VICTORY_BENCH_HOLD_END` (on) holds the route's
                        // last view, its streaming focus kept (see
                        // [`hold_end_on`]).
                        #[cfg(windows)]
                        {
                            if hold_end_on() {
                                title::hold_camera();
                            } else {
                                title::want_camera(None);
                            }
                            title::clear_explosions();
                        }
                        DONE_US.store(micros(now), Relaxed);
                        tracing::info!(
                            "BENCH_DONE route={} hash={:016x} laps={} wall_s={t:.1} present={presents}",
                            b.route.name,
                            b.route.hash,
                            b.laps
                        );
                        s.stage = Stage::Done;
                        return;
                    }
                }
            }
            let Some(g) = seg.as_mut() else { return };
            // Flown cameras are sampled directly on the title's sim thread
            // (`live_fly_cam` inside `title::step_camera`) so camera updates
            // stay 1:1 with the simulation tick without present-thread beat.
            #[cfg(windows)]
            if let Some(a) = at
                && b.route.segs[g.at.seg].explode.is_some()
                && title_ready()
            {
                explode_burst(b, g, a.into, a.lap);
            }
            g.all += 1;
            let into = (now - g.began).as_secs_f64();
            if into > b.route.trim_s {
                g.frames.push((into as f32, ms as f32));
                g.draws += draws;
            }
            if b.capture
                && let Some(&frac) = capture_at().get(g.captured)
                && into >= b.route.segs[g.at.seg].seconds * frac
            {
                g.captured += 1;
                ask_capture(g.at, presents);
            }
            if (now - g.last_look).as_secs_f64() >= 1.0 {
                g.last_look = now;
                look(g);
            }
        }
        Stage::Done => {}
    }
}

/// `VICTORY_BENCH_HOLD_END` (on unless `0`): at `BENCH_DONE` the script
/// camera stays at the route's last view and the title's streaming focus
/// stays on it, instead of the game's camera coming back.
///
/// **Why.** The player stays at the route's start place while the camera
/// flies, and the focus follows the camera, so nothing around the player is
/// kept streamed. Dropping the camera brought the view back to the player at
/// once (a jump of hundreds of metres no lap makes), and the title streamed
/// that place in over ~10 s: runq's captures after the bench (runs 2436,
/// 2438, 2453) showed unmarked roads, flat facades and bare cars there.
#[cfg(windows)]
fn hold_end_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_BENCH_HOLD_END").map_or(true, |v| v != "0"))
}

/// Where in each segment `VICTORY_BENCH_CAPTURE=1` captures, as fractions of
/// its length: `VICTORY_BENCH_CAPTURE_AT` (comma-separated, ascending, each
/// in 0..=1; e.g. `0.1,0.3,0.5,0.7,0.9` to follow streaming along a drive),
/// half way by default. The capture module looks for a request every 30th
/// present, so points closer than ~1 s merge.
fn capture_at() -> &'static [f64] {
    static AT: OnceLock<Vec<f64>> = OnceLock::new();
    AT.get_or_init(|| parse_capture_at(std::env::var("VICTORY_BENCH_CAPTURE_AT").ok().as_deref()))
}

fn parse_capture_at(v: Option<&str>) -> Vec<f64> {
    let mut at: Vec<f64> = v
        .unwrap_or("")
        .split(',')
        .filter_map(|s| s.trim().parse::<f64>().ok())
        .filter(|f| (0.0..=1.0).contains(f))
        .collect();
    at.sort_by(f64::total_cmp);
    at.dedup();
    if at.is_empty() {
        at.push(0.5);
    }
    at
}

/// Asks for a frame capture (`capture-now` in the capture folder; the
/// capture module looks every 30th present).
fn ask_capture(at: route::At, presents: u64) {
    #[cfg(windows)]
    if let Some(folder) = crate::capture::folder() {
        let ok = std::fs::write(folder.join("capture-now"), b"").is_ok();
        tracing::info!(
            "BENCH_CAPTURE lap={} seg={} present={presents} asked={}",
            at.lap,
            at.seg,
            u8::from(ok)
        );
    }
    #[cfg(not(windows))]
    let _ = (at, presents);
}

fn look(g: &mut Segment) {
    let m = memory();
    for i in 0..3 {
        g.mem_max[i] = g.mem_max[i].max(m[i]);
    }
    g.vram_end = m[0];
}

/// A place or view's world position: as given, or (`rel`) offset from
/// where the player stood when the holds began.
#[cfg(windows)]
fn resolve(rel: bool, at: [f32; 3]) -> Option<[f32; 3]> {
    if !rel {
        return Some(at);
    }
    let o = title::origin()?;
    Some([o[0] + at[0], o[1] + at[1], o[2] + at[2]])
}

/// Current flying camera sampled directly on the simulation thread (`after_script`)
/// from the route clock, avoiding present-vs-sim thread beat jitter (1-frame TAA shimmer).
#[cfg(windows)]
fn live_fly_cam() -> Option<title::Cam> {
    let b = bench()?;
    if DONE_US.load(Relaxed) != 0 || IN_GAP.load(Relaxed) {
        return None;
    }
    let start = START_US.load(Relaxed);
    if start == 0 {
        return None;
    }
    let wall_s = micros(Instant::now()).saturating_sub(start) as f64 / 1e6;
    let at = b.route.at(route_s(wall_s), b.laps)?;
    // The route clock may be a frame ahead of the present thread (a lap's
    // seam): only a segment it has opened is flown; the camera holds still
    // until then (`fly` module doc).
    if fly::guard_on() && !fly::may_fly(OPEN_SEG.load(Relaxed), at.lap, at.seg) {
        return None;
    }
    let seg = &b.route.segs[at.seg];
    let path = seg.fly?;
    fly_cam(b, path, at.into, seg.seconds)
}

/// The flown camera `into_s` seconds into a segment of `seg_seconds`, its
/// place resolved as a view's.
#[cfg(windows)]
fn fly_cam(b: &Bench, path: usize, into_s: f64, seg_seconds: f64) -> Option<title::Cam> {
    let p = &b.route.paths[path];
    let s = if fly::smooth_on() {
        fly::sample(p, into_s, seg_seconds)
    } else {
        p.sample(into_s, seg_seconds)
    };
    Some(title::Cam {
        at: resolve(p.rel, s.at)?,
        towards: s.towards,
        wide: s.wide,
    })
}

/// Whether the title's commands can be called (P1/P2 hook ready).
fn title_ready() -> bool {
    #[cfg(windows)]
    return title::ready();
    #[cfg(not(windows))]
    false
}

fn open(b: &Bench, at: route::At, now: Instant, start: Instant, presents: u64) -> Segment {
    #[cfg(windows)]
    if title_ready() {
        let seg = &b.route.segs[at.seg];
        title::want_camera(
            seg.cam
                .and_then(|v| {
                    let v = &b.route.views[v];
                    Some(title::Cam {
                        at: resolve(v.rel, v.at)?,
                        towards: v.towards,
                        wide: v.wide,
                    })
                })
                // A flight starts from its first waypoint.
                .or_else(|| fly_cam(b, seg.fly?, 0.0, seg.seconds)),
        );
    }
    OPEN_SEG.store(fly::open_code(at.lap, at.seg), Relaxed);
    if let Some(p) = b.route.segs[at.seg].fly {
        let (path, secs) = (&b.route.paths[p], b.route.segs[at.seg].seconds);
        if path.duration_s(secs) > secs {
            tracing::warn!(
                "BENCH_FLY path={} is {:.1} s of legs in a {secs:.1} s segment: it is cut short",
                path.name,
                path.duration_s(secs)
            );
        }
    }
    if at.seg == 0
        && let Some(ab) = &b.ab
    {
        let bits = lap_bits(at.lap);
        #[cfg(windows)]
        crate::ab::drive(bits);
        tracing::info!(
            "bench: lap {} A/B bits {bits} ({ab} {})",
            at.lap,
            if bits & 1 != 0 { "on" } else { "off" }
        );
    }
    let seg = &b.route.segs[at.seg];
    tracing::info!(
        "BENCH_MARK lap={} seg={} name={} edge=start present={presents} wall_s={:.3} engine_ms={}",
        at.lap,
        at.seg,
        seg.name,
        (now - start).as_secs_f64(),
        engine_ms()
    );
    // `VICTORY_VK_CARD_TIMELINE_SEG=<segment name>` (frame pacing, 12-09):
    // the card time's 3 s timeline (`VICTORY_VK_CARD_TIME`) starts as the
    // first segment of that name opens, plus 2 s.
    #[cfg(feature = "vk")]
    {
        static WANT: OnceLock<Option<String>> = OnceLock::new();
        static FIRED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if WANT
            .get_or_init(|| std::env::var("VICTORY_VK_CARD_TIMELINE_SEG").ok())
            .as_deref()
            == Some(seg.name.as_str())
            && !FIRED.swap(true, Relaxed)
        {
            let _ = std::thread::Builder::new()
                .name("bench-timeline".into())
                .spawn(|| {
                    std::thread::sleep(std::time::Duration::from_secs(2));
                    victory_vk::list::card_time::timeline_start();
                });
            tracing::info!(
                "bench: the card timeline starts in 2 s (VICTORY_VK_CARD_TIMELINE_SEG={})",
                seg.name
            );
        }
    }
    #[cfg(windows)]
    {
        static BURST: std::sync::OnceLock<(u64, u32)> = std::sync::OnceLock::new();
        let &(count, lap) = BURST.get_or_init(|| {
            let n = std::env::var("VICTORY_BENCH_CAPTURE_BURST")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(0);
            let l = std::env::var("VICTORY_BENCH_CAPTURE_LAP")
                .ok()
                .and_then(|v| v.trim().parse::<u32>().ok())
                .unwrap_or(1);
            (n, l)
        });
        if count > 0 && at.lap == lap {
            crate::capture::trigger_burst(presents.saturating_add(10), count);
        }
    }
    let mut g = Segment {
        at,
        began: now,
        frames: Vec::with_capacity(1024),
        all: 0,
        draws: 0,
        counters: counters(),
        mem_max: [0; 3],
        vram_end: 0,
        last_look: now,
        captured: 0,
        bursts: 0,
    };
    // Bursts begin again with each segment; none carry over from the last.
    #[cfg(windows)]
    title::clear_explosions();
    look(&mut g);
    g
}

/// The next explosion burst of a segment with `explode=` that is due
/// `into_s` seconds into it on the route clock: burst `k` is due at
/// [`route::EXPLODE_FIRST_S`] + `k` times the period, and every burst comes
/// (a stalled frame sets off the missed ones one a present), each from where
/// its own time puts the camera, so a lap repeats the last one's bursts
/// whatever the frame rate.
#[cfg(windows)]
fn explode_burst(b: &Bench, g: &mut Segment, into_s: f64, lap: u32) {
    let seg = &b.route.segs[g.at.seg];
    let Some(e) = seg.explode else { return };
    let due_s = route::EXPLODE_FIRST_S + f64::from(g.bursts) * e.every_s;
    if into_s < due_s || due_s >= seg.seconds || !title::explode_ready() {
        return;
    }
    // From the camera the segment shows (a flown one where it is at the
    // burst's time), else from the player.
    let from = match (seg.fly, seg.cam) {
        (Some(p), _) => fly_cam(b, p, due_s, seg.seconds),
        (_, Some(v)) => {
            let v = &b.route.views[v];
            resolve(v.rel, v.at).map(|at| title::Cam {
                at,
                towards: v.towards,
                wide: v.wide,
            })
        }
        _ => None,
    }
    .map(|c| {
        (
            [c.at[0], c.at[1], c.at[2] - route::CAM_DROP_M],
            c.towards[2],
        )
    });
    title::ask_explode(from, e.count, e.radius);
    tracing::info!(
        "BENCH_EXPLODE lap={lap} seg={} burst={} count={} radius={:.1} t_s={due_s:.2} from={}",
        g.at.seg,
        g.bursts,
        e.count,
        e.radius,
        from.map_or("player".into(), |(at, yaw)| format!(
            "{:.2},{:.2},{:.2} yaw={yaw:.1}",
            at[0], at[1], at[2]
        ))
    );
    g.bursts += 1;
}

fn close(b: &Bench, mut g: Segment, now: Instant, start: Instant, presents: u64) {
    let seg = &b.route.segs[g.at.seg];
    let (lap, i) = (g.at.lap, g.at.seg);
    tracing::info!(
        "BENCH_MARK lap={lap} seg={i} name={} edge=end present={presents} wall_s={:.3} engine_ms={}",
        seg.name,
        (now - start).as_secs_f64(),
        engine_ms()
    );
    look(&mut g);
    let end = counters();
    let d: [f64; COUNTERS.len()] =
        std::array::from_fn(|k| end[k].saturating_sub(g.counters[k]) as f64);
    let per = |v: f64| v / g.all.max(1) as f64;
    let mut ms: Vec<f32> = g.frames.iter().map(|f| f.1).collect();
    let s = record::summary(&mut ms);
    let bits = if b.ab.is_some() { lap_bits(lap) } else { 0 };
    tracing::info!(
        "BENCH_SEG lap={lap} seg={i} name={} moving={} bits={bits} s={:.1} frames={} all={} fps={:.2} mean={:.1} p50={:.1} p90={:.1} p95={:.1} p99={:.1} max={:.1} over100={} over125={} over200={} over500={} over1000={} long_ms={:.0} draws={:.0} refresh_ms={:.2} uploads={:.1} copy_mb={:.2} pipe_ms={:.2} disk_reads={:.1} disk_mb={:.1} guard_faults={:.1} vram_max={} vram_end={} shared_max={} commit_max={}",
        seg.name,
        u8::from(seg.moves()),
        (now - g.began).as_secs_f64(),
        s.frames,
        g.all,
        s.fps,
        s.mean,
        s.p50,
        s.p90,
        s.p95,
        s.p99,
        s.max,
        s.over[0],
        s.over[1],
        s.over[2],
        s.over[3],
        s.over[4],
        s.long_ms,
        g.draws as f64 / s.frames.max(1) as f64,
        per(d[0]) / 1e3,
        per(d[1]),
        per(d[2]) / 1048576.0,
        per(d[3]) / 1e3,
        per(d[4]),
        d[5] / 1048576.0,
        per(d[6]),
        g.mem_max[0],
        g.vram_end,
        g.mem_max[1],
        g.mem_max[2],
    );
    for (at_s, ms) in record::hitches(&g.frames) {
        tracing::info!("BENCH_HITCH lap={lap} seg={i} at_s={at_s:.2} ms={ms:.1}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn laps_alternate_off_on_on_off() {
        let bits: Vec<u32> = (0..9).map(lap_bits).collect();
        assert_eq!(bits, [0, 0, 1, 1, 0, 0, 1, 1, 0]);
    }

    #[test]
    fn the_steady_rule_is_measure_pys() {
        assert!(!steady(&[50.0; 5]));
        assert!(steady(&[200.0, 50.0, 52.0, 48.0, 51.0, 49.0, 50.0]));
        assert!(!steady(&[50.0, 52.0, 48.0, 51.0, 49.0, 60.0]));
        assert!(steady(&[50.0, 54.0, 46.0, 51.0, 49.0, 50.0]));
    }

    #[test]
    fn without_the_variable_nothing_runs() {
        assert!(!on());
        assert_eq!(route_pad(), None);
        presented();
    }

    #[test]
    fn capture_points_parse_sorted_and_default_to_half_way() {
        assert_eq!(parse_capture_at(None), vec![0.5]);
        assert_eq!(parse_capture_at(Some("")), vec![0.5]);
        assert_eq!(parse_capture_at(Some("x,2,-1")), vec![0.5]);
        assert_eq!(
            parse_capture_at(Some("0.9, 0.1,0.5,0.1")),
            vec![0.1, 0.5, 0.9]
        );
    }
}
