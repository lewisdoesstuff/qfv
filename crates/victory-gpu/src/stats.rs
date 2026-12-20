//! The numbers behind the stats overlay (`VICTORY_STATS`): every frame's
//! length, and a snapshot of what the meters say, taken four times a second.
//!
//! The present path (`stats_draw`) only reads what is here: the frame ring
//! is plain atomic stores and loads, and the snapshot is a few atomics a
//! thread of ours writes. That thread (`victory-stats`) does the system
//! calls (process times, memory, the card's memory budget) and the sums; the
//! render thread does none of them. Nothing here takes a lock.
//!
//! Where the numbers come from, all of them already counted in every build:
//! - frame times: the gap between two presents, one `Instant` a frame;
//! - CPU: the process's user and kernel time over the wall time (cores
//!   busy), and the frame line's "preparing" (`framelog::T::PrepareUs`);
//! - GPU: the frame line's "on the GPU" wait (`T::CardWaitUs`) and the
//!   card's clock (`T::CardIdleUs`: the card with nothing of ours queued);
//! - RAM: the process's working set and its commit;
//! - VRAM: `QueryVideoMemoryInfo`, as `Host::video_memory` reads it.
//!
//! Not the frame budget (`budget.rs`): its span timers cost 10 to 25 ms a
//! frame, and it is a diagnostics build's.
//!
//! `VICTORY_STATS` (where the overlay starts): unset (or empty) 3, the
//! default; `0` hidden; 1 a pill with the frame rate and the frame time (and
//! `PIPES n`, the pipelines compiling, while n > 0); 2 a
//! slim everyday card: the frame rate, frame time and 1% low, the frame-time
//! graph and three rows (GPU and VRAM, CPU and RAM, resolution and the
//! active modes, and `PIPES n` at its right end while n > 0); 3 the full telemetry card: P99, longest frame and the
//! hitches of the last 10 s, the mode badges (console, RT), GPU and
//! timing (busy, queued and idle ms a frame, wait, prepare), workload
//! (draws and dispatches a frame, pipelines compiling and built, DirectStorage
//! and texture streaming MB/s) and memory (RAM, commit, free, VRAM with a
//! fill bar, shared). The new counters are all atomics the code already
//! keeps or adds one relaxed add to (`io_meter`), read by the sampler's
//! thread. In the game **F8** shows or hides it (back at the
//! level it had; level 3 if it started hidden) and **Shift+F8** steps the
//! level 1, 2, 3, 1 (`Osd`, `hotkey`; the keys are read by
//! `window_mode`). Hidden, nothing is drawn or noted and the sampler's thread
//! sleeps (it starts at the first visible present, never before).
//! The overlay's own cost is in the log (`stats overlay:` lines), not on screen.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering::*};

/// The level when `VICTORY_STATS` is not set.
pub(crate) const DEFAULT_LEVEL: u8 = 3;

/// The level `VICTORY_STATS` asks for at the start: 0 (hidden), 1, 2 or 3
/// (unset: 3).
pub(crate) fn startup_level() -> u8 {
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| parse_level(std::env::var("VICTORY_STATS").ok().as_deref()))
}

/// The level the overlay shows now: 0 (hidden), 1, 2 or 3. Starts as
/// [`startup_level`]; F8 and Shift+F8 change it. An atomic load.
pub(crate) fn level() -> u8 {
    OSD.get(startup_level).level
}

/// How many times the overlay has been shown again after being hidden:
/// whoever keeps frame times drops what it noted before the hidden time
/// when this moves.
pub(crate) fn shown_generation() -> u32 {
    OSD.shown()
}

/// A level from the switch's text: unset or empty 3 (the default), numbers
/// as they are (to 3), "off" and friends 0, anything else (`on`, `true`) 3.
pub(crate) fn parse_level(v: Option<&str>) -> u8 {
    match v.map(str::trim) {
        None | Some("") => DEFAULT_LEVEL,
        Some("0" | "off" | "false" | "no") => 0,
        Some(s) => s.parse::<u8>().map_or(DEFAULT_LEVEL, |n| n.min(3)),
    }
}

/// A press of the overlay's keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Press {
    /// F8: hidden to shown, shown to hidden.
    Toggle,
    /// Shift+F8: the next level of detail, 1, 2, 3, 1 (nothing while hidden).
    Detail,
}

/// What the overlay shows: the level now (0 hidden) and the level F8 brings
/// back (the last one shown; 3 if it started hidden).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Osd {
    pub(crate) level: u8,
    back: u8,
}

impl Osd {
    pub(crate) fn from_startup(level: u8) -> Osd {
        let level = level.min(3);
        Osd {
            level,
            back: if level > 0 { level } else { DEFAULT_LEVEL },
        }
    }

    pub(crate) fn pressed(self, press: Press) -> Osd {
        match (press, self.level) {
            (Press::Toggle, 0) => Osd {
                level: self.back,
                back: self.back,
            },
            (Press::Toggle, level) => Osd {
                level: 0,
                back: level,
            },
            (Press::Detail, 0) => self,
            (Press::Detail, level) => {
                let next = level % 3 + 1;
                Osd {
                    level: next,
                    back: next,
                }
            }
        }
    }

    fn pack(self) -> u8 {
        self.level | self.back << 2
    }

    fn unpack(v: u8) -> Osd {
        Osd {
            level: v & 3,
            back: v >> 2 & 3,
        }
    }
}

/// An [`Osd`] that the window's thread changes and the presenting thread
/// reads: one atomic, no lock.
pub(crate) struct OsdCell {
    v: AtomicU8,
    shown: AtomicU32,
}

impl OsdCell {
    const UNSET: u8 = 0xFF;

    pub(crate) const fn new() -> Self {
        OsdCell {
            v: AtomicU8::new(Self::UNSET),
            shown: AtomicU32::new(0),
        }
    }

    /// The state; made from `startup` (the level the run began at) the first time.
    pub(crate) fn get(&self, startup: impl FnOnce() -> u8) -> Osd {
        let v = self.v.load(Relaxed);
        if v != Self::UNSET {
            return Osd::unpack(v);
        }
        let first = Osd::from_startup(startup());
        match self
            .v
            .compare_exchange(Self::UNSET, first.pack(), Relaxed, Relaxed)
        {
            Ok(_) => first,
            Err(now) => Osd::unpack(now),
        }
    }

    /// Applies `press`: the state before and after.
    pub(crate) fn press(&self, press: Press, startup: impl FnOnce() -> u8) -> (Osd, Osd) {
        self.get(startup);
        loop {
            let seen = self.v.load(Relaxed);
            let (old, new) = (Osd::unpack(seen), Osd::unpack(seen).pressed(press));
            if self
                .v
                .compare_exchange(seen, new.pack(), Relaxed, Relaxed)
                .is_ok()
            {
                if old.level == 0 && new.level > 0 {
                    self.shown.fetch_add(1, Release);
                }
                return (old, new);
            }
        }
    }

    pub(crate) fn shown(&self) -> u32 {
        self.shown.load(Acquire)
    }
}

static OSD: OsdCell = OsdCell::new();

/// The overlay was hidden by F8 (not by `VICTORY_STATS=0`).
static HIDDEN_BY_KEY: AtomicBool = AtomicBool::new(false);

/// Whether the user hid the overlay with F8 (it is hidden now, and was
/// hidden by the key, not by the switch at the start).
pub(crate) fn hidden_by_key() -> bool {
    HIDDEN_BY_KEY.load(Acquire)
}

/// Directly sets the stats overlay tier (`0` = off, `1` = pill, `2` = card, `3` = full).
pub(crate) fn set_level(level: u8) {
    let level = level.min(3);
    OSD.get(startup_level);
    loop {
        let seen = OSD.v.load(Relaxed);
        let old = Osd::unpack(seen);
        let new = Osd {
            level,
            back: if level > 0 { level } else { old.back },
        };
        if OSD
            .v
            .compare_exchange(seen, new.pack(), Relaxed, Relaxed)
            .is_ok()
        {
            if old.level == 0 && new.level > 0 {
                OSD.shown.fetch_add(1, Release);
            }
            HIDDEN_BY_KEY.store(new.level == 0, Release);
            if new.level > 0 {
                start();
            }
            break;
        }
    }
}

/// F8 or Shift+F8, from the window's thread. A level that was 0 at the
/// start gets its sampler here (the thread starts once, at the first time
/// the overlay is visible).
pub(crate) fn hotkey(press: Press) {
    let (old, new) = OSD.press(press, startup_level);
    // The user hid it: the compile banner (`stats_draw::banner`) stays
    // hidden too, until it is shown again.
    HIDDEN_BY_KEY.store(new.level == 0, Release);
    if new.level > 0 {
        start();
    }
    if old != new {
        tracing::info!(from = old.level, to = new.level, "OSD hotkey: {press:?}");
    }
}

/// Frame lengths kept (a power of two): the graph shows the newest of them.
pub(crate) const RING: usize = 2048;

/// The lengths of the last frames, in microseconds, written by one thread
/// (the one that presents) and read by any.
pub(crate) struct FrameRing {
    us: [AtomicU32; RING],
    head: AtomicU64,
}

impl FrameRing {
    pub(crate) const fn new() -> Self {
        FrameRing {
            us: [const { AtomicU32::new(0) }; RING],
            head: AtomicU64::new(0),
        }
    }

    /// Notes a frame's length. One writer only.
    pub(crate) fn push(&self, us: u32) {
        let head = self.head.load(Relaxed);
        self.us[head as usize % RING].store(us, Relaxed);
        self.head.store(head + 1, Release);
    }

    /// Frames noted so far.
    pub(crate) fn count(&self) -> u64 {
        self.head.load(Acquire)
    }

    /// The newest `out.len()` lengths (fewer if fewer were noted), oldest
    /// first, at the end of `out`'s used part: how many were copied. At
    /// most `RING - 16`, so that the writer does not run into what is read.
    #[cfg(test)]
    pub(crate) fn last(&self, out: &mut [u32]) -> usize {
        self.last_since(out, 0)
    }

    /// As [`FrameRing::last`], of the frames noted after the `since`th only
    /// (the count [`FrameRing::count`] gave then).
    pub(crate) fn last_since(&self, out: &mut [u32], since: u64) -> usize {
        let head = self.head.load(Acquire);
        let fresh = head.saturating_sub(since);
        let n = (out.len().min(RING - 16) as u64).min(fresh) as usize;
        for (i, slot) in out[..n].iter_mut().enumerate() {
            *slot = self.us[(head - n as u64 + i as u64) as usize % RING].load(Relaxed);
        }
        n
    }
}

/// What the snapshot holds (each a number; see [`lines`] for how each reads).
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum F {
    /// Frames a second, and the average frame in ms, over the last second.
    Fps,
    Ms,
    /// Over the frames in the ring: the 99th percentile and the longest, ms.
    P99Ms,
    MaxMs,
    /// The usual frame (the median) and the graph's full scale, microseconds.
    UsualUs,
    GraphMaxUs,
    /// Cores the process kept busy; ms a frame preparing submissions;
    /// per cent of the time the card had work of ours; ms a frame the
    /// submitting thread waited for the card.
    Cores,
    PrepMs,
    GpuBusy,
    WaitMs,
    /// The process's working set and its commit, MB.
    RamMb,
    CommitMb,
    /// The card's own memory in use and its budget; the PC's memory shared
    /// with the card in use; the PC's free RAM; MB.
    VramUsedMb,
    VramBudgetMb,
    SharedMb,
    FreeMb,
    /// Draws a frame, and ms a frame the overlay itself took on the CPU.
    Draws,
    OverlayMs,
    /// Of that, ms a frame making the text again (a copy into each buffer
    /// for every new snapshot), and the text copies a frame.
    OverlayTextMs,
    TextWrites,
    /// The frame's internal render resolution and the presented one, each
    /// `width * 65536 + height` (0: not known; `res_meter`).
    ResIn,
    ResOut,
    /// Frames over 50 ms and over 100 ms among the frames of the last 10 s
    /// (a frame over 100 ms is in both).
    Hitch50,
    Hitch100,
    /// Compute dispatches a frame the title recorded.
    Dispatches,
    /// Pipeline compile jobs queued or being made now, and finished so far.
    PipesBusy,
    PipesBuilt,
    /// MB a second read through DirectStorage, and of streamed texture
    /// levels the engine had read into our memory.
    IoMbs,
    TexMbs,
    /// What the run is set to: 1 for a Series S (0 a Series X), and 1 with
    /// the structure builder on the card's RT cores.
    SeriesS,
    RtOn,
    /// Per cent of the time anything of ours was queued on the card
    /// ([`Rates::gpu_queued`]); `GpuBusy` is the executing share.
    GpuQueued,
    Count,
}

pub(crate) const FIELDS: usize = F::Count as usize;

/// A snapshot of the numbers, as the sampler's thread last made it.
pub(crate) type Snap = [f64; FIELDS];

/// The snapshot, published by one thread, read by another.
pub(crate) struct SnapCell {
    generation: AtomicU32,
    v: [AtomicU64; FIELDS],
}

impl SnapCell {
    pub(crate) const fn new() -> Self {
        SnapCell {
            generation: AtomicU32::new(0),
            v: [const { AtomicU64::new(0) }; FIELDS],
        }
    }

    /// Replaces the snapshot; its generation moves on.
    pub(crate) fn publish(&self, snap: &Snap) {
        for (cell, v) in self.v.iter().zip(snap) {
            cell.store(v.to_bits(), Relaxed);
        }
        self.generation.fetch_add(1, Release);
    }

    /// How many snapshots were published: what a reader compares to know
    /// whether its text is old.
    pub(crate) fn generation(&self) -> u32 {
        self.generation.load(Acquire)
    }

    pub(crate) fn load(&self) -> Snap {
        std::array::from_fn(|i| f64::from_bits(self.v[i].load(Relaxed)))
    }
}

/// What the overlay reads, and what the sampler's thread writes.
pub(crate) struct Source {
    pub(crate) ring: FrameRing,
    pub(crate) snap: SnapCell,
    /// Time the overlay took on the CPU, nanoseconds, and the frames it was
    /// drawn in.
    pub(crate) overlay_ns: AtomicU64,
    pub(crate) overlay_frames: AtomicU64,
    /// Of that time, what making the text took, and how many buffers it was
    /// made into.
    pub(crate) overlay_text_ns: AtomicU64,
    pub(crate) overlay_text_writes: AtomicU64,
    /// Frames noted before this count are from before the overlay was last
    /// hidden: not shown, not in its numbers.
    pub(crate) fresh_from: AtomicU64,
}

impl Source {
    pub(crate) const fn new() -> Self {
        Source {
            ring: FrameRing::new(),
            snap: SnapCell::new(),
            overlay_ns: AtomicU64::new(0),
            overlay_frames: AtomicU64::new(0),
            overlay_text_ns: AtomicU64::new(0),
            overlay_text_writes: AtomicU64::new(0),
            fresh_from: AtomicU64::new(0),
        }
    }
}

/// The overlay's numbers in this process.
pub(crate) static SOURCE: Source = Source::new();

/// Starts the sampler's thread, once.
pub(crate) fn start() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let spawned = std::thread::Builder::new()
            .name("victory-stats".into())
            .spawn(|| {
                let mut history = History::default();
                let mut hidden = false;
                loop {
                    std::thread::sleep(std::time::Duration::from_millis(250));
                    // Hidden (F8): no system calls, and the rates start
                    // again from the first look after.
                    if level() == 0 {
                        hidden = true;
                        continue;
                    }
                    if std::mem::take(&mut hidden) {
                        history = History::default();
                    }
                    sample(&SOURCE, &mut history);
                }
            });
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "no thread for the stats overlay: its numbers stay 0");
        }
    });
}

/// Counters at one moment: the base of the rates over the last second.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(crate) struct Point {
    pub(crate) at_us: u64,
    pub(crate) frames: u64,
    pub(crate) prep_us: u64,
    pub(crate) wait_us: u64,
    pub(crate) idle_us: u64,
    /// The card executing work of ours, from GPU timestamps (vk
    /// `submit_busy`), and whether that count runs.
    pub(crate) exec_us: u64,
    pub(crate) exec_on: bool,
    pub(crate) cpu_us: u64,
    pub(crate) draws: u64,
    pub(crate) overlay_ns: u64,
    pub(crate) overlay_frames: u64,
    pub(crate) overlay_text_ns: u64,
    pub(crate) overlay_text_writes: u64,
    pub(crate) dispatches: u64,
    pub(crate) io_bytes: u64,
    pub(crate) tex_bytes: u64,
}

/// Rates between two points.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(crate) struct Rates {
    pub(crate) fps: f64,
    pub(crate) ms: f64,
    pub(crate) cores: f64,
    pub(crate) prep_ms: f64,
    /// Per cent of the time the card executed work of ours (GPU
    /// timestamps); without them, [`Rates::gpu_queued`].
    pub(crate) gpu_busy: f64,
    /// Per cent of the time anything of ours was queued (handed to Vulkan,
    /// not seen complete): waits on semaphores and other lanes included.
    pub(crate) gpu_queued: f64,
    pub(crate) wait_ms: f64,
    pub(crate) draws: f64,
    pub(crate) overlay_ms: f64,
    pub(crate) overlay_text_ms: f64,
    pub(crate) text_writes: f64,
    pub(crate) dispatches: f64,
    pub(crate) io_mbs: f64,
    pub(crate) tex_mbs: f64,
}

/// The rates from `old` to `new`; zeros where nothing happened to divide by.
pub(crate) fn rates(old: &Point, new: &Point) -> Rates {
    let dt = new.at_us.saturating_sub(old.at_us) as f64;
    let frames = new.frames.saturating_sub(old.frames) as f64;
    let per_frame = |a: u64, b: u64, unit: f64| {
        if frames > 0.0 {
            b.saturating_sub(a) as f64 / frames / unit
        } else {
            0.0
        }
    };
    if dt <= 0.0 {
        return Rates::default();
    }
    let overlay_frames = new.overlay_frames.saturating_sub(old.overlay_frames) as f64;
    let queued =
        (100.0 * (1.0 - new.idle_us.saturating_sub(old.idle_us) as f64 / dt)).clamp(0.0, 100.0);
    Rates {
        fps: frames * 1e6 / dt,
        ms: if frames > 0.0 { dt / frames / 1e3 } else { 0.0 },
        cores: new.cpu_us.saturating_sub(old.cpu_us) as f64 / dt,
        prep_ms: per_frame(old.prep_us, new.prep_us, 1e3),
        gpu_busy: if new.exec_on && old.exec_on {
            (100.0 * new.exec_us.saturating_sub(old.exec_us) as f64 / dt).clamp(0.0, 100.0)
        } else {
            queued
        },
        gpu_queued: queued,
        wait_ms: per_frame(old.wait_us, new.wait_us, 1e3),
        draws: per_frame(old.draws, new.draws, 1.0),
        overlay_ms: if overlay_frames > 0.0 {
            new.overlay_ns.saturating_sub(old.overlay_ns) as f64 / overlay_frames / 1e6
        } else {
            0.0
        },
        overlay_text_ms: if overlay_frames > 0.0 {
            new.overlay_text_ns.saturating_sub(old.overlay_text_ns) as f64 / overlay_frames / 1e6
        } else {
            0.0
        },
        text_writes: if overlay_frames > 0.0 {
            new.overlay_text_writes
                .saturating_sub(old.overlay_text_writes) as f64
                / overlay_frames
        } else {
            0.0
        },
        dispatches: per_frame(old.dispatches, new.dispatches, 1.0),
        // Bytes a second as MB (10^6, as DirectStorage's own log line says).
        io_mbs: new.io_bytes.saturating_sub(old.io_bytes) as f64 / dt,
        tex_mbs: new.tex_bytes.saturating_sub(old.tex_bytes) as f64 / dt,
    }
}

/// The last points, the oldest about a second back.
#[derive(Default)]
pub(crate) struct History {
    points: std::collections::VecDeque<Point>,
    /// Samples taken, for the log line every fifth second.
    ticks: u32,
    /// The compile pool's queue as last counted (kept when its lock was busy).
    pipes_busy: usize,
}

impl History {
    /// Notes a point; the rates from the oldest kept (at most four points
    /// back, a second at the sampler's pace) to it.
    pub(crate) fn note(&mut self, point: Point) -> Rates {
        if self.points.len() > 4 {
            self.points.pop_front();
        }
        let rates = self
            .points
            .front()
            .map_or_else(Rates::default, |old| rates(old, &point));
        self.points.push_back(point);
        rates
    }
}

/// The newest of `lengths` (microseconds, oldest first) that ended within
/// the last `window_us`: walking back from the newest, a frame counts while
/// the frames after it came to less than the window. (A long frame that
/// ended a few seconds ago still counts, whatever its length; it leaves
/// when the window has passed its end.)
pub(crate) fn within(lengths: &[u32], window_us: u64) -> &[u32] {
    let mut start = lengths.len();
    let mut sum = 0u64;
    while start > 0 && sum < window_us {
        start -= 1;
        sum += u64::from(lengths[start]);
    }
    &lengths[start..]
}

/// How the last frames were: the median, the 99th percentile and the
/// longest, in microseconds. `lengths` is sorted by the call.
pub(crate) fn window(lengths: &mut [u32]) -> (u32, u32, u32) {
    if lengths.is_empty() {
        return (0, 0, 0);
    }
    lengths.sort_unstable();
    let n = lengths.len();
    let at = |q: f64| lengths[(((n - 1) as f64) * q).round() as usize];
    (at(0.5), at(0.99), lengths[n - 1])
}

/// The numbers of the frames in the last `window_us` of `lengths`
/// (microseconds, oldest first; sorted in part by the call): the usual
/// frame (median), the 99th percentile, the longest, and the graph's full
/// scale that holds them (`graph_scale`, from the 99th percentile and
/// twice the usual: the scale follows the frames of the window).
pub(crate) fn recent(lengths: &mut [u32], window_us: u64) -> (u32, u32, u32, u32) {
    let first = lengths.len() - within(lengths, window_us).len();
    let (usual, p99, max) = window(&mut lengths[first..]);
    let need = (f64::from(p99) * 1.15).max(f64::from(usual) * 2.0);
    (usual, p99, max, graph_scale(need))
}

/// The graph's full scale: the first of a few round frame times (in
/// microseconds) that holds `need`, the last if none does.
pub(crate) fn graph_scale(need_us: f64) -> u32 {
    const STEPS_MS: [f64; 15] = [
        5.0, 10.0, 16.7, 20.0, 33.3, 50.0, 66.7, 100.0, 150.0, 200.0, 300.0, 500.0, 1000.0, 2000.0,
        5000.0,
    ];
    let ms = STEPS_MS
        .iter()
        .copied()
        .find(|&s| s * 1e3 >= need_us)
        .unwrap_or(STEPS_MS[STEPS_MS.len() - 1]);
    (ms * 1e3).round() as u32
}

/// One look at the system and the counters: what the sampler's thread does
/// every quarter second.
fn sample(source: &Source, history: &mut History) {
    use crate::framelog::{T, total};
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let epoch = *EPOCH.get_or_init(std::time::Instant::now);
    let (user, kernel) = crate::framelog::process_times();
    // Under vk the card's idle time is counted by the submitter's watcher.
    #[cfg(feature = "vk")]
    crate::frame_line::vk_card_idle_sync();
    let point = Point {
        at_us: epoch.elapsed().as_micros() as u64,
        frames: source.ring.count(),
        prep_us: total(T::PrepareUs),
        wait_us: total(T::CardWaitUs),
        idle_us: total(T::CardIdleUs),
        exec_us: card_exec_us().unwrap_or(0),
        exec_on: card_exec_us().is_some(),
        cpu_us: user + kernel,
        draws: crate::draw::drawn(),
        overlay_ns: source.overlay_ns.load(Relaxed),
        overlay_frames: source.overlay_frames.load(Relaxed),
        overlay_text_ns: source.overlay_text_ns.load(Relaxed),
        overlay_text_writes: source.overlay_text_writes.load(Relaxed),
        dispatches: dispatches_total(),
        io_bytes: crate::io_meter::total_read(),
        tex_bytes: tex_bytes_total(),
    };
    let r = history.note(point);
    // The frames of the last WINDOW_S seconds (or the ring's, if they are
    // so short that it holds fewer).
    let mut lengths = [0u32; RING - 16];
    let n = source
        .ring
        .last_since(&mut lengths, source.fresh_from.load(Relaxed));
    let (hitch50, hitch100) = hitches(&lengths[..n], WINDOW_S * 1_000_000);
    let (usual, p99, max, graph_max) = recent(&mut lengths[..n], WINDOW_S * 1_000_000);
    // SAFETY: plain data the call fills in, and our own process.
    let mut c: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
    c.cb = size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    let mb = |bytes: u64| (bytes >> 20) as f64;
    let [budget, used, _, shared] = video_memory();
    let mut s: Snap = [0.0; FIELDS];
    s[F::Fps as usize] = r.fps;
    s[F::Ms as usize] = r.ms;
    s[F::P99Ms as usize] = f64::from(p99) / 1e3;
    s[F::MaxMs as usize] = f64::from(max) / 1e3;
    s[F::UsualUs as usize] = f64::from(usual);
    s[F::GraphMaxUs as usize] = f64::from(graph_max);
    s[F::Cores as usize] = r.cores;
    s[F::PrepMs as usize] = r.prep_ms;
    s[F::GpuBusy as usize] = r.gpu_busy;
    s[F::GpuQueued as usize] = r.gpu_queued;
    s[F::WaitMs as usize] = r.wait_ms;
    s[F::RamMb as usize] = mb(c.WorkingSetSize as u64);
    s[F::CommitMb as usize] = mb(c.PagefileUsage as u64);
    s[F::VramUsedMb as usize] = mb(used);
    s[F::VramBudgetMb as usize] = mb(budget);
    s[F::SharedMb as usize] = mb(shared);
    s[F::FreeMb as usize] = crate::framelog::free_mb() as f64;
    s[F::Draws as usize] = r.draws;
    s[F::OverlayMs as usize] = r.overlay_ms;
    s[F::OverlayTextMs as usize] = r.overlay_text_ms;
    s[F::TextWrites as usize] = r.text_writes;
    let [(iw, ih), (ow, oh)] = crate::res_meter::last();
    s[F::ResIn as usize] = f64::from(iw << 16 | ih);
    s[F::ResOut as usize] = f64::from(ow << 16 | oh);
    s[F::Hitch50 as usize] = f64::from(hitch50);
    s[F::Hitch100 as usize] = f64::from(hitch100);
    s[F::Dispatches as usize] = r.dispatches;
    let (busy, built) = compile_load(history.pipes_busy);
    history.pipes_busy = busy;
    s[F::PipesBusy as usize] = busy as f64;
    s[F::PipesBuilt as usize] = built as f64;
    s[F::IoMbs as usize] = r.io_mbs;
    s[F::TexMbs as usize] = r.tex_mbs;
    s[F::SeriesS as usize] = f64::from(u8::from(
        crate::console::current() == crate::console::Console::SeriesS,
    ));
    s[F::RtOn as usize] = f64::from(u8::from(crate::vkrt::requested()));
    source.snap.publish(&s);
    // For a run's log (and its check against the frame-rate line's and the
    // memory line's own numbers): the snapshot, every fifth second.
    history.ticks += 1;
    if history.ticks % 20 == 0 {
        let g = |f: F| s[f as usize];
        tracing::info!(
            "stats overlay: {:.1} fps {:.1} ms/frame (p99 {:.1}, longest {:.1} over the last 10 s); {:.2} cores, {:.1} ms preparing, \
             the card {:.0}% busy ({}; {:.0}% with anything of ours queued) and waited for {:.1} ms; RAM {:.0} MB, commit {:.0} MB; video memory {:.0} of {:.0} MB, shared {:.0} MB; \
             the overlay itself {:.3} ms/frame on the CPU, of it {:.3} ms making its text again ({:.2} buffers a frame)",
            g(F::Fps),
            g(F::Ms),
            g(F::P99Ms),
            g(F::MaxMs),
            g(F::Cores),
            g(F::PrepMs),
            g(F::GpuBusy),
            if card_exec_us().is_some() {
                "executing, GPU timestamps"
            } else {
                "queued: no GPU timestamps"
            },
            g(F::GpuQueued),
            g(F::WaitMs),
            g(F::RamMb),
            g(F::CommitMb),
            g(F::VramUsedMb),
            g(F::VramBudgetMb),
            g(F::SharedMb),
            g(F::OverlayMs),
            g(F::OverlayTextMs),
            g(F::TextWrites),
        );
    }
}

/// Microseconds the card executed work of ours since the start, from GPU
/// timestamps (vk `submit_busy`); `None` where that count does not run.
fn card_exec_us() -> Option<u64> {
    #[cfg(feature = "vk")]
    if victory_vk::submit_busy::active() {
        return Some(victory_vk::submit_busy::card_exec_ns() / 1000);
    }
    None
}

/// Frames over 50 ms and over 100 ms (`stats_draw::SLOW_US`, `SPIKE_US`) among
/// the newest of `lengths` (microseconds, oldest first) that ended within
/// `window_us` (as [`within`]); a frame over 100 ms is in both counts.
pub(crate) fn hitches(lengths: &[u32], window_us: u64) -> (u32, u32) {
    within(lengths, window_us)
        .iter()
        .fold((0, 0), |(slow, spike), &us| {
            (
                slow + u32::from(us > crate::stats_draw::SLOW_US),
                spike + u32::from(us > crate::stats_draw::SPIKE_US),
            )
        })
}

/// Compute dispatches the title has recorded (vk; 0 without it).
fn dispatches_total() -> u64 {
    #[cfg(all(windows, feature = "vk"))]
    {
        crate::vklist::dispatches()
    }
    #[cfg(not(all(windows, feature = "vk")))]
    {
        0
    }
}

/// Bytes of streamed texture levels the engine has had read into our memory
/// (vk with the engine hooks; 0 without).
fn tex_bytes_total() -> u64 {
    #[cfg(all(windows, feature = "vk"))]
    {
        crate::vk_tex::mips::read_bytes_total()
    }
    #[cfg(not(all(windows, feature = "vk")))]
    {
        0
    }
}

/// Pipeline compile jobs queued or being made (`last` when the pool's lock is
/// busy just now), and jobs finished so far (vk; zeros without it).
fn compile_load(last: usize) -> (usize, u64) {
    #[cfg(all(windows, feature = "vk"))]
    {
        crate::vkpipe::compile_load(last)
    }
    #[cfg(not(all(windows, feature = "vk")))]
    {
        let _ = last;
        (0, 0)
    }
}

/// The card's video memory in bytes, as `[budget, used, _, shared]`. Under
/// Vulkan all three come from victory-vk's `VK_EXT_memory_budget` look
/// (`Host::video_memory` is D3D12's and reads zero there); `shared` is the
/// use of the heaps that are not device-local, as D3D12's non-local
/// segment is. Also what the bench's memory maxima read.
pub(crate) fn video_memory() -> [u64; 4] {
    #[cfg(all(windows, feature = "vk"))]
    if crate::backend::selected() == crate::backend::Backend::Vk {
        let (used, budget, shared) = crate::vklist::flip::vram_bytes();
        return [budget, used, 0, shared];
    }
    [0; 4]
}

/// How a line of the overlay's A/B status reads (the card colours it).
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tone {
    /// Nothing to say yet.
    #[default]
    Dim,
    /// A switch is on.
    On,
    /// None is.
    Off,
}

/// A line of text and its tone.
#[derive(Default, Clone, Debug, PartialEq)]
pub(crate) struct Line {
    pub(crate) text: String,
    pub(crate) tone: Tone,
}

/// Most columns a line of text may have: the card's width in characters.
pub(crate) const COLS: u32 = 32;

/// Where an `VICTORY_AB` run is, for the overlay's two lines about it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct AbView<'a> {
    pub(crate) phase: u64,
    pub(crate) cycle: u64,
    /// Which switches are on, a bit each, and their names (a bundle `a+b`
    /// is one).
    pub(crate) bits: u32,
    pub(crate) names: &'a [String],
    pub(crate) left_s: f64,
    pub(crate) settling: bool,
}

/// The overlay's lines about an A/B run: none (no `VICTORY_AB`), two that
/// say it has not begun, or two that say where it is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum AbSlot<'a> {
    Off,
    Waiting,
    Phase(AbView<'a>),
}

/// Lines the overlay reserves for an A/B run's status.
pub(crate) const AB_LINES: u32 = 2;

/// Whether `VICTORY_AB` is set (and read), in any build.
pub(crate) fn ab_enabled() -> bool {
    crate::ab::switches().is_some()
}

/// The run's status now (atomics and the clock; no lock), if `enabled`.
pub(crate) fn ab_slot(enabled: bool) -> AbSlot<'static> {
    if enabled {
        return match (crate::ab::status(), crate::ab::switches()) {
            (Some(s), Some(names)) => AbSlot::Phase(AbView {
                phase: s.phase,
                cycle: s.cycle,
                bits: s.bits,
                names,
                left_s: s.left_s,
                settling: s.settling,
            }),
            _ => AbSlot::Waiting,
        };
    }
    let _ = enabled;
    AbSlot::Off
}

/// A size in MB as GB with a decimal.
pub(crate) fn gb(mb: f64) -> String {
    format!("{:.1}", mb / 1024.0)
}

/// A scale in microseconds as ms, whole where it is.
pub(crate) fn ms_label(us: f64) -> String {
    let ms = us / 1e3;
    if (ms - ms.round()).abs() < 0.05 {
        format!("{ms:.0}")
    } else {
        format!("{ms:.1}")
    }
}

/// A packed size (`width * 65536 + height`) as `(width, height)`.
pub(crate) fn unpack(v: f64) -> (u32, u32) {
    let v = v as u32;
    (v >> 16, v & 0xffff)
}

/// Lines being filled in, one after another.
struct Fill<'a> {
    out: &'a mut [Line],
    at: usize,
}

impl Fill<'_> {
    /// A line of one cell.
    fn one(&mut self, tone: Tone, args: std::fmt::Arguments) {
        let line = &mut self.out[self.at];
        line.tone = tone;
        let _ = line.text.write_fmt(args);
        self.at += 1;
    }
}

/// The two lines about an A/B run: `A/B PHASE 7 CYCLE 2  12 S LEFT` (or
/// `SETTLING` in the first second, whose frames are not counted), and which
/// switches are on: `ON: NAME` or `OFF: NAME` for one, `ON: A B` for more
/// (`ON: NONE` with all off). On while a switch is, off when none.
fn ab_lines(f: &mut Fill, ab: AbSlot) {
    match ab {
        AbSlot::Off => {}
        AbSlot::Waiting => {
            f.one(Tone::Dim, format_args!("A/B WAITING FOR THE FIRST PHASE"));
            f.one(Tone::Dim, format_args!(""));
        }
        AbSlot::Phase(v) => {
            let tone = if v.bits != 0 { Tone::On } else { Tone::Off };
            if v.settling {
                f.one(
                    tone,
                    format_args!("A/B PHASE {} CYCLE {}  SETTLING", v.phase, v.cycle + 1),
                );
            } else {
                f.one(
                    tone,
                    format_args!(
                        "A/B PHASE {} CYCLE {}  {:.0} S LEFT",
                        v.phase,
                        v.cycle + 1,
                        v.left_s.ceil()
                    ),
                );
            }
            // The switches' names, as capitals (the font has no others).
            let at = f.at;
            let text = &mut f.out[at].text;
            if let [only] = v.names {
                let _ = write!(
                    text,
                    "{}: {}",
                    if v.bits & 1 != 0 { "ON" } else { "OFF" },
                    only.to_ascii_uppercase()
                );
            } else {
                text.push_str("ON:");
                let mut none = true;
                for (n, name) in v.names.iter().enumerate() {
                    if v.bits >> n & 1 != 0 {
                        text.push(' ');
                        text.push_str(&name.to_ascii_uppercase());
                        none = false;
                    }
                }
                if none {
                    text.push_str(" NONE");
                }
            }
            if let Some((i, _)) = text.char_indices().nth(COLS as usize) {
                text.truncate(i);
            }
            f.out[at].tone = tone;
            f.at += 1;
        }
    }
}

/// The overlay's lines about an A/B run into `out` (its strings are reused):
/// [`AB_LINES`] of them, or none without a run.
pub(crate) fn ab_text(ab: AbSlot, out: &mut Vec<Line>) {
    let n = if ab == AbSlot::Off {
        0
    } else {
        AB_LINES as usize
    };
    out.resize_with(n, Line::default);
    for line in out.iter_mut() {
        line.text.clear();
        line.tone = Tone::Dim;
    }
    let mut f = Fill { out, at: 0 };
    ab_lines(&mut f, ab);
    debug_assert_eq!(f.at, n);
}

/// The window the 99th percentile and the longest frame are taken over.
pub(crate) const WINDOW_S: u64 = 10;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_reads_as_a_level() {
        assert_eq!(parse_level(None), 3, "unset: on at level 3");
        assert_eq!(parse_level(Some("")), 3);
        assert_eq!(parse_level(Some("0")), 0);
        assert_eq!(parse_level(Some("off")), 0);
        assert_eq!(parse_level(Some("1")), 1);
        assert_eq!(parse_level(Some("3")), 3);
        assert_eq!(parse_level(Some("9")), 3);
        assert_eq!(parse_level(Some("on")), 3);
        assert_eq!(parse_level(Some(" 2 ")), 2);
    }

    #[test]
    fn the_ring_keeps_the_newest_frames_in_order() {
        let ring = FrameRing::new();
        let mut out = [0u32; 8];
        assert_eq!(ring.last(&mut out), 0, "nothing yet");
        for us in 1..=5 {
            ring.push(us * 100);
        }
        assert_eq!(ring.count(), 5);
        let mut out = [0u32; 3];
        assert_eq!(ring.last(&mut out), 3);
        assert_eq!(out, [300, 400, 500], "oldest first");
        let mut out = [0u32; 8];
        assert_eq!(ring.last(&mut out), 5, "fewer than asked for");
        assert_eq!(out[..5], [100, 200, 300, 400, 500]);
    }

    #[test]
    fn the_ring_wraps_and_never_hands_out_what_is_being_overwritten() {
        let ring = FrameRing::new();
        for us in 0..(RING as u32 * 2 + 10) {
            ring.push(us);
        }
        let mut out = [0u32; RING];
        let n = ring.last(&mut out);
        assert_eq!(n, RING - 16, "never the whole ring");
        let newest = RING as u32 * 2 + 9;
        assert_eq!(out[n - 1], newest);
        assert_eq!(out[0], newest - (n as u32 - 1));
        assert!(out[..n].windows(2).all(|w| w[1] == w[0] + 1), "in order");
    }

    #[test]
    fn the_ring_is_read_while_it_is_written() {
        static RING_BOTH: FrameRing = FrameRing::new();
        let writer = std::thread::spawn(|| {
            for us in 0..200_000u32 {
                RING_BOTH.push(us);
            }
        });
        let mut out = [0u32; 100];
        let mut looks = 0;
        while !writer.is_finished() {
            let n = RING_BOTH.last(&mut out);
            // (A reader held up for 140 pushes could see newer values in
            // its oldest places, so only what is always true is checked.)
            assert!(out[..n].iter().all(|&v| v < 200_000));
            looks += 1;
        }
        writer.join().unwrap();
        assert!(looks > 0);
        let n = RING_BOTH.last(&mut out);
        assert_eq!(n, 100);
        assert!(out.windows(2).all(|w| w[1] == w[0] + 1) && out[99] == 199_999);
    }

    #[test]
    fn the_window_is_the_median_the_99th_percentile_and_the_longest() {
        let mut v: Vec<u32> = (1..=100).map(|n| n * 1000).collect();
        v.reverse();
        assert_eq!(window(&mut v), (51_000, 99_000, 100_000));
        assert_eq!(window(&mut []), (0, 0, 0));
        assert_eq!(window(&mut [7]), (7, 7, 7));
    }

    #[test]
    fn the_graph_scale_is_the_first_round_frame_time_that_holds_the_frames() {
        assert_eq!(graph_scale(0.0), 5_000);
        assert_eq!(graph_scale(16_000.0), 16_700);
        assert_eq!(graph_scale(16_700.0), 16_700);
        assert_eq!(graph_scale(16_701.0), 20_000);
        assert_eq!(graph_scale(83_000.0), 100_000);
        assert_eq!(graph_scale(9e9), 5_000_000, "the last step holds the rest");
    }

    #[test]
    fn rates_come_from_counter_differences() {
        let old = Point {
            at_us: 1_000_000,
            frames: 100,
            prep_us: 1_000,
            wait_us: 2_000,
            idle_us: 100_000,
            exec_us: 0,
            exec_on: false,
            cpu_us: 5_000_000,
            draws: 1_000,
            overlay_ns: 1_000,
            overlay_frames: 10,
            overlay_text_ns: 500,
            overlay_text_writes: 4,
            dispatches: 500,
            io_bytes: 10_000_000,
            tex_bytes: 1_000_000,
        };
        let new = Point {
            at_us: 2_000_000,
            frames: 112,
            prep_us: 1_000 + 12 * 50_000,
            wait_us: 2_000 + 12 * 30_000,
            idle_us: 100_000 + 250_000,
            exec_us: 0,
            exec_on: false,
            cpu_us: 5_000_000 + 3_400_000,
            draws: 1_000 + 12 * 4_000,
            overlay_ns: 1_000 + 12 * 50_000,
            overlay_frames: 22,
            overlay_text_ns: 500 + 12 * 30_000,
            overlay_text_writes: 4 + 18,
            dispatches: 500 + 12 * 300,
            io_bytes: 10_000_000 + 125_000_000,
            tex_bytes: 1_000_000 + 14_500_000,
        };
        let r = rates(&old, &new);
        assert!(
            (r.dispatches - 300.0).abs() < 1e-9,
            "300 dispatches a frame"
        );
        assert!((r.io_mbs - 125.0).abs() < 1e-9, "125 MB over the second");
        assert!((r.tex_mbs - 14.5).abs() < 1e-9);
        assert!(
            (r.overlay_text_ms - 0.03).abs() < 1e-9,
            "30 us of the 50 us a frame is the text"
        );
        assert!(
            (r.text_writes - 1.5).abs() < 1e-9,
            "18 buffers in 12 frames"
        );
        assert!((r.fps - 12.0).abs() < 1e-9);
        assert!((r.ms - 1000.0 / 12.0).abs() < 1e-9);
        assert!((r.cores - 3.4).abs() < 1e-9);
        assert!((r.prep_ms - 50.0).abs() < 1e-9);
        assert!((r.wait_ms - 30.0).abs() < 1e-9);
        assert!(
            (r.gpu_busy - 75.0).abs() < 1e-9,
            "idle a quarter of the time"
        );
        assert!(
            (r.gpu_queued - 75.0).abs() < 1e-9,
            "without timestamps busy is the queued share"
        );
        assert!((r.draws - 4_000.0).abs() < 1e-9);
        assert!((r.overlay_ms - 0.05).abs() < 1e-9);
        // With GPU timestamps, busy is the executing share and queued stays.
        let (old_x, new_x) = (
            Point {
                exec_on: true,
                exec_us: 7_000_000,
                ..old
            },
            Point {
                exec_on: true,
                exec_us: 7_000_000 + 400_000,
                ..new
            },
        );
        let r = rates(&old_x, &new_x);
        assert!((r.gpu_busy - 40.0).abs() < 1e-9, "executing 0.4 s of 1 s");
        assert!((r.gpu_queued - 75.0).abs() < 1e-9);
        // No frames: no division by them; no time: nothing.
        let still = Point { frames: 100, ..new };
        let r = rates(&old, &still);
        assert_eq!((r.fps, r.ms, r.prep_ms, r.draws), (0.0, 0.0, 0.0, 0.0));
        assert_eq!(rates(&old, &old), Rates::default());
    }

    #[test]
    fn the_history_looks_a_second_back() {
        let mut h = History::default();
        let at = |s: u64, frames: u64| Point {
            at_us: s * 250_000,
            frames,
            ..Point::default()
        };
        assert_eq!(
            h.note(at(0, 0)),
            Rates::default(),
            "nothing to compare with"
        );
        // 3 frames every quarter second: 12 a second, however many points.
        for s in 1..12 {
            let r = h.note(at(s, 3 * s));
            assert!((r.fps - 12.0).abs() < 1e-9, "{s}: {}", r.fps);
        }
        // A burst moves the rate, and only over a second.
        let r = h.note(at(12, 36 + 30));
        assert!((r.fps - 42.0).abs() < 1e-9, "{}", r.fps);
    }

    fn snap() -> Snap {
        let mut s = [0.0; FIELDS];
        s[F::Fps as usize] = 12.34;
        s[F::Ms as usize] = 81.04;
        s[F::P99Ms as usize] = 140.0;
        s[F::MaxMs as usize] = 201.26;
        s[F::GraphMaxUs as usize] = 200_000.0;
        s[F::Cores as usize] = 3.44;
        s[F::PrepMs as usize] = 52.1;
        s[F::GpuBusy as usize] = 74.4;
        s[F::WaitMs as usize] = 30.2;
        s[F::RamMb as usize] = 22.1 * 1024.0;
        s[F::CommitMb as usize] = 28.0 * 1024.0;
        s[F::VramUsedMb as usize] = 9.8 * 1024.0;
        s[F::VramBudgetMb as usize] = 11.0 * 1024.0;
        s[F::SharedMb as usize] = 1.2 * 1024.0;
        s[F::FreeMb as usize] = 3.1 * 1024.0;
        s[F::Draws as usize] = 4200.4;
        s[F::OverlayMs as usize] = 0.0512;
        s[F::ResIn as usize] = f64::from(1920u32 << 16 | 1080);
        s[F::ResOut as usize] = f64::from(3840u32 << 16 | 2160);
        s
    }

    fn view<'a>(names: &'a [String], bits: u32, left_s: f64, settling: bool) -> AbSlot<'a> {
        AbSlot::Phase(AbView {
            phase: 7,
            cycle: 1,
            bits,
            names,
            left_s,
            settling,
        })
    }

    #[test]
    fn only_the_frames_that_ended_in_the_window_count() {
        let frames = [40_000_000u32, 50_000, 60_000, 70_000];
        // The newest 10 s: the three short frames (180 ms), and back to the
        // long one, which is counted whole, as the sum is still short of 10 s
        // before it.
        assert_eq!(within(&frames, 10_000_000), &frames[..]);
        // Frames of 1 s each: the last ten, not eleven.
        let second = vec![1_000_000u32; 30];
        assert_eq!(within(&second, 10_000_000).len(), 10);
        assert_eq!(within(&second, 10_500_000).len(), 11);
        // Fewer than the window: all of them; none: none.
        assert_eq!(within(&second[..4], 10_000_000).len(), 4);
        assert_eq!(within(&[], 10_000_000).len(), 0);
        // A window of nothing holds nothing.
        assert_eq!(within(&second, 0).len(), 0);
    }

    #[test]
    fn hitches_are_the_frames_over_50_and_over_100_ms_of_the_window_only() {
        // Exactly 50 ms and 100 ms are not over; a 120 ms frame is in both.
        let frames = [16_000u32, 50_000, 50_001, 100_000, 100_001, 120_000, 16_000];
        assert_eq!(hitches(&frames, 10_000_000), (4, 2));
        assert_eq!(hitches(&[], 10_000_000), (0, 0));
        assert_eq!(hitches(&[16_700; 600], 10_000_000), (0, 0));
        // 1 s frames: only the last ten are in the window; a slow one older than
        // that is out.
        let mut v = vec![60_000u32; 1];
        v.extend(vec![16_000u32; 700]);
        assert_eq!(hitches(&v, 10_000_000), (0, 0), "ended long before");
        v.push(60_000);
        assert_eq!(hitches(&v, 10_000_000), (1, 0));
    }

    #[test]
    fn a_stall_is_in_the_numbers_for_ten_seconds_after_it_ended_and_then_gone() {
        // A 40 s load among 56 ms frames (the screenshot: P99 1125 ms and the
        // longest 40,295 ms were of the last frames, however long ago).
        let mut frames: Vec<u32> = vec![56_000; 100];
        frames.push(40_295_000);
        let window = 10_000_000;
        // Just after it: it counts.
        let mut v = frames.clone();
        v.extend(std::iter::repeat_n(56_000, 20));
        let (usual, p99, max, scale) = recent(&mut v, window);
        assert_eq!(max, 40_295_000);
        assert_eq!(usual, 56_000);
        assert_eq!(
            p99, max,
            "21 frames in the window: the stall is the 99th percentile"
        );
        assert_eq!(scale, 5_000_000);
        // After 10 s of frames (179 of 56 ms): gone, the window is what is normal.
        let mut v = frames.clone();
        v.extend(std::iter::repeat_n(56_000, 180));
        let (usual, p99, max, scale) = recent(&mut v, window);
        assert_eq!((usual, p99, max, scale), (56_000, 56_000, 56_000, 150_000));
    }

    #[test]
    fn the_scale_follows_the_window_up_and_down() {
        let window = 10_000_000;
        // A steady 16 ms game: the scale holds 2x the usual frame (33 ms).
        let mut v = vec![16_000u32; 600];
        assert_eq!(recent(&mut v, window).3, 33_300);
        // The same with a few long frames: the P99 raises it.
        let mut v = vec![16_000u32; 600];
        for i in 0..8 {
            v[i * 70] = 120_000;
        }
        let (_, p99, max, scale) = recent(&mut v, window);
        assert_eq!((p99, max), (120_000, 120_000));
        assert_eq!(scale, 150_000);
        // Nothing yet: the smallest scale.
        assert_eq!(recent(&mut [], window), (0, 0, 0, 5_000));
        // A slow game, 56 ms with the odd 130: 2x the usual and 1.15 P99 both under 150.
        let mut v = vec![56_000u32; 170];
        v[10] = 130_000;
        v[90] = 130_000;
        v[150] = 130_000;
        assert_eq!(recent(&mut v, window).3, 150_000);
    }

    #[test]
    fn the_snapshot_is_published_whole_and_counted() {
        let cell = SnapCell::new();
        assert_eq!(cell.generation(), 0);
        cell.publish(&snap());
        assert_eq!(cell.generation(), 1);
        assert_eq!(cell.load(), snap());
    }

    #[test]
    fn the_full_font_has_ink_for_what_the_text_uses() {
        for c in ('A'..='Z')
            .filter(|c| !"F P S".contains(*c))
            .chain("0123456789.%/:-+>".chars())
        {
            assert_ne!(crate::fpsbox::glyph(c), [0; 7], "{c}");
        }
        assert_eq!(crate::fpsbox::glyph(' '), [0; 7]);
        // Rows are five dots wide.
        for c in ('A'..='Z').chain("0123456789.%/:->+".chars()) {
            assert!(crate::fpsbox::glyph(c).iter().all(|&r| r < 32), "{c}");
        }
    }

    #[test]
    fn f8_shows_and_hides_at_the_level_it_had_and_shift_f8_steps_the_detail() {
        let on = |l| Osd::from_startup(l);
        // Started visible: F8 hides, F8 again is back at that level.
        for level in 1..=3 {
            let hidden = on(level).pressed(Press::Toggle);
            assert_eq!(hidden.level, 0, "{level}");
            assert_eq!(hidden.pressed(Press::Toggle).level, level);
        }
        // Started hidden (VICTORY_STATS=0): F8 turns it on at the full level.
        assert_eq!(on(0).level, 0);
        assert_eq!(on(0).pressed(Press::Toggle).level, 3);
        // More than 3 is 3.
        assert_eq!(on(9).level, 3);
        // Shift+F8 cycles 1, 2, 3, 1 ...
        let mut o = on(1);
        let mut seen = Vec::new();
        for _ in 0..7 {
            o = o.pressed(Press::Detail);
            seen.push(o.level);
        }
        assert_eq!(seen, [2, 3, 1, 2, 3, 1, 2]);
        // ... and does nothing while hidden (it does not turn it on).
        let hidden = on(2).pressed(Press::Toggle);
        assert_eq!(hidden.pressed(Press::Detail), hidden);
        // The level picked by Shift+F8 is what F8 brings back.
        let picked = on(3).pressed(Press::Detail); // 1
        assert_eq!(picked.level, 1);
        assert_eq!(
            picked.pressed(Press::Toggle).pressed(Press::Toggle).level,
            1
        );
        // A hidden start, shown, stepped, hidden, shown: the stepped level.
        let o = on(0)
            .pressed(Press::Toggle)
            .pressed(Press::Detail)
            .pressed(Press::Toggle)
            .pressed(Press::Toggle);
        assert_eq!(o.level, 1);
        // Packed into a byte and back, every state.
        for level in 0..=3 {
            for back in 1..=3 {
                let o = Osd { level, back };
                assert_eq!(Osd::unpack(o.pack()), o);
                assert_ne!(o.pack(), OsdCell::UNSET);
            }
        }
    }

    #[test]
    fn the_cell_starts_from_the_switch_once_and_counts_each_time_it_is_shown_again() {
        let cell = OsdCell::new();
        // The startup level is asked for once, whatever happens after.
        let asked = std::cell::Cell::new(0);
        let counter = &asked;
        let start = |l: u8| {
            move || {
                counter.set(counter.get() + 1);
                l
            }
        };
        assert_eq!(cell.get(start(0)).level, 0);
        assert_eq!(cell.get(start(2)).level, 0, "the first answer stays");
        assert_eq!(asked.get(), 1);
        assert_eq!(cell.shown(), 0);
        // F8: on at 3; counted.
        let (old, new) = cell.press(Press::Toggle, start(0));
        assert_eq!((old.level, new.level), (0, 3));
        assert_eq!(cell.shown(), 1);
        // Detail and hide are not "shown again".
        cell.press(Press::Detail, start(0));
        assert_eq!(cell.get(start(0)).level, 1);
        assert_eq!(cell.shown(), 1);
        assert_eq!(cell.press(Press::Toggle, start(0)).1.level, 0);
        assert_eq!(cell.press(Press::Detail, start(0)).1.level, 0);
        assert_eq!(cell.shown(), 1);
        assert_eq!(cell.press(Press::Toggle, start(0)).1.level, 1);
        assert_eq!(cell.shown(), 2);
        assert_eq!(asked.get(), 1);
        // A press before anyone asked reads the startup level itself.
        let fresh = OsdCell::new();
        assert_eq!(fresh.press(Press::Toggle, start(2)).0.level, 2);
        assert_eq!(fresh.get(start(0)).level, 0);
        // Hammered from two threads: every state stays a valid one.
        let cell = std::sync::Arc::new(OsdCell::new());
        let threads: Vec<_> = (0..2)
            .map(|i| {
                let cell = cell.clone();
                std::thread::spawn(move || {
                    for n in 0..5_000 {
                        let p = if (n + i) % 3 == 0 {
                            Press::Detail
                        } else {
                            Press::Toggle
                        };
                        let (old, new) = cell.press(p, || 3);
                        assert!(old.level <= 3 && new.level <= 3);
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        assert!(cell.get(|| 3).level <= 3);
    }

    #[test]
    fn frames_before_the_overlay_was_hidden_are_not_handed_out() {
        let ring = FrameRing::new();
        for us in 1..=10 {
            ring.push(us);
        }
        let mut out = [0u32; 8];
        // Everything after the 6th frame: the 4 newest.
        assert_eq!(ring.last_since(&mut out, 6), 4);
        assert_eq!(out[..4], [7, 8, 9, 10]);
        // Nothing after the last, or after one that is not yet: nothing.
        assert_eq!(ring.last_since(&mut out, 10), 0);
        assert_eq!(ring.last_since(&mut out, 99), 0);
        // Since 0 is all of them (as `last`).
        assert_eq!(ring.last_since(&mut out, 0), 8);
        assert_eq!(ring.last(&mut out), 8);
    }

    #[test]
    fn an_ab_run_has_two_lines_that_say_where_it_is() {
        let one = vec!["VICTORY_HEAP_WORKER".to_string()];
        let mut out = Vec::new();
        // No VICTORY_AB: no lines.
        ab_text(AbSlot::Off, &mut out);
        assert!(out.is_empty());
        // On, 11.2 s left in the phase: whole seconds, rounded up.
        ab_text(view(&one, 1, 11.2, false), &mut out);
        let ab: Vec<(&str, Tone)> = out.iter().map(|l| (l.text.as_str(), l.tone)).collect();
        assert_eq!(
            ab,
            [
                ("A/B PHASE 7 CYCLE 2  12 S LEFT", Tone::On),
                ("ON: VICTORY_HEAP_WORKER", Tone::On)
            ]
        );
        assert_eq!(out.len(), AB_LINES as usize);
        // Off: another tone, and the switch named as off.
        ab_text(view(&one, 0, 3.0, false), &mut out);
        assert_eq!(out[0].text, "A/B PHASE 7 CYCLE 2  3 S LEFT");
        assert_eq!(out[1].text, "OFF: VICTORY_HEAP_WORKER");
        assert_eq!((out[0].tone, out[1].tone), (Tone::Off, Tone::Off));
        // The first second of a phase is marked as not counted.
        ab_text(view(&one, 1, 19.5, true), &mut out);
        assert_eq!(out[0].text, "A/B PHASE 7 CYCLE 2  SETTLING");
        // Two or more switches: the ones that are on (bit 1 is the second).
        let two = vec!["VICTORY_A".to_string(), "VICTORY_B+VICTORY_C".to_string()];
        ab_text(view(&two, 2, 5.0, false), &mut out);
        assert_eq!(out[1].text, "ON: VICTORY_B+VICTORY_C");
        ab_text(view(&two, 3, 5.0, false), &mut out);
        // Cut at the card's 32 columns.
        assert_eq!(out[1].text, "ON: VICTORY_A VICTORY_B+VICTORY_");
        ab_text(view(&two, 0, 5.0, false), &mut out);
        assert_eq!((out[1].text.as_str(), out[1].tone), ("ON: NONE", Tone::Off));
        // A line too long for the card is cut at its width, and every
        // character of it is in the font.
        let long = vec!["VICTORY_A_VERY_LONG_SWITCH_NAME_INDEED_SO_LONG".to_string()];
        ab_text(view(&long, 1, 5.0, false), &mut out);
        assert_eq!(out[1].text.chars().count() as u32, COLS);
        for l in &out {
            assert!(
                l.text
                    .chars()
                    .all(|c| c == ' ' || crate::fpsbox::glyph(c) != [0; 7]),
                "{:?}",
                l.text
            );
        }
        // Lowercase names are shown as capitals.
        let lower = vec!["victory_x".to_string()];
        ab_text(view(&lower, 1, 5.0, false), &mut out);
        assert_eq!(out[1].text, "ON: VICTORY_X");
        // Before the first present: two lines that say so.
        ab_text(AbSlot::Waiting, &mut out);
        assert_eq!(out.len(), AB_LINES as usize);
        assert_eq!(out[0].text, "A/B WAITING FOR THE FIRST PHASE");
        assert!(out[0].text.len() as u32 <= COLS);
        // None of it without a diagnostics build or without VICTORY_AB.
        assert!(!ab_enabled() || cfg!(feature = "diagnostics"));
        assert_eq!(ab_slot(false), AbSlot::Off);
    }

    #[test]
    fn the_small_formats_are_what_the_card_prints() {
        assert_eq!(gb(22.1 * 1024.0), "22.1");
        assert_eq!(gb(0.0), "0.0");
        assert_eq!(ms_label(200_000.0), "200");
        assert_eq!(ms_label(33_300.0), "33.3");
        assert_eq!(ms_label(16_700.0), "16.7");
        assert_eq!(unpack(f64::from(1920u32 << 16 | 1080)), (1920, 1080));
        assert_eq!(unpack(0.0), (0, 0));
    }
}
