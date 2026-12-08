//! Frame capture and replay (`VICTORY_TRACE_OUT`, `victory replay`).
//!
//! **What it is for.** A few frames of the title, captured once, replayed
//! in a loop without the game: the real victory-gpu, victory-vk and
//! victory-mem paths (recording, `sync_heaps_vk`, the submit pipeline, the
//! memory engine's release, textures, `vkQueueSubmit2`, the card) run on the
//! captured calls, so a 100-frame A/B takes seconds instead of a game run.
//! Design notes: `victory-notes/vk-replay/DESIGN.md`.
//!
//! **The boundary is the title's.** What crosses from the title into the
//! runtime is captured, nothing below it:
//! - the D3D12.X methods the title calls through our objects' tables
//!   ([`methods`]: with a trace asked for, every object gets a copy of its
//!   table whose slots record, then call the method as before);
//! - xmem's memory topology (victory-hle's `xmem::trace`): the title's
//!   reservations and physical pages from process start, its views at the
//!   window's start, maps within the window;
//! - title memory the card reads ([`content`]): its bytes at the window's
//!   start, then what each frame of the window changed;
//! - descriptor heaps as views ([`desc`]), since their records name entries
//!   of a process-global table.
//!
//! **Zero cost without it.** `VICTORY_TRACE_OUT` unset: [`on`] is false
//! (read once), no table is replaced, and every hook below is one relaxed
//! load of [`STATE`].
//!
//! **Capture** (`VICTORY_TRACE_OUT=<file>`): from the start, objects'
//! creations and lists' calls since their reset are kept (history). At the
//! present `VICTORY_TRACE_AT` (default: the first present after the world
//! has settled, see [`capture::settled`]), discovery begins: `VICTORY_TRACE_FRAMES`
//! frames (default 6) during which the memory the card reads is noted; then
//! the window: the snapshot is written and the next `VICTORY_TRACE_FRAMES`
//! frames are captured; the trace is closed and capture stops.

pub mod format;

#[cfg(all(windows, feature = "vk"))]
pub(crate) mod args;
#[cfg(all(windows, feature = "vk"))]
pub(crate) mod capture;
#[cfg(all(windows, feature = "vk"))]
pub(crate) mod content;
#[cfg(all(windows, feature = "vk"))]
pub(crate) mod desc;
#[cfg(all(windows, feature = "vk"))]
pub(crate) mod methods;
#[cfg(all(windows, feature = "vk"))]
pub mod replay;

use std::sync::atomic::{AtomicU8, Ordering};

/// Off (no trace asked for, or not read yet).
pub(crate) const OFF: u8 = 0;
/// A trace is asked for: objects and list histories are kept.
pub(crate) const HISTORY: u8 = 1;
/// The frames before the window: the card's memory is noted.
pub(crate) const DISCOVERY: u8 = 2;
/// The window: every call is recorded.
pub(crate) const WINDOW: u8 = 3;
/// Done (written, or given up): nothing more is recorded.
pub(crate) const DONE: u8 = 4;
/// Replaying (`victory replay`): the replay's own hooks run.
pub(crate) const REPLAY: u8 = 5;

/// Where capture is. [`on`] sets it from `OFF` once.
pub(crate) static STATE: AtomicU8 = AtomicU8::new(OFF);

/// The state now (one relaxed load).
#[inline]
pub(crate) fn state() -> u8 {
    STATE.load(Ordering::Relaxed)
}

/// Whether a trace was asked for (`VICTORY_TRACE_OUT`), read once; the
/// replay turns it on too (its objects need the same tables).
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var_os("VICTORY_TRACE_OUT").is_some_and(|v| !v.is_empty());
        #[cfg(all(windows, feature = "vk"))]
        if asked && STATE.load(Ordering::Relaxed) == OFF {
            STATE.store(HISTORY, Ordering::Relaxed);
            tracing::info!(
                out = ?std::env::var_os("VICTORY_TRACE_OUT"),
                "trace: capture asked for (VICTORY_TRACE_OUT): objects and list histories are kept from now on"
            );
        }
        asked && cfg!(all(windows, feature = "vk"))
    })
}

/// Whether the replay is running (its forced allocations and hooks).
#[inline]
pub(crate) fn replaying() -> bool {
    state() == REPLAY
}

/// Whether this process is a replay (`victory replay`).
pub fn replay_running() -> bool {
    replaying()
}

/// What `victory replay` asks.
#[derive(Clone, Debug)]
pub struct Options {
    /// Passes over the captured window.
    pub loops: u32,
    /// Presents not measured, from the first (pipelines, textures and the
    /// staging rings warm up there).
    pub warm: u32,
    /// No window shown (the swapchain's window stays minimized).
    pub headless: bool,
}

/// What the runtime (victory-hle's xmem) does for the replay.
pub struct Hooks {
    /// Its init (the GPU side's hooks into it, as for a game).
    pub init: fn(),
    /// Keeps ranges free; returns those it could not.
    pub reserve_guards: fn(&[(u64, u64)]) -> Vec<(u64, u64)>,
    /// Lets go of the guard over an address.
    pub release_guard: fn(usize),
    /// One xmem event of the capture, made again.
    pub xmem_event: fn(&[u8]),
    /// xmem's views, mapped again.
    pub views: fn(&[u8]),
    /// xmem's views again over `(address, pages)` ranges only (a loop's
    /// maps undone).
    pub restore_views: fn(&[u8], &[(u64, u64)]),
    /// The page mapper (`resource::use_page_mapper`).
    pub page_mapper: fn(u64, u64, u64) -> bool,
}

/// The replay's summary numbers.
#[derive(Debug, Default)]
pub struct Summary {
    pub frames: usize,
    pub mean_ms: f64,
    pub p50_ms: f64,
    pub p90_ms: f64,
    pub p99_ms: f64,
    pub card_idle_ms: f64,
    pub device_lost: bool,
}

/// Runs a trace (`victory replay`): see [`replay`]. Without the vk backend
/// built in, an error.
pub fn run_replay(path: &std::path::Path, opts: Options, hooks: Hooks) -> anyhow::Result<Summary> {
    #[cfg(all(windows, feature = "vk"))]
    {
        replay::run(path, opts, hooks)
    }
    #[cfg(not(all(windows, feature = "vk")))]
    {
        let _ = (path, opts, hooks);
        anyhow::bail!("this build has no vk backend (victory-gpu's `vk` feature): it cannot replay")
    }
}

/// victory-hle's xmem tells each of its events (encoded by it); kept as
/// history before the window and recorded as calls within it.
pub fn xmem_event(payload: &[u8]) {
    #[cfg(all(windows, feature = "vk"))]
    if on() {
        capture::xmem_event(payload);
    }
    #[cfg(not(all(windows, feature = "vk")))]
    let _ = payload;
}

/// Whether the window is being captured (xmem's maps are told only then).
pub fn in_window() -> bool {
    state() == WINDOW
}

/// xmem reserved `[at, at + len)` at an address of its choosing (the
/// replay keeps these ranges free from its start).
pub fn reserved(at: u64, len: u64) {
    #[cfg(all(windows, feature = "vk"))]
    if on() {
        capture::reserved(at, len);
    }
    #[cfg(not(all(windows, feature = "vk")))]
    let _ = (at, len);
}

/// victory-hle's xmem writes its views at the window's start through this
/// (registered once at its init; called on the thread that starts the
/// window).
pub type ViewsWriter = fn(&mut dyn FnMut(&[u8]));
static VIEWS_WRITER: std::sync::OnceLock<ViewsWriter> = std::sync::OnceLock::new();

/// Registers xmem's views writer.
pub fn set_views_writer(f: ViewsWriter) {
    let _ = VIEWS_WRITER.set(f);
}

pub(crate) fn views_writer() -> Option<ViewsWriter> {
    VIEWS_WRITER.get().copied()
}

/// The device was created (its place in the xmem history: the replay makes
/// the device at the same point).
pub(crate) fn device_created(iid: &crate::object::Iid) {
    #[cfg(all(windows, feature = "vk"))]
    if on() {
        capture::device_created(iid);
    }
    #[cfg(not(all(windows, feature = "vk")))]
    let _ = iid;
}
