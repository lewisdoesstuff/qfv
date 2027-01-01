//! The console's audio decoder (`xapu.dll`): Opus packets in, float PCM out.
//!
//! A title connects once for one kind of processing, gets a block of memory
//! for its packets and output, and then queues per-stream commands
//! (activate, process, reset, deactivate) and dequeues one result per
//! command. By default we decode each command when it is queued, so its
//! result is ready at once; the order of results is the order of commands.
//!
//! `VICTORY_APU_ASYNC=1` works like the console's APU, which is hardware
//! beside the CPU: a command becomes a job for one of `VICTORY_APU_WORKERS`
//! threads ("victory apu", default 2; a stream always goes to worker
//! `stream % W`, so its commands run in order), the decode runs outside the
//! connection lock, and the result stays pending until its job is done. The
//! title already polls for pending results, and keeps a packet and its output
//! buffer until it has dequeued the result.
//!
//! `VICTORY_APU_QUICK` (on; `=0`: as before): a command that needs no decode (a
//! packet the decode cache has, 60 % of them in a dense drive, and everything
//! but a packet) is answered as it is queued, if its stream has nothing with a
//! worker: it costs less than the job and the wake it would be. And a stream
//! makes its decoder (70 KB of buffers a channel) at its first packet that is
//! not in the cache, out of one an ended stream left if there is one, and
//! resets it only before it decodes again ([`Stream::ready`]).
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::Layout;
use std::cell::RefCell;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Instant;

use victory_opus::OpusDecoder;
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::System::Threading::{CreateEventW, SetEvent};

use super::audio::chain::{self, Follow};
use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

const E_NOTIMPL: HRESULT = 0x8000_4001_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
const QUEUE_FULL: HRESULT = 0x8AC8_1000_u32 as i32;
/// No result yet, which titles poll for.
pub(crate) const PENDING_RESULTS: HRESULT = 0x8AC8_1001_u32 as i32;
const INVALID_COMMAND: HRESULT = 0x8AC8_1002_u32 as i32;
const INVALID_STREAM: HRESULT = 0x8AC8_1003_u32 as i32;
const ALREADY_ACTIVE: HRESULT = 0x8AC8_1005_u32 as i32;
const BAD_PACKET: HRESULT = 0x8AC8_1008_u32 as i32;

/// Processing kinds; only plain decoding is implemented.
const DECODE_OPUS: u32 = 1;

const ACTIVATE: u32 = 1;
const DEACTIVATE: u32 = 2;
const PROCESS: u32 = 3;
const NOTIFY: u32 = 4;
const RESET: u32 = 5;

/// Command option: signal the connection's event when the result is ready.
const SIGNAL: u32 = 1;
/// Connect options.
const DEINTERLEAVED_OUTPUT: u32 = 4;
const RESULT_EVENT: u32 = 8;

/// The longest Opus packet duration at 48 kHz (120 ms).
const MAX_FRAMES: usize = 5760;

#[repr(C)]
pub struct ConnectInput {
    process: u32,
    streams: u32,
    commands_per_stream: u32,
    memory: u32,
    frames_per_output: u32,
    options: u32,
}

#[repr(C)]
pub struct ConnectOutput {
    memory: *mut c_void,
    result_event: HANDLE,
}

/// What every command starts with, and what its result echoes.
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct CommandId {
    kind: u32,
    stream: u32,
    sequence: u32,
    options: u32,
    context: u64,
}

#[repr(C, packed)]
struct Activate {
    id: CommandId,
    channels: u32,
    init_length: u32,
    init: *const c_void,
    start_pitch: f32,
    processing_length: u32,
    processing: *mut c_void,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Process {
    id: CommandId,
    pitch_ramp: f32,
    target_pitch: f32,
    first_frame: u32,
    frame_count: u32,
    input_length: u32,
    input: *const u8,
    output_length: u32,
    output: *mut u8,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ApuResult {
    id: CommandId,
    state: u32,
    state_data: u64,
    usec: u64,
    error: HRESULT,
    frames: u32,
    output_length: u32,
    output: *mut u8,
    pitch: f32,
    input_length: u32,
    input: *const u8,
}

// SAFETY: the raw pointers are title addresses carried through, never
// dereferenced after the result is made.
unsafe impl Send for ApuResult {}

/// The title's handle. The workers hold the shared part while a job runs.
pub struct Connection {
    shared: Arc<Shared>,
}

struct Shared {
    memory: *mut u8,
    layout: Layout,
    event: HANDLE,
    options: u32,
    per_stream: u32,
    /// Commands run on the workers (`VICTORY_APU_ASYNC=1`).
    asynchronous: bool,
    /// One decoder per stream. Without async it is locked under `state`; with
    /// async only the stream's worker locks it, and never with `state` held.
    decoders: Box<[Mutex<Option<Stream>>]>,
    state: Mutex<State>,
    /// Signalled when a job is done, for `XApuDisconnect`.
    jobs_done: Condvar,
}

// SAFETY: `memory` and `event` are owned by the connection and freed once, in
// `Drop`; everything else that changes is behind a mutex.
unsafe impl Send for Shared {}
// SAFETY: as above.
unsafe impl Sync for Shared {}

impl Drop for Shared {
    fn drop(&mut self) {
        if !self.event.is_null() {
            // SAFETY: our event.
            unsafe { CloseHandle(self.event) };
        }
        // SAFETY: allocated in `XApuConnect` with this layout.
        unsafe { std::alloc::dealloc(self.memory, self.layout) };
    }
}

/// One command's result, in command order.
struct Slot {
    result: ApuResult,
    /// The job has run (always true without async).
    done: bool,
}

struct State {
    /// Results not yet dequeued, per stream.
    queued: Vec<u32>,
    results: VecDeque<Slot>,
    /// The ticket of `results[0]`; a job finds its slot by its ticket.
    front: u64,
    /// Jobs queued to the workers and not yet done, in all and per stream.
    in_flight: usize,
    pending: Vec<u32>,
    commands: u32,
    dequeued: u32,
}

impl State {
    /// Done results at the front, which the title may dequeue now.
    fn ready(&self) -> usize {
        self.results.iter().take_while(|s| s.done).count()
    }
}

fn lock(c: &Shared) -> std::sync::MutexGuard<'_, State> {
    c.state.lock().unwrap_or_else(|e| e.into_inner())
}

fn lock_decoder(c: &Shared, stream: usize) -> std::sync::MutexGuard<'_, Option<Stream>> {
    c.decoders[stream].lock().unwrap_or_else(|e| e.into_inner())
}

/// An active stream: its decoder, and its place in the decode cache
/// (Wave 20B, [`chain`]).
struct Stream {
    channels: usize,
    /// None until a packet needs it, with [`quick`].
    decoder: Option<Box<OpusDecoder>>,
    /// The decoder is to be reset before it decodes.
    stale: bool,
    follow: Follow,
}

/// `VICTORY_APU_QUICK` (the module's notes).
fn quick() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_APU_QUICK").map_or(true, |v| v.trim() != "0"))
}

/// Decoders ended streams left, for mono and stereo ones: this many of each.
const SPARE_MAX: usize = 8;
static SPARE: [Mutex<Vec<Box<OpusDecoder>>>; 2] = [const { Mutex::new(Vec::new()) }; 2];

fn spare(channels: usize) -> std::sync::MutexGuard<'static, Vec<Box<OpusDecoder>>> {
    SPARE[channels - 1]
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

impl Stream {
    /// `channels` is 1 or 2.
    fn new(channels: usize, lazy: bool, on: bool) -> Option<Stream> {
        let mut stream = Stream {
            channels,
            decoder: None,
            stale: false,
            follow: Follow::default(),
        };
        if !lazy {
            stream.decoder = Some(Box::new(OpusDecoder::new(48_000, channels).ok()?));
        }
        stream.follow.restart(opus_seed(channels), on);
        Some(stream)
    }

    /// The stream starts over. (`reset_state` sets every field to what `new`
    /// gives it, opus-pure 0.2.4, so a reset stream's chain starts where an
    /// activated one's does.)
    fn reset(&mut self, lazy: bool, on: bool) {
        self.stale = self.decoder.is_some();
        if !lazy {
            self.ready();
        }
        self.follow.restart(opus_seed(self.channels), on);
    }

    /// Has the decoder there, in the state the stream's packets so far (less the
    /// ones it owes, [`Follow`]) left it in; false if none could be made.
    fn ready(&mut self) -> bool {
        if self.decoder.is_none() {
            self.decoder = spare(self.channels).pop();
            self.stale = self.decoder.is_some();
        }
        match &mut self.decoder {
            Some(decoder) => {
                if self.stale {
                    let _ = decoder.reset_state();
                    self.stale = false;
                }
            }
            none => *none = OpusDecoder::new(48_000, self.channels).ok().map(Box::new),
        }
        self.decoder.is_some()
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if quick()
            && let Some(decoder) = self.decoder.take()
        {
            let mut spare = spare(self.channels);
            if spare.len() < SPARE_MAX {
                spare.push(decoder);
            }
        }
    }
}

/// Decoded Opus packets by chain (`VICTORY_APU_CACHE_MB`, default 256: ~68k
/// mono 20 ms packets).
static OPUS_CACHE: chain::Cache<f32> = chain::Cache::new_ram_scaled("VICTORY_APU_CACHE_MB", 256);

/// Where a stream's chain starts: a fresh decoder of `channels`.
fn opus_seed(channels: usize) -> u128 {
    chain::link(0, b"opus", channels as u64)
}

/// Decode on the workers instead of the title's thread (always on since the
/// Stage 0 cleanup, runs 2072..2089).
fn async_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        tracing::info!(workers = workers().len(), "audio decoder: async decode");
        true
    })
}

pub extern "system" fn XApuConnect(
    input: *const ConnectInput,
    output: *mut ConnectOutput,
    handle: *mut *mut Connection,
) -> HRESULT {
    connect(input, output, handle, async_enabled())
}

fn connect(
    input: *const ConnectInput,
    output: *mut ConnectOutput,
    handle: *mut *mut Connection,
    asynchronous: bool,
) -> HRESULT {
    if input.is_null() || output.is_null() || handle.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    let input = unsafe { &*input };
    if !(1..=500).contains(&input.streams)
        || !(1..=16).contains(&input.commands_per_stream)
        || input.memory == 0
    {
        return E_INVALIDARG;
    }
    if input.process != DECODE_OPUS {
        // shortcut: rate conversion (decode-convert, PCM convert) is not
        // implemented; add a resampler if a title connects for it.
        tracing::warn!(
            process = input.process,
            "audio decoder: processing kind not implemented"
        );
        return E_NOTIMPL;
    }
    if input.frames_per_output != 0 {
        return E_INVALIDARG;
    }
    let Ok(layout) = Layout::from_size_align(input.memory as usize, 16) else {
        return E_INVALIDARG;
    };
    // SAFETY: non-zero size.
    let memory = unsafe { std::alloc::alloc_zeroed(layout) };
    if memory.is_null() {
        return E_OUTOFMEMORY;
    }
    let event = if input.options & RESULT_EVENT != 0 {
        // SAFETY: plain auto-reset event, no name.
        unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) }
    } else {
        std::ptr::null_mut()
    };
    let streams = input.streams as usize;
    tracing::info!(
        streams,
        memory = input.memory,
        options = input.options,
        asynchronous,
        "audio decoder connected"
    );
    let connection = Box::new(Connection {
        shared: Arc::new(Shared {
            memory,
            layout,
            event,
            options: input.options,
            per_stream: input.commands_per_stream,
            asynchronous,
            decoders: (0..streams).map(|_| Mutex::new(None)).collect(),
            state: Mutex::new(State {
                queued: vec![0; streams],
                results: VecDeque::new(),
                front: 0,
                in_flight: 0,
                pending: vec![0; streams],
                commands: 0,
                dequeued: 0,
            }),
            jobs_done: Condvar::new(),
        }),
    });
    // SAFETY: checked non-null.
    unsafe {
        output.write(ConnectOutput {
            memory: memory.cast(),
            result_event: event,
        });
        handle.write(Box::into_raw(connection));
    }
    S_OK
}

pub extern "system" fn XApuDisconnect(handle: *mut Connection) -> HRESULT {
    if handle.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XApuConnect`; disconnected once.
    let connection = unsafe { Box::from_raw(handle) };
    let shared = &connection.shared;
    // Let the queued jobs finish: they write the title's output buffers, and
    // the memory goes with the connection.
    let mut state = lock(shared);
    while state.in_flight > 0 {
        state = shared
            .jobs_done
            .wait(state)
            .unwrap_or_else(|e| e.into_inner());
    }
    drop(state);
    // The memory and the event go when the last worker lets go of `shared`.
    drop(connection);
    S_OK
}

/// A command as queued, read out of the title's struct.
#[derive(Clone, Copy)]
enum Command {
    Activate { channels: u32 },
    Deactivate,
    Reset,
    Notify,
    Process(Process),
}

// SAFETY: `Process` carries title addresses, which stay valid until the
// title dequeues the result (the hardware contract).
unsafe impl Send for Command {}

/// Runs one command on its stream's decoder, filling its result.
fn run(stream: &mut Option<Stream>, options: u32, command: &Command, result: &mut ApuResult) {
    run_with(stream, chain::opt(), options, command, result);
}

/// [`run`] if that takes no decode, with the same result; false, and nothing
/// done, if it does.
fn run_quick(
    stream: &mut Option<Stream>,
    on: bool,
    options: u32,
    command: &Command,
    result: &mut ApuResult,
) -> bool {
    if let Command::Process(command) = command
        && let Some(stream) = stream
    {
        return process_hit(stream, on, options, command, result).is_ok();
    }
    run_with(stream, on, options, command, result);
    true
}

/// [`run`], with the decode cache `on` or not.
fn run_with(
    stream: &mut Option<Stream>,
    on: bool,
    options: u32,
    command: &Command,
    result: &mut ApuResult,
) {
    match *command {
        Command::Activate { channels } => {
            tracing::debug!(
                stream = { result.id.stream },
                channels,
                "Opus stream activated"
            );
            result.error = if stream.is_some() {
                ALREADY_ACTIVE
            } else if !(1..=2).contains(&channels) {
                E_INVALIDARG
            } else {
                *stream = Stream::new(channels as usize, quick(), on);
                if stream.is_some() { S_OK } else { E_INVALIDARG }
            };
        }
        Command::Deactivate => *stream = None,
        Command::Reset => {
            if let Some(s) = stream {
                s.reset(quick(), on);
            }
        }
        Command::Notify => {}
        Command::Process(ref command) => match stream {
            Some(s) => process(s, on, options, command, result),
            None => result.error = INVALID_STREAM,
        },
    }
}

/// `VICTORY_AUDIO_PRIORITY` (default `above_normal`; `highest`/`high`,
/// `0`/`normal`, `below`/`low`): our audio decoding threads (the "victory apu"
/// workers here, the "victory XMA decoder" in `audio.rs`, and the DSP convolver
/// in `dsp.rs`) default to `THREAD_PRIORITY_ABOVE_NORMAL` (+1) now that native
/// AVX2/SSE4.1 C `libopus` decodes 2.5–3.5× faster than pure-Rust `opus-pure`
/// with 2 default APU workers instead of 4. This keeps audio decoding strictly
/// above `normal` (0) while never tying/preempting GTA 6's 5 Render Threads at
/// `THREAD_PRIORITY_HIGHEST` (+2).
/// Applied once, at each thread's start, like `VICTORY_DSTORAGE_PRIORITY`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AudioPriority {
    Highest,
    AboveNormal,
    Normal,
    BelowNormal,
}

fn parse_audio_priority(raw: Option<&str>) -> AudioPriority {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        None | Some("" | "above" | "above_normal") => AudioPriority::AboveNormal,
        Some("1" | "2" | "highest" | "high" | "on") => AudioPriority::Highest,
        Some("0" | "off" | "normal") => AudioPriority::Normal,
        Some("below" | "low" | "below_normal") => AudioPriority::BelowNormal,
        Some(_) => AudioPriority::AboveNormal,
    }
}

pub(crate) fn audio_thread_below_normal() {
    static MODE: OnceLock<AudioPriority> = OnceLock::new();
    let mode = *MODE.get_or_init(|| {
        let raw = std::env::var("VICTORY_AUDIO_PRIORITY").ok();
        let mode = parse_audio_priority(raw.as_deref());
        tracing::info!(
            priority = ?mode,
            "audio decoding threads' priority (VICTORY_AUDIO_PRIORITY)"
        );
        mode
    });
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
            THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_HIGHEST,
        };
        let prio = match mode {
            AudioPriority::Highest => Some(THREAD_PRIORITY_HIGHEST),
            AudioPriority::AboveNormal => Some(THREAD_PRIORITY_ABOVE_NORMAL),
            AudioPriority::Normal => None,
            AudioPriority::BelowNormal => Some(THREAD_PRIORITY_BELOW_NORMAL),
        };
        if let Some(p) = prio {
            // SAFETY: a plain call on our own thread's pseudo-handle.
            unsafe { SetThreadPriority(GetCurrentThread(), p) };
        }
    }
}

/// A command for a worker; its result is the slot with this ticket.
struct Job {
    shared: Arc<Shared>,
    ticket: u64,
    stream: usize,
    command: Command,
    result: ApuResult,
    queued: Option<Instant>,
}

/// The worker pool, started on first use: one FIFO per worker.
fn workers() -> &'static [Sender<Job>] {
    static POOL: OnceLock<Vec<Sender<Job>>> = OnceLock::new();
    POOL.get_or_init(|| {
        let n = std::env::var("VICTORY_APU_WORKERS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|n| (1..=16).contains(n))
            .unwrap_or(2);
        (0..n)
            .map(|i| {
                let (send, receive) = channel::<Job>();
                std::thread::Builder::new()
                    .name(format!("victory apu {i}"))
                    .spawn(move || {
                        audio_thread_below_normal();
                        for job in receive {
                            work(job);
                        }
                    })
                    .expect("audio decoder worker");
                send
            })
            .collect()
    })
}

fn work(mut job: Job) {
    let shared = &*job.shared;
    let began = job.queued.map(|_| Instant::now());
    run(
        &mut lock_decoder(shared, job.stream),
        shared.options,
        &job.command,
        &mut job.result,
    );
    let times = match (job.queued, began) {
        (Some(queued), Some(began)) => {
            let ended = Instant::now();
            Some((ended.duration_since(queued), ended.duration_since(began)))
        }
        _ => None,
    };
    let mut state = lock(shared);
    let index = (job.ticket - state.front) as usize;
    let slot = &mut state.results[index];
    slot.result = job.result;
    slot.done = true;
    state.in_flight -= 1;
    state.pending[job.stream] -= 1;
    if job.result.id.options & SIGNAL != 0 && !shared.event.is_null() {
        // SAFETY: our event; closed only after the last job lets go.
        unsafe { SetEvent(shared.event) };
    }
    shared.jobs_done.notify_all();
    drop(state);
    meter_job(times);
}

const TELEMETRY_SAMPLE_MASK: u32 = 63;
const TELEMETRY_SAMPLE_STRIDE: u64 = (TELEMETRY_SAMPLE_MASK + 1) as u64;

/// The async line (`apu: …`, every ~5 s, info): jobs, the longest a result
/// was pending (queued to done), dequeues that found the front not done yet,
/// time spent running jobs on the workers, and commands answered as they were
/// queued ([`quick`]).
static ASYNC_COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static ASYNC_LAST: Mutex<Option<Instant>> = Mutex::new(None);

fn meter_job(times: Option<(std::time::Duration, std::time::Duration)>) {
    let c = &ASYNC_COUNTS;
    c[0].fetch_add(1, Relaxed);
    let Some((pending, ran)) = times else {
        return;
    };
    c[1].fetch_max(pending.as_micros() as u64, Relaxed);
    c[3].fetch_add((ran.as_micros() as u64) * TELEMETRY_SAMPLE_STRIDE, Relaxed);
    let now = Instant::now();
    let mut last = ASYNC_LAST.lock().unwrap_or_else(|e| e.into_inner());
    let since = *last.get_or_insert(now);
    let secs = now.duration_since(since).as_secs_f64();
    if secs < 5.0 {
        return;
    }
    *last = Some(now);
    drop(last);
    let v: Vec<u64> = c.iter().map(|x| x.swap(0, Relaxed)).collect();
    tracing::info!(
        "apu: {:.0} jobs/s, max pending age {:.2} ms, {:.1} dequeue_pending/s, {:.1} decode ms/s, {:.0} answered at once/s",
        v[0] as f64 / secs,
        v[1] as f64 / 1000.0,
        v[2] as f64 / secs,
        v[3] as f64 / 1000.0 / secs,
        v[4] as f64 / secs
    );
}

pub extern "system" fn XApuEnqueueCommand(
    handle: *mut Connection,
    command: *const CommandId,
    total: *mut u32,
) -> HRESULT {
    if handle.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a connection from `XApuConnect`; every command starts with an id.
    let (connection, id) = unsafe { (&*handle, command.read_unaligned()) };
    let shared = &connection.shared;
    let stream = id.stream as usize;
    let mut state = lock(shared);
    if stream >= shared.decoders.len() {
        return INVALID_STREAM;
    }
    if state.queued[stream] >= shared.per_stream {
        return QUEUE_FULL;
    }
    let parsed = match id.kind {
        // SAFETY: an activate command is this struct.
        ACTIVATE => Command::Activate {
            channels: unsafe { command.cast::<Activate>().read_unaligned() }.channels,
        },
        DEACTIVATE => Command::Deactivate,
        RESET => Command::Reset,
        NOTIFY => Command::Notify,
        // SAFETY: a process command is this struct.
        PROCESS => Command::Process(unsafe { command.cast::<Process>().read_unaligned() }),
        _ => return INVALID_COMMAND,
    };
    let mut result = ApuResult {
        id,
        state: 0,
        state_data: 0,
        usec: 0,
        error: S_OK,
        frames: 0,
        output_length: 0,
        output: std::ptr::null_mut(),
        pitch: 1.0,
        input_length: 0,
        input: std::ptr::null(),
    };
    state.queued[stream] += 1;
    state.commands = state.commands.wrapping_add(1);
    if !total.is_null() {
        // SAFETY: optional out parameter.
        unsafe { total.write(state.commands) };
    }
    if shared.asynchronous
        && quick()
        && state.pending[stream] == 0
        && let Ok(mut decoder) = shared.decoders[stream].try_lock()
        && run_quick(
            &mut decoder,
            chain::opt(),
            shared.options,
            &parsed,
            &mut result,
        )
    {
        ASYNC_COUNTS[4].fetch_add(1, Relaxed);
        state.results.push_back(Slot { result, done: true });
        if id.options & SIGNAL != 0 && !shared.event.is_null() {
            // SAFETY: our event.
            unsafe { SetEvent(shared.event) };
        }
        return S_OK;
    }
    if shared.asynchronous {
        let ticket = state.front + state.results.len() as u64;
        state.results.push_back(Slot {
            result,
            done: false,
        });
        state.in_flight += 1;
        state.pending[stream] += 1;
        drop(state);
        let pool = workers();
        thread_local! {
            static QUEUE_TICK: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
        }
        let sample = QUEUE_TICK.with(|t| {
            let v = t.get();
            t.set(v.wrapping_add(1));
            v & TELEMETRY_SAMPLE_MASK == 0
        });
        let job = Job {
            shared: Arc::clone(shared),
            ticket,
            stream,
            command: parsed,
            result,
            queued: sample.then(Instant::now),
        };
        if let Err(e) = pool[stream % pool.len()].send(job) {
            // The workers never exit, so this does not happen; run it here.
            work(e.0);
        }
        return S_OK;
    }
    run(
        &mut lock_decoder(shared, stream),
        shared.options,
        &parsed,
        &mut result,
    );
    state.results.push_back(Slot { result, done: true });
    if id.options & SIGNAL != 0 && !shared.event.is_null() {
        // SAFETY: our event.
        unsafe { SetEvent(shared.event) };
    }
    S_OK
}

/// Since the last line (`audio decoder per second`, every ~5 s, info): what
/// the title had decoded, to size the decode work on its audio thread
/// (reaudit cpu-capacity-2026-12-01 b4: 17.7 ms/f of opus in run 961).
/// Packets; of them SILK, hybrid, CELT (by the TOC); stereo; frames decoded
/// (48 kHz, per channel); frames kept for the title; packets that kept
/// fewer frames than they decoded; packets with a pitch asked other than 1;
/// bytes in; microseconds decoding; packets decoded though one with the same
/// bytes was lately ([`note_bytes`]).
static COUNTS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
static LAST_LINE: Mutex<Option<std::time::Instant>> = Mutex::new(None);

/// `cycles`: this thread's CPU cycles in the decode (Wave 20B), beside
/// `us` of wall clock, which counts the time a below-normal worker was
/// preempted.
#[allow(clippy::too_many_arguments)]
fn count(
    packet: &[u8],
    channels: usize,
    decoded: usize,
    kept: usize,
    pitch: bool,
    us: Option<u64>,
    cycles: u64,
) {
    use std::sync::atomic::Ordering::Relaxed;
    let c = &COUNTS;
    c[0].fetch_add(1, Relaxed);
    let kind = match packet.first().map_or(0, |t| t >> 3) {
        0..=11 => 1,
        12..=15 => 2,
        _ => 3,
    };
    c[kind].fetch_add(1, Relaxed);
    if channels == 2 {
        c[4].fetch_add(1, Relaxed);
    }
    c[5].fetch_add(decoded as u64, Relaxed);
    c[6].fetch_add(kept as u64, Relaxed);
    if kept < decoded {
        c[7].fetch_add(1, Relaxed);
    }
    if pitch {
        c[8].fetch_add(1, Relaxed);
    }
    c[10].fetch_add(cycles, Relaxed);
    let Some(us) = us else {
        return;
    };
    c[9].fetch_add(us * TELEMETRY_SAMPLE_STRIDE, Relaxed);
    let now = std::time::Instant::now();
    let mut last = LAST_LINE.lock().unwrap_or_else(|e| e.into_inner());
    let since = *last.get_or_insert(now);
    let secs = now.duration_since(since).as_secs_f64();
    if secs < 5.0 {
        return;
    }
    *last = Some(now);
    drop(last);
    let v: Vec<f64> = c.iter().map(|x| x.swap(0, Relaxed) as f64 / secs).collect();
    tracing::info!(
        "audio decoder per second: {:.0} packets ({:.0} SILK, {:.0} hybrid, {:.0} CELT; {:.0} stereo),          {:.2} s of audio decoded per channel layout and {:.2} s kept, {:.0} packets kept less than they decoded,          {:.0} asked a pitch other than 1, {:.0} ms decoding",
        v[0],
        v[1],
        v[2],
        v[3],
        v[4],
        v[5] / 48_000.0,
        v[6] / 48_000.0,
        v[7],
        v[8],
        v[9] / 1000.0
    );
    let s = OPUS_CACHE.take_stats();
    let all = (s.hits + s.misses).max(1) as f64;
    tracing::info!(
        "audio decoder cache (VICTORY_W20B_BGCPU_OPT={}): {:.0} Mcycles/s decoding, {:.1}% of packets from the cache, {:.0} decoded again to catch up/s, {:.0} chains kept/s, {:.1} MB kept, {:.0} decoded/s with the bytes of one lately under another chain",
        u8::from(chain::opt()),
        v[10] / 1e6,
        100.0 * s.hits as f64 / all,
        s.replayed as f64 / secs,
        s.admitted as f64 / secs,
        s.kept_mb,
        v[11]
    );
}

/// Decodes one packet into the command's output buffer, keeping the frames
/// from `first_frame` on, at most `frame_count` of them.
fn process(stream: &mut Stream, on: bool, options: u32, command: &Process, result: &mut ApuResult) {
    thread_local! {
        /// One packet's PCM, kept between calls (46 KB stereo) instead of a
        /// zeroed allocation per packet.
        static PCM: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    }
    PCM.with_borrow_mut(|pcm| {
        if pcm.len() < MAX_FRAMES * 2 {
            pcm.resize(MAX_FRAMES * 2, 0.0);
        }
        process_with(stream, on, options, command, result, pcm);
    });
}

/// A process command's packet, its result begun; `None` (and the result says
/// so) if it is not one.
fn packet_of<'a>(command: &Process, result: &mut ApuResult) -> Option<&'a [u8]> {
    let (input, input_length) = (command.input, command.input_length);
    result.input = input;
    result.input_length = input_length;
    result.output = command.output;
    if input.is_null() || result.output.is_null() || input_length == 0 {
        result.error = E_INVALIDARG;
        return None;
    }
    // SAFETY: the title's packet in its connection memory, which it leaves
    // alone until it has dequeued the result.
    Some(unsafe { std::slice::from_raw_parts(input, input_length as usize) })
}

/// [`process`], if the packet is in the cache; else its key there, if it has
/// one, and nothing done.
#[inline]
fn sample_decode_clock() -> Option<Instant> {
    thread_local! {
        static DECODE_TICK: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }
    let hit = DECODE_TICK.with(|t| {
        let v = t.get();
        t.set(v.wrapping_add(1));
        v & TELEMETRY_SAMPLE_MASK == 0
    });
    hit.then(Instant::now)
}

fn process_hit(
    stream: &mut Stream,
    on: bool,
    options: u32,
    command: &Process,
    result: &mut ApuResult,
) -> Result<(), Option<u128>> {
    let mut started = *result;
    let Some(packet) = packet_of(command, &mut started) else {
        *result = started;
        return Ok(());
    };
    let channels = stream.channels;
    let next = super::audio::next_key(&stream.follow, packet, 0, on);
    let Some((key, hit)) = next
        .and_then(|k| OPUS_CACHE.get(k).map(|hit| (k, hit)))
        .filter(|(_, hit)| hit.len() <= MAX_FRAMES * channels)
    else {
        return Err(next);
    };
    let began = sample_decode_clock();
    *result = started;
    stream.follow.owe(packet, 0, key);
    let meter = chain::Meter::start();
    hand_out(
        &hit, packet, channels, options, command, result, began, meter,
    );
    Ok(())
}

fn process_with(
    stream: &mut Stream,
    on: bool,
    options: u32,
    command: &Process,
    result: &mut ApuResult,
    pcm: &mut [f32],
) {
    // Wave 20B: the packet's samples from the cache when its chain was
    // decoded before; else the decoder catches up on what the cache handed
    // out, then decodes it.
    let Err(key) = process_hit(stream, on, options, command, result) else {
        return;
    };
    let Some(packet) = packet_of(command, result) else {
        return;
    };
    let channels = stream.channels;
    let pcm = &mut pcm[..MAX_FRAMES * channels];
    let began = sample_decode_clock();
    let meter = chain::Meter::start();
    if !stream.ready() {
        result.error = E_OUTOFMEMORY;
        return;
    }
    let Stream {
        decoder, follow, ..
    } = stream;
    let Some(decoder) = decoder else { return };
    follow.catch_up(&OPUS_CACHE, |owed, _| {
        let _ = decoder.decode(owed, MAX_FRAMES, pcm);
    });
    match decoder.decode(packet, MAX_FRAMES, pcm) {
        Ok(n) => {
            follow.decoded(key, true);
            let pcm = &pcm[..n * channels];
            if let Some(k) = key {
                note_bytes(packet);
                OPUS_CACHE.offer(k, pcm);
            }
            hand_out(
                pcm, packet, channels, options, command, result, began, meter,
            );
        }
        Err(_) => {
            follow.decoded(None, false);
            result.error = BAD_PACKET;
        }
    }
}

/// Counts (in [`COUNTS`]) whether `packet`, whose chain the cache had not, has
/// the bytes of another such packet lately: a sound played before, from another
/// start or after other packets. Those a larger cache does not find, and a key
/// that knew less of the past would.
fn note_bytes(packet: &[u8]) {
    static LATELY: [AtomicU64; 1 << 16] = [const { AtomicU64::new(0) }; 1 << 16];
    let hash = twox_hash::XxHash3_128::oneshot(packet) as u64;
    let slot = &LATELY[(hash >> 48) as usize];
    if slot.swap(hash, Relaxed) == hash {
        COUNTS[11].fetch_add(1, Relaxed);
    }
}

/// `pcm`, all of a packet's samples, as the command asks for them.
#[allow(clippy::too_many_arguments)]
fn hand_out(
    pcm: &[f32],
    packet: &[u8],
    channels: usize,
    options: u32,
    command: &Process,
    result: &mut ApuResult,
    began: Option<Instant>,
    meter: chain::Meter,
) {
    let (output, output_length) = (command.output, command.output_length);
    let decoded = pcm.len() / channels;
    let first = (command.first_frame as usize).min(decoded);
    let frames = (decoded - first)
        .min(command.frame_count as usize)
        .min(output_length as usize / (4 * channels));
    let kept = &pcm[first * channels..(first + frames) * channels];
    let (pitch_ramp, target_pitch) = (command.pitch_ramp, command.target_pitch);
    count(
        packet,
        channels,
        decoded,
        frames,
        target_pitch != 1.0 || pitch_ramp != 0.0,
        began.map(|t| t.elapsed().as_micros() as u64),
        meter.cycles(),
    );
    // SAFETY: the title's output buffer holds `output_length` bytes.
    let out = unsafe { std::slice::from_raw_parts_mut(output.cast::<f32>(), frames * channels) };
    if options & DEINTERLEAVED_OUTPUT != 0 && channels == 2 {
        for (i, frame) in kept.as_chunks::<2>().0.iter().enumerate() {
            (out[i], out[frames + i]) = (frame[0], frame[1]);
        }
    } else {
        out.copy_from_slice(kept);
    }
    result.frames = frames as u32;
    result.output_length = (frames * channels * 4) as u32;
}

pub extern "system" fn XApuDequeueResult(handle: *mut Connection, out: *mut ApuResult) -> HRESULT {
    if handle.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a connection from `XApuConnect`.
    let mut state = lock(unsafe { &(*handle).shared });
    match state.results.front() {
        None => return PENDING_RESULTS,
        Some(slot) if !slot.done => {
            ASYNC_COUNTS[2].fetch_add(1, Relaxed);
            return PENDING_RESULTS;
        }
        Some(_) => {}
    }
    let Some(Slot { result, .. }) = state.results.pop_front() else {
        return PENDING_RESULTS;
    };
    state.front += 1;
    let stream = result.id.stream as usize;
    state.queued[stream] -= 1;
    state.dequeued = state.dequeued.wrapping_add(1);
    // SAFETY: the title passes room for one result.
    unsafe { out.write_unaligned(result) };
    S_OK
}

pub extern "system" fn XApuGetResultCount(handle: *mut Connection, total: *mut u32) -> u32 {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: a connection from `XApuConnect`.
    let state = lock(unsafe { &(*handle).shared });
    if !total.is_null() {
        // SAFETY: optional out parameter.
        unsafe { total.write(state.dequeued) };
    }
    state.ready() as u32
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "apu",
        dlls: &["xapu.dll"],
        exports: vec![
            hle_export!(XApuConnect),
            hle_export!(XApuDisconnect),
            hle_export!(XApuEnqueueCommand),
            hle_export!(XApuDequeueResult),
            hle_export!(XApuGetResultCount),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use opus_pure::{Application, OpusEncoder};

    fn id(kind: u32, stream: u32) -> CommandId {
        CommandId {
            kind,
            stream,
            sequence: 7,
            options: 0,
            context: 0x1234,
        }
    }

    /// Waits (up to 5 s) until `n` results are ready, as the title polls.
    fn wait_ready(handle: *mut Connection, n: u32) {
        let began = Instant::now();
        while XApuGetResultCount(handle, std::ptr::null_mut()) < n {
            assert!(began.elapsed().as_secs() < 5, "results not ready");
            std::thread::yield_now();
        }
    }

    fn dequeue(handle: *mut Connection) -> ApuResult {
        let mut result = std::mem::MaybeUninit::<ApuResult>::zeroed();
        assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
        // SAFETY: written above.
        unsafe { result.assume_init() }
    }

    fn connect_for_test(asynchronous: bool, streams: u32, per_stream: u32) -> *mut Connection {
        let input = ConnectInput {
            process: DECODE_OPUS,
            streams,
            commands_per_stream: per_stream,
            memory: 0x1000,
            frames_per_output: 0,
            options: RESULT_EVENT,
        };
        let mut output = ConnectOutput {
            memory: std::ptr::null_mut(),
            result_event: std::ptr::null_mut(),
        };
        let mut handle = std::ptr::null_mut();
        assert_eq!(
            connect(&input, &mut output, &mut handle, asynchronous),
            S_OK
        );
        handle
    }

    fn activate(handle: *mut Connection, stream: u32, sequence: u32) {
        let mut command = Activate {
            id: id(ACTIVATE, stream),
            channels: 2,
            init_length: 0,
            init: std::ptr::null(),
            start_pitch: 1.0,
            processing_length: 0,
            processing: std::ptr::null_mut(),
        };
        command.id.sequence = sequence;
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const command).cast(), std::ptr::null_mut()),
            S_OK
        );
    }

    /// `count` consecutive 20 ms stereo packets of a tone at `hz`.
    fn packets(hz: f32, count: usize) -> Vec<Vec<u8>> {
        let mut encoder = OpusEncoder::new(48_000, 2, Application::Audio).unwrap();
        (0..count)
            .map(|p| {
                let tone: Vec<f32> = (0..960 * 2)
                    .map(|i| {
                        let t = (p * 960 + i / 2) as f32 / 48_000.0;
                        (t * hz * std::f32::consts::TAU).sin() * 0.5
                    })
                    .collect();
                let mut packet = [0u8; 1500];
                let n = encoder.encode(&tone, 960, &mut packet).unwrap();
                packet[..n].to_vec()
            })
            .collect()
    }

    fn process_command(stream: u32, sequence: u32, packet: &[u8], out: &mut [f32]) -> Process {
        let mut command = Process {
            id: id(PROCESS, stream),
            pitch_ramp: 0.0,
            target_pitch: 1.0,
            first_frame: 0,
            frame_count: 960,
            input_length: packet.len() as u32,
            input: packet.as_ptr(),
            output_length: (out.len() * 4) as u32,
            output: out.as_mut_ptr().cast(),
        };
        command.id.sequence = sequence;
        command
    }

    /// Holds a stream's decoder on another thread until `release` is sent,
    /// so that stream's jobs stay pending.
    fn hold_decoder(
        handle: *mut Connection,
        stream: usize,
    ) -> (Sender<()>, std::thread::JoinHandle<()>) {
        // SAFETY: a live connection.
        let shared = unsafe { Arc::clone(&(*handle).shared) };
        let (locked, held) = channel();
        let (release, released) = channel::<()>();
        let thread = std::thread::spawn(move || {
            let guard = lock_decoder(&shared, stream);
            locked.send(()).unwrap();
            let _ = released.recv();
            drop(guard);
        });
        held.recv().unwrap();
        (release, thread)
    }

    /// Wave 20B: a stream through the decode cache decodes bit for bit as
    /// without it, over repeated sounds, sounds that share a start and then
    /// diverge, resets between them, and the switch flipping mid-stream.
    #[test]
    fn decode_cache_is_bit_exact() {
        let a = packets(440.0, 12);
        let mut b = a[..5].to_vec();
        b.extend(packets(660.0, 7));
        let c = packets(300.0, 9);
        let plays: [&[Vec<u8>]; 10] = [&a, &b, &a, &c, &b, &a, &c, &a, &b, &a];
        let decode_all = |on: &dyn Fn(usize) -> bool| {
            // SAFETY: a plain struct; zero is a valid value of each field.
            let mut result: ApuResult = unsafe { std::mem::zeroed() };
            let mut stream = None;
            run_with(
                &mut stream,
                on(0),
                0,
                &Command::Activate { channels: 2 },
                &mut result,
            );
            let (mut step, mut out) = (0, Vec::new());
            for (i, play) in plays.iter().enumerate() {
                if i > 0 {
                    run_with(&mut stream, on(step), 0, &Command::Reset, &mut result);
                }
                for packet in play.iter() {
                    let mut pcm = vec![0f32; 1920];
                    let command = process_command(0, 0, packet, &mut pcm);
                    run_with(
                        &mut stream,
                        on(step),
                        0,
                        &Command::Process(command),
                        &mut result,
                    );
                    let error = result.error;
                    assert_eq!(error, S_OK);
                    step += 1;
                    out.push(pcm);
                }
            }
            out
        };
        let plain = decode_all(&|_| false);
        assert!(plain.iter().flatten().any(|&s| s != 0.0));
        assert!(plain == decode_all(&|_| true), "cache on differs");
        assert!(plain == decode_all(&|s| (s / 7) % 2 == 0), "flips differ");
        assert!(plain == decode_all(&|s| s % 3 != 0), "flips differ");
        // `a`'s third packet is kept (seen in several plays).
        let mut key = opus_seed(2);
        for p in &a[..3] {
            key = chain::link(key, p, 0);
        }
        assert!(OPUS_CACHE.get(key).is_some(), "a repeated chain is kept");
    }

    /// Sounds started, cut off and started again on a few streams, through the
    /// console's calls: the samples are those of a new decoder for each sound,
    /// though packets come from the cache as they are queued and decoders go
    /// from ended streams to new ones.
    #[test]
    fn quick_answers_are_a_new_decoders_samples() {
        let sounds: Vec<Vec<Vec<u8>>> = (0..4)
            .map(|s| packets(500.0 + 90.0 * s as f32, 8))
            .collect();
        let alone: Vec<Vec<f32>> = sounds
            .iter()
            .map(|sound| {
                let mut decoder = OpusDecoder::new(48_000, 2).unwrap();
                let mut out = vec![0f32; 1920 * sound.len()];
                for (packet, out) in sound.iter().zip(out.chunks_mut(1920)) {
                    assert_eq!(decoder.decode(packet, 960, out).unwrap(), 960);
                }
                out
            })
            .collect();
        let handle = connect_for_test(true, 3, 16);
        let queue = |command: *const CommandId| {
            assert_eq!(
                XApuEnqueueCommand(handle, command, std::ptr::null_mut()),
                S_OK
            );
        };
        for round in 0..24usize {
            let (stream, s) = (round % 3, round * 7 % 4);
            // Played whole, or cut off.
            let n = [8, 3, 8, 5][round % 4];
            if round < 3 {
                activate(handle, stream as u32, 0);
            } else if round % 5 == 0 {
                queue(&id(DEACTIVATE, stream as u32));
                activate(handle, stream as u32, 0);
            } else {
                queue(&id(RESET, stream as u32));
            }
            let mut out = vec![0f32; 1920 * n];
            for (packet, out) in sounds[s].iter().zip(out.chunks_mut(1920)) {
                let command = process_command(stream as u32, 0, packet, out);
                queue((&raw const command).cast());
            }
            let mut left = n + 1 + usize::from(round >= 3 && round % 5 == 0);
            while left > 0 {
                wait_ready(handle, 1);
                let error = dequeue(handle).error;
                assert_eq!(error, S_OK);
                left -= 1;
            }
            assert!(out == alone[s][..1920 * n], "round {round}");
        }
        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    /// A packet costs no memory, found in the cache or decoded (what the cache
    /// keeps of it aside).
    #[test]
    fn packets_take_no_memory() {
        use crate::modules::xmem::heap_count::counted;
        // SAFETY: a plain struct; zero is a valid value of each field.
        let mut result: ApuResult = unsafe { std::mem::zeroed() };
        let sounds: Vec<_> = (0..6)
            .map(|s| packets(233.0 + 7.0 * s as f32, 20))
            .collect();
        let mut stream = None;
        run_with(
            &mut stream,
            true,
            0,
            &Command::Activate { channels: 2 },
            &mut result,
        );
        let mut pcm = vec![0f32; 1920];
        let mut play = |sound: &[Vec<u8>]| {
            run_with(&mut stream, true, 0, &Command::Reset, &mut result);
            let t = Instant::now();
            let n = counted(|| {
                for packet in sound {
                    let command = Command::Process(process_command(0, 0, packet, &mut pcm));
                    run_with(&mut stream, true, 0, &command, &mut result);
                }
            });
            (n, t.elapsed().as_secs_f64() * 1e6 / sound.len() as f64)
        };
        play(&sounds[0]);
        // First seen (nothing is kept), then kept, then found.
        let (mut first, mut hit) = (([0; 2], 0.0), ([0; 2], f64::MAX));
        for sound in &sounds[1..] {
            first = play(sound);
            play(sound);
            play(sound);
            (0..20).for_each(|_| {
                let h = play(sound);
                hit = (h.0, h.1.min(hit.1));
            });
        }
        for (name, ([n, bytes], us)) in [("decoded", first), ("found", hit)] {
            eprintln!(
                "bench opus {name}: {:.2} blocks, {:.0} bytes, {us:.2} us a packet",
                n as f64 / 20.0,
                bytes as f64 / 20.0
            );
        }
        assert!(first.0[0] <= 2 && hit.0[0] == 0, "{first:?} {hit:?}");
    }

    /// What a stream's start and a cached packet cost (`--ignored
    /// --nocapture`, with `VICTORY_APU_QUICK=0` for the old way).
    #[test]
    #[ignore = "a measurement"]
    fn speed() {
        const STREAMS: u32 = 64;
        let sound = packets(410.0, 12);
        let handle = connect_for_test(true, STREAMS, 16);
        let mut out = vec![0f32; 1920 * STREAMS as usize];
        let drain = |n: u32| {
            for _ in 0..n {
                let mut result = std::mem::MaybeUninit::<ApuResult>::zeroed();
                while XApuDequeueResult(handle, result.as_mut_ptr()) == PENDING_RESULTS {
                    std::hint::spin_loop();
                }
            }
        };
        let (mut start, mut queue, mut all) = (f64::MAX, f64::MAX, f64::MAX);
        for _ in 0..40 {
            let at = Instant::now();
            for s in 0..STREAMS {
                activate(handle, s, 0);
            }
            drain(STREAMS);
            start = start.min(at.elapsed().as_secs_f64());
            for packet in &sound {
                let at = Instant::now();
                for (s, out) in out.chunks_mut(1920).enumerate() {
                    let command = process_command(s as u32, 0, packet, out);
                    XApuEnqueueCommand(handle, (&raw const command).cast(), std::ptr::null_mut());
                }
                let queued = at.elapsed().as_secs_f64();
                drain(STREAMS);
                queue = queue.min(queued);
                all = all.min(at.elapsed().as_secs_f64());
            }
            for s in 0..STREAMS {
                XApuEnqueueCommand(handle, &id(DEACTIVATE, s), std::ptr::null_mut());
            }
            drain(STREAMS);
        }
        let us = |t: f64| t * 1e6 / f64::from(STREAMS);
        println!(
            "quick {}: start {:.2} us, cached packet queued in {:.2} us, done in {:.2} us",
            quick(),
            us(start),
            us(queue),
            us(all)
        );
        let mut parts = [f64::MAX; 2];
        for _ in 0..200 {
            let at = Instant::now();
            let mut decoder = Box::new(OpusDecoder::new(48_000, 1).unwrap());
            parts[0] = parts[0].min(at.elapsed().as_secs_f64() * 1e6);
            let at = Instant::now();
            let _ = decoder.reset_state();
            parts[1] = parts[1].min(at.elapsed().as_secs_f64() * 1e6);
        }
        println!(
            "a mono decoder made {:.2} us, reset {:.2} us",
            parts[0], parts[1]
        );
        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    #[test]
    fn decodes_opus_as_the_title_drives_it() {
        drive(false);
    }

    #[test]
    fn decodes_opus_as_the_title_drives_it_async() {
        drive(true);
    }

    /// Commands on many streams, interleaved, decode the same with async as
    /// without, and their results come back in command order.
    #[test]
    fn async_keeps_per_stream_order() {
        const STREAMS: usize = 6;
        const PACKETS: usize = 5;
        let inputs: Vec<Vec<Vec<u8>>> = (0..STREAMS)
            .map(|s| packets(220.0 + 110.0 * s as f32, PACKETS))
            .collect();
        let decode = |asynchronous: bool| {
            let handle = connect_for_test(asynchronous, STREAMS as u32, 16);
            let mut outputs = vec![vec![0f32; 1920]; STREAMS * PACKETS];
            let mut sequence = 0;
            for s in 0..STREAMS {
                activate(handle, s as u32, sequence);
                sequence += 1;
            }
            for p in 0..PACKETS {
                for (s, input) in inputs.iter().enumerate() {
                    let out = &mut outputs[s * PACKETS + p];
                    let command = process_command(s as u32, sequence, &input[p], out);
                    sequence += 1;
                    assert_eq!(
                        XApuEnqueueCommand(
                            handle,
                            (&raw const command).cast(),
                            std::ptr::null_mut()
                        ),
                        S_OK
                    );
                }
            }
            wait_ready(handle, sequence);
            for expected in 0..sequence {
                let result = dequeue(handle);
                let (got, error) = (result.id.sequence, result.error);
                assert_eq!((got, error), (expected, S_OK));
            }
            assert_eq!(XApuDisconnect(handle), S_OK);
            outputs
        };
        let (plain, overlapped) = (decode(false), decode(true));
        assert!(plain.iter().flatten().any(|&s| s != 0.0));
        assert_eq!(
            plain, overlapped,
            "async decode differs from in-order decode"
        );
    }

    /// A result is pending until its job is done, and the event is set only
    /// then.
    #[test]
    fn async_result_pending_until_done_then_event() {
        use windows_sys::Win32::Foundation::{WAIT_OBJECT_0, WAIT_TIMEOUT};
        use windows_sys::Win32::System::Threading::WaitForSingleObject;
        let handle = connect_for_test(true, 4, 4);
        // SAFETY: a live connection.
        let event = unsafe { (&*handle).shared.event };
        assert!(!event.is_null());
        activate(handle, 1, 0);
        wait_ready(handle, 1);
        dequeue(handle);

        let input = packets(440.0, 1);
        let mut out = vec![0f32; 1920];
        let mut command = process_command(1, 1, &input[0], &mut out);
        command.id.options = SIGNAL;
        let (release, holder) = hold_decoder(handle, 1);
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const command).cast(), std::ptr::null_mut()),
            S_OK
        );
        std::thread::sleep(std::time::Duration::from_millis(20));
        let mut result = std::mem::MaybeUninit::<ApuResult>::zeroed();
        assert_eq!(
            XApuDequeueResult(handle, result.as_mut_ptr()),
            PENDING_RESULTS
        );
        assert_eq!(XApuGetResultCount(handle, std::ptr::null_mut()), 0);
        // SAFETY: our event.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_TIMEOUT);

        release.send(()).unwrap();
        holder.join().unwrap();
        // SAFETY: our event.
        assert_eq!(unsafe { WaitForSingleObject(event, 5000) }, WAIT_OBJECT_0);
        assert_eq!(XApuGetResultCount(handle, std::ptr::null_mut()), 1);
        let decoded = dequeue(handle);
        let (error, frames) = (decoded.error, decoded.frames);
        assert_eq!((error, frames), (S_OK, 960));
        assert!(out.iter().any(|&s| s != 0.0));
        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    /// `XApuDisconnect` waits for the jobs still queued, which write the
    /// title's buffers.
    #[test]
    fn async_disconnect_drains() {
        let handle = connect_for_test(true, 4, 4);
        activate(handle, 2, 0);
        wait_ready(handle, 1);
        dequeue(handle);
        let input = packets(330.0, 1);
        let mut out = vec![0f32; 1920];
        let command = process_command(2, 1, &input[0], &mut out);
        let (release, holder) = hold_decoder(handle, 2);
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const command).cast(), std::ptr::null_mut()),
            S_OK
        );
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(100));
            release.send(()).unwrap();
        });
        assert_eq!(XApuDisconnect(handle), S_OK);
        // The job ran before the disconnect returned.
        assert!(out.iter().any(|&s| s != 0.0), "disconnect did not drain");
        releaser.join().unwrap();
        holder.join().unwrap();
    }

    fn drive(asynchronous: bool) {
        assert_eq!(size_of::<ApuResult>(), 0x50);
        // 256 mono/stereo streams, two commands each, as the title connects.
        let input = ConnectInput {
            process: DECODE_OPUS,
            streams: 256,
            commands_per_stream: 2,
            memory: 0x10_4000,
            frames_per_output: 0,
            options: 1,
        };
        let mut output = ConnectOutput {
            memory: std::ptr::null_mut(),
            result_event: std::ptr::null_mut(),
        };
        let mut handle = std::ptr::null_mut();
        assert_eq!(
            connect(&input, &mut output, &mut handle, asynchronous),
            S_OK
        );
        let base = output.memory.cast::<u8>();

        let activate = Activate {
            id: id(ACTIVATE, 3),
            channels: 2,
            init_length: 0,
            init: std::ptr::null(),
            start_pitch: 1.0,
            processing_length: 0,
            processing: std::ptr::null_mut(),
        };
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const activate).cast(), std::ptr::null_mut()),
            S_OK
        );

        // A 20 ms stereo packet of a 440 Hz tone.
        let tone: Vec<f32> = (0..960 * 2)
            .map(|i| ((i / 2) as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.5)
            .collect();
        let mut encoder = OpusEncoder::new(48_000, 2, Application::Audio).unwrap();
        let mut packet = [0u8; 1500];
        let n = encoder.encode(&tone, 960, &mut packet).unwrap();
        // SAFETY: inside the connection memory.
        unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, n) };
        let process = Process {
            id: id(PROCESS, 3),
            pitch_ramp: 0.0,
            target_pitch: 1.0,
            first_frame: 0,
            frame_count: 960,
            input_length: n as u32,
            input: base,
            output_length: 0xf00 * 2,
            output: base.wrapping_add(0x14000),
        };
        let mut total = 0;
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const process).cast(), &mut total),
            S_OK
        );
        assert_eq!(total, 2);
        // Two results queued for stream 3: its queue is full.
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const process).cast(), &mut total),
            QUEUE_FULL
        );
        wait_ready(handle, 2);
        assert_eq!(XApuGetResultCount(handle, std::ptr::null_mut()), 2);

        let mut result = std::mem::MaybeUninit::<ApuResult>::zeroed();
        assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
        // SAFETY: written above.
        let first = unsafe { result.assume_init() };
        let (kind, error, context) = (first.id.kind, first.error, first.id.context);
        assert_eq!((kind, error, context), (ACTIVATE, S_OK, 0x1234));
        assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
        // SAFETY: written above.
        let decoded = unsafe { result.assume_init() };
        let (kind, error, frames, length) = (
            decoded.id.kind,
            decoded.error,
            decoded.frames,
            decoded.output_length,
        );
        assert_eq!((kind, error, frames, length), (PROCESS, S_OK, 960, 960 * 8));
        // SAFETY: the decoder wrote 960 stereo frames there.
        let pcm =
            unsafe { std::slice::from_raw_parts(base.wrapping_add(0x14000).cast::<f32>(), 1920) };
        let energy: f32 = pcm.iter().map(|s| s * s).sum::<f32>() / 1920.0;
        assert!(energy > 0.01, "decoded a tone, energy {energy}");
        assert_eq!(
            XApuDequeueResult(handle, result.as_mut_ptr()),
            PENDING_RESULTS
        );
        let mut dequeued = 0;
        assert_eq!(XApuGetResultCount(handle, &mut dequeued), 0);
        assert_eq!(dequeued, 2);

        // A process on a stream that was never activated fails in its result.
        let mut stray = process;
        stray.id.stream = 4;
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const stray).cast(), &mut total),
            S_OK
        );
        wait_ready(handle, 1);
        assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
        // SAFETY: written above.
        let error = unsafe { result.assume_init() }.error;
        assert_eq!(error, INVALID_STREAM);
        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    fn snr_db(reference: &[f32], candidate: &[f32]) -> f64 {
        assert_eq!(reference.len(), candidate.len());
        let mut sig = 0.0f64;
        let mut err = 0.0f64;
        for (&r, &c) in reference.iter().zip(candidate.iter()) {
            let rf = r as f64;
            let diff = rf - c as f64;
            sig += rf * rf;
            err += diff * diff;
        }
        if err == 0.0 {
            f64::INFINITY
        } else {
            10.0 * (sig / err).log10()
        }
    }

    fn packets_ch(channels: usize, hz: f32, count: usize) -> Vec<Vec<u8>> {
        let mut encoder = OpusEncoder::new(48_000, channels, Application::Audio).unwrap();
        (0..count)
            .map(|p| {
                let tone: Vec<f32> = (0..960 * channels)
                    .map(|i| {
                        let t = (p * 960 + i / channels) as f32 / 48_000.0;
                        let ch_scale = if channels == 2 && i % 2 == 1 {
                            0.7
                        } else {
                            1.0
                        };
                        (t * hz * std::f32::consts::TAU).sin() * 0.5 * ch_scale
                    })
                    .collect();
                let mut packet = [0u8; 1500];
                let n = encoder.encode(&tone, 960, &mut packet).unwrap();
                packet[..n].to_vec()
            })
            .collect()
    }

    #[test]
    fn audio_priority_defaults_to_above_normal() {
        assert_eq!(parse_audio_priority(None), AudioPriority::AboveNormal);
        assert_eq!(parse_audio_priority(Some("")), AudioPriority::AboveNormal);
        assert_eq!(
            parse_audio_priority(Some("above_normal")),
            AudioPriority::AboveNormal
        );
        assert_eq!(
            parse_audio_priority(Some("highest")),
            AudioPriority::Highest
        );
        assert_eq!(parse_audio_priority(Some("normal")), AudioPriority::Normal);
        assert_eq!(
            parse_audio_priority(Some("below_normal")),
            AudioPriority::BelowNormal
        );
    }

    #[test]
    fn libopus_matches_opus_pure_mono_and_stereo() {
        for channels in [1usize, 2] {
            let pkts = packets_ch(channels, 440.0, 20);
            let mut dec_c = OpusDecoder::new(48_000, channels).unwrap();
            let mut dec_rs = opus_pure::OpusDecoder::new(48_000, channels).unwrap();
            let mut pcm_c = vec![0.0f32; MAX_FRAMES * channels];
            let mut pcm_rs = vec![0.0f32; MAX_FRAMES * channels];

            let mut all_c = Vec::new();
            let mut all_rs = Vec::new();
            for pkt in &pkts {
                let nc = dec_c.decode(pkt, MAX_FRAMES, &mut pcm_c).unwrap();
                let nr = dec_rs.decode(pkt, MAX_FRAMES, &mut pcm_rs).unwrap();
                assert_eq!(nc, nr, "channels={channels} frame count mismatch");
                all_c.extend_from_slice(&pcm_c[..nc * channels]);
                all_rs.extend_from_slice(&pcm_rs[..nr * channels]);
            }
            let snr = snr_db(&all_rs, &all_c);
            eprintln!("parity ch={channels}: SNR={snr:.2} dB");
            assert!(snr > 60.0, "channels={channels} SNR too low: {snr:.2} dB");

            // PLC produces valid finite samples and reset restores initial output.
            let plc_n = dec_c.decode_plc(960, &mut pcm_c).unwrap();
            assert_eq!(plc_n, 960);
            assert!(pcm_c[..960 * channels].iter().all(|s| s.is_finite()));

            dec_c.reset_state().unwrap();
            let nc_after_reset = dec_c.decode(&pkts[0], MAX_FRAMES, &mut pcm_c).unwrap();
            let mut fresh = OpusDecoder::new(48_000, channels).unwrap();
            let mut pcm_fresh = vec![0.0f32; MAX_FRAMES * channels];
            let nc_fresh = fresh.decode(&pkts[0], MAX_FRAMES, &mut pcm_fresh).unwrap();
            assert_eq!(nc_after_reset, nc_fresh);
            assert_eq!(
                &pcm_c[..nc_after_reset * channels],
                &pcm_fresh[..nc_fresh * channels]
            );
        }
    }

    fn packets_complex(channels: usize, count: usize) -> Vec<Vec<u8>> {
        let mut encoder = OpusEncoder::new(48_000, channels, Application::Audio).unwrap();
        let mut lfsr = 0x1234_5678u32;
        (0..count)
            .map(|p| {
                let buf: Vec<f32> = (0..960 * channels)
                    .map(|i| {
                        let t = (p * 960 + i / channels) as f32 / 48_000.0;
                        lfsr = lfsr.wrapping_mul(1664525).wrapping_add(1013904223);
                        let noise = ((lfsr >> 8) as f32 / 16_777_216.0 - 0.5) * 0.25;
                        let s = (t * 220.0 * std::f32::consts::TAU).sin() * 0.2
                            + (t * 659.25 * std::f32::consts::TAU).sin() * 0.15
                            + (t * 1760.0 * std::f32::consts::TAU).sin() * 0.1
                            + noise;
                        s.clamp(-0.99, 0.99)
                    })
                    .collect();
                let mut packet = [0u8; 1500];
                let n = encoder.encode(&buf, 960, &mut packet).unwrap();
                packet[..n].to_vec()
            })
            .collect()
    }

    fn packets_voip(channels: usize, count: usize) -> Vec<Vec<u8>> {
        let mut encoder = OpusEncoder::new(48_000, channels, Application::Voip).unwrap();
        (0..count)
            .map(|p| {
                let buf: Vec<f32> = (0..960 * channels)
                    .map(|i| {
                        let t = (p * 960 + i / channels) as f32 / 48_000.0;
                        let env = (t * 4.0 * std::f32::consts::TAU).sin().abs();
                        ((t * 160.0 * std::f32::consts::TAU).sin() * 0.35
                            + (t * 480.0 * std::f32::consts::TAU).sin() * 0.2)
                            * env
                    })
                    .collect();
                let mut packet = [0u8; 1500];
                let n = encoder.encode(&buf, 960, &mut packet).unwrap();
                packet[..n].to_vec()
            })
            .collect()
    }

    #[test]
    fn libopus_vs_opus_pure_speed_bench() {
        let cases: [(&str, usize, Vec<Vec<u8>>); 3] = [
            ("tone_2ch", 2, packets_ch(2, 440.0, 64)),
            ("complex_2ch", 2, packets_complex(2, 64)),
            ("voip_1ch", 1, packets_voip(1, 64)),
        ];
        let iters = 2_000usize;
        for (name, ch, pkts) in cases {
            let mut pcm = vec![0.0f32; MAX_FRAMES * ch];
            let avg_bytes: f64 =
                pkts.iter().map(|p| p.len() as f64).sum::<f64>() / pkts.len() as f64;

            let mut dec_rs = opus_pure::OpusDecoder::new(48_000, ch).unwrap();
            let t0 = Instant::now();
            for i in 0..iters {
                let _ = dec_rs
                    .decode(&pkts[i % pkts.len()], MAX_FRAMES, &mut pcm)
                    .unwrap();
            }
            let rs_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

            let mut dec_c = OpusDecoder::new(48_000, ch).unwrap();
            let t1 = Instant::now();
            for i in 0..iters {
                let _ = dec_c
                    .decode(&pkts[i % pkts.len()], MAX_FRAMES, &mut pcm)
                    .unwrap();
            }
            let c_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

            eprintln!(
                "opus bench [{name}] ({avg_bytes:.0}B/pkt, {iters}f): opus-pure={rs_us:.2} us/f, libopus={c_us:.2} us/f, speedup={:.2}x",
                rs_us / c_us.max(1e-6)
            );
        }
    }
}
