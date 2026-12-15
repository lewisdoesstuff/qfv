//! The console's audio DSP (`chad.dll`): streams that convolve blocks of
//! float samples with an impulse response (phone calls, in-world TVs/speakers,
//! and reverb), or run other block transforms, on a coprocessor.
//!
//! A title connects once with a memory block for the DSP, activates streams,
//! and submits one command per block (begin/end gains, an input and an output
//! buffer). Activation hands back a status block whose second word is the
//! ticket of the last completed command and whose fourth is its result; the
//! title polls it one block later.
//!
//! Mono 1024-frame convolution streams are computed on a per-stream worker
//! thread (`victory-dsp-convolve`, [`convolve`]) so the title's audio thread
//! only copies the input block and moves on. Unsupported stream kinds, stereo,
//! or 512-frame convolutions complete synchronously with silence.
//! `VICTORY_DSP_CONVOLVE=0` turns convolution off; `VICTORY_DSP_GAIN` scales
//! the computed output (default `1.0`, clamped to `0.0..=4.0`).
//!
//! Ported from upstream GPL-3.0-or-later implementations (`81e97992e` by
//! NotBalkanus / Yve / VKtory, gain ramping from `33742c55a` / capibawa and
//! mothercore, atomic status & submit serialization from `9e1b3f854` /
//! fuzeofficial).
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

mod convolve;

const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;

const CONVOLUTION: u32 = 1;
/// Option bits that need a stereo stream, and one convolution refuses.
const STEREO_OPTIONS: u32 = 2 | 8;
const NOT_FOR_CONVOLUTION: u32 = 4;

/// Bounded queue depth for a stream's convolution worker. Deep enough that a
/// scheduler hiccup or initial IR parse fits behind the first 21.3 ms blocks.
const QUEUE: usize = 4;

/// Whether mono 1024-frame convolutions are computed (`VICTORY_DSP_CONVOLVE=0`
/// disables them and restores silence).
fn convolve_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DSP_CONVOLVE").is_none_or(|v| v != "0"))
}

/// Overall scale applied on top of the command's own gains (`VICTORY_DSP_GAIN`,
/// clamped to `0.0..=4.0`, default `1.0` = textbook `1/2048` inverse FFT).
fn dsp_gain() -> f32 {
    static GAIN: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *GAIN.get_or_init(|| {
        std::env::var("VICTORY_DSP_GAIN")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|g| g.is_finite())
            .map_or(1.0, |g| g.clamp(0.0, 4.0))
    })
}

fn record_convolve_time(t: std::time::Duration) {
    static SUM: Mutex<(u32, std::time::Duration, std::time::Duration)> =
        Mutex::new((0, std::time::Duration::ZERO, std::time::Duration::ZERO));
    let mut s = SUM.lock().unwrap_or_else(|e| e.into_inner());
    s.0 += 1;
    s.1 += t;
    if t > s.2 {
        s.2 = t;
    }
    if s.0 == 470 {
        tracing::debug!(
            total_ms = s.1.as_secs_f64() * 1e3,
            mean_us = s.1.as_secs_f64() / 470.0 * 1e6,
            max_us = s.2.as_secs_f64() * 1e6,
            "audio DSP convolve: 470 blocks"
        );
        *s = (0, std::time::Duration::ZERO, std::time::Duration::ZERO);
    }
}

pub struct Dsp {
    max_streams: u32,
    active: Mutex<u32>,
}

/// What activation describes.
#[repr(C, packed)]
pub struct StreamDesc {
    kind: u32,
    options: u32,
    frames: u32,
    channels: u32,
    ir_floats: u32,
    ir: *const f32,
}

/// The status block a stream's owner polls (exact 16-byte C layout).
#[repr(C)]
pub struct Status {
    submitted: AtomicU32,
    completed: AtomicU32,
    reserved: AtomicU32,
    result: AtomicI32,
}

const _: () = {
    assert!(std::mem::size_of::<Status>() == 16);
    assert!(std::mem::align_of::<Status>() == 4);
    assert!(std::mem::offset_of!(Status, submitted) == 0);
    assert!(std::mem::offset_of!(Status, completed) == 4);
    assert!(std::mem::offset_of!(Status, reserved) == 8);
    assert!(std::mem::offset_of!(Status, result) == 12);
};

struct Job {
    ticket: u32,
    samples: usize,
    input: Vec<f32>,
    output: *mut f32,
    gains: [f32; 2],
    status: *const Status,
}

// SAFETY: `output` points to the title's per-command output buffer, which the
// title does not touch until `status.completed` publishes `ticket`; `status`
// lives inside `Stream.status` until `Stream::drop` joins the worker thread.
unsafe impl Send for Job {}

enum Task {
    Build(Box<[f32]>),
    Block(Job),
}

struct WorkerHandle {
    send: std::sync::mpsc::SyncSender<Task>,
    /// Wave H14c: recycled input buffers so `XDspSubmitCommand` performs zero
    /// heap allocations on the title's audio thread once warm.
    recycle: Arc<Mutex<Vec<Vec<f32>>>>,
    join: std::thread::JoinHandle<()>,
}

pub struct Stream {
    dsp: *mut Dsp,
    frames: u32,
    channels: u32,
    /// Serializes ticket assignment and submission ordering across threads.
    submit: Mutex<u32>,
    status: Box<Status>,
    worker: Option<WorkerHandle>,
}

impl Drop for Stream {
    fn drop(&mut self) {
        // Close the channel first so the worker drains queued jobs and exits
        // before `self.status` is freed.
        if let Some(WorkerHandle { send, join, .. }) = self.worker.take() {
            drop(send);
            if let Err(e) = join.join() {
                tracing::warn!("audio DSP convolution worker panicked: {e:?}");
            }
        }
    }
}

fn convolve_worker(recv: std::sync::mpsc::Receiver<Task>, recycle: Arc<Mutex<Vec<Vec<f32>>>>) {
    // Wave H14c: DSP convolution runs on background workers with 21.3 ms
    // block slack; keep them below normal like `victory apu` / XMA so they
    // never preempt title render or Vulkan submit threads.
    super::apu::audio_thread_below_normal();
    let mut convolver: Option<convolve::Convolver> = None;
    while let Ok(task) = recv.recv() {
        match task {
            Task::Build(ir) => {
                let start = std::time::Instant::now();
                convolver = match convolve::Convolver::new(&ir) {
                    Some(c) => Some(c),
                    None => {
                        tracing::warn!(
                            ir_floats = ir.len(),
                            "audio DSP: impulse response not in coprocessor layout; stream left silent"
                        );
                        None
                    }
                };
                tracing::debug!(
                    ms = start.elapsed().as_secs_f64() * 1e3,
                    ok = convolver.is_some(),
                    "audio DSP convolution built"
                );
            }
            Task::Block(mut job) => {
                let start = std::time::Instant::now();
                if !job.output.is_null() {
                    // SAFETY: `job.output` holds `job.samples` floats and is
                    // exclusively owned by this command until `completed`.
                    let output = unsafe { std::slice::from_raw_parts_mut(job.output, job.samples) };
                    match &mut convolver {
                        Some(c) if job.samples == convolve::B && job.input.len() == convolve::B => {
                            c.process(&job.input, output, job.gains);
                        }
                        _ => output.fill(0.0),
                    }
                }
                record_convolve_time(start.elapsed());
                // Publish `result` before `completed` (Release) so title threads
                // polling `completed` observe both the output samples and `result`.
                // SAFETY: `Stream::drop` joins this thread before freeing `status`.
                let status = unsafe { &*job.status };
                status.result.store(S_OK, Ordering::Relaxed);
                status.completed.store(job.ticket, Ordering::Release);
                let buf = std::mem::take(&mut job.input);
                if buf.capacity() >= convolve::B && buf.capacity() <= convolve::N {
                    let mut pool = recycle.lock().unwrap_or_else(|e| e.into_inner());
                    if pool.len() < QUEUE + 2 {
                        pool.push(buf);
                    }
                }
            }
        }
    }
}

/// One block of work.
#[repr(C)]
pub struct Command {
    gains: [f32; 2],
    input: *const f32,
    output: *mut f32,
    reserved: u64,
}

pub extern "system" fn XDspConnectWithMaximumStreamLimit(
    base: *mut c_void,
    base_length: u32,
    ir_seconds: u32,
    max_streams: u32,
    max_channels: u32,
    out: *mut *mut Dsp,
) -> HRESULT {
    if base.is_null()
        || !(0x1_0000..=0x1F40_0000).contains(&base_length)
        || ir_seconds > 0x80
        || max_streams > 0x100
        || max_channels > 2
    {
        return E_INVALIDARG;
    }
    if out.is_null() {
        return E_POINTER;
    }
    tracing::info!(
        base_length,
        ir_seconds,
        max_streams,
        max_channels,
        "audio DSP connected"
    );
    let dsp = Box::new(Dsp {
        max_streams,
        active: Mutex::new(0),
    });
    // SAFETY: checked non-null.
    unsafe { out.write(Box::into_raw(dsp)) };
    S_OK
}

pub extern "system" fn XDspDisconnect(dsp: *mut Dsp) -> HRESULT {
    if dsp.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspConnectWithMaximumStreamLimit`; disconnected
    // once, after its streams.
    drop(unsafe { Box::from_raw(dsp) });
    S_OK
}

fn valid(desc: &StreamDesc) -> bool {
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    let shape = if kind == CONVOLUTION {
        (1..=2).contains(&channels)
            && matches!(frames, 0x200 | 0x400)
            && options & NOT_FOR_CONVOLUTION == 0
    } else {
        channels == 1 && matches!(frames, 0x200 | 0x400 | 0x800)
    };
    shape && (options & STEREO_OPTIONS == 0 || channels == 2)
}

pub extern "system" fn XDspActivate(
    dsp: *mut Dsp,
    desc: *const StreamDesc,
    status: *mut *const Status,
    stream: *mut *mut Stream,
) -> HRESULT {
    if status.is_null() || stream.is_null() {
        return E_POINTER;
    }
    if dsp.is_null() || desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes its description.
    let desc = unsafe { &*desc };
    if !valid(desc) {
        return E_INVALIDARG;
    }
    let (kind, options, frames, channels, ir_floats, ir) = (
        desc.kind,
        desc.options,
        desc.frames,
        desc.channels,
        desc.ir_floats,
        desc.ir,
    );
    {
        // SAFETY: a connection from `XDspConnectWithMaximumStreamLimit`.
        let dsp = unsafe { &*dsp };
        let mut active = dsp.active.lock().unwrap_or_else(|e| e.into_inner());
        if *active >= dsp.max_streams {
            return E_OUTOFMEMORY;
        }
        *active += 1;
    }

    let computed = kind == CONVOLUTION
        && convolve_on()
        && channels == 1
        && frames == convolve::B as u32
        && !ir.is_null()
        && ir_floats >= convolve::N as u32;

    let worker = if computed {
        // Copy the IR now so the title may free or reuse its buffer after
        // activation returns; parsing and partition allocation run on the worker.
        // SAFETY: title provides `ir_floats` f32s per `StreamDesc`.
        let copy: Box<[f32]> = unsafe { std::slice::from_raw_parts(ir, ir_floats as usize) }.into();
        let (send, recv) = std::sync::mpsc::sync_channel::<Task>(QUEUE);
        let recycle = Arc::new(Mutex::new(Vec::with_capacity(QUEUE + 2)));
        let worker_recycle = Arc::clone(&recycle);
        match std::thread::Builder::new()
            .name("victory-dsp-convolve".into())
            .spawn(move || convolve_worker(recv, worker_recycle))
        {
            Ok(join) => {
                let handle = WorkerHandle {
                    send,
                    recycle,
                    join,
                };
                if handle.send.send(Task::Build(copy)).is_err() {
                    tracing::warn!("audio DSP convolution worker exited immediately");
                }
                Some(handle)
            }
            Err(e) => {
                tracing::warn!("audio DSP convolution worker spawn failed: {e}");
                None
            }
        }
    } else {
        None
    };

    tracing::debug!(
        kind,
        options,
        frames,
        channels,
        ir_floats,
        computed = worker.is_some(),
        "audio DSP stream activated"
    );

    let new = Box::new(Stream {
        dsp,
        frames,
        channels,
        submit: Mutex::new(0),
        status: Box::new(Status {
            submitted: AtomicU32::new(0),
            completed: AtomicU32::new(0),
            reserved: AtomicU32::new(0),
            result: AtomicI32::new(S_OK),
        }),
        worker,
    });
    let raw = Box::into_raw(new);
    // SAFETY: `status` and `stream` are non-null; `status_ptr` points to the
    // heap-allocated `Status` owned by `raw`.
    unsafe {
        let status_ptr: *const Status = &*(*raw).status;
        status.write(status_ptr);
        stream.write(raw);
    }
    S_OK
}

pub extern "system" fn XDspDeactivate(stream: *mut Stream) -> HRESULT {
    if stream.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspActivate`; deactivated once.
    let stream = unsafe { Box::from_raw(stream) };
    let dsp = stream.dsp;
    // Drop `stream` first so its worker drains and joins before decrementing active.
    drop(stream);
    // SAFETY: the connection outlives its streams.
    let dsp = unsafe { &*dsp };
    *dsp.active.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
    S_OK
}

/// Queues the command for the stream's convolution worker (when active) or
/// completes synchronously with silence.
pub extern "system" fn XDspSubmitCommand(
    stream: *mut Stream,
    command: *const Command,
    ticket: *mut u32,
) -> HRESULT {
    if stream.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: shared reference to `Stream` (interior mutability via `submit`
    // mutex and atomic `status`), and title's `Command`.
    let (stream, command) = unsafe { (&*stream, &*command) };
    let samples = (stream.frames * stream.channels) as usize;

    let mut last_ticket = stream.submit.lock().unwrap_or_else(|e| e.into_inner());
    let next = last_ticket.wrapping_add(1);
    *last_ticket = next;
    stream.status.submitted.store(next, Ordering::Release);

    if let Some(worker) = &stream.worker {
        let mut input = worker
            .recycle
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop()
            .unwrap_or_else(|| Vec::with_capacity(samples));
        if command.input.is_null() {
            input.clear();
            input.resize(samples, 0.0f32);
        } else {
            input.clear();
            // SAFETY: title's input buffer holds `samples` floats for this block.
            input.extend_from_slice(unsafe { std::slice::from_raw_parts(command.input, samples) });
        }
        let scale = dsp_gain();
        let job = Job {
            ticket: next,
            samples,
            input,
            output: command.output,
            gains: [command.gains[0] * scale, command.gains[1] * scale],
            status: &*stream.status as *const Status,
        };
        if worker.send.send(Task::Block(job)).is_err() {
            // Worker exited unexpectedly; complete silently so the title does not hang.
            if !command.output.is_null() {
                // SAFETY: title's output buffer holds `samples` floats.
                unsafe { std::ptr::write_bytes(command.output, 0, samples) };
            }
            stream.status.result.store(S_OK, Ordering::Relaxed);
            stream.status.completed.store(next, Ordering::Release);
        }
    } else {
        if !command.output.is_null() {
            // SAFETY: the title's output buffer holds one block of the stream.
            unsafe { std::ptr::write_bytes(command.output, 0, samples) };
        }
        stream.status.result.store(S_OK, Ordering::Relaxed);
        stream.status.completed.store(next, Ordering::Release);
    }

    drop(last_ticket);
    if !ticket.is_null() {
        // SAFETY: optional out parameter.
        unsafe { ticket.write(next) };
    }
    S_OK
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dsp",
        dlls: &["chad.dll"],
        exports: vec![
            hle_export!(XDspConnectWithMaximumStreamLimit),
            hle_export!(XDspDisconnect),
            hle_export!(XDspActivate),
            hle_export!(XDspDeactivate),
            hle_export!(XDspSubmitCommand),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wait_completed(status: *const Status, want: u32) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            // SAFETY: `status` points to the active stream's `Status`.
            let done = unsafe { (*status).completed.load(Ordering::Acquire) };
            if done == want {
                return;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for ticket {want}, saw {done}"
            );
            std::thread::yield_now();
        }
    }

    #[test]
    fn convolution_stream_as_the_title_drives_it() {
        let mut base = vec![0u8; 0x10_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(
                base.as_mut_ptr().cast(),
                0x10_0000,
                24,
                0x80,
                1,
                &mut dsp
            ),
            S_OK
        );
        let ir = vec![0f32; 0x800];
        // Stereo convolution with option 2, as the title asks for (still silent).
        let desc = StreamDesc {
            kind: CONVOLUTION,
            options: 2,
            frames: 0x400,
            channels: 2,
            ir_floats: 0x800,
            ir: ir.as_ptr(),
        };
        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);
        let mut output = vec![1f32; 0x800];
        let input = vec![0.5f32; 0x800];
        let command = Command {
            gains: [1.0, 1.0],
            input: input.as_ptr(),
            output: output.as_mut_ptr(),
            reserved: 0,
        };
        let mut ticket = 0;
        assert_eq!(XDspSubmitCommand(stream, &command, &mut ticket), S_OK);
        // SAFETY: the stream's status block.
        let (completed, result) = unsafe {
            (
                (*status).completed.load(Ordering::Acquire),
                (*status).result.load(Ordering::Relaxed),
            )
        };
        assert_eq!((completed, result), (ticket, S_OK));
        assert!(output.iter().all(|&s| s == 0.0));
        assert_eq!(XDspDeactivate(stream), S_OK);

        // Mono streams refuse stereo options; transforms are mono only.
        let bad = StreamDesc {
            channels: 1,
            ..desc
        };
        assert_eq!(
            XDspActivate(dsp, &bad, &mut status, &mut stream),
            E_INVALIDARG
        );
        let transform = StreamDesc {
            kind: 2,
            options: 0,
            channels: 1,
            ir_floats: 0,
            ir: std::ptr::null(),
            ..desc
        };
        assert_eq!(
            XDspActivate(dsp, &transform, &mut status, &mut stream),
            S_OK
        );
        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn mono_convolution_computes_on_worker_and_ramps_gain() {
        let mut base = vec![0u8; 0x10_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(
                base.as_mut_ptr().cast(),
                0x10_0000,
                24,
                0x80,
                1,
                &mut dsp
            ),
            S_OK
        );
        let ir = convolve::layout(&[1.0]);
        let desc = StreamDesc {
            kind: CONVOLUTION,
            options: 0,
            frames: 0x400,
            channels: 1,
            ir_floats: ir.len() as u32,
            ir: ir.as_ptr(),
        };
        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);

        let input = vec![0.5f32; 0x400];
        let mut output = vec![0.0f32; 0x400];
        let cmd = Command {
            gains: [1.0, 0.0],
            input: input.as_ptr(),
            output: output.as_mut_ptr(),
            reserved: 0,
        };
        let mut ticket = 0;
        assert_eq!(XDspSubmitCommand(stream, &cmd, &mut ticket), S_OK);
        assert_eq!(ticket, 1);
        wait_completed(status, ticket);
        assert!((output[0] - 0.5).abs() < 1e-3, "start {}", output[0]);
        assert!((output[512] - 0.25).abs() < 1e-3, "mid {}", output[512]);
        assert!(output[1023].abs() < 2e-3, "end {}", output[1023]);

        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn concurrent_submits_get_unique_ordered_tickets() {
        let mut base = vec![0u8; 0x10_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(
                base.as_mut_ptr().cast(),
                0x10_0000,
                24,
                0x80,
                1,
                &mut dsp
            ),
            S_OK
        );
        let desc = StreamDesc {
            kind: 2,
            options: 0,
            frames: 0x400,
            channels: 1,
            ir_floats: 0,
            ir: std::ptr::null(),
        };
        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);
        let stream_addr = stream as usize;
        let threads: Vec<_> = (0..4)
            .map(|_| {
                std::thread::spawn(move || {
                    let s = stream_addr as *mut Stream;
                    let input = [0.0f32; 0x400];
                    let mut output = [1.0f32; 0x400];
                    let mut tickets = Vec::with_capacity(200);
                    for _ in 0..200 {
                        let cmd = Command {
                            gains: [1.0, 1.0],
                            input: input.as_ptr(),
                            output: output.as_mut_ptr(),
                            reserved: 0,
                        };
                        let mut t = 0;
                        assert_eq!(XDspSubmitCommand(s, &cmd, &mut t), S_OK);
                        tickets.push(t);
                    }
                    tickets
                })
            })
            .collect();
        let mut all: Vec<u32> = threads
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect();
        all.sort_unstable();
        assert_eq!(all, (1..=800).collect::<Vec<u32>>());
        // SAFETY: stream still active.
        assert_eq!(unsafe { (*status).completed.load(Ordering::Acquire) }, 800);
        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }
}
