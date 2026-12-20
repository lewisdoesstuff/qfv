//! The frame-rate line and the window caption, every second, fed by the
//! presents of `vklist::flip` ([`vk_presented`]), and the submission and
//! card-clock totals behind them ([`vk_submission_us`], [`vk_card_idle_sync`]).
//!
//! Re-homed out of `host.rs` and `host_frame_lines.rs` (Cleanup Stage 2). The
//! lines are logged under the targets `victory_gpu::host` and
//! `victory_gpu::host::frame_lines` they always had: `tools/framestats.py`,
//! `tools/runq/measure.py` and qtop read them by that name and by the line's
//! text, so neither changes.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Foundation::HWND;
use windows::Win32::UI::WindowsAndMessaging::{InternalGetWindowText, SetWindowTextW};
use windows::core::PCWSTR;

/// H35a: a line for every frame past `VICTORY_VK_SLOW_FRAME_MS` (40).
#[cfg(feature = "vk")]
mod slow;

/// Time spent in submissions since the last frame-rate line, in
/// microseconds: preparing them on the CPU (title memory copies, texture
/// detiling), then waiting for the GPU.
pub(crate) static SUBMISSION_US: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Of the preparing: title memory copies (microseconds, bytes) and texture
/// refreshes (microseconds, bytes hashed), since the last frame-rate line.
pub(crate) static PREPARING: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Shader-written ranges compared and copied back into title memory
/// (microseconds, bytes that differed), since the last frame-rate line.
pub(crate) static COPY_BACK: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// The card's clock, for the frame line of every run, in microseconds since
/// the last one: how long the card had nothing of ours queued; how much of
/// that while the thread that holds the submission lock was working (the
/// card idle behind us: preparing and copying back are done with the card
/// standing); and how long that thread stood waiting for the card.
pub(crate) static CARD_CLOCK_US: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Adds to [`SUBMISSION_US`] and to the frame log's totals.
pub(crate) fn submission_us(i: usize, us: u64) {
    SUBMISSION_US[i].fetch_add(us, Ordering::Relaxed);
    crate::framelog::add(
        [
            crate::framelog::T::PrepareUs,
            crate::framelog::T::CardWaitUs,
        ][i],
        us,
    );
    if i == 0 {
        crate::framelog::add(crate::framelog::T::Submissions, 1);
    }
}

/// Adds to [`CARD_CLOCK_US`] and, for the card's idle times, to the frame
/// log's totals.
pub(crate) fn card_clock_us(i: usize, us: u64) {
    CARD_CLOCK_US[i].fetch_add(us, Ordering::Relaxed);
    match i {
        0 => crate::framelog::add(crate::framelog::T::CardIdleUs, us),
        1 => crate::framelog::add(crate::framelog::T::CardIdleBehindUs, us),
        _ => {}
    }
}

/// What the vk side feeds the frame line, the stats overlay's `PREP` and
/// `WAIT` and qtop: `i` 0 is microseconds the title's thread spent preparing
/// submissions (`ExecuteCommandLists` on the vk path), 1 microseconds the
/// presenting thread stood waiting for the card (also the card's clock's
/// "stood waiting"). Atomic adds only.
#[cfg(feature = "vk")]
pub(crate) fn vk_submission_us(i: usize, us: u64) {
    submission_us(i, us);
    if i == 1 {
        card_clock_us(2, us);
    }
}

/// Books what the vk side's card clock has counted since the last call into
/// [`CARD_CLOCK_US`] and the frame log (`CardIdleUs`: the stats overlay's
/// `GPU % BUSY`, the frame line's card clock, qtop's "GPU q"). Called by
/// the stats sampler and the frame line; whoever comes first books it.
#[cfg(feature = "vk")]
pub(crate) fn vk_card_idle_sync() {
    static BOOKED_US: AtomicU64 = AtomicU64::new(0);
    let now = victory_vk::submit::card_idle_ns() / 1000;
    let before = BOOKED_US.fetch_max(now, Ordering::Relaxed);
    if now > before {
        card_clock_us(0, now - before);
    }
}

/// For the frame-rate line: [`CARD_CLOCK_US`] per frame, `ms` being the
/// frame's time.
fn card_clock_line(frames: f64, ms: f64) {
    let [idle, behind, stood] =
        [0, 1, 2].map(|i| CARD_CLOCK_US[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames);
    let pct = |x: f64| {
        if ms > 0.0 {
            (100.0 * x / ms).clamp(0.0, 100.0)
        } else {
            0.0
        }
    };
    // vk-submit-idle (12-20): "busy by this count" is a queued share (work
    // waiting on semaphores and other lanes included). The executing share
    // comes from GPU timestamps (`victory_vk::submit_busy`). The text up to
    // "stood waiting for the card N ms" stays as the tools read it.
    #[cfg(feature = "vk")]
    let exec = victory_vk::submit_busy::active().then(|| {
        static LAST_NS: AtomicU64 = AtomicU64::new(0);
        let now = victory_vk::submit_busy::card_exec_ns();
        // The first line has no base (the count began before its frames).
        let before = match LAST_NS.swap(now, Ordering::Relaxed) {
            0 => now,
            b => b,
        };
        now.saturating_sub(before) as f64 / 1e6 / frames
    });
    #[cfg(not(feature = "vk"))]
    let exec: Option<f64> = None;
    let exec = match exec {
        Some(e) => format!(
            "; executing work of ours {e:.1} ms (the card {:.0}% busy by GPU timestamps), queued but not executing {:.1} ms",
            pct(e),
            (ms - idle - e).max(0.0)
        ),
        None => "; executing: no GPU timestamps (VICTORY_VK_BUSY_STAMPS)".to_string(),
    };
    tracing::info!(
        target: "victory_gpu::host",
        "the card's clock per frame: nothing of ours queued {idle:.1} ms (the card about {:.0}% busy by this count: queued, not executing), \
         {behind:.1} ms of that while the submitting thread was working (the card idle behind us), the rest while the title \
         had not submitted; the submitting thread stood waiting for the card {stood:.1} ms{exec}",
        pct(ms - idle)
    );
}

/// The frame rate, shown in the window's caption every second and logged
/// every few seconds.
struct Meter {
    since: std::time::Instant,
    frames: u32,
    #[cfg(feature = "diagnostics")]
    copy_stats_frames: u64,
    drawn: u64,
    dropped: u64,
    last_busy: usize,
    logged: std::time::Instant,
    /// The caption the window had, once read.
    caption: Option<Vec<u16>>,
}

impl Meter {
    fn new() -> Self {
        let now = std::time::Instant::now();
        Meter {
            since: now,
            frames: 0,
            #[cfg(feature = "diagnostics")]
            copy_stats_frames: 0,
            drawn: crate::draw::drawn(),
            dropped: {
                #[cfg(all(windows, feature = "vk"))]
                {
                    crate::vklist::not_ready_skips()
                }
                #[cfg(not(all(windows, feature = "vk")))]
                {
                    0
                }
            },
            last_busy: 0,
            logged: now,
            caption: None,
        }
    }

    /// Counts a presented frame.
    fn frame(&mut self, hwnd: HWND) {
        #[cfg(feature = "diagnostics")]
        tracing::debug!(target: "victory_gpu::frame", token = crate::frame::current(), "present");
        #[cfg(feature = "diagnostics")]
        crate::copystat::presented();
        #[cfg(feature = "diagnostics")]
        crate::write_sites::frame();
        #[cfg(feature = "diagnostics")]
        crate::readback_probe::frame();
        #[cfg(feature = "diagnostics")]
        crate::budget::presented();
        self.frames += 1;
        #[cfg(feature = "diagnostics")]
        {
            self.copy_stats_frames += 1;
        }
        let elapsed = self.since.elapsed();
        if elapsed < std::time::Duration::from_secs(1) {
            return;
        }
        // `VICTORY_VK_FRAME_TRACE=1`: the second's line burst, on this thread.
        crate::frame_trace::add(crate::frame_trace::G::FrameLines, 1);
        let _trace = crate::frame_trace::Timer::new(crate::frame_trace::G::FrameLinesNs);
        let drawn = crate::draw::drawn();
        let frames = f64::from(self.frames);
        let fps = frames / elapsed.as_secs_f64();
        let ms = elapsed.as_secs_f64() * 1000.0 / frames;
        let draws = (drawn - self.drawn) as f64 / frames;
        (self.since, self.frames, self.drawn) = (std::time::Instant::now(), 0, drawn);
        // Of a frame, ms preparing submissions and ms waiting for the GPU.
        let [cpu, gpu] =
            [0, 1].map(|i| SUBMISSION_US[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames);
        let [copy_ms, copy_mb, texture_ms, texture_mb] = [0, 1, 2, 3].map(|i| {
            let scale = if i % 2 == 0 { 1e3 } else { 1e6 };
            PREPARING[i].swap(0, Ordering::Relaxed) as f64 / scale / frames
        });
        let [back_ms, back_mb] =
            [0, 1].map(|i| COPY_BACK[i].swap(0, Ordering::Relaxed) as f64 / [1e3, 1e6][i] / frames);
        let indirect = crate::list::take_indirect() as f64 / frames;
        // Over the same frames as the counts above.
        #[cfg(feature = "diagnostics")]
        let slow = crate::watch::slow_asks();
        tracing::info!("{}", crate::queue::cross_line(frames));
        crate::gpu_class::apply();
        // The processor's time by thread group (release builds too).
        crate::cpu_groups::line(frames);
        crate::watch::free_line(frames);
        #[cfg(feature = "diagnostics")]
        crate::watch::lockmeter::line(frames);
        crate::memory_second::line();
        #[cfg(feature = "vk")]
        vk_card_idle_sync();
        card_clock_line(frames, ms);
        crate::plaincopy::line(frames);
        if self.logged.elapsed() >= std::time::Duration::from_secs(5) {
            crate::writeback::line(self.logged.elapsed().as_secs_f64());
            self.logged = std::time::Instant::now();
            #[cfg(feature = "diagnostics")]
            tracing::info!(
                "write-watch askings of a millisecond or more: {:.1} a frame, {:.1} ms a frame; the longest asking {:.1} ms",
                slow[0] as f64 / frames,
                slow[1] as f64 / 1e3 / frames,
                slow[2] as f64 / 1e3
            );
            // `VICTORY_HEAP_PRIORITY`'s A/B: whether the title's threads lose
            // processor time.
            {
                // This part runs every few lines (~5 s), and `frames` counts
                // the last second's: per frame here is over the frames
                // since this part last ran (runs 938-960 printed ~5x).
                static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
                let span = {
                    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
                    let since = last.map_or(elapsed, |t| t.elapsed());
                    *last = Some(std::time::Instant::now());
                    (since.as_secs_f64() * fps).max(1.0)
                };
                let (ours, others, heap) = crate::cpu_split::per_frame(span);
                tracing::info!(
                    "processor time per frame (VICTORY_HEAP_PRIORITY={}, VICTORY_HEAP_FIND_QUICK=0): ours {ours:.1} ms (of it the heap pass's thread {heap:.1}), not ours (the title's, the driver's) {others:.1} ms",
                    0,
                );
            }
            // The tools read this line (`framestats.py`, `measure.py`): its
            // text stays as it was, with real counts for draws skipped while
            // their pipeline was compiling and pipelines currently in flight.
            #[cfg(all(windows, feature = "vk"))]
            let (dropped, making) = {
                let now = crate::vklist::not_ready_skips();
                let delta = now.saturating_sub(self.dropped);
                self.dropped = now;
                let (busy, _) = crate::vkpipe::compile_load(self.last_busy);
                self.last_busy = busy;
                (delta, busy)
            };
            #[cfg(not(all(windows, feature = "vk")))]
            let (dropped, making) = (0u64, 0usize);
            tracing::info!(
                target: "victory_gpu::host::frame_lines",
                "{fps:.1} fps, {ms:.1} ms/frame ({cpu:.1} preparing: copies {copy_ms:.1} ms \
                 {copy_mb:.1} MB, textures {texture_ms:.1} ms {texture_mb:.1} MB; {gpu:.1} on the \
                 GPU; {back_ms:.1} copying back {back_mb:.1} MB), {draws:.0} draws/frame, \
                 dropped {dropped} without a host pipeline ({making} being made) and \
                 {indirect:.0} indirect"
            );
            // Once, in every build: whether mimalloc got large pages.
            #[cfg(feature = "mimalloc")]
            {
                static TOLD: std::sync::atomic::AtomicBool =
                    std::sync::atomic::AtomicBool::new(false);
                if !TOLD.swap(true, Ordering::Relaxed) {
                    crate::heap::large_pages_line();
                    #[cfg(all(windows, not(feature = "diagnostics")))]
                    crate::alloc_profile::start();
                }
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::log(std::mem::take(&mut self.copy_stats_frames) as f64);
        }
        if self.caption.is_none() {
            // The window's own text, read without a message.
            let mut buffer = vec![0u16; 512];
            // SAFETY: a window handle and a buffer of that length.
            let n = unsafe { InternalGetWindowText(hwnd, &mut buffer) };
            buffer.truncate(n.max(0) as usize);
            self.caption = Some(buffer);
        }
        let Some(caption) = &self.caption else { return };
        let text = format!(" | VIctory {fps:.0} fps {ms:.1} ms/frame {draws:.0} draws/frame");
        let mut text: Vec<u16> = caption.iter().copied().chain(text.encode_utf16()).collect();
        text.push(0);
        // Setting the text waits for the window's thread (a title thread,
        // which may not pump for a while), so a thread of ours does it and
        // presenting never waits; it takes the newest text when free.
        static PENDING: Mutex<Option<(usize, Vec<u16>)>> = Mutex::new(None);
        static SETTER: std::sync::Once = std::sync::Once::new();
        *PENDING.lock().unwrap_or_else(|e| e.into_inner()) = Some((hwnd.0 as usize, text));
        SETTER.call_once(|| {
            let _ = std::thread::Builder::new()
                .name("victory-caption".into())
                .spawn(|| {
                    loop {
                        let next = PENDING.lock().unwrap_or_else(|e| e.into_inner()).take();
                        match next {
                            // SAFETY: a window handle and a NUL-terminated text.
                            Some((hwnd, text)) => unsafe {
                                let _ = SetWindowTextW(HWND(hwnd as *mut _), PCWSTR(text.as_ptr()));
                            },
                            None => std::thread::sleep(std::time::Duration::from_millis(100)),
                        }
                    }
                });
        });
    }
}

/// The vk backend's meter, fed by the presents of `vklist::flip`.
static VK_METER: Mutex<Option<Meter>> = Mutex::new(None);

/// Counts a frame the vk backend presented into the window `hwnd` (its
/// handle as an integer); the frame line and the caption follow once a second.
pub(crate) fn vk_presented(hwnd: isize) {
    #[cfg(feature = "vk")]
    slow::presented();
    let mut meter = VK_METER.lock().unwrap_or_else(|e| e.into_inner());
    meter
        .get_or_insert_with(Meter::new)
        .frame(HWND(hwnd as *mut _));
}
