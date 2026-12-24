//! A card probe of what the screen shows with and without the present
//! thread's hold (ignored; run by name through gpu-test.sh, on Windows, with a
//! display on): a borderless window over the primary display, frames of
//! uneven length on the card, at most two in flight, and the interval between
//! presents each way.
//!
//! What was **shown** is best taken from the kernel's own flips (a trace of
//! `Microsoft-Windows-DxgKrnl`, keyword 0x8000000: event 17 names the flip on
//! screen at each refresh): each way prints its span on the performance
//! counter for that. The driver's first-pixel times are printed too, but it
//! loses some and then gives later ones to the wrong present.
//!
//! Tried here and not kept (2026-12-24): the driver's hold (relative target
//! times: fixed refreshes, frames 9 to 24% further apart than asked), and a
//! present queued at once behind an event the host sets when it is due (no
//! more even than waiting before the call, and worse on a busy processor), and
//! presents from the compute-only family (2 ms sooner on the screen here, no
//! sooner and no steadier in the game: run 2620 against 2615).

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::mpsc;
use std::time::Duration;

use ash::vk;

use crate::cadence::Stats;
use crate::device::present::{Mode, Swapchain};
use crate::pace::clock_ns;
use crate::present_timing::Times;
use crate::testkit::Kit;

/// Lengths of frames on the card, ms: `mean` with an uneven part.
fn lengths(n: usize, mean: f64, spread: f64) -> Vec<f64> {
    let mut x = 0x2545_f491_4f6c_dd1du64;
    (0..n)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let r = (x >> 40) as f64 / (1u64 << 24) as f64 * 2.0 - 1.0;
            // One in 40 is a third longer.
            let long = if i % 40 == 39 { mean * 0.33 } else { 0.0 };
            (mean + r * spread + long).max(1.0)
        })
        .collect()
}

#[test]
#[ignore = "a probe: a window on the display for half a minute"]
fn vk_gpu_present_cadence_probe() {
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let d = &dev.device;
    let (Some(timing), Some(present_queue)) = (dev.present_timing.as_ref(), dev.queues.present)
    else {
        eprintln!("no VK_EXT_present_timing, or no present queue");
        return;
    };
    let class: Vec<u16> = "STATIC\0".encode_utf16().collect();
    // SAFETY: plain Win32 calls; the window is ours and destroyed below.
    let (hwnd, inst, size) = unsafe {
        let inst = GetModuleHandleW(std::ptr::null());
        let (w, h) = (
            wm::GetSystemMetrics(wm::SM_CXSCREEN),
            wm::GetSystemMetrics(wm::SM_CYSCREEN),
        );
        let hwnd = wm::CreateWindowExW(
            wm::WS_EX_TOPMOST,
            class.as_ptr(),
            class.as_ptr(),
            wm::WS_POPUP | wm::WS_VISIBLE,
            0,
            0,
            w,
            h,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            inst,
            std::ptr::null(),
        );
        wm::SetForegroundWindow(hwnd);
        let size = vk::Extent2D {
            width: w as u32,
            height: h as u32,
        };
        (hwnd, inst, size)
    };
    assert!(!hwnd.is_null());
    let pump = || {
        // SAFETY: this thread's messages, into a local.
        unsafe {
            let mut m: wm::MSG = std::mem::zeroed();
            while wm::PeekMessageW(&mut m, std::ptr::null_mut(), 0, 0, wm::PM_REMOVE) != 0 {
                wm::DispatchMessageW(&m);
            }
        }
    };
    // The load: fills of a card buffer.
    const FILL: u64 = 64 << 20;
    let load = dev
        .buffer(
            FILL,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )
        .unwrap();
    // SAFETY: a pool, its buffers and a timeline of ours, freed at the end
    // once idle.
    let (pool, cbs, tl) = unsafe {
        let pool = d
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(dev.family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
            .unwrap();
        let cbs = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(4),
            )
            .unwrap();
        let mut ty = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let tl = d
            .create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ty), None)
            .unwrap();
        (pool, cbs, tl)
    };
    let wait = |v: u64| {
        let (s, v) = ([tl], [v]);
        let i = vk::SemaphoreWaitInfo::default().semaphores(&s).values(&v);
        // SAFETY: our timeline.
        unsafe { d.wait_semaphores(&i, 2_000_000_000).unwrap() };
    };
    const ALL: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::ALL_COMMANDS;
    let range = vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .level_count(1)
        .layer_count(1);
    // A frame: `fills` of the load, then `image` cleared to a grey.
    let record = |cb: vk::CommandBuffer, fills: u32, image: Option<(vk::Image, f32)>| {
        let flush = [vk::MemoryBarrier2::default()
            .src_stage_mask(ALL)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(ALL)
            .dst_access_mask(vk::AccessFlags2::MEMORY_WRITE)];
        // SAFETY: recording our buffer, not pending (the callers waited).
        unsafe {
            d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default())
                .unwrap();
            for i in 0..fills {
                d.cmd_fill_buffer(cb, load.buffer, 0, FILL, i);
                d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&flush));
            }
            if let Some((image, grey)) = image {
                let to = |old, new| {
                    let b = [vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(ALL)
                        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                        .dst_stage_mask(ALL)
                        .dst_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                        .old_layout(old)
                        .new_layout(new)
                        .image(image)
                        .subresource_range(range)];
                    d.cmd_pipeline_barrier2(
                        cb,
                        &vk::DependencyInfo::default().image_memory_barriers(&b),
                    );
                };
                let colour = vk::ClearColorValue {
                    float32: [grey, grey, grey, 1.0],
                };
                to(vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
                d.cmd_clear_color_image(cb, image, vk::ImageLayout::GENERAL, &colour, &[range]);
                to(vk::ImageLayout::GENERAL, vk::ImageLayout::PRESENT_SRC_KHR);
            }
            d.end_command_buffer(cb).unwrap();
        }
    };
    let submit = |cb, value, waits: &[vk::Semaphore], signals: &[vk::Semaphore]| {
        let info = |s: &vk::Semaphore| {
            vk::SemaphoreSubmitInfo::default()
                .semaphore(*s)
                .stage_mask(ALL)
        };
        let w: Vec<_> = waits.iter().map(info).collect();
        let mut s: Vec<_> = signals.iter().map(info).collect();
        s.push(info(&tl).value(value));
        let c = [vk::CommandBufferSubmitInfo::default().command_buffer(cb)];
        let i = [vk::SubmitInfo2::default()
            .wait_semaphore_infos(&w)
            .command_buffer_infos(&c)
            .signal_semaphore_infos(&s)];
        // SAFETY: our objects, alive until the queue is idle at the end; one
        // thread submits to this queue.
        unsafe { d.queue_submit2(dev.queue, &i, vk::Fence::null()).unwrap() };
    };
    let mut value = 0u64;
    // How long a fill takes: the card clocks up over the first runs.
    let mut a_fill_ms = 1.0;
    for _ in 0..4 {
        value += 1;
        record(cbs[0], 200, None);
        let t0 = clock_ns();
        submit(cbs[0], value, &[], &[]);
        wait(value);
        a_fill_ms = (clock_ns() - t0) as f64 / 1e6 / 200.0;
    }
    eprintln!("probe: {size:?}, a fill takes {a_fill_ms:.3} ms");

    let ms = |x: f64| (x * 1e6) as u64;
    let fns = ash::khr::swapchain::Device::new(&dev.instance, d);
    let mut sc = Swapchain::new(
        dev,
        crate::platform::Window {
            hwnd: hwnd as isize,
            hinstance: inst as isize,
        },
        size,
        Mode::Fifo,
    )
    .expect("a swapchain");
    let handle = sc.swapchain;
    // As in a game: every processor has a thread that never rests.
    let (busy, stop) = (AtomicBool::new(false), AtomicBool::new(false));
    std::thread::scope(|threads| {
        for _ in 0..std::thread::available_parallelism().map_or(8, |n| n.get()) {
            threads.spawn(|| {
                while !stop.load(Relaxed) {
                    if busy.load(Relaxed) {
                        std::hint::spin_loop();
                    } else {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                }
            });
        }
        // The title starts a frame every `cap` (its side of the limiter).
        for (cap, on_busy, mean, spread, hold) in [
            (33.333, false, 22.0, 4.0, false),
            (33.333, false, 22.0, 4.0, true),
            (33.333, true, 22.0, 4.0, false),
            (33.333, true, 22.0, 4.0, true),
            (16.667, true, 11.0, 3.0, false),
            (16.667, true, 11.0, 3.0, true),
        ] {
            busy.store(on_busy, Relaxed);
            let interval = ms(cap);
            let shown: Mutex<Vec<Times>> = Mutex::new(Vec::new());
            let calls: Mutex<Vec<u64>> = Mutex::new(Vec::new());
            // The swapchain, one user at a time.
            let turn = Mutex::new(());
            let (tx, rx) = mpsc::sync_channel::<(u32, vk::Semaphore, u64)>(1);
            let from = clock_ns();
            std::thread::scope(|s| {
                let (shown, calls, turn, wait, fns) = (&shown, &calls, &turn, &wait, &fns);
                s.spawn(move || {
                    let mut pacer = crate::present_pace::Pacer::new();
                    while let Ok((index, done, v)) = rx.recv() {
                        if hold {
                            wait(v);
                            crate::pace::wait_clock(pacer.due(clock_ns(), interval));
                        }
                        let mut chain = timing.chain(handle).expect("timed");
                        let (sems, swaps, idx) = ([done], [handle], [index]);
                        let mut info = vk::PresentInfoKHR::default()
                            .wait_semaphores(&sems)
                            .swapchains(&swaps)
                            .image_indices(&idx);
                        info.p_next = chain.link(std::ptr::null());
                        let _g = turn.lock().unwrap();
                        calls.lock().unwrap().push(clock_ns());
                        // SAFETY: this thread's own queue; the swapchain under
                        // `turn`.
                        if let Err(e) = unsafe { fns.queue_present(present_queue, &info) } {
                            eprintln!("present: {e:?}");
                            break;
                        }
                        timing.poll(handle, |t| shown.lock().unwrap().push(t));
                    }
                });
                let mut slot = clock_ns();
                for (i, len) in lengths(200, mean, spread).iter().enumerate() {
                    pump();
                    crate::pace::wait_clock(slot);
                    slot = clock_ns().max(slot) + interval;
                    if value >= 2 {
                        wait(value - 1);
                    }
                    let (index, acquired) = {
                        let _g = turn.lock().unwrap();
                        sc.acquire(dev).expect("an image")
                    };
                    let done = sc.render_done[index as usize];
                    let grey = 0.2 + 0.1 * ((i % 20) as f32 / 20.0);
                    let image = sc.images[index as usize];
                    record(cbs[i % 4], (len / a_fill_ms) as u32, Some((image, grey)));
                    value += 1;
                    submit(cbs[i % 4], value, &[acquired], &[done]);
                    if tx.send((index, done, value)).is_err() {
                        break;
                    }
                }
                drop(tx);
            });
            wait(value);
            std::thread::sleep(Duration::from_millis(100));
            timing.poll(handle, |t| shown.lock().unwrap().push(t));
            let dts = |v: &[u64]| -> Vec<f64> {
                // The first ones settle the queue.
                v.windows(2)
                    .skip(10)
                    .map(|w| w[1].saturating_sub(w[0]) as f64 / 1e6)
                    .collect()
            };
            let out: Vec<u64> = shown
                .into_inner()
                .unwrap()
                .iter()
                .map(|t| t.out)
                .filter(|&t| t != 0)
                .collect();
            eprintln!(
                "probe: cap {cap} busy {on_busy} load {mean}+-{spread} hold {hold} foreground {}: \
                 qpc_ms {:.1} {:.1}, timed {}/200\n  out   {}\n  call  {}",
                // SAFETY: a plain query.
                unsafe { wm::GetForegroundWindow() } == hwnd,
                from as f64 / 1e6,
                clock_ns() as f64 / 1e6,
                out.len(),
                Stats::of(&dts(&out)),
                Stats::of(&dts(&calls.into_inner().unwrap())),
            );
        }
        stop.store(true, Relaxed);
    });
    sc.destroy(dev);
    // SAFETY: the queue is idle after this; then everything is ours to free.
    unsafe {
        d.queue_wait_idle(dev.queue).unwrap();
        d.destroy_semaphore(tl, None);
        d.destroy_command_pool(pool, None);
        wm::DestroyWindow(hwnd);
    }
    dev.free(&load);
}
