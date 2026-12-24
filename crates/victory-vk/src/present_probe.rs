//! A card probe of what the screen shows for each way to present (ignored;
//! run by name through gpu-test.sh, on Windows, with a display on): a
//! borderless window over the primary display, frames of uneven length on
//! the card, at most two in flight (a card-bound title), and the first
//! pixel out of every one (`present_timing`).

use std::sync::Mutex;
use std::sync::mpsc;

use ash::vk;

use crate::cadence::Stats;
use crate::device::present::{Mode, Swapchain};
use crate::pace::clock_ns;
use crate::present_timing::Times;
use crate::testkit::Kit;

/// How the present thread presents.
#[derive(Clone, Copy, Debug)]
enum Way {
    /// `vkQueuePresentKHR` right after the submit: the driver waits.
    AtOnce,
    /// After the host saw the picture done.
    Ready,
    /// The same, then not before this long after the last call (ns).
    Hold(u64),
    /// The driver's own hold: a relative target time (ns).
    Relative(u64),
    /// The present thread's pacer: the call waits for its turn.
    Paced,
    /// The call at once; its semaphore waits, on the card, for an event the
    /// host sets when it is the flip's turn.
    Gated,
}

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
    let Some(timing) = dev.present_timing.as_ref() else {
        eprintln!("no VK_EXT_present_timing");
        return;
    };
    let class: Vec<u16> = "STATIC\0".encode_utf16().collect();
    // SAFETY: plain Win32 calls; the window is ours and destroyed below.
    let (hwnd, inst, w, h) = unsafe {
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
        (hwnd, inst, w as u32, h as u32)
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
    // The load: fills of a card buffer, timed first.
    const FILL: u64 = 64 << 20;
    let load = dev
        .buffer(
            FILL,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )
        .unwrap();
    // SAFETY: a pool and a timeline of ours, freed at the end once idle.
    let (pool, tl) = unsafe {
        let pool = d
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(dev.family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
            .unwrap();
        let mut ty = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let tl = d
            .create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ty), None)
            .unwrap();
        (pool, tl)
    };
    // SAFETY: from our pool.
    let cbs = unsafe {
        d.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .command_buffer_count(4),
        )
        .unwrap()
    };
    let wait = |v: u64| {
        let (s, v) = ([tl], [v]);
        let i = vk::SemaphoreWaitInfo::default().semaphores(&s).values(&v);
        // SAFETY: our timeline.
        unsafe { d.wait_semaphores(&i, 2_000_000_000).unwrap() };
    };
    let fills = |cb: vk::CommandBuffer, n: u32| {
        let b = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
        for i in 0..n {
            // SAFETY: recording our buffer.
            unsafe {
                d.cmd_fill_buffer(cb, load.buffer, 0, FILL, i);
                d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&b));
            }
        }
    };
    let mut value = 0u64;
    let begin = |cb| {
        // SAFETY: recording our buffer, not pending (the callers waited).
        unsafe {
            d.begin_command_buffer(
                cb,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .unwrap()
        }
    };
    // The card clocks up over the first runs: the last one counts.
    let mut a_fill_ms = 1.0;
    for _ in 0..4 {
        begin(cbs[0]);
        fills(cbs[0], 200);
        value += 1;
        // SAFETY: submitting our buffer; waited for below.
        unsafe {
            d.end_command_buffer(cbs[0]).unwrap();
            let c = [vk::CommandBufferSubmitInfo::default().command_buffer(cbs[0])];
            let s = [vk::SemaphoreSubmitInfo::default()
                .semaphore(tl)
                .value(value)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
            let t0 = clock_ns();
            d.queue_submit2(
                dev.queue,
                &[vk::SubmitInfo2::default()
                    .command_buffer_infos(&c)
                    .signal_semaphore_infos(&s)],
                vk::Fence::null(),
            )
            .unwrap();
            wait(value);
            a_fill_ms = (clock_ns() - t0) as f64 / 1e6 / 200.0;
        }
    }
    eprintln!("probe: {w}x{h}, a fill takes {a_fill_ms:.3} ms");

    // The gates: a command buffer each that waits for its event.
    let gates: Vec<(vk::Event, vk::CommandBuffer)> = (0..8)
        .map(|_| {
            // SAFETY: an event and a buffer of ours, recorded once.
            unsafe {
                let e = d
                    .create_event(&vk::EventCreateInfo::default(), None)
                    .unwrap();
                let cb = d
                    .allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default()
                            .command_pool(pool)
                            .command_buffer_count(1),
                    )
                    .unwrap()[0];
                d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default())
                    .unwrap();
                d.cmd_wait_events(
                    cb,
                    &[e],
                    vk::PipelineStageFlags::HOST,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    &[],
                    &[],
                    &[],
                );
                d.end_command_buffer(cb).unwrap();
                (e, cb)
            }
        })
        .collect();
    let ms = |x: f64| (x * 1e6) as u64;
    let range = vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .level_count(1)
        .layer_count(1);
    let fns = ash::khr::swapchain::Device::new(&dev.instance, d);
    // `own`: presented on the present queue, as the backend does; else on
    // the frames' own, where a held present comes behind the next frame.
    let own = dev.queues.present;
    eprintln!("probe: a present queue of its own: {}", own.is_some());
    // `cap`: the title starts a frame every so many ms (its own pacing).
    // `busy`: every processor has a thread that never rests, as in a game.
    let busy = std::sync::atomic::AtomicBool::new(false);
    let stop = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|spin| {
        for _ in 0..std::thread::available_parallelism().map_or(8, |n| n.get()) {
            let (busy, stop) = (&busy, &stop);
            spin.spawn(move || {
                use std::sync::atomic::Ordering::Relaxed;
                while !stop.load(Relaxed) {
                    if busy.load(Relaxed) {
                        std::hint::spin_loop();
                    } else {
                        std::thread::sleep(std::time::Duration::from_millis(5));
                    }
                }
            });
        }
        let three = &[Way::AtOnce, Way::Paced, Way::Gated][..];
        for (vsync, own, load_cpu, cap, mean, spread, ways) in [
            (true, own, false, None, 22.0, 4.0, three),
            (true, own, true, None, 22.0, 4.0, three),
            (true, own, true, Some(ms(33.333)), 22.0, 4.0, three),
            (true, own, true, Some(ms(16.667)), 11.0, 3.0, three),
        ] {
            busy.store(load_cpu, std::sync::atomic::Ordering::Relaxed);
            let present_queue = own.unwrap_or(dev.queue);
            let window = crate::platform::Window {
                hwnd: hwnd as isize,
                hinstance: inst as isize,
            };
            let size = vk::Extent2D {
                width: w,
                height: h,
            };
            let mut sc = Swapchain::new(
                dev,
                window,
                size,
                if vsync { Mode::Fifo } else { Mode::Immediate },
            )
            .expect("a swapchain");
            for &way in ways {
                let lens = lengths(200, mean, spread);
                let shown: Mutex<Vec<Times>> = Mutex::new(Vec::new());
                let calls: Mutex<Vec<u64>> = Mutex::new(Vec::new());
                // The swapchain and the queue, one user at a time.
                let turn = Mutex::new(());
                let (tx, rx) = mpsc::sync_channel::<(u32, vk::Semaphore, u64)>(1);
                let (handle, tf) = (sc.swapchain, &fns);
                let from = clock_ns();
                std::thread::scope(|s| {
                    let (shown, calls, turn, wait, gates) = (&shown, &calls, &turn, &wait, &gates);
                    s.spawn(move || {
                        let mut last = 0u64;
                        let mut pacer = crate::present_pace::Pacer::new();
                        let mut n = 0usize;
                        while let Ok((index, done, v)) = rx.recv() {
                            let mut chain = timing.chain(handle).expect("timed");
                            match way {
                                Way::AtOnce => {}
                                Way::Ready => wait(v),
                                Way::Hold(ns) => {
                                    wait(v);
                                    while clock_ns() < last + ns {
                                        std::hint::spin_loop();
                                    }
                                }
                                Way::Relative(ns) => {
                                    wait(v);
                                    chain.at_least_after_last(ns);
                                }
                                Way::Paced => {
                                    wait(v);
                                    let due = pacer.due(clock_ns(), cap);
                                    crate::pace::wait_clock(due);
                                }
                                Way::Gated => {
                                    let (sems, vals) = ([tl], [v]);
                                    let on = vk::PipelineStageFlags2::ALL_COMMANDS;
                                    let ws = [vk::SemaphoreSubmitInfo::default()
                                        .semaphore(sems[0])
                                        .value(vals[0])
                                        .stage_mask(on)];
                                    let ss = [vk::SemaphoreSubmitInfo::default()
                                        .semaphore(done)
                                        .stage_mask(on)];
                                    let c = [vk::CommandBufferSubmitInfo::default()
                                        .command_buffer(gates[n % 8].1)];
                                    // SAFETY: the gate's last use was eight frames
                                    // ago (at most two are in flight); its event is
                                    // set below, whatever happens.
                                    unsafe {
                                        d.reset_event(gates[n % 8].0).unwrap();
                                        d.queue_submit2(
                                            present_queue,
                                            &[vk::SubmitInfo2::default()
                                                .wait_semaphore_infos(&ws)
                                                .command_buffer_infos(&c)
                                                .signal_semaphore_infos(&ss)],
                                            vk::Fence::null(),
                                        )
                                        .unwrap();
                                    }
                                }
                            }
                            let (sems, swaps, idx) = ([done], [handle], [index]);
                            let mut info = vk::PresentInfoKHR::default()
                                .wait_semaphores(&sems)
                                .swapchains(&swaps)
                                .image_indices(&idx);
                            info.p_next = chain.link(std::ptr::null());
                            let _g = turn.lock().unwrap();
                            last = clock_ns();
                            // SAFETY: the queue and the swapchain under `turn`.
                            let r = unsafe { tf.queue_present(present_queue, &info) };
                            if let Way::Gated = way {
                                drop(_g);
                                wait(v);
                                let due = pacer.due(clock_ns(), cap);
                                crate::pace::wait_clock(due);
                                last = clock_ns();
                                // SAFETY: our event.
                                unsafe { d.set_event(gates[n % 8].0).unwrap() };
                                n += 1;
                            }
                            calls.lock().unwrap().push(last);
                            if let Err(e) = r {
                                eprintln!("present: {e:?}");
                                break;
                            }
                            timing.poll(handle, |t| shown.lock().unwrap().push(t));
                        }
                    });
                    let mut slot = clock_ns();
                    for (i, len) in lens.iter().enumerate() {
                        pump();
                        if let Some(cap) = cap {
                            crate::pace::wait_clock(slot);
                            slot = clock_ns().max(slot) + cap;
                        }
                        if value >= 2 {
                            wait(value - 1);
                        }
                        let (index, acquired) = {
                            let _g = turn.lock().unwrap();
                            sc.acquire(dev).expect("an image")
                        };
                        let cb = cbs[i % 4];
                        let image = sc.images[index as usize];
                        let bar = |old, new| {
                            [vk::ImageMemoryBarrier2::default()
                                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                                .dst_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                                .old_layout(old)
                                .new_layout(new)
                                .image(image)
                                .subresource_range(range)]
                        };
                        begin(cb);
                        fills(cb, (len / a_fill_ms) as u32);
                        let (x, y) = (vk::ImageLayout::GENERAL, vk::ImageLayout::PRESENT_SRC_KHR);
                        let grey = 0.2 + 0.1 * ((i % 20) as f32 / 20.0);
                        let colour = vk::ClearColorValue {
                            float32: [grey, grey, grey, 1.0],
                        };
                        let done = sc.render_done[index as usize];
                        value += 1;
                        // SAFETY: recording and submitting our buffer; the queue
                        // under `turn`; everything outlives the idle below.
                        unsafe {
                            let b = bar(vk::ImageLayout::UNDEFINED, x);
                            d.cmd_pipeline_barrier2(
                                cb,
                                &vk::DependencyInfo::default().image_memory_barriers(&b),
                            );
                            d.cmd_clear_color_image(cb, image, x, &colour, &[range]);
                            let b = bar(x, y);
                            d.cmd_pipeline_barrier2(
                                cb,
                                &vk::DependencyInfo::default().image_memory_barriers(&b),
                            );
                            d.end_command_buffer(cb).unwrap();
                            let c = [vk::CommandBufferSubmitInfo::default().command_buffer(cb)];
                            let on = vk::PipelineStageFlags2::ALL_COMMANDS;
                            let ws = [vk::SemaphoreSubmitInfo::default()
                                .semaphore(acquired)
                                .stage_mask(on)];
                            let ss = [
                                vk::SemaphoreSubmitInfo::default()
                                    .semaphore(tl)
                                    .value(value)
                                    .stage_mask(on),
                                vk::SemaphoreSubmitInfo::default()
                                    .semaphore(done)
                                    .stage_mask(on),
                            ];
                            // Gated: the gate signals `done`.
                            let ss = &ss[..if let Way::Gated = way { 1 } else { 2 }];
                            let _g = turn.lock().unwrap();
                            d.queue_submit2(
                                dev.queue,
                                &[vk::SubmitInfo2::default()
                                    .wait_semaphore_infos(&ws)
                                    .command_buffer_infos(&c)
                                    .signal_semaphore_infos(ss)],
                                vk::Fence::null(),
                            )
                            .unwrap();
                        }
                        if tx.send((index, done, value)).is_err() {
                            break;
                        }
                    }
                    drop(tx);
                });
                wait(value);
                std::thread::sleep(std::time::Duration::from_millis(100));
                timing.poll(handle, |t| shown.lock().unwrap().push(t));
                let shown = shown.into_inner().unwrap();
                let calls = calls.into_inner().unwrap();
                let dts = |v: &[u64]| -> Vec<f64> {
                    // The first ones settle the queue.
                    v.windows(2)
                        .skip(10)
                        .map(|w| w[1].saturating_sub(w[0]) as f64 / 1e6)
                        .collect()
                };
                let out: Vec<u64> = shown.iter().map(|t| t.out).filter(|&t| t != 0).collect();
                let ready: Vec<u64> = shown.iter().map(|t| t.ready).filter(|&t| t != 0).collect();
                let out_dts = dts(&out);
                // On a fixed-rate display every interval is a whole number of
                // its refreshes: how far off that they are, at 360 Hz.
                let off = |hz: f64| {
                    let r = 1000.0 / hz;
                    out_dts
                        .iter()
                        .map(|d| (d / r - (d / r).round()).abs())
                        .sum::<f64>()
                        / out_dts.len().max(1) as f64
                };
                eprintln!(
                    "probe: vsync {vsync} busy {load_cpu} cap {} own queue {} foreground {} load {mean}+-{spread} {way:?}: qpc_ms {:.1} {:.1}, timed {}/{}\n  \
                 out   {}\n  ready {}\n  call  {}\n  off a 360 Hz grid {:.3}, a 60 Hz one {:.3} (random: 0.25)\n  \
                 first outs {:?}",
                    cap.map_or(0.0, |c| c as f64 / 1e6),
                    own.is_some(),
                    // SAFETY: a plain query.
                    unsafe { wm::GetForegroundWindow() } == hwnd,
                    from as f64 / 1e6,
                    clock_ns() as f64 / 1e6,
                    out.len(),
                    lens.len(),
                    Stats::of(&out_dts),
                    Stats::of(&dts(&ready)),
                    Stats::of(&dts(&calls)),
                    off(360.0),
                    off(60.0),
                    out_dts
                        .iter()
                        .take(16)
                        .map(|d| (d * 100.0).round() / 100.0)
                        .collect::<Vec<_>>(),
                );
            }
            sc.destroy(dev);
        }
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
    });
    // SAFETY: the queue is idle after this; then everything is ours to free.
    unsafe {
        d.queue_wait_idle(dev.queue).unwrap();
        for (e, _) in &gates {
            d.destroy_event(*e, None);
        }
        d.destroy_semaphore(tl, None);
        d.destroy_command_pool(pool, None);
        wm::DestroyWindow(hwnd);
    }
    dev.free(&load);
}
