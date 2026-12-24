//! The flip over the real backend (`Backend::present`, vk-lead 12-02): the
//! title's back buffer blitted into the swapchain and presented as one
//! submitter item on the graphics queue, held behind held title work like
//! any item, paced to two frames in flight, and re-made when a present
//! finds the swapchain out of date. Windows only (Linux has no surface).

#[cfg(windows)]
#[test]
fn vk_gpu_flips_go_through_the_submitter_held_paced_and_after_a_remake() {
    use std::time::{Duration, Instant};

    use ash::vk;
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DestroyWindow, WS_OVERLAPPEDWINDOW,
    };

    use super::fixture::{Fixture, Options};
    use crate::backend::{FlipSource, Presented};
    use crate::platform::Window;
    use crate::submit::{GpuEpoch, QueueKind};

    // vk-lead 12-02 (present core): six flips of a 320x240 source into a
    // 640x480 swapchain (scaled, linear); a flip queued behind a title value
    // wait is not presented until the wait is met; a remake (a present that
    // found the swapchain out of date) re-makes it and flips again; VVL clean.
    let Some(f) = Fixture::for_test(Options::default()) else {
        return;
    };
    let b = f.backend();
    let d = &b.dev.device;
    let h = b.submit.handle();
    let class: Vec<u16> = "STATIC\0".encode_utf16().collect();
    // SAFETY: plain Win32 calls; the window is ours and destroyed below.
    let (hwnd, inst) = unsafe {
        let inst = GetModuleHandleW(std::ptr::null());
        let hwnd = CreateWindowExW(
            0,
            class.as_ptr(),
            class.as_ptr(),
            WS_OVERLAPPEDWINDOW,
            0,
            0,
            656,
            519,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            inst,
            std::ptr::null(),
        );
        (hwnd, inst)
    };
    assert!(!hwnd.is_null());
    let window = Window {
        hwnd: hwnd as isize,
        hinstance: inst as isize,
    };
    let screen = vk::Extent2D {
        width: 640,
        height: 480,
    };
    b.attach_window(window, screen, crate::device::present::Mode::Immediate)
        .expect("attach_window");

    // The source: a cleared colour image in GENERAL, as the title's back
    // buffer is.
    let extent = vk::Extent2D {
        width: 320,
        height: 240,
    };
    let format = vk::Format::R8G8B8A8_UNORM;
    // SAFETY: an image and its memory of ours, freed below once idle.
    let (image, memory) = unsafe {
        let image = d
            .create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width: extent.width,
                        height: extent.height,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST),
                None,
            )
            .unwrap();
        let req = d.get_image_memory_requirements(image);
        let ty = b
            .dev
            .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            .expect("a device-local type");
        let memory = d
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(ty),
                None,
            )
            .unwrap();
        d.bind_image_memory(image, memory, 0).unwrap();
        (image, memory)
    };
    let range = vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .level_count(1)
        .layer_count(1);
    let made = h
        .run_item(QueueKind::Graphics, GpuEpoch::default(), &mut |d, cb| {
            let to_general = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::NONE)
                .dst_stage_mask(vk::PipelineStageFlags2::CLEAR)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .image(image)
                .subresource_range(range)];
            let colour = vk::ClearColorValue {
                float32: [0.2, 0.6, 0.9, 1.0],
            };
            // SAFETY: recording the item's buffer; the image is ours.
            unsafe {
                d.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_general),
                );
                d.cmd_clear_color_image(cb, image, vk::ImageLayout::GENERAL, &colour, &[range]);
            }
        })
        .unwrap();
    assert!(h.wait_epoch(made, 10_000_000_000).unwrap());
    let src = || FlipSource {
        image,
        extent,
        format,
        keep: None,
        overlay: None,
        sampled: false,
        color_space: crate::hdr::COLOR_SPACE_SDR,
    };
    let flipped = |e: GpuEpoch| h.wait_epoch(e, 10_000_000_000).unwrap();
    // H26: the `vk-present` thread presents a flip once the card has run
    // its blit (the wait before the driver): its count moves a moment after
    // the flip's value passes.
    let presented = |n: u64| {
        let t0 = Instant::now();
        while b.submit.flips().0 < n && t0.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(1));
        }
        b.submit.flips().0
    };

    // Six flips, paced (the seventh call's pacing waits for the fifth).
    let (flips0, errors0) = b.submit.flips();
    let mut last = GpuEpoch::default();
    for frame in 0..6 {
        match b.present(frame, src()).unwrap() {
            Presented::Queued(e) => last = e,
            Presented::Skipped(why) => panic!("frame {frame} skipped: {why}"),
        }
    }
    assert!(flipped(last));
    assert_eq!(presented(flips0 + 6), flips0 + 6, "six presents");
    assert_eq!(
        b.submit.flips(),
        (flips0 + 6, errors0),
        "six presents, none failed"
    );
    // The capture of the presented source (B07): the cleared colour, every
    // texel (unorm rounding may differ by one).
    let bytes = b.read_back(image, extent, 4, last).unwrap();
    assert_eq!(bytes.len(), (extent.width * extent.height * 4) as usize);
    let want = [51u8, 153, 230, 255];
    assert!(
        bytes
            .chunks(4)
            .all(|t| t.iter().zip(want).all(|(&g, w)| g.abs_diff(w) <= 1)),
        "the read-back source is the cleared colour: first texel {:?}",
        &bytes[..4]
    );

    f.vvl_check()
        .unwrap_or_else(|e| panic!("after the six flips: {e}"));
    // H26: back to back with the wait before the driver (the run-ahead
    // the swapchain allows), then without it (the old run-ahead of one):
    // never skipped, every one presented once, the title never holding
    // more flips un-presented than allowed, VVL (and sync VVL) clean: the
    // `done` semaphores (one per image) and the `acquired` ones (two, paced
    // to frame N-2) are each free again when reused.
    let ahead = b.flip.lock().unwrap().as_ref().unwrap().present_ahead();
    let mut frame = 100;
    let mut flips_n = flips0 + 6;
    for (on, n) in [(true, 24u64), (false, 6)] {
        crate::submit::set_present_wait_before_khr(on);
        let allowed = if on { ahead } else { 0 };
        let mut most = 0;
        for _ in 0..n {
            match b.present(frame, src()).unwrap() {
                Presented::Queued(e) => last = e,
                Presented::Skipped(why) => panic!("frame {frame} (on {on}) skipped: {why}"),
            }
            frame += 1;
            // Right after the hand-off: what was left, plus the flip just
            // queued (it may not be handed on yet).
            most = most.max(b.submit.presents_unissued());
        }
        assert!(
            most <= allowed + 2,
            "on {on}: {most} flips un-presented with a run-ahead of {allowed}"
        );
        assert!(flipped(last));
        flips_n += n;
        assert_eq!(presented(flips_n), flips_n, "on {on}: every flip presented");
        f.vvl_check()
            .unwrap_or_else(|e| panic!("after the back-to-back flips (on {on}): {e}"));
    }
    crate::submit::set_present_wait_before_khr(true);
    let flips0 = flips_n - 6;
    // Held: a flip behind a title value wait is not presented until it is met.
    let slot = b.fences.take(0).unwrap();
    b.submit
        .wait_title_fence(QueueKind::Graphics, &slot, 1)
        .unwrap();
    let Presented::Queued(held) = b.present(6, src()).unwrap() else {
        panic!("the held flip was skipped");
    };
    std::thread::sleep(Duration::from_millis(200));
    assert!(!h.reached(held), "the flip waits behind the title's wait");
    assert_eq!(b.submit.flips().0, flips0 + 6, "and is not presented yet");
    b.submit.cpu_signal(&slot, 1);
    assert!(flipped(held));
    let t0 = Instant::now();
    while b.submit.flips().0 < flips0 + 7 && t0.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(b.submit.flips().0, flips0 + 7, "presented once released");

    f.vvl_check()
        .unwrap_or_else(|e| panic!("after the held flip: {e}"));
    // Out of date: the next present re-makes the swapchain, then flips.
    b.submit.mark_stale();
    let before = b.flip.lock().unwrap().as_ref().unwrap().extent();
    let Presented::Queued(e) = b.present(7, src()).unwrap() else {
        panic!("the flip after a remake was skipped");
    };
    assert!(flipped(e));
    assert_eq!(b.flip.lock().unwrap().as_ref().unwrap().extent(), before);
    assert_eq!(presented(flips0 + 8), flips0 + 8);
    assert_eq!(b.submit.flips(), (flips0 + 8, errors0));

    f.vvl_check()
        .unwrap_or_else(|e| panic!("after the flip after the remake: {e}"));
    // Frame generation on, changed and off while flipping, as the in-game
    // menu does it: the acquire semaphores follow (two title frames' worth of
    // `1 + generated`), also when a title frame brings generated flips before
    // the re-make was asked for (`asked` false). Reused too soon, one is
    // acquired into while its wait is pending: VVL says so.
    let sems = || {
        let g = b.flip.lock().unwrap();
        g.as_ref().unwrap().acquire_semaphores()
    };
    assert_eq!(sems(), 2);
    let mut n = flips0 + 8;
    let mut frame = 200;
    for (asked, gens) in [(true, 3u32), (true, 1), (true, 0), (false, 3), (true, 0)] {
        if asked {
            crate::fg::set_extra_presents(gens);
            b.request_swapchain_remake();
        }
        for _ in 0..8 {
            let pace = crate::fg::Pace {
                interval_ns: 500_000,
                ..Default::default()
            };
            let (real, queued) = b
                .present_fg(
                    frame,
                    (0..gens).map(|_| (src(), None)).collect(),
                    src(),
                    None,
                    pace,
                )
                .unwrap();
            let Presented::Queued(e) = real else {
                panic!("frame {frame} ({gens} generated) skipped: {real:?}");
            };
            assert_eq!(queued, gens, "frame {frame}: every generated flip queued");
            last = e;
            frame += 1;
            n += u64::from(gens) + 1;
        }
        assert_eq!(sems(), 2 * (1 + gens as usize), "{gens} generated");
        assert!(flipped(last));
        assert_eq!(presented(n), n, "{gens} generated: every flip presented");
        f.vvl_check()
            .unwrap_or_else(|e| panic!("{gens} generated (asked {asked}): {e}"));
    }
    b.fences.give_back(slot, e, b.submit.retire());
    b.detach_window().unwrap();
    // SAFETY: detach idled the device; the image and memory are ours.
    unsafe {
        d.destroy_image(image, None);
        d.free_memory(memory, None);
        DestroyWindow(hwnd);
    }
    f.vvl_check().unwrap();
}
