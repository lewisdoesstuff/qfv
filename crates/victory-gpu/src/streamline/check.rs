//! `victory upscaler-check [--device]`: whether DLSS can start here, without
//! the title.
//!
//! Without `--device`: the library is found, its signatures checked,
//! `slInit` called for Vulkan, DLSS's support and what it needs of the
//! device read, and Streamline shut down.
//!
//! With `--device` (it uses the card: never while a game runs): a real
//! device is made with those extras and handed to Streamline, the optimal
//! render sizes asked for 3840x2160 and 1920x1080 in every mode, and three
//! real evaluations recorded and run on stand-in images; the output must
//! not be all zero and `slShutdown` must succeed.

use super::abi;

/// The check; `Err` says what failed.
pub fn run(device: bool) -> Result<(), String> {
    let asked = super::Asked::from_env()?;
    let dir = super::find_dir(asked.dir.as_deref()).ok_or_else(|| {
        format!(
            "no {} in any of {:?} (VICTORY_STREAMLINE_DIR)",
            super::INTERPOSER,
            super::dirs(asked.dir.as_deref())
        )
    })?;
    println!("streamline     {}", dir.display());
    for name in super::SIGNED {
        let path = std::path::absolute(dir.join(name)).map_err(|e| e.to_string())?;
        super::verify_signature(&path)?;
        println!("signed         {name}");
    }
    // Ray Reconstruction is optional: reported, and loaded when its signed
    // files are there (SR must pass without them).
    let rr_files = super::rr_files(&dir);
    match &rr_files {
        Ok(()) => println!("RR files       found, signed (sl.dlss_d.dll, nvngx_dlssd.dll)"),
        Err(why) => println!("RR files       {why} (Ray Reconstruction off; SR unaffected)"),
    }
    let sl = super::start(&dir, asked.log_dir.as_deref(), rr_files.is_ok())?;
    println!(
        "slInit         ok (Vulkan, manual hooking, no downloads), features {}",
        if super::RR_LOADED.load(std::sync::atomic::Ordering::Relaxed) {
            "[0, 1001]"
        } else {
            "[0]"
        }
    );
    match super::supported_on_nvidia(sl) {
        Ok(()) => println!("supported      DLSS Super Resolution: yes"),
        Err(why) => {
            println!("supported      no: {why}");
            let _ = super::shutdown();
            return Err(why);
        }
    }
    #[cfg(feature = "vk")]
    {
        let extra = match super::requirements(sl) {
            Ok(extra) => extra,
            Err(why) => {
                let _ = super::shutdown();
                return Err(why);
            }
        };
        println!("instance ext   {}", extra.instance_exts.join(" "));
        println!("device ext     {}", extra.device_exts.join(" "));
        println!("features 1.2   {}", extra.features12.join(" "));
        println!("features 1.3   {}", extra.features13.join(" "));
        println!(
            "queues         {} graphics, {} compute",
            extra.graphics_queues, extra.compute_queues
        );
        if device {
            let plan = super::Plan {
                asked: asked.clone(),
                dir: dir.clone(),
                extra: extra.clone(),
            };
            let _ = super::PLAN.set(plan);
            return on_device::run(sl, extra);
        }
    }
    #[cfg(not(feature = "vk"))]
    if device {
        let _ = super::shutdown();
        return Err("--device needs a build with the Vulkan backend".into());
    }
    let code = super::shutdown();
    println!("slShutdown     {} ({code})", abi::result_name(code));
    if code != abi::RESULT_OK {
        return Err(format!("slShutdown: {} ({code})", abi::result_name(code)));
    }
    Ok(())
}

#[cfg(feature = "vk")]
mod on_device {
    use std::sync::atomic::Ordering::Relaxed;

    use ash::vk;
    use ash::vk::Handle;
    use victory_vk::device::{Device, Options, extra::Extra};

    use super::super::{Sl, abi, plan};

    /// One stand-in image, its memory and view.
    struct Image {
        image: vk::Image,
        memory: vk::DeviceMemory,
        view: vk::ImageView,
        format: vk::Format,
        size: [u32; 2],
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
    }

    fn memory_type(dev: &Device, bits: u32, want: vk::MemoryPropertyFlags) -> Option<u32> {
        (0..dev.mem.memory_type_count).find(|&i| {
            bits & (1 << i) != 0
                && dev.mem.memory_types[i as usize]
                    .property_flags
                    .contains(want)
        })
    }

    fn image(
        dev: &Device,
        format: vk::Format,
        size: [u32; 2],
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
    ) -> Result<Image, String> {
        let d = &dev.device;
        let ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: size[0],
                height: size[1],
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: plain creation and binding on a live device.
        unsafe {
            let image = d
                .create_image(&ci, None)
                .map_err(|e| format!("vkCreateImage: {e}"))?;
            let req = d.get_image_memory_requirements(image);
            let ty = memory_type(
                dev,
                req.memory_type_bits,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .ok_or("no device-local memory type")?;
            let memory = d
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(ty),
                    None,
                )
                .map_err(|e| format!("vkAllocateMemory: {e}"))?;
            d.bind_image_memory(image, memory, 0)
                .map_err(|e| format!("vkBindImageMemory: {e}"))?;
            let view = d
                .create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(format)
                        .subresource_range(range(aspect)),
                    None,
                )
                .map_err(|e| format!("vkCreateImageView: {e}"))?;
            Ok(Image {
                image,
                memory,
                view,
                format,
                size,
                usage,
                aspect,
            })
        }
    }

    fn range(aspect: vk::ImageAspectFlags) -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange::default()
            .aspect_mask(aspect)
            .level_count(1)
            .layer_count(1)
    }

    fn barrier(
        i: &Image,
        from: vk::ImageLayout,
        to: vk::ImageLayout,
    ) -> vk::ImageMemoryBarrier2<'static> {
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(S::ALL_COMMANDS)
            .src_access_mask(A::MEMORY_WRITE)
            .dst_stage_mask(S::ALL_COMMANDS)
            .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)
            .old_layout(from)
            .new_layout(to)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(i.image)
            .subresource_range(range(i.aspect))
    }

    fn resource(i: &Image, layout: u32) -> abi::Resource {
        abi::Resource::vk_image(
            i.image.as_raw(),
            i.memory.as_raw(),
            i.view.as_raw(),
            layout,
            i.size,
            i.format.as_raw() as u32,
            1,
            1,
            0,
            i.usage.as_raw(),
        )
    }

    /// Records `f` into a fresh command buffer, runs it and waits.
    fn submit(
        dev: &Device,
        pool: vk::CommandPool,
        f: impl FnOnce(vk::CommandBuffer),
    ) -> Result<(), String> {
        let d = &dev.device;
        // SAFETY: one command buffer of our own pool, run and waited for.
        unsafe {
            let cb = d
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .map_err(|e| format!("vkAllocateCommandBuffers: {e}"))?[0];
            d.begin_command_buffer(
                cb,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|e| format!("vkBeginCommandBuffer: {e}"))?;
            f(cb);
            d.end_command_buffer(cb)
                .map_err(|e| format!("vkEndCommandBuffer: {e}"))?;
            let cbs = [cb];
            d.queue_submit(
                dev.queue,
                &[vk::SubmitInfo::default().command_buffers(&cbs)],
                vk::Fence::null(),
            )
            .map_err(|e| format!("vkQueueSubmit: {e}"))?;
            d.queue_wait_idle(dev.queue)
                .map_err(|e| format!("vkQueueWaitIdle: {e}"))?;
            d.free_command_buffers(pool, &cbs);
        }
        Ok(())
    }

    pub(super) fn run(sl: &Sl, extra: Extra) -> Result<(), String> {
        let dev = Device::new(Options {
            heap: false,
            extra,
            hdr: false,
        })
        .map_err(|e| format!("the Vulkan device with DLSS's extras: {e}"))?;
        println!(
            "device         {} (driver {})",
            String::from_utf8_lossy(
                &dev.props
                    .device_name
                    .iter()
                    .take_while(|&&c| c != 0)
                    .map(|&c| c as u8)
                    .collect::<Vec<u8>>()
            ),
            dev.driver_version()
        );
        let out = evaluate_on(sl, &dev);
        // Streamline goes before the device.
        let code = super::super::shutdown();
        println!("slShutdown     {} ({code})", abi::result_name(code));
        drop(dev);
        out?;
        if code != abi::RESULT_OK {
            return Err(format!("slShutdown: {} ({code})", abi::result_name(code)));
        }
        Ok(())
    }

    fn evaluate_on(sl: &Sl, dev: &Device) -> Result<(), String> {
        super::super::hand_over(sl, dev)?;
        println!("slSetVulkanInfo ok");
        let functions = super::super::functions(sl)?;
        let _ = super::super::FUNCTIONS.set(functions);
        super::super::DLSS_READY.store(true, Relaxed);
        super::super::log_version(sl);
        let f = super::super::FUNCTIONS.get().ok_or("no DLSS functions")?;
        let preset = super::super::PLAN
            .get()
            .map_or(plan::DEFAULT_PRESET, |p| p.asked.preset);
        let mut render = None;
        {
            let mut calls = super::super::calls();
            for output in [[3840, 2160], [1920, 1080]] {
                for &mode in &plan::MODES {
                    let sizes = super::super::optimal_sizes(&mut calls, f, preset, output, mode);
                    match sizes {
                        Some([opt, min, max]) => println!(
                            "optimal        {}x{} {:<16} {}x{} (min {}x{}, max {}x{})",
                            output[0],
                            output[1],
                            plan::sl_mode_name(mode),
                            opt[0],
                            opt[1],
                            min[0],
                            min[1],
                            max[0],
                            max[1]
                        ),
                        None => println!(
                            "optimal        {}x{} {:<16} none",
                            output[0],
                            output[1],
                            plan::sl_mode_name(mode)
                        ),
                    }
                    if output == [1920, 1080] && mode == abi::DLSS_MAX_QUALITY {
                        render = sizes.map(|s| s[0]);
                    }
                }
            }
        }
        let render = render.ok_or("DLSS answered no render size for quality at 1920x1080")?;
        let output = [1920, 1080];
        evaluate_three(dev, render, output)?;
        rr_on(sl, dev);
        // DLSS Frame Generation through NGX directly, beside Streamline's
        // NGX on the same device: fatal only when it was asked for.
        match fg_on(dev) {
            Ok(()) => {}
            Err(why) if super::super::fg::wanted() => return Err(format!("DLSS-G: {why}")),
            Err(why) => println!("FG             not checked: {why}"),
        }
        Ok(())
    }

    /// Frame generation on the device: the model signed, NGX's extension
    /// list, its init beside Streamline, a parameter map's round trip, the
    /// capabilities, and two synthetic frames (reset, then a new colour)
    /// evaluated into `M` outputs that must not be all zero.
    fn fg_on(dev: &Device) -> Result<(), String> {
        use super::super::ngx::{self, Feature};
        use super::super::ngx_abi::{self as n, Params};
        use vk::ImageUsageFlags as U;
        let dir = super::super::PLAN
            .get()
            .map(|p| p.dir.clone())
            .ok_or("no Streamline folder")?;
        for name in super::super::fg::FG_SIGNED {
            let path = std::path::absolute(dir.join(name)).map_err(|e| e.to_string())?;
            if !path.is_file() {
                return Err(format!("no {name} in {}", dir.display()));
            }
            super::super::verify_signature(&path)?;
            println!("FG signed      {name}");
        }
        let core = ngx::get()?;
        println!("NGX core       {}", core.path.display());
        match ngx::device_extensions(
            core,
            dev.instance.handle().as_raw(),
            dev.pdev.as_raw(),
            &dir,
        ) {
            Some(exts) => {
                let missing: Vec<&String> = exts
                    .iter()
                    .filter(|e| !dev.enabled.iter().any(|x| x == *e))
                    .collect();
                println!("FG device ext  {} (missing: {missing:?})", exts.join(" "));
                if !missing.is_empty() {
                    return Err(format!("the device lacks {missing:?}"));
                }
            }
            None => println!("FG device ext  (no answer)"),
        }
        ngx::init(core, dev, &dir, false)?;
        println!("NGX init       ok (beside Streamline's)");
        // The parameter map's vtable, round trip: a wrong slot order shows.
        {
            let _g = super::super::ngx_lock();
            let mut p = std::ptr::null_mut();
            // SAFETY: an out pointer.
            let r = unsafe { (core.allocate)(&mut p) };
            if n::failed(r) || p.is_null() {
                return Err(format!("AllocateParameters: {r:#x} {}", n::result_name(r)));
            }
            let m = Params(p);
            let mut dummy = 7u64;
            m.set_u32(c"Victory.U32", 7);
            m.set_i32(c"Victory.I32", -5);
            m.set_f32(c"Victory.F32", 0.25);
            m.set_u64(c"Victory.U64", u64::MAX - 1);
            m.set_ptr(c"Victory.Ptr", (&raw mut dummy).cast());
            let got = (
                m.get_u32(c"Victory.U32"),
                m.get_i32(c"Victory.I32"),
                m.get_f32(c"Victory.F32"),
                m.get_u64(c"Victory.U64"),
                m.get_ptr(c"Victory.Ptr"),
            );
            // SAFETY: the map allocated above.
            unsafe { (core.destroy)(p) };
            let want = (
                Some(7),
                Some(-5),
                Some(0.25f32),
                Some(u64::MAX - 1),
                Some((&raw mut dummy).cast::<std::ffi::c_void>()),
            );
            if got != want {
                return Err(format!(
                    "the parameter map's round trip: {got:?}, wanted {want:?}"
                ));
            }
            println!("NGX params     round trip ok (u32, i32, f32, u64, ptr)");
        }
        let caps = ngx::caps(core)?;
        println!(
            "FG caps        available {} init result {:#x} {} needs driver {} max generated per frame {}",
            caps.available,
            caps.init_result,
            n::result_name(caps.init_result),
            caps.needs_driver,
            caps.multi_frame_max
        );
        if !caps.available {
            return Err("frame generation is not available".into());
        }
        let m = caps.multi_frame_max.clamp(1, 3);
        let output = [1920u32, 1080];
        let render = [960u32, 540];
        let d = &dev.device;
        let color = vk::ImageAspectFlags::COLOR;
        let rgba = vk::Format::R8G8B8A8_UNORM;
        let mut images = vec![
            image(dev, rgba, output, U::SAMPLED | U::TRANSFER_DST, color)?,
            image(
                dev,
                vk::Format::D32_SFLOAT,
                render,
                U::SAMPLED | U::TRANSFER_DST,
                vk::ImageAspectFlags::DEPTH,
            )?,
            image(
                dev,
                vk::Format::R16G16_SFLOAT,
                render,
                U::SAMPLED | U::TRANSFER_DST,
                color,
            )?,
        ];
        for _ in 0..m {
            images.push(image(
                dev,
                rgba,
                output,
                U::STORAGE | U::SAMPLED | U::TRANSFER_SRC,
                color,
            )?);
        }
        // SAFETY: a plain pool on the device's own queue family.
        let pool = unsafe {
            d.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(dev.family),
                None,
            )
        }
        .map_err(|e| format!("vkCreateCommandPool: {e}"))?;
        let mut feature: Option<Feature> = None;
        let result = (|| -> Result<(), String> {
            let read = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
            let general = vk::ImageLayout::GENERAL;
            let dst = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
            let mut codes = Vec::new();
            for (frame, grey) in [(1u64, 0.2f32), (2, 0.8)] {
                let mut made: Result<(), String> = Ok(());
                submit(dev, pool, |cb| {
                    let (back, depth, motion) = (&images[0], &images[1], &images[2]);
                    let from = |f: u64| {
                        if f == 1 {
                            vk::ImageLayout::UNDEFINED
                        } else {
                            read
                        }
                    };
                    let mut b = vec![
                        barrier(back, from(frame), dst),
                        barrier(depth, from(frame), dst),
                        barrier(motion, from(frame), dst),
                    ];
                    for g in &images[3..] {
                        b.push(barrier(
                            g,
                            if frame == 1 {
                                vk::ImageLayout::UNDEFINED
                            } else {
                                general
                            },
                            general,
                        ));
                    }
                    let c = vk::ClearColorValue {
                        float32: [grey, grey * 0.5, 1.0 - grey, 1.0],
                    };
                    let z = vk::ClearColorValue { float32: [0.0; 4] };
                    let dz = vk::ClearDepthStencilValue {
                        depth: 0.5,
                        stencil: 0,
                    };
                    // SAFETY: a recording command buffer; our images.
                    unsafe {
                        d.cmd_pipeline_barrier2(
                            cb,
                            &vk::DependencyInfo::default().image_memory_barriers(&b),
                        );
                        d.cmd_clear_color_image(cb, back.image, dst, &c, &[range(color)]);
                        d.cmd_clear_color_image(cb, motion.image, dst, &z, &[range(color)]);
                        d.cmd_clear_depth_stencil_image(
                            cb,
                            depth.image,
                            dst,
                            &dz,
                            &[range(vk::ImageAspectFlags::DEPTH)],
                        );
                        let to_read = [
                            barrier(back, dst, read),
                            barrier(depth, dst, read),
                            barrier(motion, dst, read),
                        ];
                        d.cmd_pipeline_barrier2(
                            cb,
                            &vk::DependencyInfo::default().image_memory_barriers(&to_read),
                        );
                    }
                    if feature.is_none() {
                        match Feature::create(
                            core,
                            d.handle().as_raw(),
                            cb.as_raw(),
                            output,
                            rgba.as_raw(),
                            render,
                        ) {
                            Ok(f) => feature = Some(f),
                            Err(e) => {
                                made = Err(e);
                                return;
                            }
                        }
                    }
                    let f = feature.as_ref().expect("made above");
                    let e = f.eval;
                    let res = |i: &Image, rw: bool| {
                        n::ResourceVk::image(
                            i.view.as_raw(),
                            i.image.as_raw(),
                            i.aspect.as_raw(),
                            i.format.as_raw() as u32,
                            i.size,
                            rw,
                        )
                    };
                    let mut back_r = res(back, false);
                    let mut depth_r = res(depth, false);
                    let mut mv_r = res(motion, false);
                    let cam = super::super::plan::Camera {
                        jitter: [0.0, 0.0],
                        motion_scale: [1.0, 1.0],
                        render,
                        output,
                        near: 0.1,
                        far: 1000.0,
                        fov_y: 1.0,
                        reset: false,
                        flags: 0,
                    };
                    let fc = super::super::fg::fg_camera(&cam, [1.0; 2], [1.0; 2], None, None);
                    let mut mats = [
                        fc.view_to_clip,
                        fc.clip_to_view,
                        plan::IDENTITY,
                        fc.clip_to_prev_clip,
                        fc.prev_clip_to_clip,
                    ];
                    super::super::fg::set_common_for_check(&e, &fc, false, frame, render);
                    use super::super::ngx_abi::key;
                    e.set_ptr(key::BACKBUFFER, (&raw mut back_r).cast());
                    e.set_ptr(key::DEPTH, (&raw mut depth_r).cast());
                    e.set_ptr(key::MVECS, (&raw mut mv_r).cast());
                    for k in [
                        key::HUDLESS,
                        key::UI,
                        key::UI_ALPHA,
                        key::DISTORTION_FIELD,
                        key::OUTPUT_REAL,
                        key::OUTPUT_DISABLE_INTERPOLATION,
                    ] {
                        e.set_ptr(k, std::ptr::null_mut());
                    }
                    e.set_ptr(key::VIEW_TO_CLIP, mats[0].as_mut_ptr().cast());
                    e.set_ptr(key::CLIP_TO_VIEW, mats[1].as_mut_ptr().cast());
                    e.set_ptr(key::CLIP_TO_LENS_CLIP, mats[2].as_mut_ptr().cast());
                    e.set_ptr(key::CLIP_TO_PREV_CLIP, mats[3].as_mut_ptr().cast());
                    e.set_ptr(key::PREV_CLIP_TO_CLIP, mats[4].as_mut_ptr().cast());
                    e.set_u32(key::MULTI_FRAME_COUNT, m);
                    let mut outs: Vec<n::ResourceVk> =
                        images[3..].iter().map(|g| res(g, true)).collect();
                    for (i, out) in outs.iter_mut().enumerate() {
                        e.set_u32(key::MULTI_FRAME_INDEX, i as u32 + 1);
                        e.set_u32(key::RESET, u32::from(frame == 1 && i == 0));
                        e.set_ptr(key::OUTPUT_INTERPOLATED, std::ptr::from_mut(out).cast());
                        codes.push(f.evaluate(core, cb.as_raw()));
                    }
                })?;
                made?;
            }
            println!(
                "FG evaluate    {} calls over 2 frames: {:?}",
                codes.len(),
                codes.iter().map(|&c| n::result_name(c)).collect::<Vec<_>>()
            );
            if let Some(&bad) = codes.iter().find(|&&c| n::failed(c)) {
                return Err(format!("EvaluateFeature: {bad:#x} {}", n::result_name(bad)));
            }
            let bytes = u64::from(output[0]) * u64::from(output[1]) * 4;
            for (i, g) in images[3..].iter().enumerate() {
                let nonzero = read_back_nonzero(dev, pool, g, bytes)?;
                println!("FG output {}    {nonzero} of {bytes} bytes not zero", i + 1);
                if nonzero == 0 {
                    return Err(format!("generated frame {} is all zero", i + 1));
                }
            }
            Ok(())
        })();
        // SAFETY: every submission was waited for; the feature is released
        // before its images go.
        unsafe {
            let _ = d.device_wait_idle();
            if let Some(f) = feature.take() {
                let r = f.release(core);
                println!("FG release     {}", n::result_name(r));
            }
            d.destroy_command_pool(pool, None);
            for i in &images {
                d.destroy_image_view(i.view, None);
                d.destroy_image(i.image, None);
                d.free_memory(i.memory, None);
            }
        }
        result
    }

    /// Ray Reconstruction on the device (when `slInit` loaded it): its
    /// support, functions and the guides' programs, and its optimal render
    /// sizes at 3840x2160. Only reported: RR is optional.
    fn rr_on(sl: &Sl, dev: &Device) {
        use ash::vk::Handle;
        if !super::super::RR_LOADED.load(Relaxed) {
            println!("RR             not loaded (its files are missing or unsigned)");
            return;
        }
        let ai = abi::AdapterInfo {
            base: abi::BaseStructure::new(abi::ADAPTER_INFO, 1),
            device_luid: std::ptr::null(),
            device_luid_size: 0,
            vk_physical_device: dev.pdev.as_raw() as usize as *mut std::ffi::c_void,
        };
        super::super::rr_device_made(sl, dev, &ai);
        if !super::super::RR_READY.load(Relaxed) {
            println!("RR             not ready on this device (see the log)");
            return;
        }
        println!(
            "RR             ready (isFeatureSupported(1001) ok, maxPushDescriptors {})",
            victory_vk::list::rr_guides::max_push_descriptors(dev)
        );
        let Some(f) = super::super::RR_FUNCTIONS.get() else {
            return;
        };
        let preset = super::super::PLAN.get().map_or(0, |p| p.asked.rr_preset);
        let mut calls = super::super::calls();
        let output = [3840, 2160];
        for &mode in &plan::MODES {
            match super::super::optimal_sizes_rr(&mut calls, f, preset, output, mode) {
                Some([opt, min, max]) => println!(
                    "RR optimal     {}x{} {:<16} {}x{} (min {}x{}, max {}x{})",
                    output[0],
                    output[1],
                    plan::sl_mode_name(mode),
                    opt[0],
                    opt[1],
                    min[0],
                    min[1],
                    max[0],
                    max[1]
                ),
                None => println!(
                    "RR optimal     {}x{} {:<16} none",
                    output[0],
                    output[1],
                    plan::sl_mode_name(mode)
                ),
            }
        }
    }

    fn evaluate_three(dev: &Device, render: [u32; 2], output: [u32; 2]) -> Result<(), String> {
        use vk::ImageUsageFlags as U;
        let d = &dev.device;
        let color = vk::ImageAspectFlags::COLOR;
        let images = [
            image(
                dev,
                vk::Format::R16G16B16A16_SFLOAT,
                render,
                U::SAMPLED | U::TRANSFER_DST,
                color,
            )?,
            image(
                dev,
                vk::Format::D32_SFLOAT,
                render,
                U::SAMPLED | U::TRANSFER_DST,
                vk::ImageAspectFlags::DEPTH,
            )?,
            image(
                dev,
                vk::Format::R16G16_SFLOAT,
                render,
                U::SAMPLED | U::TRANSFER_DST,
                color,
            )?,
            image(
                dev,
                vk::Format::R16G16B16A16_SFLOAT,
                output,
                U::STORAGE | U::TRANSFER_SRC,
                color,
            )?,
        ];
        let [colour, depth, motion, out] = &images;
        // SAFETY: a plain pool on the device's own queue family.
        let pool = unsafe {
            d.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(dev.family),
                None,
            )
        }
        .map_err(|e| format!("vkCreateCommandPool: {e}"))?;
        let bytes = u64::from(output[0]) * u64::from(output[1]) * 8;
        let result = (|| -> Result<(), String> {
            // The stand-ins' contents: a grey-ish colour, a mid depth, still
            // motion; the output black.
            submit(dev, pool, |cb| {
                let to_dst: Vec<_> = images
                    .iter()
                    .map(|i| {
                        barrier(
                            i,
                            vk::ImageLayout::UNDEFINED,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        )
                    })
                    .collect();
                // SAFETY: a recording command buffer; our images.
                unsafe {
                    d.cmd_pipeline_barrier2(
                        cb,
                        &vk::DependencyInfo::default().image_memory_barriers(&to_dst),
                    );
                    let r = [range(color)];
                    d.cmd_clear_color_image(
                        cb,
                        colour.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &vk::ClearColorValue {
                            float32: [0.5, 0.25, 0.125, 1.0],
                        },
                        &r,
                    );
                    d.cmd_clear_color_image(
                        cb,
                        motion.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &vk::ClearColorValue { float32: [0.0; 4] },
                        &r,
                    );
                    d.cmd_clear_depth_stencil_image(
                        cb,
                        depth.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &vk::ClearDepthStencilValue {
                            depth: 0.5,
                            stencil: 0,
                        },
                        &[range(vk::ImageAspectFlags::DEPTH)],
                    );
                    let to_use = [
                        barrier(
                            colour,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        ),
                        barrier(
                            depth,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        ),
                        barrier(
                            motion,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        ),
                        barrier(
                            out,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            vk::ImageLayout::GENERAL,
                        ),
                    ];
                    d.cmd_pipeline_barrier2(
                        cb,
                        &vk::DependencyInfo::default().image_memory_barriers(&to_use),
                    );
                }
            })?;
            let read = plan::LAYOUT_SHADER_READ_ONLY;
            for n in 0..3 {
                let camera = plan::Camera {
                    jitter: [0.0, 0.0],
                    motion_scale: [1.0, 1.0],
                    render,
                    output,
                    near: 0.1,
                    far: 1000.0,
                    fov_y: 1.0,
                    reset: n == 0,
                    flags: plan::FFX_HIGH_DYNAMIC_RANGE
                        | plan::FFX_DEPTH_INVERTED
                        | plan::FFX_AUTO_EXPOSURE,
                };
                let id = super::super::next_id();
                let p = super::super::prepare(&camera, 1.0, true, id)?;
                let mut resources = [
                    (
                        resource(colour, read),
                        abi::BUFFER_SCALING_INPUT_COLOR,
                        render,
                    ),
                    (resource(depth, read), abi::BUFFER_DEPTH, render),
                    (resource(motion, read), abi::BUFFER_MOTION_VECTORS, render),
                    (
                        resource(out, plan::LAYOUT_GENERAL),
                        abi::BUFFER_SCALING_OUTPUT_COLOR,
                        output,
                    ),
                ];
                let mut tags: Vec<abi::ResourceTag> = resources
                    .iter_mut()
                    .map(|(r, kind, size)| {
                        abi::ResourceTag::new(
                            r,
                            *kind,
                            abi::VALID_UNTIL_EVALUATE,
                            abi::Extent::sized(*size),
                        )
                    })
                    .collect();
                let mut inputs: Vec<*const abi::BaseStructure> =
                    vec![std::ptr::from_ref(&p.viewport.base)];
                inputs.extend(tags.iter_mut().map(|t| std::ptr::from_ref(&t.base)));
                let mut code = -1;
                submit(dev, pool, |cb| {
                    code = super::super::evaluate(&p, &inputs, cb.as_raw());
                })?;
                drop(p);
                println!(
                    "evaluate {}     {} ({code}), {}x{} -> {}x{}",
                    n + 1,
                    abi::result_name(code),
                    render[0],
                    render[1],
                    output[0],
                    output[1]
                );
                if code != abi::RESULT_OK && code != abi::RESULT_WARN_OUT_OF_VRAM {
                    return Err(format!(
                        "slEvaluateFeature: {} ({code})",
                        abi::result_name(code)
                    ));
                }
            }
            let nonzero = read_back_nonzero(dev, pool, out, bytes)?;
            println!("output         {nonzero} of {} bytes not zero", bytes);
            if nonzero == 0 {
                return Err("DLSS's output is all zero".into());
            }
            Ok(())
        })();
        // SAFETY: the queue is idle (every submission was waited for), and
        // Streamline keeps none of the stand-ins past an evaluation.
        unsafe {
            let _ = d.device_wait_idle();
            d.destroy_command_pool(pool, None);
            for i in &images {
                d.destroy_image_view(i.view, None);
                d.destroy_image(i.image, None);
                d.free_memory(i.memory, None);
            }
        }
        result
    }

    /// The output read back; how many of its bytes are not zero.
    fn read_back_nonzero(
        dev: &Device,
        pool: vk::CommandPool,
        out: &Image,
        bytes: u64,
    ) -> Result<usize, String> {
        let d = &dev.device;
        // SAFETY: a host buffer of our own, written by a copy we wait for,
        // then mapped and read; freed after.
        unsafe {
            let buffer = d
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(bytes)
                        .usage(vk::BufferUsageFlags::TRANSFER_DST),
                    None,
                )
                .map_err(|e| format!("vkCreateBuffer: {e}"))?;
            let req = d.get_buffer_memory_requirements(buffer);
            let ty = memory_type(
                dev,
                req.memory_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .ok_or("no host-visible memory type")?;
            let memory = d
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(ty),
                    None,
                )
                .map_err(|e| format!("vkAllocateMemory: {e}"))?;
            d.bind_buffer_memory(buffer, memory, 0)
                .map_err(|e| format!("vkBindBufferMemory: {e}"))?;
            submit(dev, pool, |cb| {
                let region = vk::BufferImageCopy::default()
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .layer_count(1),
                    )
                    .image_extent(vk::Extent3D {
                        width: out.size[0],
                        height: out.size[1],
                        depth: 1,
                    });
                d.cmd_copy_image_to_buffer(
                    cb,
                    out.image,
                    vk::ImageLayout::GENERAL,
                    buffer,
                    &[region],
                );
            })?;
            let at = d
                .map_memory(memory, 0, bytes, vk::MemoryMapFlags::empty())
                .map_err(|e| format!("vkMapMemory: {e}"))?;
            let data = std::slice::from_raw_parts(at.cast::<u8>(), bytes as usize);
            let nonzero = data.iter().filter(|&&b| b != 0).count();
            d.unmap_memory(memory);
            d.destroy_buffer(buffer, None);
            d.free_memory(memory, None);
            Ok(nonzero)
        }
    }
}
