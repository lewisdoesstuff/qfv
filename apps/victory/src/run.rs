use std::path::Path;

use anyhow::{Context, Result};

use crate::{Console, Unimplemented};

#[cfg(windows)]
pub fn run(
    exe: &Path,
    unimplemented: Unimplemented,
    strict: bool,
    execute: bool,
    console: Console,
) -> Result<()> {
    use std::sync::Arc;
    use victory_hle::{HleResolver, HostPolicy};
    use victory_loader::{BindReport, UnimplementedPolicy, WithTitleDlls};

    // A title that relaunched itself: the old process must be gone first.
    victory_hle::modules::lifecycle::wait_for_previous();
    // Hold a contiguous placeholder below 4 GiB before loading images/Vulkan so
    // the title's 185 MiB 32-bit graphics heap never fails with at=0x0.
    victory_hle::modules::xmem::pre_reserve_low_32bit();
    // And the vk pool window, before anything else in the process takes part of it.
    victory_hle::modules::xmem::pre_reserve_window();
    // The window now, with a status screen until the first flip takes it,
    // and the shaders warmed first when the cache is not warm for this exe
    // (`prewarm`): a cold start never sits silent on a black screen.
    if execute {
        victory_gpu::splash::open("Starting...");
        crate::prewarm::gate(exe);
        victory_gpu::splash::set("Starting the game...", "", None);
        victory_gpu::splash::follow_boot();
    }
    let cfg = victory_core::Config::load()?;
    let original = std::fs::read(exe).with_context(|| format!("reading {}", exe.display()))?;
    let prepared = victory_loader::prepare(&original)?;
    let hash = prepared.original_hash.to_hex();
    match victory_game::identify(&hash) {
        Some(build) => println!("build          {} ({hash})", build.label),
        None => println!("build          unknown ({hash})"),
    }

    let images = cfg.cache_subdir("images")?;
    victory_hle::modules::d3d12x::use_shader_cache(cfg.cache_subdir("shaders")?);
    if execute {
        crate::mods::load_pre_map();
    }
    let image = victory_loader::load(&prepared, &images)?;
    // The program is mapped from the copy `load` wrote: the file's bytes
    // and their patched copy are not read again, and were held for the
    // whole run (two blocks of 114.7 MB each for the title, in
    // physical memory: run 65's memory map).
    drop(prepared);
    drop(original);
    victory_hle::runtime::set_main_image(image.base());
    victory_hle::runtime::set_image_path(image.base(), exe);
    println!(
        "mapped at      {:#x} (preferred {:#x})",
        image.base(),
        image.info().image_base
    );
    let resolver = HleResolver::new(if strict {
        HostPolicy::none()
    } else {
        HostPolicy::default()
    });
    let wanted = |dll: &str| title_dll(&resolver.host, dll);
    let title_dir = exe.parent().unwrap_or(Path::new("."));
    // A missing manifest leaves id 0 and no storage quota.
    let manifest =
        std::fs::read_to_string(title_dir.join("MicrosoftGame.config")).unwrap_or_default();
    let title = victory_hle::runtime::Title::from_manifest(&manifest);
    let storage = cfg.data_subdir(&format!("{:08X}/storage", title.id))?;
    println!(
        "title          {:08X}, storage {} ({} MB)",
        title.id,
        storage.display(),
        title.storage_bytes >> 20
    );
    // The console's fixed drives: the package as `G:`, temporary files `T:`.
    victory_hle::modules::files::mount_at('G', title_dir);
    let temp = cfg.data_subdir(&format!("{:08X}/temp", title.id))?;
    victory_hle::modules::files::mount_at('T', &temp);
    let storage_dir = storage.clone();
    victory_hle::runtime::set_title(victory_hle::runtime::Title { storage, ..title });
    // `VICTORY_CONSOLE=series-s` (or `series-x`) stands for `--console`: the
    // run queue's jobs (`tools/runq`) pass environment variables only. It
    // wins over the flag.
    let console = match std::env::var("VICTORY_CONSOLE").as_deref() {
        Ok("series-s") => Console::SeriesS,
        Ok("series-x") => Console::SeriesX,
        Ok(other) => {
            println!(
                "VICTORY_CONSOLE={other} is no console (series-x, series-s): --console stands"
            );
            console
        }
        Err(_) => console,
    };
    victory_hle::console::set(match console {
        Console::SeriesX => victory_hle::console::Console::SeriesX,
        Console::SeriesS => victory_hle::console::Console::SeriesS,
    });
    println!("console        {}", victory_hle::console::current().name());
    // A `settings.ini` beside the storage folder (the bench kit's console
    // profile) goes into the title's `settings.xml`, which the title reads
    // when it starts. Nothing happens without that file.
    if execute {
        let outcome =
            crate::settings_ini::run(&storage_dir, crate::settings_ini::Overrides::from_env());
        crate::settings_ini::say(&outcome);
        // This run's output size, never the one the title saved last.
        #[cfg(windows)]
        victory_loader::resolution::decide_output(
            victory_hle::console::current() == victory_hle::console::Console::SeriesS,
            crate::settings_ini::output(&outcome),
        );
    }
    // DLSS (`VICTORY_DLSS=1`): Streamline starts before the title's DLLs,
    // the title and the Vulkan device (manual hooking; CUDA's room above
    // the title's window). Nothing happens without the switch.
    let dlss = execute && start_dlss(&image);
    let dlls = victory_loader::load_title_dlls(image.info(), title_dir, &images, &wanted)?;
    for (name, dll) in &dlls {
        println!("title dll      {name} at {:#x}", dll.base());
        victory_hle::runtime::set_image_path(dll.base(), &title_dir.join(name));
    }

    let policy = match unimplemented {
        Unimplemented::Trap => UnimplementedPolicy::Trap,
        Unimplemented::Zero => UnimplementedPolicy::ReturnZero,
    };
    let with_dlls = WithTitleDlls {
        inner: &resolver,
        dlls: &dlls,
    };
    // With DLSS, the title's FidelityFX API goes through ours.
    let with_dlls = victory_hle::modules::fidelityfx::Interpose { inner: &with_dlls };
    let show = |name: &str, report: BindReport| {
        println!(
            "bound          {name}: {} hle, {} host, {} title, {} missing",
            report.hle,
            report.host,
            report.title,
            report.missing.len()
        );
        for m in &report.missing {
            println!("  missing      {}!{}", m.dll, m.symbol);
        }
    };
    for (name, dll) in &dlls {
        show(name, dll.bind_imports(&with_dlls, policy)?);
    }
    let exe_name = exe.file_name().unwrap_or_default().to_string_lossy();
    show(&exe_name, image.bind_imports(&with_dlls, policy)?);
    // The output size and render scale (VICTORY_OUTPUT, VICTORY_RENDER_SCALE,
    // VICTORY_UPSCALER; each off without it).
    #[cfg(windows)]
    if execute {
        let size = image.info().size_of_image as usize;
        // Whether the output arena holds as many copies as the limiter asks.
        let mut arena_sized = false;
        // The bench (VICTORY_BENCH) reads the title's clock words; kept
        // only, nothing read without it.
        victory_gpu::bench::title_image(image.base(), size);
        // Its clock and weather holds (route lines hold-clock/hold-weather):
        // the title's own commands, called after its script runs (four
        // function-table words exchanged; no title instruction changes).
        if victory_gpu::bench::wants_title() {
            let done = victory_gpu::bench::title::check(image.base(), size).and_then(|()| {
                // SAFETY: the image is mapped, its hash is checked inside,
                // and nothing of it has run yet.
                unsafe {
                    victory_loader::after_scripts::install(
                        image.base(),
                        size,
                        hash.as_str(),
                        victory_gpu::bench::title::after_script,
                    )
                }
            });
            victory_gpu::bench::title::said(done);
        }
        let series_s = victory_hle::console::current() == victory_hle::console::Console::SeriesS;
        // The scene this run asks for. One above 2560x1440 needs the title's
        // render pools grown (`VICTORY_LARGE_RENDER_POOLS`); if they are not,
        // it is kept to what the title's own take.
        let scaling = (!dlss).then(victory_loader::resolution::Scaling::from_env);
        let mode = victory_gpu::streamline::mode().filter(|_| dlss);
        let mut large = victory_loader::resolution::output()
            .is_some_and(victory_loader::ultrawide::large_pools_fit);
        // The memory for this output and for the copies the title keeps of
        // it (three with VICTORY_TITLE_BUFFERS, below).
        let heavy_graphics = victory_loader::title_hooks::graphics_preset::wants_heavy_pools();
        if let Some(out) = victory_loader::resolution::output() {
            use victory_loader::output_memory as memory;
            let need = memory::Need {
                out,
                ui: victory_loader::ultrawide::plane_size(out),
                scene: scene(out, series_s, large, scaling, mode),
                series_s,
                copies: victory_gpu::limiter::copies(),
                heavy_graphics,
            };
            // SAFETY: as above.
            unsafe {
                let grown = memory::grow_pools(image.base(), size, &need);
                if heavy_graphics && !grown {
                    eprintln!(
                        "graphics preset: render pools could not be grown; disarming ps5-pro tier upgrade hook"
                    );
                    victory_loader::title_hooks::graphics_preset::refuse_heavy_pools();
                }
                large &= grown;
                match memory::size_arena(image.base(), size, &need) {
                    Ok(()) => arena_sized = true,
                    Err(why) => {
                        println!("output arena   left as it is: {why}");
                    }
                }
            }
        } else if heavy_graphics {
            eprintln!(
                "graphics preset: output size unknown so render pools were not grown; disarming ps5-pro tier upgrade hook"
            );
            victory_loader::title_hooks::graphics_preset::refuse_heavy_pools();
        }
        let scaling = scaling
            .zip(victory_loader::resolution::output())
            .map(|(s, out)| s.fitted(out, series_s, large));
        // SAFETY: the image stays mapped and nothing of it has run yet.
        unsafe { victory_loader::resolution::apply_asked(image.base(), size, scaling) };
        // An output the title was not laid out for (another shape, or below 4K
        // on Series X; `VICTORY_ULTRAWIDE=0` off): the interface, the cameras
        // and the pause map for it.
        // SAFETY: as above.
        unsafe { victory_loader::ultrawide::apply(image.base(), size, series_s) };
        // DLSS: the title renders through its FidelityFX path at the mode's
        // scale (all places or none; DLSS off if not), kept to a scene the
        // title's memory takes.
        if let Some((mode, out)) = mode.zip(victory_loader::resolution::output()) {
            let (ffx_mode, scale) =
                victory_loader::ultrawide::dlss_scale(out, mode.ffx_mode(), mode.scale(), large);
            // SAFETY: the image stays mapped and nothing of it has run yet.
            let done = unsafe {
                victory_loader::resolution::apply_dlss(image.base(), size, ffx_mode, scale)
            };
            if let Err(why) = done {
                victory_gpu::streamline::renderer_refused(&why);
            }
        }
        // Beer RR raw reflections (`VICTORY_DLSS_RR_RAW=1`, default off):
        // full-res RT reflections without the title's spatial/temporal/SSR
        // filtering, only when DLSS Ray Reconstruction is ready at boot.
        // SAFETY: the image stays mapped and nothing of it has run yet.
        let beer_outcome = unsafe {
            victory_loader::beer::arm_at_boot(
                image.base(),
                size,
                victory_gpu::streamline::rr_planned(),
            )
        };
        if beer_outcome == victory_loader::beer::Outcome::Armed {
            victory_gpu::streamline::on_rr_stand_down(|on| {
                if on {
                    victory_loader::beer::turn_raw();
                } else {
                    victory_loader::beer::turn_stock();
                }
            });
        }
        // (Only where the output arena's place was the one known: that build.)
        #[cfg(feature = "diagnostics")]
        if arena_sized {
            pools_used(image.base());
        }
        // SAFETY: the image stays mapped and nothing of it has run yet.
        unsafe { victory_loader::frame_rate::apply_asked(image.base(), size) };
        // The frames that the title waits for a save's memory
        // (VICTORY_PATCH_SAVE_WAIT, on; `=0` off).
        // SAFETY: as above.
        unsafe { victory_loader::save_wait::install_asked(image.base(), size) };
        // Verified live RAGE9 graphics settings for the in-game menu (all 12
        // BLAKE3 anchors checked; automatically disabled on other builds).
        // SAFETY: image stays mapped and no title code has run yet.
        if unsafe { victory_loader::live_settings::verify_and_arm(image.base(), size) } {
            fn map_field(
                f: victory_gpu::menu::RageField,
            ) -> victory_loader::live_settings::LiveField {
                use victory_gpu::menu::RageField as R;
                use victory_loader::live_settings::LiveField as L;
                match f {
                    R::SharpenEnabled => L::SharpenEnabled,
                    R::MotionBlurScale => L::MotionBlurScale,
                    R::SharpenIntensity => L::SharpenIntensity,
                    R::LodScale => L::LodScale,
                    R::TexLodGlobal => L::TexLodGlobal,
                    R::VehicleLodBias => L::VehicleLodBias,
                    R::SmallCull => L::SmallCull,
                    R::MaxTexUpgrades => L::MaxTexUpgrades,
                }
            }
            victory_gpu::menu::register_rage_hooks(victory_gpu::menu::RageLiveHooks {
                read_bool: |f| victory_loader::live_settings::read_bool(map_field(f)),
                write_bool: |f, v| victory_loader::live_settings::write_bool(map_field(f), v),
                read_f32: |f| victory_loader::live_settings::read_f32(map_field(f)),
                write_f32: |f, v| victory_loader::live_settings::write_f32(map_field(f), v),
            });
        }
        // The title's fence busy-wait (VICTORY_OPT_FENCE_WAIT, on for the
        // 1.0.2.1 build unless `=0`/`off`; from ka1qux/clancy-larp, GPL-3.0):
        // it sleeps on the fence word, woken by our fence stores.
        victory_gpu::fence_wait::install(
            hash.as_str(),
            image.base(),
            size,
            |target, entry, rip_relative, hook, original| {
                // SAFETY: the image is mapped, the site is for its hash (the
                // entry bytes are compared before anything is written), and
                // nothing of it has run yet; the hook has the wait's ABI.
                unsafe {
                    victory_loader::streamed_wcheap_hooks::detour(
                        target,
                        entry,
                        rip_relative,
                        hook,
                        original,
                    )
                }
            },
        );
        // The title's static descriptor free list (VICTORY_OPT_DESC_FREELIST,
        // Track 2a, on for the 1.0.2.1 build unless `=0`/`off`): its links
        // kept out of the guarded descriptor heap (run 2414: all 86,693
        // `fault_desc_heap` faults were its link stores). All three sites or
        // none; the code reaching them is compared first too.
        if victory_gpu::desc_freelist::wanted() {
            match victory_gpu::desc_freelist::sites(hash.as_str()) {
                None => victory_gpu::desc_freelist::said("no sites for this build"),
                Some(sites) => {
                    // SAFETY: the image is mapped and nothing of it has run yet.
                    match unsafe { victory_gpu::desc_freelist::check_extra(image.base(), size) } {
                        Err(why) => victory_gpu::desc_freelist::said(&why),
                        Ok(()) => {
                            use victory_loader::mips_tex_hooks as hooks;
                            let replaces: Vec<hooks::Replace> = sites
                                .into_iter()
                                .map(|r| hooks::Replace {
                                    name: r.name,
                                    rva: r.rva,
                                    entry: r.entry,
                                    hook: r.hook,
                                })
                                .collect();
                            // SAFETY: the image is mapped, every site's bytes are
                            // compared before anything is written, nothing of it has
                            // run yet, and each hook has its function's ABI.
                            match unsafe { hooks::install(image.base(), size, &replaces, &[]) } {
                                Ok(_) => victory_gpu::desc_freelist::installed(),
                                Err(hooks::Refused::Partial(name, rva)) => panic!(
                                    "desc freelist: {name} at title+{rva:#x} not patched after others \
                                     were: the list would be half replaced"
                                ),
                                Err(e) => victory_gpu::desc_freelist::said(&format!(
                                    "not installed: {e:?}"
                                )),
                            }
                        }
                    }
                }
            }
        } else {
            victory_gpu::desc_freelist::said("VICTORY_OPT_DESC_FREELIST=0");
        }
        // The title's two dynamic descriptor-table builders (Track 2a part B;
        // VICTORY_VK_DESC_RING_HOOK_VERIFY / VICTORY_VK_DESC_RING_NO_WW, both
        // off: nothing put in): each table's pages marked after it is filled,
        // for the descriptor sync of the ring overlap. Both builders' code and
        // calls are compared before anything is written.
        victory_gpu::desc_ring_hook::install(
            hash.as_str(),
            image.base(),
            size,
            |target, entry, rip_relative, hook, original| {
                // SAFETY: the image is mapped, the sites are for its hash
                // (the displaced bytes are compared before anything is
                // written), and nothing of it has run yet; each hook has its
                // builder's ABI.
                unsafe {
                    victory_loader::streamed_wcheap_hooks::detour(
                        target,
                        entry,
                        rip_relative,
                        hook,
                        original,
                    )
                }
            },
        );
        // The title's ray-tracing structure memory (Wave H16b, on for the
        // 1.0.2.1 build under hardware RT unless VICTORY_VK_RT_FREE_HOOK /
        // VICTORY_VK_RT_RANGE_EVICT `=0`/`off`; from ka1qux/clancy-larp,
        // GPL-3.0): `xmem_free_bvh` evicts the host structures in what it
        // frees, and a BLAS build knows the arena range it owns.
        victory_gpu::bvh_mem::install(
            hash.as_str(),
            image.base(),
            size,
            |target, entry, rip_relative, hook, original| {
                // SAFETY: the image is mapped, the sites are for its hash
                // (the entry bytes are compared before anything is written),
                // and nothing of it has run yet; each hook has its
                // function's ABI.
                unsafe {
                    victory_loader::streamed_wcheap_hooks::detour(
                        target,
                        entry,
                        rip_relative,
                        hook,
                        original,
                    )
                }
            },
        );
        // Streamed textures' engine hooks (VICTORY_VK_MIPS_HOOKS, default on
        // for the 1.0.2.1 build under vk; ported from larp, GPL-3.0): the
        // title's mip streaming and loaded textures served under handles.
        // All sites or none; with none the generic guarded path stays.
        if victory_gpu::mips_hooks::wanted(hash.as_str())
            && let Some((replaces, calls)) = victory_gpu::mips_hooks::sites(hash.as_str())
        {
            use victory_loader::mips_tex_hooks as hooks;
            let replaces: Vec<hooks::Replace> = replaces
                .into_iter()
                .map(|r| hooks::Replace {
                    name: r.name,
                    rva: r.rva,
                    entry: r.entry,
                    hook: r.hook,
                })
                .collect();
            let calls: Vec<hooks::Retarget> = calls
                .into_iter()
                .map(|c| hooks::Retarget {
                    name: c.name,
                    rva: c.rva,
                    bytes: c.bytes,
                    hook: c.hook,
                })
                .collect();
            // SAFETY: the image is mapped, its hash is the table's, and
            // nothing of it has run yet.
            let done = unsafe { hooks::install(image.base(), size, &replaces, &calls) };
            match done {
                Ok(n) => {
                    // (Index 0 when the OS gave the title slot 0: its loads
                    // were left as they are.)
                    let tls_index = victory_loader::title_tls_index().unwrap_or(0);
                    victory_gpu::mips_hooks::installed(hash.as_str(), image.base(), tls_index);
                    victory_gpu::mips_hooks::said(&format!("{n} sites patched"));
                }
                Err(hooks::Refused::Partial(name, rva)) => panic!(
                    "mips hooks: {name} at title+{rva:#x} not patched after others were: streamed textures \
                     would be half replaced"
                ),
                Err(e) => victory_gpu::mips_hooks::said(&format!("not installed: {e:?}")),
            }
        }
        // The graphics-heap feed's hook (VICTORY_VK_HEAP_FEED=1 or
        // VICTORY_VK_HEAP_CHECK=1): the title's GPU page-pool bump allocator
        // announces each range it hands out.
        if victory_gpu::heap_feed::wanted() {
            let (head, slots, mask) = victory_gpu::heap_feed::ring_addrs();
            // SAFETY: as above; the ring is a process-lifetime static.
            let done = unsafe {
                victory_loader::heap_feed_hook::install(image.base(), size, head, slots, mask)
            };
            victory_gpu::heap_feed::said(
                victory_loader::heap_feed_hook::BUMP.what,
                &format!("{done:?}"),
            );
            // The pool's second bump (16-byte aligned; run 1632's missed
            // descriptor slots).
            // SAFETY: as above.
            let done = unsafe {
                victory_loader::heap_feed_hook::install_bump16(
                    image.base(),
                    size,
                    head,
                    slots,
                    mask,
                )
            };
            victory_gpu::heap_feed::said(
                victory_loader::heap_feed_hook::BUMP16.what,
                &format!("{done:?}"),
            );
            // Each fresh page's 0x18-byte header (the bumps never hand it
            // out; VICTORY_VK_HEAP_FEED_PAGE=whole: the page whole), in both
            // contexts' page takes.
            let whole = victory_gpu::heap_feed::page_whole();
            for site in [
                &victory_loader::heap_feed_hook::TAKE_GFX,
                &victory_loader::heap_feed_hook::TAKE_COMPUTE,
            ] {
                // SAFETY: as above.
                let done = unsafe {
                    victory_loader::heap_feed_hook::install_take(
                        image.base(),
                        size,
                        site,
                        head,
                        slots,
                        mask,
                        whole,
                    )
                };
                victory_gpu::heap_feed::said(site.what, &format!("{done:?}"));
            }
            // The pool's globals, for the check's page offsets.
            victory_gpu::heap_feed::set_pool_globals(
                image.base() + victory_loader::heap_feed_hook::POOL_BASE,
                image.base() + victory_loader::heap_feed_hook::PAGE_SIZE,
                image.base() + victory_loader::heap_feed_hook::POOL_TOTAL,
            );
            // The ring's parts (the check's report by part) and the frame
            // ring's tables (where in it a miss lies).
            {
                use victory_loader::heap_feed_hook as h;
                let at = |o: usize| image.base() + o;
                victory_gpu::heap_feed::set_split_globals(
                    h::SPLIT_BASES.map(at),
                    h::SPLIT_SIZES.map(at),
                );
                victory_gpu::heap_feed::set_ring_tables(victory_gpu::heap_feed::RingTables {
                    slot_bases: at(h::KIND_SLOT_BASES),
                    slots: at(h::KIND_SLOTS),
                    slot_size: at(h::KIND_SLOT_SIZE),
                    kinds: h::KINDS,
                    blocks: h::RING_BLOCKS
                        .iter()
                        .map(|b| victory_gpu::heap_feed::RingBlockAt {
                            base: at(b.base),
                            // 0: init keeps no size.
                            size: if b.size == 0 { 0 } else { at(b.size) },
                            size_u64: b.size_u64,
                            name: b.name,
                        })
                        .collect(),
                    ready: at(h::RING_READY),
                    objs: at(h::RING_OBJS),
                    obj_count: at(h::RING_OBJ_COUNT),
                    obj_fields: h::OBJ_FIELDS,
                });
            }
            // VICTORY_VK_HEAP_FEED_COVER=ring: the frame-ring allocator
            // announces what it hands out of the 0x2404 and 0x2004 splits
            // (the title's write-backs feed the ring through the write-back
            // hook below, VICTORY_CLWB_HOOK).
            if victory_gpu::heap_feed::ring_wanted() {
                // SAFETY: as above.
                let done = unsafe {
                    victory_loader::heap_feed_hook::install_kind(
                        image.base(),
                        size,
                        head,
                        slots,
                        mask,
                    )
                };
                victory_gpu::heap_feed::said_ring(
                    victory_loader::heap_feed_hook::KIND_EXIT.what,
                    &format!("{done:?}"),
                );
            }
        }
        // The title's cache write-backs (VICTORY_CLWB_HOOK, on): the heap
        // feed's ring cover takes the graphics ring's writes from them.
        if victory_gpu::writeback::on() {
            let site = victory_loader::resolution::Site {
                at: victory_gpu::writeback::HELPER,
                what: "the title's write-back helper (clwb by line)",
                bytes: &victory_gpu::writeback::HELPER_BYTES,
            };
            let code = victory_gpu::writeback::entry_code();
            // SAFETY: as above.
            let done =
                unsafe { victory_loader::resolution::write(image.base(), size, &site, &code) };
            victory_gpu::writeback::said_hooked(&format!("{done:?}"));
            // Its loops inlined in one function, five.
            for (i, &(at, _, bytes)) in victory_gpu::writeback::INLINED.iter().enumerate() {
                let site = victory_loader::resolution::Site {
                    at,
                    what: "a write-back loop inlined (clwb by line)",
                    bytes,
                };
                let code = victory_gpu::writeback::inlined_code(i);
                // SAFETY: as above.
                let done =
                    unsafe { victory_loader::resolution::write(image.base(), size, &site, &code) };
                victory_gpu::writeback::said_hooked(&format!("inlined {i} at {at:#x}: {done:?}"));
            }
        }
        // The title's statements of final memory (streamed chunks, the
        // write-combined heap; VICTORY_VK_STREAMED_FINALS / _WCHEAP_FINALS).
        victory_hle::modules::xmem::finals::install(image.base(), size, hash.as_str());
        victory_gpu::limiter::note_base(image.base());
        // The title's frame-latency limiter (VICTORY_TITLE_FRAMES; a
        // measurement).
        if victory_gpu::limiter::wanted() {
            let site = victory_loader::resolution::Site {
                at: victory_gpu::limiter::AT,
                what: "the title's frame-latency limiter",
                bytes: &victory_gpu::limiter::BYTES,
            };
            let code = victory_gpu::limiter::entry_code(image.base());
            // SAFETY: as above.
            let done =
                unsafe { victory_loader::resolution::write(image.base(), size, &site, &code) };
            victory_gpu::limiter::said(&format!("{done:?}"));
        }
        // With it, the title's own triple buffering (VICTORY_TITLE_BUFFERS).
        // Every read of the count, so the arrays and the wrap agree.
        if victory_gpu::limiter::buffers_wanted() && !arena_sized {
            println!(
                "limiter        two copies kept: the output arena could not be sized for three"
            );
        } else if victory_gpu::limiter::buffers_wanted() {
            for (i, &(at, bytes, code)) in victory_gpu::limiter::BUFFER_SITES.iter().enumerate() {
                let site = victory_loader::resolution::Site {
                    at,
                    what: "the title's per-frame copy count",
                    bytes,
                };
                // SAFETY: as above.
                let done =
                    unsafe { victory_loader::resolution::write(image.base(), size, &site, code) };
                victory_gpu::limiter::said_buffers(i, &format!("{done:?}"));
            }
            // reaudit's hang candidates, each by its own switch (off).
            for &(at, bytes, code, switch) in &victory_gpu::limiter::HANG_SITES {
                if std::env::var_os(switch).is_none_or(|v| v == "0") {
                    continue;
                }
                let site = victory_loader::resolution::Site {
                    at,
                    what: "a 3-frame hang candidate (reaudit §3.4)",
                    bytes,
                };
                // SAFETY: as above.
                let done =
                    unsafe { victory_loader::resolution::write(image.base(), size, &site, code) };
                victory_gpu::limiter::said_hang(switch, at, &format!("{done:?}"));
            }
            // And its waits of two frames on the frame counter: three.
            for (i, &(at, bytes, code)) in victory_gpu::limiter::AGE_SITES.iter().enumerate() {
                let site = victory_loader::resolution::Site {
                    at,
                    what: "a two-frame wait on the title's frame counter",
                    bytes,
                };
                // SAFETY: as above.
                let done =
                    unsafe { victory_loader::resolution::write(image.base(), size, &site, code) };
                victory_gpu::limiter::said_ages(i, &format!("{done:?}"));
            }
        }
        // The title's flag stores that change nothing, left out
        // (VICTORY_SKIP_SAME_STORES; reaudit/pool-writer-2026-11-30.md).
        if victory_gpu::samestores::wanted()
            && let Some(codes) = victory_gpu::samestores::patches(image.base(), size)
        {
            for (i, (s, code)) in victory_gpu::samestores::SITES.iter().zip(codes).enumerate() {
                let site = victory_loader::resolution::Site {
                    at: s.at,
                    what: "a title flag store (checked before it is made)",
                    bytes: s.bytes,
                };
                // SAFETY: as above.
                let done =
                    unsafe { victory_loader::resolution::write(image.base(), size, &site, &code) };
                victory_gpu::samestores::said(i, &format!("{done:?}"));
            }
        }
        // Map data registered without a loader object (its bytes did not
        // parse) is skipped at placement and activation instead of faulting
        // at +0x7b619c; the warnings tell H1 from H2
        // (VICTORY_PATCH_MAPDATA_GUARD, on; `=0` off).
        // SAFETY: as above; the build, its functions and the sites' bytes
        // are checked before anything is written.
        unsafe { victory_loader::mapdata_guard::install_asked(image.base(), size, hash.as_str()) };
        // Hooks in the title's own calls, for speed (docs/title-hooks.md;
        // those that keep the picture are on, VICTORY_TITLE_HOOKS=0 leaves
        // them out; those that lower detail need their own switch).
        // SAFETY: as above; the build, and every place's bytes, are checked
        // before anything is written.
        unsafe {
            victory_loader::title_hooks::install_asked(
                image.base(),
                size,
                hash.as_str(),
                victory_gpu::ab_switched,
            )
        };
        if victory_loader::title_hooks::wave_shadow::wanted() {
            victory_gpu::on_texture_landed(victory_loader::title_hooks::wave_shadow::landed);
        }
        if victory_loader::title_hooks::vram_budget::wanted() {
            use victory_loader::title_hooks::vram_budget::{Reading, reading};
            victory_gpu::on_card_memory(|f| {
                reading(f.map(|f| Reading {
                    demoted: f.demoted,
                    room: f.room,
                    capacity: f.capacity,
                }));
            });
        }
        // Wave D: the title's lock and job-queue pop spin politely
        // (VICTORY_TITLE_SPINFIX, on; tequila 6995186). Last, after every
        // other patch: each site is checked by its functions' hashes.
        // SAFETY: as above.
        let _ = unsafe { victory_loader::spin_fixes::install(image.base(), size) };
        // uProf-guided title spin-lock fixes (default ON; VICTORY_UPROF_SPIN_FIXES=0 off):
        // +0x4b40 lock_mutex TTAS and +0x4f2ab2f cmpxchg16b ring spin TTAS+pause.
        // SAFETY: as above; non-overlapping with title_hooks, peng_cpu, enginehook_cpu, and hybrid_cpu_heaps.
        let _ = unsafe { victory_loader::uprof_spins::install_asked(image.base(), size) };
        // PengVIn 0.3.1 / Bedrock title binary CPU patches
        // (VICTORY_PENG_CPU=0 turns all off; individual VICTORY_PENG_*=0 toggles).
        victory_loader::peng_cpu::rage9_draw_hooks::register(victory_gpu::list::rage9_emit);
        victory_loader::peng_cpu::rage9_draw_hooks::register_drain_flag(
            victory_gpu::list::set_rage9_pending_list,
        );
        victory_gpu::list::register_rage9_drain(
            victory_loader::peng_cpu::rage9_draw_hooks::rage9_drain,
        );
        // SAFETY: as above; non-overlapping with spin_fixes and title_hooks.
        unsafe { victory_loader::peng_cpu::install_asked(image.base(), size, hash.as_str()) };
        // EngineHook v3.3.0 CPU/GPU hooks (SavageCore/EngineHook a0f91fcef, GPL-3.0-or-later).
        // VICTORY_ENGINEHOOK_CPU=0 turns all off; individual VICTORY_EH_*=0 toggles.
        // Runs after title_hooks so first_list defers to phase-order when installed.
        // SAFETY: as above; every site verified against retail 1.0.2.1 bytes before writing.
        unsafe { victory_loader::enginehook_cpu::install_asked(image.base(), size, hash.as_str()) };
        // Hybrid No-UMA Layer B1: pure-CPU allocations off xmem/write-watch/page pool
        // (VICTORY_HYBRID_CPU_HEAPS=0 turns all off; individual VICTORY_HYBRID_*=0 toggles).
        // SAFETY: as above; non-overlapping with spin_fixes, title_hooks, peng_cpu, and enginehook_cpu.
        unsafe {
            victory_loader::hybrid_cpu_heaps::install_asked(image.base(), size, hash.as_str())
        };
        // Hybrid No-UMA Layer B3: Class-A and TxdStore Class-B streamed chunks on
        // plain VirtualAlloc with post-upload 4 KiB MEM_DECOMMIT
        // (VICTORY_HYBRID_STREAMED_CHUNKS=0 off; VICTORY_HYBRID_STREAMED_TXD=0 keeps TxdStore on xmem).
        // SAFETY: as above; non-overlapping with all hooks above.
        if unsafe {
            victory_loader::hybrid_streamed_chunks::install_asked(image.base(), size, hash.as_str())
        } {
            victory_hle::modules::xmem::hybrid_geom::register_loader_hooks();
            victory_gpu::mips_hooks::set_on_loaded_uploaded(
                victory_loader::hybrid_streamed_chunks::decommit_range,
            );
        }
        // True 1:1 direct mouse look hook (`VICTORY_MOUSE_HOOK=0` falls back to
        // legacy stick emulation; skipped automatically in bench mode).
        // SAFETY: as above; build hash and exact prologue checked before writing.
        unsafe { victory_hle::modules::mouselook::install(image.base(), hash.as_str()) };
        // Live auto-switching KB/M <-> Xbox <-> PlayStation button prompts
        // (`VICTORY_LIVE_PROMPTS=0` falls back to static `VICTORY_PROMPTS`).
        // SAFETY: as above; build hash, bounds, and exact prologue checked before writing.
        unsafe { victory_hle::modules::live_prompts::install(image.base(), size, hash.as_str()) };
    }
    if !execute {
        println!("not executing (pass --execute to start the title)");
        return Ok(());
    }
    victory_loader::report_crashes();
    victory_loader::log_crashes_to(temp.with_file_name("crashes.log"));
    victory_hle::runtime::use_console_timers();
    #[cfg(feature = "diagnostics")]
    diagnostics(&image, &cfg);
    let late = LateDlls {
        host: resolver.host.clone(),
        title_dir: title_dir.to_owned(),
        cache_dir: images,
        policy,
        mapped: std::sync::Mutex::new(dlls.clone()),
        lock: LoaderLock::default(),
    };
    victory_hle::runtime::set_title_dll_loader(Box::new(move |file| {
        late.load(file, show).map_err(|e| format!("{e:#}"))
    }));
    // Post-map, pre-entry mods: ScriptHookVI / ViceHook SDKs, *.asi plugins,
    // and VictoryModInit / VertexModInit callbacks.
    crate::mods::load_post_map(image.base(), hash.as_str());
    // SAFETY: imports are bound; from here on we run title code.
    let main = unsafe { Arc::new(image).spawn_main(dlls)? };
    let code = main
        .join()
        .map_err(|_| anyhow::anyhow!("title main thread panicked"))??;
    println!("title exited with {code}");
    Ok(())
}

/// The debugging aids (README): scheduled stack dumps, watched values and
/// memory saved on a crash.
#[cfg(all(windows, feature = "diagnostics"))]
fn diagnostics(image: &victory_loader::LoadedImage, cfg: &victory_core::Config) {
    victory_loader::dump_stacks_on_schedule();
    victory_hle::modules::audio::capture::start();
    watch(image.base(), image.info().size_of_image as usize);
    // Debugging aid: `VICTORY_CRASH_SAVE=<rva>:<len>,...` (hex) writes those
    // title ranges to `crash-<rva>.bin` in the cache dir on a crash.
    let size = image.info().size_of_image as usize;
    let ranges = std::env::var("VICTORY_CRASH_SAVE").unwrap_or_default();
    let hex = |s: &str| usize::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
    victory_loader::save_on_crash(
        ranges
            .split(',')
            .filter_map(|r| r.split_once(':'))
            .filter_map(|(rva, len)| Some((hex(rva)?, hex(len)?)))
            .filter(|&(rva, len)| rva.checked_add(len).is_some_and(|end| end <= size))
            .map(|(rva, len)| {
                let file = cfg.cache_dir.join(format!("crash-{rva:x}.bin"));
                (image.base() + rva, len, file)
            })
            .collect(),
    );
}

/// Debugging aid: `VICTORY_WATCH=<rva>,...` (hex) logs the u32 at each
/// title+rva whenever it changes, polled every 5 ms (an engine's state, say).
#[cfg(all(windows, feature = "diagnostics"))]
fn watch(base: usize, size: usize) {
    let Ok(list) = std::env::var("VICTORY_WATCH") else {
        return;
    };
    let rvas: Vec<usize> = list
        .split(',')
        .filter_map(|r| usize::from_str_radix(r.trim().trim_start_matches("0x"), 16).ok())
        .filter(|&rva| rva + 4 <= size)
        .collect();
    std::thread::spawn(move || {
        let mut seen = vec![None; rvas.len()];
        loop {
            for (&rva, seen) in rvas.iter().zip(&mut seen) {
                // SAFETY: four bytes inside the mapped image, checked above.
                let value = unsafe { ((base + rva) as *const u32).read_volatile() };
                if *seen != Some(value) {
                    eprintln!("VIctory: title+{rva:#x} = {value:#x}");
                    *seen = Some(value);
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    });
}

/// `VICTORY_DLSS=1`: Streamline started for Vulkan (`victory_gpu::streamline`),
/// at a mode the title has room for: DLAA (a full-size scene) only on Series X,
/// above 2560x1440 only where its render pools can be grown for it. False
/// without the switch or when DLSS cannot start (said why); the title then renders as before.
#[cfg(windows)]
fn start_dlss(image: &victory_loader::LoadedImage) -> bool {
    use victory_gpu::streamline;
    let mut asked = match streamline::Asked::from_env() {
        Ok(asked) => asked,
        Err(why) => {
            eprintln!("VIctory: {why}; DLSS is off");
            return false;
        }
    };
    if !asked.dlss {
        return false;
    }
    let series_s = victory_hle::console::current() == victory_hle::console::Console::SeriesS;
    let full_size_fits = !series_s
        && victory_loader::resolution::output().is_some_and(|out| full_size_scene_fits(image, out));
    asked.fit(series_s, full_size_fits);
    streamline::init(&asked)
}

/// Whether a Series X scene of the output's full size fits: in the title's own
/// memory, or in render pools that can be grown for it.
#[cfg(windows)]
fn full_size_scene_fits(image: &victory_loader::LoadedImage, out: (u32, u32)) -> bool {
    use victory_loader::{output_memory as memory, ultrawide};
    let need = memory::Need {
        out,
        ui: ultrawide::plane_size(out),
        scene: out,
        series_s: false,
        copies: 2,
        heavy_graphics: false,
    };
    ultrawide::full_size_fits(out)
        || ultrawide::large_pools_fit(out)
            // SAFETY: the image is mapped.
            && unsafe { memory::can_grow(image.base(), image.info().size_of_image as usize, &need) }
}

/// The scene this run asks for at an output of `out`: DLSS's at `mode`, else
/// `scaling`'s.
#[cfg(windows)]
fn scene(
    out: (u32, u32),
    series_s: bool,
    large: bool,
    scaling: Option<victory_loader::resolution::Scaling>,
    mode: Option<victory_gpu::streamline::Mode>,
) -> (u32, u32) {
    use victory_loader::ultrawide;
    if let Some(m) = mode {
        let (_, scale) = ultrawide::dlss_scale(out, m.ffx_mode(), m.scale(), large);
        return ultrawide::scene_size(out, scale);
    }
    scaling
        .unwrap_or_default()
        .fitted(out, series_s, large)
        .scene(out, series_s)
}

/// Logs how full the title's render target heap and alias pool have been,
/// each time either has grown by 16 MB (the heap looked at every quarter
/// second, the pool every five).
#[cfg(all(windows, feature = "diagnostics"))]
fn pools_used(base: usize) {
    use victory_loader::output_memory as memory;
    std::thread::spawn(move || {
        let (mut heap, mut alias, mut said) = ((0, 0), (0, 0), (0, 0));
        for tick in 0..=u32::MAX {
            // SAFETY: the image stays mapped; the caller checked its build.
            unsafe {
                if let Some((size, used)) = memory::heap_use(base) {
                    heap = (size >> 20, heap.1.max(used >> 20));
                }
                if tick % 20 == 0
                    && let Some((n, table)) = memory::alias_pages(base)
                {
                    let used = victory_hle::modules::xmem::pages_touched(table, n);
                    alias = (n >> 4, alias.1.max(used >> 4));
                }
            }
            if heap.1 >= said.0 + 16 || alias.1 >= said.1 + 16 {
                said = (heap.1, alias.1);
                memory::say_used(heap, alias);
            }
            std::thread::sleep(std::time::Duration::from_millis(250));
        }
    });
}

/// DLLs the host or our runtime provide are never taken from the title.
#[cfg(windows)]
fn title_dll(host: &victory_hle::HostPolicy, dll: &str) -> bool {
    !host.allows(dll) && !victory_hle::registry().iter().any(|m| m.serves(dll))
}

/// Title DLLs the title loads itself (`LoadLibrary`) that nothing imports,
/// e.g. The title's upscaler behind its FidelityFX loader.
#[cfg(windows)]
struct LateDlls {
    host: victory_hle::HostPolicy,
    title_dir: std::path::PathBuf,
    cache_dir: std::path::PathBuf,
    policy: victory_loader::UnimplementedPolicy,
    /// Every title DLL mapped so far, to bind new ones against.
    mapped: std::sync::Mutex<Vec<(String, victory_loader::LoadedImage)>>,
    lock: LoaderLock,
}

#[cfg(windows)]
impl LateDlls {
    /// Every `LoadLibrary` of the title comes here first. Returns a title
    /// image called `file`, mapping it and the title DLLs it needs first,
    /// binding them and running their `DllMain` on the calling thread, as
    /// the Windows loader would; `None` if `file` is no title image.
    fn load(
        &self,
        file: &str,
        show: impl Fn(&str, victory_loader::BindReport),
    ) -> Result<Option<usize>> {
        use victory_hle::runtime::{forget_image, image_named, set_image_path};
        // Waits while another thread initialises a DLL; a `DllMain` that
        // loads another DLL re-enters.
        self.lock.hold(|| {
            if let Some(base) = image_named(file) {
                return Ok(Some(base));
            }
            let new = {
                let mut mapped = self.mapped.lock().unwrap_or_else(|e| e.into_inner());
                let wanted = |dll: &str| title_dll(&self.host, dll) && image_named(dll).is_none();
                let new = victory_loader::load_title_dll(
                    file,
                    &self.title_dir,
                    &self.cache_dir,
                    &wanted,
                )?;
                let hle = victory_hle::HleResolver::new(self.host.clone());
                let old = victory_loader::WithTitleDlls {
                    inner: &hle,
                    dlls: &mapped,
                };
                let resolver = victory_loader::WithTitleDlls {
                    inner: &old,
                    dlls: &new,
                };
                let resolver = victory_hle::modules::fidelityfx::Interpose { inner: &resolver };
                for (name, dll) in &new {
                    println!(
                        "title dll      {name} at {:#x} (loaded by the title)",
                        dll.base()
                    );
                    show(name, dll.bind_imports(&resolver, self.policy)?);
                    set_image_path(dll.base(), &self.title_dir.join(name));
                }
                // Visible before their `DllMain`s run, which may load more.
                mapped.extend(new.iter().cloned());
                new
            };
            let failed = new.iter().enumerate().find_map(|(i, (name, dll))| {
                // SAFETY: bound above, dependencies attached first.
                let attached = unsafe { dll.attach() };
                attached
                    .err()
                    .map(|e| (i, e.context(format!("attaching {name}"))))
            });
            let Some((i, error)) = failed else {
                return Ok(new.last().map(|(_, dll)| dll.base()));
            };
            // As `LoadLibrary` does when a `DllMain` fails: detach what this
            // load attached (the failed one too) and unmap all of it.
            let bases: Vec<_> = new.iter().map(|(_, d)| d.base()).collect();
            self.mapped
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|(_, d)| !bases.contains(&d.base()));
            for (_, done) in new[..=i].iter().rev() {
                // SAFETY: attached (or failing to) on this thread just now.
                unsafe { done.detach() };
            }
            for (_, dll) in new {
                forget_image(dll.base());
                // SAFETY: detached, and no title code holds it yet.
                unsafe { dll.unload() };
            }
            Err(error)
        })
    }
}

/// The Windows loader lock's shape: one thread at a time, re-entered by
/// the thread that holds it.
#[cfg(windows)]
#[derive(Default)]
struct LoaderLock {
    owner: std::sync::Mutex<(Option<std::thread::ThreadId>, usize)>,
    free: std::sync::Condvar,
}

#[cfg(windows)]
impl LoaderLock {
    fn hold<T>(&self, f: impl FnOnce() -> T) -> T {
        let me = std::thread::current().id();
        let lock = || self.owner.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut owner = lock();
            while owner.0.is_some_and(|o| o != me) {
                owner = self.free.wait(owner).unwrap_or_else(|e| e.into_inner());
            }
            *owner = (Some(me), owner.1 + 1);
        }
        let result = f();
        let mut owner = lock();
        owner.1 -= 1;
        if owner.1 == 0 {
            owner.0 = None;
            self.free.notify_one();
        }
        result
    }
}

#[cfg(all(test, windows))]
mod tests {
    use std::sync::{Arc, Mutex};

    #[test]
    fn loader_lock_is_reentrant_and_exclusive() {
        let lock = Arc::new(super::LoaderLock::default());
        assert_eq!(lock.hold(|| lock.hold(|| 7)), 7);
        let order = Arc::new(Mutex::new(Vec::new()));
        let other = lock.hold(|| {
            let (theirs, their_order) = (lock.clone(), order.clone());
            let other = std::thread::spawn(move || {
                theirs.hold(|| their_order.lock().unwrap().push(2));
            });
            std::thread::sleep(std::time::Duration::from_millis(50));
            order.lock().unwrap().push(1);
            other
        });
        other.join().unwrap();
        assert_eq!(*order.lock().unwrap(), [1, 2]);
    }
}

#[cfg(not(windows))]
pub fn run(_: &Path, _: Unimplemented, _: bool, _: bool, _: Console) -> Result<()> {
    anyhow::bail!("running titles requires Windows")
}
