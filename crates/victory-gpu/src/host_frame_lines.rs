//! The frame-rate lines (`Meter::frame`: what is said every second), out of `host.rs` for its size.

use super::*;

impl Meter {
    /// Counts a presented frame.
    pub(super) fn frame(&mut self, hwnd: HWND) {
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
        crate::fpsbox::set(fps);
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
        let dropped = crate::draw::take_dropped() as f64 / frames;
        let indirect = crate::list::take_indirect() as f64 / frames;
        let mesh_largest = MESH_GROUPS[0].swap(0, Ordering::Relaxed);
        let mesh_groups = MESH_GROUPS[1].swap(0, Ordering::Relaxed) as f64 / frames;
        tracing::info!(
            "indirect mesh dispatches: the largest group count asked for {mesh_largest} (run: at most 65535), {mesh_groups:.0} groups asked per frame"
        );
        let compute_widest = COMPUTE_GROUPS[0].swap(0, Ordering::Relaxed);
        let compute_cut = COMPUTE_GROUPS[1].swap(0, Ordering::Relaxed) as f64 / frames;
        // Names, once, each program that asks for more (`indirect_split`).
        crate::indirect_split::report();
        tracing::info!(
            "indirect compute dispatches: the largest group count in x asked for {compute_widest} (one dispatch: at most 65535), {compute_cut:.1} records per frame asked for more: {}",
            if crate::indirect_split::on() {
                "run in parts (VICTORY_INDIRECT_SPLIT)"
            } else {
                "cut to that (VICTORY_INDIRECT_SPLIT=0)"
            }
        );
        {
            let [texture_us, slots] =
                [0, 1].map(|i| crate::draw::HEAP_PASS_PARTS[i].swap(0, Ordering::Relaxed));
            tracing::info!(
                "the pass over the heap per frame (the frame line's \"heap buffers ... ms\" is both parts): {:.1} ms in its                  pass over textures picked by index; {:.0} buffer slots looked at by its pass over buffer views",
                texture_us as f64 / 1e3 / frames,
                slots as f64 / frames
            );
        }
        crate::indirect_hoist::places_line(frames);
        #[cfg(feature = "diagnostics")]
        tracing::info!("{}", crate::indirect_hoist::line(frames));
        crate::descriptor::host::slots_line(frames);
        tracing::info!("{}", crate::queue::cross_line(frames));
        crate::gpu_class::apply();
        crate::alias_targets::line(frames);
        crate::resource::cast_line(frames);
        {
            let [busy, detiling, lists, shown, again, left] =
                std::array::from_fn::<f64, 6, _>(|i| {
                    crate::heap_worker::STATS[i].swap(0, Ordering::Relaxed) as f64 / frames
                });
            if busy > 0.0 {
                tracing::info!(
                    "textures picked by index, their own thread (VICTORY_HEAP_WORKER), per frame: {:.1} ms at work, of them {:.1} detiling; \
                     {lists:.1} lists, {shown:.0} slots shown, {again:.1} written again before, {left:.1} textures left to the submission",
                    busy / 1e6,
                    detiling / 1e6
                );
            }
        }
        crate::shadow::exact_line(frames);
        crate::descriptor::sync_line(frames);
        crate::list_defer::line(frames);
        crate::ecl_async::line(frames);
        crate::watch::free_line(frames);
        crate::push::line(frames);
        #[cfg(feature = "diagnostics")]
        crate::upload_watch::line(frames);
        #[cfg(feature = "diagnostics")]
        {
            let visited =
                crate::host::CURRENT_VISITED.swap(0, std::sync::atomic::Ordering::Relaxed);
            if visited > 0 {
                tracing::info!(
                    "title copies per frame: {:.0} entries of the copies kept current looked at by their cuts (Batch::title_wrote's retain)",
                    visited as f64 / frames
                );
            }
        }
        crate::list::lazy_line(frames);
        // C6's holders: the host lists alive by where they were made, every
        // tenth frame line.
        #[cfg(feature = "diagnostics")]
        crate::host::alive_by_site_line(10);
        late_line(frames);
        super::pipe::line(frames);
        super::sweep_thread::line(frames);
        crate::home_copies::line(frames);
        crate::barrier_census::line(frames);
        crate::ei_runs::line(frames);
        crate::arg_repeats::line(frames);
        crate::t2bind::line(frames);
        #[cfg(feature = "diagnostics")]
        crate::stale_diag::line(frames);
        #[cfg(feature = "diagnostics")]
        crate::watch::lockmeter::line(frames);
        crate::descriptor::host::null_kind::line(frames);
        crate::release_later::line(frames);
        crate::memory_second::line();
        #[cfg(feature = "diagnostics")]
        crate::card_time::line(frames);
        #[cfg(feature = "vk")]
        vk_card_idle_sync();
        card_clock_line(frames, ms);
        crate::queue2::line(frames);
        crate::plaincopy::line(frames);
        #[cfg(feature = "diagnostics")]
        crate::backreads::line(frames);
        crate::shadow::placed_line();
        if let Some(host) = host() {
            host.drain_messages();
        }
        {
            let held = crate::pipeline::WALKS_HELD.swap(0, Ordering::Relaxed);
            if held > 0 {
                tracing::info!(
                    "dispatches of programs that walk ray-tracing structures held back per frame (VICTORY_BVH_HOLD=1; the                      builder has not built them): {:.1}",
                    held as f64 / frames
                );
            }
        }
        crate::shadow::back_line(frames);
        #[cfg(feature = "diagnostics")]
        crate::fetch_rate::line(frames);
        {
            let [passes, pieces, compares, scattered, scatter_pieces] =
                [0, 1, 2, 3, 4].map(|i| CARD_PASSES[i].swap(0, Ordering::Relaxed) as f64 / frames);
            if scattered > 0.0 {
                tracing::info!(
                    "the card's scatter pass per frame (VICTORY_CARD_SCATTER): {scattered:.1} copies' runs sent up as one pass each, {scatter_pieces:.0} pieces"
                );
            }
            if passes + compares > 0.0 {
                tracing::info!(
                    "our passes over copies in the card's memory per frame: {passes:.0} hash passes over {pieces:.0} pieces after \
                     ranges were sent up (VICTORY_CARD_REHASH_RUNS=1 joins them: now {}), {compares:.0} compare passes",
                    if rehash_runs() { "on" } else { "off" }
                );
            }
        }
        {
            let [own, asking, still, all] = [0, 1, 2, 3].map(|i| {
                crate::texture::REFRESH_WAITS[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames
            });
            if all >= 1.0 {
                tracing::info!(
                    "texture refreshes per frame, all threads: {all:.1} ms, of them {own:.1} ms waiting for a texture another thread \
                     is refreshing, {asking:.1} ms asking the write watch and the guards, {still:.1} ms waiting for title memory to \
                     hold still (the runtime remapping it); the rest is reading, hashing and detiling"
                );
            }
            let [through, left] = [0, 1]
                .map(|i| crate::texture::UNLOCKED[i].swap(0, Ordering::Relaxed) as f64 / frames);
            if through + left > 0.0 {
                tracing::info!(
                    "texture refreshes that did not wait for title memory to hold still, per frame (VICTORY_TEXTURE_NO_WAIT=1): \
                     {through:.1} read through the kernel, {left:.1} left for the next refresh (a page was not there)"
                );
            }
        }
        {
            let [copies, joined] =
                [0, 1].map(|i| COPIES_JOINED[i].swap(0, Ordering::Relaxed) as f64 / frames);
            if copies > 0.0 {
                tracing::info!(
                    "title buffer copies recorded per frame: {copies:.0}, of them {joined:.0} continue the one before \
                     (VICTORY_JOIN_COPIES=1 makes those one copy with it: now {})",
                    if join_copies() { "on" } else { "off" }
                );
            }
        }
        #[cfg(feature = "diagnostics")]
        lock_waits_line(frames);
        // Passes over the heap's buffer views for shaders that pick them by index.
        #[cfg(feature = "diagnostics")]
        {
            let [full, full_us, other, other_us] =
                [0, 1, 2, 3].map(|i| crate::draw::HEAP_SWEEPS[i].swap(0, Ordering::Relaxed));
            if full > 0 {
                tracing::info!(
                    "  the heap's buffer-view passes: {full} of the first phase in 16 ({}) at {:.1} ms each, the last at                      frame % 16 == {}; {other} others at {:.1} ms each",
                    if crate::draw::spread_sweep() {
                        "a sixteenth of the slots, VICTORY_HEAP_SPREAD"
                    } else {
                        "every slot"
                    },
                    full_us as f64 / 1e3 / full as f64,
                    crate::draw::HEAP_SWEEPS[4].load(Ordering::Relaxed),
                    other_us as f64 / 1e3 / other.max(1) as f64,
                );
            }
            let t = &crate::draw::HEAP_PASS_TIMES;
            let [looped, mirror, copy, spans, refresh, slots, unchanged] =
                [0, 1, 2, 3, 4, 5, 6].map(|i| t[i].swap(0, Ordering::Relaxed));
            if slots > 0 {
                tracing::info!(
                    "  the heap's buffer-view passes per frame, by part: the loop over {:.0} slots {:.1} ms \
                     (mirror {:.1}, buffer_copy {:.1}; {:.0} slots' records unchanged since their last look, {:.0} passed over by VICTORY_HEAP_SAME; of the rest {:.0} swept without a range, \
                     {:.0} unmade or gone, {:.0} made from another record; stale ranges found by the check every 64 passes, since the start: {}), spans {:.1} ms ({} copies from {} kept ranges), refreshes {:.1} ms",
                    slots as f64 / frames,
                    looped as f64 / 1e3 / frames,
                    mirror as f64 / 1e3 / frames,
                    copy as f64 / 1e3 / frames,
                    unchanged as f64 / frames,
                    t[9].swap(0, Ordering::Relaxed) as f64 / frames,
                    t[10].swap(0, Ordering::Relaxed) as f64 / frames,
                    t[11].swap(0, Ordering::Relaxed) as f64 / frames,
                    t[12].swap(0, Ordering::Relaxed) as f64 / frames,
                    t[13].load(Ordering::Relaxed),
                    spans as f64 / 1e3 / frames,
                    t[7].load(Ordering::Relaxed),
                    t[8].load(Ordering::Relaxed),
                    refresh as f64 / 1e3 / frames,
                );
                if crate::reuse_count::on() {
                    tracing::info!(
                        "  descriptor work that repeats a frame before's (VICTORY_REUSE_COUNT): {}",
                        crate::reuse_count::line(frames)
                    );
                }
                if crate::hang_marks::on() {
                    let [n, ns] = crate::hang_marks::COST
                        .each_ref()
                        .map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
                    tracing::info!(
                        "  the card's marks of lists started and finished, per frame (VICTORY_HANG_MARKS): {n:.0} recorded, {:.3} ms recording them",
                        ns / 1e6
                    );
                }
                if crate::hang_ring::on() {
                    let [n, ns] = crate::hang_ring::COST
                        .each_ref()
                        .map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
                    tracing::info!(
                        "  host memory made and let go, noted per frame (VICTORY_HANG_RING): {n:.0} entries, {:.3} ms noting them; {:.1} textures made level by level went while a slot still held their resource (their tiles given back: the hazard); VICTORY_TILES_KEEP {}: {:.1} held instead, {:.1} held ones given back, {} held now",
                        ns / 1e6,
                        crate::hang_ring::TILED_OUTLIVED.swap(0, Ordering::Relaxed) as f64 / frames,
                        if crate::tiles::keep_on() { "on" } else { "off" },
                        crate::tiles::HELD_COUNTS[0].swap(0, Ordering::Relaxed) as f64 / frames,
                        crate::tiles::HELD_COUNTS[1].swap(0, Ordering::Relaxed) as f64 / frames,
                        crate::tiles::held_now(),
                    );
                }
                if crate::heap_async::on() {
                    let [waited, us, joined] = crate::heap_async::WAITS
                        .each_ref()
                        .map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
                    tracing::info!(
                        "  the heap pass on its own thread per frame (VICTORY_HEAP_ASYNC): {joined:.1} joined at a list's                          {}, {waited:.1} of them waited for it, {:.1} ms in all",
                        if crate::heap_async::join_late() {
                            "submission (VICTORY_HEAP_JOIN_LATE)"
                        } else {
                            "close"
                        },
                        us / 1e3,
                    );
                }
                let [records, finding, making, keeping, made] = crate::draw::HEAP_PASS_STEPS
                    .each_ref()
                    .map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
                tracing::info!(
                    "  the heap's buffer-view passes per frame, on the binding thread: records and made_as {:.1} ms,                      finding the slots to make {:.1} ms; with VICTORY_HEAP_WIDE making {:.0} slots on the kept threads                      {:.1} ms, keeping their ranges {:.1} ms",
                    records / 1e3,
                    finding / 1e3,
                    made,
                    making / 1e3,
                    keeping / 1e3,
                );
                let kinds = crate::draw::HEAP_MIRROR_KINDS
                    .iter()
                    .zip([
                        "constant",
                        "buffer SRV",
                        "texture SRV",
                        "UAV",
                        "placed",
                        "none",
                    ])
                    .map(|(k, name)| {
                        let [looked, made, ns] = [0, 1, 2].map(|i| k[i].swap(0, Ordering::Relaxed));
                        format!(
                            "{name} {:.0}/{:.0}/{:.1}",
                            looked as f64 / frames,
                            made as f64 / frames,
                            ns as f64 / 1e6 / frames
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                tracing::info!(
                    "  the heap's buffer-view passes per frame, the slots looked at in full by view kind \
                     (looked at / made / mirror ms): {kinds}"
                );
                let [held, shown] =
                    [0, 1].map(|i| crate::descriptor::host::NEW_LATER[i].load(Ordering::Relaxed));
                tracing::info!(
                    "  slots held until the submissions begun before their texture was made had run \
                     (VICTORY_SHOW_NEW_LATER={}), since the start: {held} held, {shown} shown when their time came",
                    u8::from(crate::descriptor::host::show_new_later()),
                );
                let [quick, locked] = [0, 1].map(|i| {
                    crate::descriptor::host::SPANS_QUICK[i].swap(0, Ordering::Relaxed) as f64
                        / frames
                });
                tracing::info!(
                    "  writes of views to title slots per frame: {quick:.0} left the placed spans' lock alone, {locked:.0} took it \
                     (VICTORY_SPANS_QUICK={})",
                    u8::from(crate::descriptor::host::spans_quick()),
                );
            }
        }
        let picked = crate::draw::HEAP_BUFFER_PASSES.swap(0, Ordering::Relaxed) as f64 / frames;
        let picked_ms =
            crate::draw::HEAP_BUFFER_MICROS.swap(0, Ordering::Relaxed) as f64 / 1e3 / frames;
        // Copies between depth textures and their colour twins, each way.
        let [twin_to_depth, twin_to_colour] =
            [2, 3].map(|i| crate::resource::TWINS[i].swap(0, Ordering::Relaxed) as f64 / frames);
        // Depth planes drawn from their twins.
        let planes = crate::resource::PLANES[0].swap(0, Ordering::Relaxed) as f64 / frames;
        // Copies in the card's memory (`crate::shadow::cards`).
        let card = crate::shadow::card_stats();
        #[cfg(feature = "diagnostics")]
        let slow = crate::watch::slow_asks();
        // Over the same frames as the counts above.
        #[cfg(feature = "diagnostics")]
        let drops = crate::pipeline::take_drops();
        if self.logged.elapsed() >= std::time::Duration::from_secs(5) {
            crate::writeback::line(self.logged.elapsed().as_secs_f64());
            self.logged = std::time::Instant::now();
            tracing::info!(
                "placed texture views: {} writes of another view of the texture a slot showed (it kept the old view until the new was made)",
                crate::descriptor::host::KEPT_VIEWS.load(Ordering::Relaxed)
            );
            tracing::info!(
                "copies left out since the start because both sides were one host texture: {}",
                crate::list::SELF_COPIES.load(Ordering::Relaxed)
            );
            if crate::drvwatch::errors() > 0 {
                tracing::warn!(
                    "errors the graphics driver reported to the system since the start: {} (the paths under suspicion are off)",
                    crate::drvwatch::errors()
                );
            }
            crate::tiles::status();
            {
                let [queued, due, away, partly, oldest] = [0, 1, 2, 3, 4]
                    .map(|i| crate::draw::HEAP_TEXTURES_QUEUE[i].load(Ordering::Relaxed));
                let [same, parts, tails] =
                    [0, 1, 2].map(|i| crate::draw::HEAP_TEXTURES_PARTLY[i].load(Ordering::Relaxed));
                tracing::info!(
                    "textures picked by index, the queue: {queued} slots, {due} of them due (the oldest written {oldest} frames ago), \
                     {away} waiting for their memory, {partly} uploaded in part; since the start: {} slots found uploaded already by \
                     the draws that read them through tables, {} writes of tables' slots (due some frames later), {} slots taken out \
                     as read through a table, {parts} uploads of textures not all mapped ({tails} of them without their first page), \
                     {same} looks that found no more mapped; {} slots made stale by a newer view of other memory there, \
                     {} ranges of memory mapped, unmapped or written under texture views ({} dropped), {} slots made due by them, \
                     {} made slots found unmapped and made null",
                    crate::draw::HEAP_TEXTURES_TABLED.load(Ordering::Relaxed),
                    crate::descriptor::host::TABLED_WRITES[0].load(Ordering::Relaxed),
                    crate::descriptor::host::TABLED_WRITES[1].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[0].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[1].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[2].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[3].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[4].load(Ordering::Relaxed)
                );
            }
            {
                let mode = crate::watch::page_writes();
                let [writes, bytes, guarded, plain] =
                    [0, 1, 2, 3].map(|i| crate::watch::WRITTEN[i].load(Ordering::Relaxed));
                let [kept, dropped, slots, uploaded] = [0, 1, 2, 3]
                    .map(|i| crate::descriptor::host::PAGE_WRITES[i].load(Ordering::Relaxed));
                tracing::info!(
                    "writes behind the guards, since the start: {writes} DirectStorage writes into physical pages at addresses the                      title had mapped ({} MB); {guarded} guarded 64 KiB blocks of host copies lay under them ({}); {plain} reads to                      plain addresses finished ({}); {kept} ranges under texture views kept for the texture pass ({dropped} dropped);                      {slots} slots of placed textures held their bytes, {uploaded} of them uploaded before the write ({})                      (VICTORY_PAGE_WRITES: unset or guards opens the guarded blocks, 0 counts only, 1, slots, all)",
                    bytes >> 20,
                    if mode & 1 != 0 {
                        "opened, taken again"
                    } else {
                        "left as they were"
                    },
                    if mode & 4 != 0 {
                        "told as well"
                    } else {
                        "counted only"
                    },
                    if mode & 2 != 0 {
                        "made due again"
                    } else {
                        "left as they were"
                    }
                );
            }
            #[cfg(feature = "diagnostics")]
            tracing::info!(
                "write-watch askings of a millisecond or more: {:.1} a frame, {:.1} ms a frame; the longest asking {:.1} ms",
                slow[0] as f64 / frames,
                slow[1] as f64 / 1e3 / frames,
                slow[2] as f64 / 1e3
            );
            video_memory_line();
            crate::buffer_pool::line();
            crate::resource::tex_budget_line();
            // `VICTORY_HEAP_PRIORITY`'s A/B: the heap pass's joins and
            // whether the title's threads lose processor time.
            {
                // This part runs every few lines (~5 s), and `frames` counts
                // the last second's: per frame here is over the frames
                // since this part last ran (runs 938-960 printed ~5x).
                static LAST: std::sync::Mutex<Option<std::time::Instant>> =
                    std::sync::Mutex::new(None);
                let span = {
                    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
                    let since = last.map_or(elapsed, |t| t.elapsed());
                    *last = Some(std::time::Instant::now());
                    (since.as_secs_f64() * fps).max(1.0)
                };
                let (ours, others, heap) = crate::cpu_split::per_frame(span);
                #[cfg(not(feature = "diagnostics"))]
                let joins = if crate::heap_async::on() {
                    let [waited, us, joined] = crate::heap_async::WAITS
                        .each_ref()
                        .map(|c| c.swap(0, Ordering::Relaxed) as f64 / span);
                    format!(
                        "; the heap pass joined {joined:.1}, waited for {waited:.1}, {:.2} ms waited",
                        us / 1e3
                    )
                } else {
                    String::new()
                };
                #[cfg(feature = "diagnostics")]
                let joins = String::new();
                tracing::info!(
                    "processor time per frame (VICTORY_HEAP_PRIORITY={}, VICTORY_HEAP_FIND_QUICK={}): ours {ours:.1} ms (of it the heap pass's thread {heap:.1}), not ours (the title's, the driver's) {others:.1} ms{joins}",
                    u8::from(crate::gating_priority::heap_on()),
                    u8::from(crate::draw::heap_find_quick()),
                );
            }
            if crate::shadow::cards() {
                let per_frame = |i: usize| card[i] as f64 / frames;
                tracing::info!(
                    "host copies in the card's memory: {} copies {} MB, their bytes from before {} MB; per frame: \
                     {:.1} MB sent up in {:.0} ranges, {:.0} pieces compared on the card, {:.0} of them fetched \
                     ({:.1} MB) with {:.1} more waits for the card ({:.1} ms)",
                    card[7],
                    card[8] >> 20,
                    card[9] >> 20,
                    per_frame(0) / 1e6,
                    per_frame(1),
                    per_frame(2),
                    per_frame(3),
                    per_frame(4) / 1e6,
                    per_frame(5),
                    per_frame(6) / 1e3
                );
            }
            tracing::info!(
                "{fps:.1} fps, {ms:.1} ms/frame ({cpu:.1} preparing: copies {copy_ms:.1} ms \
                 {copy_mb:.1} MB, textures {texture_ms:.1} ms {texture_mb:.1} MB; {gpu:.1} on the \
                 GPU; {back_ms:.1} copying back {back_mb:.1} MB), {draws:.0} draws/frame, \
                 dropped {dropped:.0} without a host pipeline ({making} being made) and \
                 {indirect:.0} indirect; heap buffers {picked:.1} passes {picked_ms:.1} ms;                  texture slots written so far: {placed} placed, {objects} of objects; \
                 textures picked by index: {picked_textures} uploaded so far ({picked_mb} MB), \
                 {picked_waiting} waiting, {picked_away} passed over unmapped; depth textures with                  unordered access: {du0} made, bound as depth {du1}x, cleared as depth {du2}x,                  unordered views refused {du3}x; buffer views left null as the host would refuse them: {refused}",
                picked_textures = crate::draw::HEAP_TEXTURES.load(Ordering::Relaxed),
                picked_mb = crate::draw::HEAP_TEXTURE_BYTES.load(Ordering::Relaxed) >> 20,
                picked_waiting = crate::draw::HEAP_TEXTURES_WAITING.load(Ordering::Relaxed),
                picked_away = crate::draw::HEAP_TEXTURES_AWAY.load(Ordering::Relaxed),
                du0 = crate::resource::DEPTH_UNORDERED[0].load(Ordering::Relaxed),
                du1 = crate::resource::DEPTH_UNORDERED[1].load(Ordering::Relaxed),
                du2 = crate::resource::DEPTH_UNORDERED[2].load(Ordering::Relaxed),
                du3 = crate::resource::DEPTH_UNORDERED[3].load(Ordering::Relaxed),
                refused = format!(
                    "{}; depth twins: {} alive, {} depth textures left without one; twin copies per frame: {twin_to_depth:.1} into depth textures, {twin_to_colour:.1} into twins; depth planes: {planes:.1} drawn from their twins per frame, {} times not given back to a twin, {} times used before the pass",
                    crate::descriptor::host::REFUSED_VIEWS.load(Ordering::Relaxed),
                    crate::resource::TWINS[0].load(Ordering::Relaxed),
                    crate::resource::TWINS[1].load(Ordering::Relaxed),
                    crate::resource::PLANES[1].load(Ordering::Relaxed),
                    crate::resource::PLANES[2].load(Ordering::Relaxed)
                ),
                making = crate::pipeline::making(),
                placed = crate::descriptor::host::PLACED_TEXTURE_SLOTS.load(Ordering::Relaxed),
                objects = crate::descriptor::host::OBJECT_TEXTURE_SLOTS.load(Ordering::Relaxed)
            );
            let builder = crate::draw::take_builder_dropped() as f64 / frames;
            if builder > 0.0 {
                tracing::info!(
                    "  dispatches of the ray-tracing structure builder left out per frame (it is off; not missing pipelines): {builder:.0}"
                );
            }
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
            {
                crate::copystat::log(std::mem::take(&mut self.copy_stats_frames) as f64);
                for (why, n) in drops.iter().take(40) {
                    tracing::info!(
                        "dropped {:.1}/frame without a host pipeline: {why}",
                        *n as f64 / frames
                    );
                }
            }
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

/// The vk backend's meter: the same [`Meter`] the D3D12 presenter has (its
/// frame line and caption), fed by the presents of `vklist::flip`.
static VK_METER: Mutex<Option<Meter>> = Mutex::new(None);

/// Counts a frame the vk backend presented into the window `hwnd` (its
/// handle as an integer); the frame line and the caption follow once a second.
pub(crate) fn vk_presented(hwnd: isize) {
    let mut meter = VK_METER.lock().unwrap_or_else(|e| e.into_inner());
    meter
        .get_or_insert_with(Meter::new)
        .frame(HWND(hwnd as *mut _));
}
