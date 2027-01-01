//! The sync at a submit: what the background left, taken and mirrored before
//! the recordings run.

use super::*;
#[cfg(windows)]
use sync_slow::Part;

/// Makes the host descriptor for what the title wrote at `handle`, if it
/// is in a shader-visible heap (a victory-vk heap slot).
#[cfg(windows)]
pub(crate) fn mirror(handle: u64) {
    let Some((heap, index)) = shader_slot(handle) else {
        return;
    };
    // The record is decoded and written to victory-vk's heaps.
    if crate::vkdesc::selected() {
        crate::vkdesc::mirror(heap, index, handle);
    }
}

/// Mirrors records copied directly into placed shader-visible heaps. Calls
/// to `Create*View` are already mirrored by [`mirror`]; raw CPU copies leave
/// only write-watch pages to reveal which slots changed.
///
/// Upstream VIctory 86a5ed6 does the same and counts 1,300 to 14,400 such
/// slots a frame in the world of the title this fork works on, against a
/// few hundred views made by calls; without it those host slots stayed
/// null, or went on showing what they showed before.
/// `VICTORY_HEAP_SYNC=0`: not done, as before.
///
/// The changed pages' records are read through the kernel and handed to
/// [`crate::vkdesc::sync_page_fast`], which skips the ones it last saw there.
/// Heaps that are not write-watched (never tracked) are not seen at all;
/// [`crate::vkdesc::heap_made`] counts them.
#[cfg(windows)]
pub(crate) fn sync_heaps() {
    let _trace = crate::frame_trace::Timer::new(crate::frame_trace::G::SyncHeapsNs);
    let _title = crate::title_timeline::span(crate::title_timeline::Title::SyncHeaps);
    // The mip hooks' views, whatever the switch below says: they are calls'.
    late_mirror::finish();
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC").is_none_or(|v| v != "0")) {
        return;
    }
    // The changed pages go to vkdesc, on this thread.
    if crate::vkdesc::selected() {
        let _up = ceiling::Caller::raise();
        let _slow = sync_slow::Sync::begin();
        sync_heaps_vk();
    }
}

#[cfg(windows)]
fn sync_heaps_vk() {
    use std::sync::atomic::Ordering::Relaxed;
    let t_ticks = std::time::Instant::now();
    // Arch A Step 2: create-time pins let go of late (one load when none
    // waits).
    crate::create_pin::tick();
    // The static slots the title freed that no list can read any more.
    crate::desc_freelist::tick();
    sync_slow::note(Part::Ticks, t_ticks.elapsed().as_nanos() as u64);
    // True Architecture A: the 10 s line's flush count.
    crate::vkdesc::arch_a::count_flush();
    ensure_vk_sync_thread();
    crate::sync_join::register_mem_runner();
    if vk_sync_bg_threads() == 0 {
        if sync_pipe::on() {
            sync_pipe::run(None, sync_threads());
        } else {
            sync_heaps_vk_with(sync_threads());
        }
        return;
    }
    let t_bg = std::time::Instant::now();
    let active_batch = {
        let mut st = BG_SYNC.state.lock().unwrap_or_else(|e| e.into_inner());
        st.submit_waiting = true;
        while st.taking {
            st = BG_SYNC.done_cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        st.batch.clone()
    };
    let taking_ns = t_bg.elapsed().as_nanos() as u64;
    BG_SPLIT[0].fetch_add(taking_ns, Relaxed);
    sync_slow::note(Part::Taking, taking_ns);
    let threads = sync_threads();
    if sync_pipe::on() {
        BG_WAIT_NS.fetch_add(t_bg.elapsed().as_nanos() as u64, Relaxed);
        if active_batch.is_some() {
            BG_SPLIT[3].fetch_add(1, Relaxed);
        }
        sync_pipe::run(active_batch, threads);
        let mut st = BG_SYNC.state.lock().unwrap_or_else(|e| e.into_inner());
        st.submit_waiting = false;
        BG_SYNC.wake_bg.notify_all();
        return;
    }
    // vk-sync-contention-opt: the own take first, while the bg workers drain.
    // The order every page is synced in stays: the batch's pages (taken
    // before) are all done before any page of the own take is looked at, and
    // a batch page done after the take reads the page as it is then.
    let mut own: Option<(OwnSync, u64)> = None;
    if let Some(b) = active_batch {
        if bg_overlap_on() {
            let o = OwnSync::take(false);
            let take_ns = o.started.elapsed().as_nanos() as u64;
            own = Some((o, take_ns));
        }
        // Holding the heap list's read lock (the own take): the helpers must
        // not take it again (a writer queued meanwhile would hold them off).
        let held = own.is_some();
        let drain = |b: &std::sync::Arc<BgBatch>| {
            if held {
                drain_bg_batch_held(b, false);
            } else {
                drain_bg_batch(b, false);
            }
        };
        // vk-sync-page-fast: the own pages outside the ring (the CPU
        // watch's) cannot be any of the batch's (the bg take asks the ring
        // only): they are synced beside the batch's help, not after its tail.
        let early: Vec<SyncPage> = match own.as_mut() {
            Some((o, _)) if early_pages_on() => o.take_outside_ring(),
            _ => Vec::new(),
        };
        let t_drain = std::time::Instant::now();
        let rem = b
            .pages
            .len()
            .saturating_sub(b.cursor.load(std::sync::atomic::Ordering::Relaxed));
        let early_cursor = std::sync::atomic::AtomicUsize::new(0);
        let help = || {
            drain(&b);
            if !early.is_empty() {
                let t = std::time::Instant::now();
                let c0 = crate::sync_join::thread_cycles();
                sync_pull::drain(&early, &early_cursor, 4);
                PAR_SPLIT[PS_OWN].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
                PAR_SPLIT[PS_CYC].fetch_add(
                    crate::sync_join::thread_cycles().saturating_sub(c0),
                    Relaxed,
                );
            }
        };
        if rem + early.len() >= SYNC_SPLIT_MIN {
            let threads = sync_split_threads(rem + early.len(), threads);
            if crate::sync_join::on() {
                crate::sync_join::run(threads, help);
            } else {
                victory_vk::mem::release::run_parallel(threads, |_, _| help());
            }
        } else if rem + early.len() > 0 {
            help();
        }
        OWN_SRC[2].fetch_add(early.len() as u64, Relaxed);
        let t_tail = std::time::Instant::now();
        sync_pull::wait_and_drop(&b);
        let help_ns = (t_tail - t_drain).as_nanos() as u64;
        let tail_ns = t_tail.elapsed().as_nanos() as u64;
        BG_SPLIT[1].fetch_add(help_ns, Relaxed);
        BG_SPLIT[2].fetch_add(tail_ns, Relaxed);
        sync_slow::note(Part::Help, help_ns);
        sync_slow::note(Part::Tail, tail_ns);
    }
    match own {
        Some((mut o, take_ns)) => {
            // B1: what the batch's pages could not read comes back now.
            o.add_retries();
            let waited = (t_bg.elapsed().as_nanos() as u64).saturating_sub(take_ns);
            BG_WAIT_NS.fetch_add(waited, Relaxed);
            BG_SPLIT[3].fetch_add(1, Relaxed);
            o.run(threads, take_ns);
        }
        None => {
            BG_WAIT_NS.fetch_add(t_bg.elapsed().as_nanos() as u64, Relaxed);
            sync_heaps_vk_with(threads);
        }
    }

    let mut st = BG_SYNC.state.lock().unwrap_or_else(|e| e.into_inner());
    st.submit_waiting = false;
    BG_SYNC.wake_bg.notify_all();
}

#[cfg(windows)]
fn sync_heaps_vk_with(threads: usize) {
    let o = OwnSync::take(true);
    let take_ns = o.started.elapsed().as_nanos() as u64;
    o.run(threads, take_ns);
}

/// The submit thread's own sync: the pages taken under [`SYNCING`] and the
/// heap list's read lock, both held until the pages are done (a heap is not
/// dropped meanwhile).
#[cfg(windows)]
pub(super) struct OwnSync {
    pub(super) started: std::time::Instant,
    pub(super) _one: std::sync::MutexGuard<'static, ()>,
    pub(super) heaps: std::sync::RwLockReadGuard<'static, Vec<(u64, u64, usize)>>,
    pub(super) work: Vec<SyncPage>,
}

#[cfg(windows)]
impl OwnSync {
    /// The written pages of every claimed heap (`retries`: and the ranges
    /// kept for a retry; else [`Self::add_retries`] later).
    pub(super) fn take(retries: bool) -> OwnSync {
        let started = std::time::Instant::now();
        let one = SYNCING.lock().unwrap_or_else(|e| e.into_inner());
        let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        let locks_ns = started.elapsed().as_nanos() as u64;
        TAKE_SPLIT[0].fetch_add(locks_ns, std::sync::atomic::Ordering::Relaxed);
        sync_slow::note(Part::Locks, locks_ns);
        TAKE_SPLIT[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut work = take_own_pages(&heaps);
        if retries {
            push_retries(&heaps, &mut work);
        }
        OwnSync {
            started,
            _one: one,
            heaps,
            work,
        }
    }

    /// vk-sync-page-fast: the taken pages wholly outside the ring, taken out
    /// of the work (none without a ring).
    fn take_outside_ring(&mut self) -> Vec<SyncPage> {
        let Some((r_start, r_end)) = crate::vram_home::vk_ring_bounds() else {
            return Vec::new();
        };
        take_outside(&mut self.work, r_start, r_end)
    }

    /// The ranges a sync could not read (B1), kept since the take.
    fn add_retries(&mut self) {
        push_retries(&self.heaps, &mut self.work);
    }

    /// The pages, split over `threads`, and the 10 s line.
    pub(super) fn run(self, threads: usize, take_ns: u64) {
        sync_own_pages(&self.work, threads, take_ns);
        drop(self);
    }
}

/// B1 (Neon 12-03): the ranges a sync could not read come back, as pages.
#[cfg(windows)]
pub(super) fn push_retries(heaps: &[(u64, u64, usize)], work: &mut Vec<SyncPage>) {
    for &(start, end, at) in heaps.iter() {
        // SAFETY: registered heaps are live while the list is read-locked.
        let heap = unsafe { &*(at as *const Heap) };
        let Some(step) = increment(heap.desc.kind) else {
            continue;
        };
        if !crate::vkdesc::claimed(at, heap.samplers()) {
            continue;
        }
        for (f, t) in heap_retries(at) {
            push_sync_pages(
                work,
                at,
                start,
                end,
                u64::from(step),
                f,
                t,
                crate::vram_home::DESC_PAGE,
            );
        }
    }
}

/// The written ranges of every claimed heap in `heaps`, as pages.
#[cfg(windows)]
fn take_own_pages(heaps: &[(u64, u64, usize)]) -> Vec<SyncPage> {
    take_own_pages_parts(heaps, true, true)
}

/// [`take_own_pages`]'s parts (vk-sync-page-fast's pipeline takes them
/// apart): `cpu`, the memory engine's CPU watches; `ring`, the ring's write
/// watch and the kernel write watches of the other heaps.
#[cfg(windows)]
pub(super) fn take_own_pages_parts(
    heaps: &[(u64, u64, usize)],
    cpu: bool,
    ring: bool,
) -> Vec<SyncPage> {
    let mut work: Vec<SyncPage> = Vec::new();
    let mut cpu_writes: Vec<victory_mem::Range> = Vec::new();
    for &(start, end, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        let Some(step) = increment(heap.desc.kind) else {
            continue;
        };
        if !crate::vkdesc::claimed(at, heap.samplers()) {
            continue;
        }
        let step = u64::from(step);
        // The written ranges: the kernel's write watch, or (H08, run 1118:
        // the title's heaps sit in section views it cannot watch) the memory
        // engine's CPU watch (vk-mem WP-M19).
        let t_part = std::time::Instant::now();
        let ranges: Vec<(usize, usize, u8)> = match &heap.written {
            Some(_) if !ring => Vec::new(),
            Some(written) => {
                let r = written
                    .take(start as usize, end as usize)
                    .into_iter()
                    .map(|(f, t)| (f, t, crate::vram_home::DESC_PAGE))
                    .collect();
                TAKE_SPLIT[3].fetch_add(
                    t_part.elapsed().as_nanos() as u64,
                    std::sync::atomic::Ordering::Relaxed,
                );
                r
            }
            None => {
                cpu_writes.clear();
                let took = cpu && crate::vkdesc::take_cpu_writes(at, &mut cpu_writes);
                if cpu {
                    let ns = t_part.elapsed().as_nanos() as u64;
                    TAKE_SPLIT[1].fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
                    sync_slow::note(Part::CpuWatch, ns);
                }
                let mut out: Vec<(usize, usize, u8)> = if !took {
                    Vec::new()
                } else {
                    cpu_writes
                        .iter()
                        .filter_map(|r| {
                            let (from, to) = (r.start.max(start), r.end.min(end));
                            (from < to).then_some((
                                from as usize,
                                to as usize,
                                crate::vram_home::DESC_PAGE,
                            ))
                        })
                        .collect()
                };
                // `VICTORY_VK_DESC_RING_HOOK_VERIFY`: the CPU watch's pages
                // outside the ring against the hooks' and our own stores'.
                if took {
                    crate::desc_ring_hook::verify_static(start as usize, end as usize, &mut out);
                }
                // Wave 39: if a shader-visible heap straddles into the Vulkan
                // Class A `MEM_WRITE_WATCH` ring (`VICTORY_VK_RING_HOME=1`),
                // query hardware PTE dirty pages on the ring overlap via
                // `GetWriteWatch` so dynamic descriptor writes in the ring are
                // mirrored with zero SEH faults!
                if ring && let Some((r_start, r_end)) = crate::vram_home::vk_ring_bounds() {
                    let o_from = (start as usize).max(r_start);
                    let o_to = (end as usize).min(r_end);
                    if o_from < o_to {
                        static LOGGED: std::sync::atomic::AtomicBool =
                            std::sync::atomic::AtomicBool::new(false);
                        if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                            tracing::info!(
                                heap_start = format_args!("{start:#x}"),
                                heap_end = format_args!("{end:#x}"),
                                ring_start = format_args!("{r_start:#x}"),
                                ring_end = format_args!("{r_end:#x}"),
                                overlap_kb = (o_to - o_from) >> 10,
                                "vk sync_heaps_vk: watching descriptor heap ring overlap via GetWriteWatch"
                            );
                        }
                        // vk-take-pin-batch: only the heap's overlap is
                        // asked (`take_narrow_on`), not the whole ring.
                        let t_ring = std::time::Instant::now();
                        let before = work.len();
                        query_ring_write_watch(
                            o_from,
                            o_to,
                            !take_narrow_on(),
                            |pf, pt, kind, subpage_mask| {
                                push_sync_pages_subpage(
                                    &mut work,
                                    at,
                                    start,
                                    end,
                                    step,
                                    pf,
                                    pt,
                                    kind,
                                    subpage_mask,
                                );
                            },
                        );
                        OWN_SRC[1].fetch_add(
                            (work.len() - before) as u64,
                            std::sync::atomic::Ordering::Relaxed,
                        );
                        let ns = t_ring.elapsed().as_nanos() as u64;
                        TAKE_SPLIT[2].fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
                        sync_slow::note(Part::Ring, ns);
                    }
                }
                out
            }
        };
        // (B1's retries: `push_retries`, by the caller.)
        let ring = crate::vram_home::vk_ring_bounds();
        for (range_from, range_end, kind) in ranges {
            let before = work.len();
            push_sync_pages(&mut work, at, start, end, step, range_from, range_end, kind);
            let in_ring = ring.is_some_and(|(rs, re)| range_from < re && range_end > rs);
            OWN_SRC[usize::from(in_ring)].fetch_add(
                (work.len() - before) as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
        }
    }
    work
}

/// The own take's pages (the caller keeps the heaps read-locked until they
/// are done: a heap is not dropped meanwhile), and the 10 s line.
#[cfg(windows)]
pub(super) fn sync_own_pages(work: &[SyncPage], threads: usize, take_ns: u64) {
    // Main 12-04 (ECL meter, runs 1323/1324): the title changes ~96k records
    // a frame (one table per draw), 60-70 ms a frame on the submit thread.
    // Pages are independent (disjoint slots; title threads write slots
    // concurrently anyway): with enough of them, split over threads.
    let t_pages = std::time::Instant::now();
    if threads > 1 && work.len() >= SYNC_SPLIT_MIN {
        let len = work.len();
        // A dynamic cursor (chunks of `vkdesc::sync_chunk` pages, as
        // `drain_bg_batch`): a thread that draws slow pages doesn't hold the
        // rest up.
        let cursor = std::sync::atomic::AtomicUsize::new(0);
        let call = crate::vkdesc::ab_call();
        let chunk = crate::vkdesc::sync_chunk(call);
        let chunks = || {
            let _ab = crate::vkdesc::ab_force(call);
            let t = std::time::Instant::now();
            let c0 = crate::sync_join::thread_cycles();
            sync_pull::drain(work, &cursor, chunk);
            PAR_SPLIT[PS_OWN].fetch_add(
                t.elapsed().as_nanos() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
            PAR_SPLIT[PS_CYC].fetch_add(
                crate::sync_join::thread_cycles().saturating_sub(c0),
                std::sync::atomic::Ordering::Relaxed,
            );
        };
        let threads = sync_split_threads(len, threads);
        if crate::sync_join::on() {
            crate::sync_join::run(threads, chunks);
        } else {
            victory_vk::mem::release::run_parallel(threads, |_tid, _nthreads| chunks());
        }
    } else {
        let t = std::time::Instant::now();
        let c0 = crate::sync_join::thread_cycles();
        sync_pages(work);
        PAR_SPLIT[PS_OWN].fetch_add(
            t.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        PAR_SPLIT[PS_CYC].fetch_add(
            crate::sync_join::thread_cycles().saturating_sub(c0),
            std::sync::atomic::Ordering::Relaxed,
        );
    }
    let pages_ns = t_pages.elapsed().as_nanos() as u64;
    sync_slow::note(Part::Pages, pages_ns);
    sync_split_line(take_ns, pages_ns, work.len());
}
