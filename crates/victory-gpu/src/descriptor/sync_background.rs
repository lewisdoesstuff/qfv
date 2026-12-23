//! The background sync: a thread that takes the title's writes ahead of the
//! submit that needs them.

use super::*;

/// [`sync_heaps`] under vk (P3, H08): the pages the title changed in the
/// placed shader-visible heaps victory-vk mirrors, their records read through
/// the kernel and handed to [`crate::vkdesc::sync_record`], which skips the
/// ones it last saw there. Heaps that are not write-watched (never tracked)
/// are not seen at all; [`crate::vkdesc::heap_made`] counts them.
/// Wave 45: non-blocking overlapped background descriptor sync threads for Vulkan
/// (`VICTORY_VK_SYNC_BG_THREADS`, default `2`, `0` disables).
/// Background workers drain `GetWriteWatch` dirty pages from the 27 MiB `0x8404`
/// ring overlap while the submit thread runs `release_before` + `qsub` + `present`,
/// NEVER holding `SYNCING` across `sync_pages` and NEVER touching `run_parallel`.
/// When `ExecuteCommandLists` arrives, it immediately joins any remaining work in
/// the active batch across `vk-par` threads, waits for `active == 0`, then runs a
/// tiny catch-up pass.
#[cfg(windows)]
pub(super) fn vk_sync_bg_threads() -> usize {
    #[cfg(test)]
    {
        0
    }
    #[cfg(not(test))]
    {
        // 2 on a 12-thread CPU; from the host's topology (`victory_mem::cpu`).
        crate::cores::threads(victory_mem::cpu::Pool::HeapSync)
    }
}

#[cfg(windows)]
pub(super) struct BgBatch {
    pub(super) pages: Vec<SyncPage>,
    pub(super) cursor: std::sync::atomic::AtomicUsize,
    pub(super) active: std::sync::atomic::AtomicUsize,
    /// vk-xlat2-1200cyc: the batch's A/B variant (`vkdesc::ab_call`).
    pub(super) call: Option<u8>,
}

#[cfg(windows)]
pub(super) struct BgState {
    pub(super) batch: Option<std::sync::Arc<BgBatch>>,
    pub(super) submit_waiting: bool,
    pub(super) taking: bool,
}

#[cfg(windows)]
pub(super) struct BgSync {
    pub(super) state: std::sync::Mutex<BgState>,
    pub(super) wake_bg: std::sync::Condvar,
    pub(super) done_cv: std::sync::Condvar,
    pub(super) bg_pages: std::sync::atomic::AtomicU64,
}

#[cfg(windows)]
pub(super) static BG_SYNC: std::sync::LazyLock<BgSync> = std::sync::LazyLock::new(|| BgSync {
    state: std::sync::Mutex::new(BgState {
        batch: None,
        submit_waiting: false,
        taking: false,
    }),
    wake_bg: std::sync::Condvar::new(),
    done_cv: std::sync::Condvar::new(),
    bg_pages: std::sync::atomic::AtomicU64::new(0),
});

#[cfg(windows)]
pub(super) fn drain_bg_batch(batch: &std::sync::Arc<BgBatch>, is_bg: bool) {
    // vk-sync-contention-opt: the heap list's read lock before the batch
    // counts this thread as active. The submit thread may hold a read lock
    // (its own take, overlapped with the batch: `sync_heaps_vk`) while it
    // waits for `active` to reach 0; a writer queued in between holds new
    // readers off, so a thread counted before its read lock would wait on
    // the writer, the writer on the submit thread, and that on the count. A
    // thread held off finds the batch's cursor at its end when it comes in.
    let _heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    drain_bg_batch_held(batch, is_bg);
}

/// [`drain_bg_batch`] for a caller whose heaps are kept alive already (a
/// read lock of [`SHADER_HEAPS`] held by it or, inside `run_parallel`, by
/// the submit thread that called it).
#[cfg(windows)]
pub(super) fn drain_bg_batch_held(batch: &std::sync::Arc<BgBatch>, is_bg: bool) {
    use std::sync::atomic::Ordering;
    batch.active.fetch_add(1, Ordering::AcqRel);
    let len = batch.pages.len();
    let mut done_here = 0u64;
    let t = std::time::Instant::now();
    let c0 = crate::sync_join::thread_cycles();
    // vk-xlat2-1200cyc: the chunk (`vkdesc::sync_chunk`) and the batch's
    // A/B variant for this thread's runs.
    let chunk = crate::vkdesc::sync_chunk(batch.call);
    let _ab = crate::vkdesc::ab_force(batch.call);
    loop {
        let lo = batch.cursor.fetch_add(chunk, Ordering::Relaxed);
        if lo >= len {
            break;
        }
        let hi = (lo + chunk).min(len);
        sync_pages(&batch.pages[lo..hi]);
        done_here += (hi - lo) as u64;
    }
    if done_here != 0 {
        let at = if is_bg { PS_BG } else { PS_HELP };
        PAR_SPLIT[at].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        PAR_SPLIT[at + 1].fetch_add(done_here, Ordering::Relaxed);
        let k = if is_bg { 1 } else { 2 };
        PAR_SPLIT[PS_CYC + k].fetch_add(
            crate::sync_join::thread_cycles().saturating_sub(c0),
            Ordering::Relaxed,
        );
    }
    if is_bg && done_here != 0 {
        BG_SYNC.bg_pages.fetch_add(done_here, Ordering::Relaxed);
    }
    if batch.active.fetch_sub(1, Ordering::AcqRel) == 1 {
        let mut st = BG_SYNC.state.lock().unwrap_or_else(|e| e.into_inner());
        if st
            .batch
            .as_ref()
            .is_some_and(|cur| std::sync::Arc::ptr_eq(cur, batch))
            && batch.cursor.load(Ordering::Relaxed) >= len
        {
            st.batch = None;
        }
        BG_SYNC.done_cv.notify_all();
    }
}

#[cfg(windows)]
pub(super) fn ensure_vk_sync_thread() {
    let n = vk_sync_bg_threads();
    if n == 0 {
        return;
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        for wid in 0..n {
            let _ = std::thread::Builder::new()
                .name(format!("vk-heap-sync-{wid}"))
                .spawn(move || {
                    let min_poll = std::time::Duration::from_micros({
                        static US: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
                        *US.get_or_init(|| {
                            std::env::var("VICTORY_VK_SYNC_BG_MIN_US")
                                .ok()
                                .and_then(|v| v.trim().parse().ok())
                                .unwrap_or(1000)
                        })
                    });
                    let mut last_take: Option<std::time::Instant> = None;
                    loop {
                        // A flush waits for this thread's batch under way:
                        // the card-feeding priority (`VICTORY_VK_FEED_PRIO`,
                        // vk-record-idle; above normal otherwise, as the
                        // cores placement gives it).
                        victory_vk::feed_prio::apply(victory_vk::feed_prio::ABOVE_NORMAL);
                        let batch = {
                            let mut st = BG_SYNC.state.lock().unwrap_or_else(|e| e.into_inner());
                            if let Some(b) = st.batch.as_ref()
                                && b.cursor.load(std::sync::atomic::Ordering::Relaxed)
                                    < b.pages.len()
                            {
                                Some(b.clone())
                            } else if wid == 0
                                && !st.submit_waiting
                                && !st.taking
                                && st.batch.is_none()
                            {
                                if crate::vkdesc::selected()
                                    && crate::vram_home::vk_ring_bounds().is_some()
                                {
                                    // Avoid spinning `GetWriteWatch` at 0 us
                                    // intervals while dirty pages arrive, which
                                    // hammers the Windows kernel working-set
                                    // lock alongside title SEH faults.
                                    if let Some(prev) = last_take
                                        && let Some(rem) = min_poll.checked_sub(prev.elapsed())
                                    {
                                        let _ = BG_SYNC.wake_bg.wait_timeout(st, rem);
                                        None
                                    } else {
                                        st.taking = true;
                                        drop(st);
                                        last_take = Some(std::time::Instant::now());
                                        let pages = take_ring_write_watch_pages();
                                        let mut st =
                                            BG_SYNC.state.lock().unwrap_or_else(|e| e.into_inner());
                                        st.taking = false;
                                        if !pages.is_empty() {
                                            let b = std::sync::Arc::new(BgBatch {
                                                pages,
                                                cursor: std::sync::atomic::AtomicUsize::new(0),
                                                active: std::sync::atomic::AtomicUsize::new(0),
                                                call: crate::vkdesc::ab_call(),
                                            });
                                            st.batch = Some(b.clone());
                                            BG_SYNC.wake_bg.notify_all();
                                            BG_SYNC.done_cv.notify_all();
                                            Some(b)
                                        } else {
                                            BG_SYNC.done_cv.notify_all();
                                            let poll_us: u64 = {
                                                static US: std::sync::OnceLock<u64> =
                                                    std::sync::OnceLock::new();
                                                *US.get_or_init(|| {
                                                    std::env::var("VICTORY_VK_SYNC_BG_POLL_US")
                                                        .ok()
                                                        .and_then(|v| v.trim().parse().ok())
                                                        .unwrap_or(1500)
                                                })
                                            };
                                            let _ = BG_SYNC.wake_bg.wait_timeout(
                                                st,
                                                std::time::Duration::from_micros(poll_us),
                                            );
                                            None
                                        }
                                    }
                                } else {
                                    drop(st);
                                    std::thread::sleep(std::time::Duration::from_millis(2));
                                    None
                                }
                            } else {
                                let _ = BG_SYNC
                                    .wake_bg
                                    .wait_timeout(st, std::time::Duration::from_millis(2));
                                None
                            }
                        };
                        if let Some(b) = batch {
                            drain_bg_batch(&b, true);
                        }
                    }
                });
        }
    });
}

/// `VICTORY_VK_SYNC_EARLY` (default on; in-run A/B-able): with a bg batch in
/// flight, the own take's pages outside the ring are synced beside the
/// batch's help (`sync_heaps_vk`), not after the batch is done.
#[cfg(windows)]
pub(super) fn early_pages_on() -> bool {
    crate::toggled!("VICTORY_VK_SYNC_EARLY", on)
}

/// `VICTORY_VK_SYNC_BG_OVERLAP` (default on; `0`: off). With a bg batch in
/// flight when the submit thread syncs, the submit thread takes its own
/// pages (the write watch's drain, ~2.4 ms a frame in run 1762's `take_ms`)
/// while the bg workers go on draining the batch, and only then helps them;
/// before, it drained the batch first and took after.
#[cfg(windows)]
pub(super) fn bg_overlap_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_SYNC_BG_OVERLAP").map_or(true, |v| v.trim() != "0")
    })
}
