//! vk-sync-page-fast: the submit thread's descriptor sync as one pipeline.
//!
//! Before, a sync was serial on the submit thread: the own take (the ring's
//! write watch, then the memory engine's CPU-watch take of the heap's 11 MiB
//! outside the ring: hashes, re-arm `VirtualProtect`s; ~0.36 ms, ~2.5 ms a
//! frame in run 1915), then the bg batch's help and tail, then the own
//! pages. Here the ring's query (one `GetWriteWatch`, ~0.08 ms) comes first
//! and the helpers start at once on the bg batch and then the ring's pages,
//! while the submit thread takes the CPU watch; its pages join the helpers'
//! work when the take returns.
//!
//! The order the sync keeps: a page of the own take that may be one of the
//! bg batch's (anything inside the ring; the bg take asks the ring only) is
//! looked at only after every page of the batch is done (its cursor spent
//! and no thread inside it). The CPU watch's pages outside the ring cannot
//! be the batch's and go as soon as they are taken. Each page is read after
//! its take (the CPU watch's re-arm comes before the read, its contract).
//!
//! `VICTORY_VK_SYNC_PIPE` (default on; `0`: the serial sync; in-run A/B-able).

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use super::{
    BG_SYNC, BgBatch, SHADER_HEAPS, SYNCING, SyncPage, TAKE_SPLIT, drain_bg_batch_held,
    push_retries, sync_pages, sync_split_line, take_own_pages_parts,
};

/// Pages a thread takes at a time.
const CHUNK: usize = 4;

/// `[syncs, their wall ns, the CPU-watch take's ns, ns the threads waited
/// for work (the batch's last chunks or the CPU watch's pages)]` since the
/// last [`counts`].
static PIPE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`PIPE`], taken (the sync's 10 s line).
pub(super) fn counts() -> [u64; 4] {
    std::array::from_fn(|i| PIPE[i].swap(0, Ordering::Relaxed))
}

pub(super) fn on() -> bool {
    crate::toggled!("VICTORY_VK_SYNC_PIPE", on)
}

/// A list of pages and its cursor.
struct Pages {
    v: Vec<SyncPage>,
    next: AtomicUsize,
}

impl Pages {
    fn new(v: Vec<SyncPage>) -> Pages {
        Pages {
            v,
            next: AtomicUsize::new(0),
        }
    }

    /// Syncs the next chunk; false when the list is spent.
    fn step(&self) -> bool {
        let lo = self.next.fetch_add(CHUNK, Ordering::Relaxed);
        if lo >= self.v.len() {
            return false;
        }
        sync_pages(&self.v[lo..(lo + CHUNK).min(self.v.len())]);
        true
    }

    fn spent(&self) -> bool {
        self.next.load(Ordering::Relaxed) >= self.v.len()
    }
}

/// One sync of the submit thread, with `batch` (the bg batch in flight, if
/// any) to finish first where it matters. The caller has set
/// `submit_waiting` (no new bg take starts) and waited for a bg take in
/// progress.
pub(super) fn run(batch: Option<Arc<BgBatch>>, threads: usize) {
    let started = Instant::now();
    let _one = SYNCING.lock().unwrap_or_else(|e| e.into_inner());
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    TAKE_SPLIT[0].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    TAKE_SPLIT[4].fetch_add(1, Ordering::Relaxed);
    // The ring's part (and the kernel-watched heaps'): after the batch.
    let late = Pages::new(take_own_pages_parts(&heaps, false, true));
    let ring_ns = started.elapsed().as_nanos() as u64;
    // The CPU watch's: outside the ring at once, inside after the batch.
    let cpu: OnceLock<(Pages, Pages)> = OnceLock::new();
    let batch_done = AtomicBool::new(batch.is_none());
    let caller = std::thread::current().id();
    let cpu_ns = AtomicU64::new(0);
    let idle_ns = AtomicU64::new(0);
    let t_pages = Instant::now();
    let job = || {
        if std::thread::current().id() == caller && cpu.get().is_none() {
            let t = Instant::now();
            let all = take_own_pages_parts(&heaps, true, false);
            let ring = crate::vram_home::vk_ring_bounds();
            let (free, gated): (Vec<SyncPage>, Vec<SyncPage>) = all
                .into_iter()
                .partition(|p| ring.is_none_or(|(rs, re)| p.to <= rs || p.from >= re));
            let _ = cpu.set((Pages::new(free), Pages::new(gated)));
            cpu_ns.store(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        let mut idle_since: Option<Instant> = None;
        let mut spins = 0u32;
        loop {
            let mut did = false;
            if let Some(b) = &batch
                && !batch_done.load(Ordering::Acquire)
            {
                // Returns when the batch's cursor is spent (the heaps are
                // read-locked by the caller for every helper). Entered only
                // while it has pages: a thread inside counts as active, and
                // helpers re-entering a spent batch could keep the count
                // above 0 for each other.
                if b.cursor.load(Ordering::Relaxed) < b.pages.len() {
                    drain_bg_batch_held(b, false);
                }
                // Every chunk handed out is done once no thread is inside.
                if b.active.load(Ordering::SeqCst) == 0
                    && b.cursor.load(Ordering::SeqCst) >= b.pages.len()
                {
                    batch_done.store(true, Ordering::Release);
                }
            }
            let done = batch_done.load(Ordering::Acquire);
            let cpu_pages = cpu.get();
            if let Some((free, _)) = cpu_pages {
                did |= free.step();
            }
            if !did && done {
                did |= late.step();
                if !did && let Some((_, gated)) = cpu_pages {
                    did |= gated.step();
                }
            }
            if did {
                if let Some(t) = idle_since.take() {
                    idle_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                spins = 0;
                continue;
            }
            if done
                && late.spent()
                && cpu_pages.is_some_and(|(free, gated)| free.spent() && gated.spent())
            {
                break;
            }
            // Waiting: for the batch's last chunks (bg workers) or for the
            // CPU watch's pages (the caller's take).
            idle_since.get_or_insert_with(Instant::now);
            spins += 1;
            if spins < 64 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
        if let Some(t) = idle_since {
            idle_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    };
    crate::sync_join::run(threads, job);
    let pages_ns = t_pages.elapsed().as_nanos() as u64;
    // The batch is done: let it go (as the serial sync's tail does).
    if let Some(b) = &batch {
        let mut st = BG_SYNC.state.lock().unwrap_or_else(|e| e.into_inner());
        while b.active.load(Ordering::Acquire) > 0 {
            st = BG_SYNC.done_cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        if st.batch.as_ref().is_some_and(|cur| Arc::ptr_eq(cur, b)) {
            st.batch = None;
        }
    }
    // B1: what a page could not read meanwhile (the batch's too) comes back
    // now.
    let mut retries = Vec::new();
    push_retries(&heaps, &mut retries);
    if !retries.is_empty() {
        sync_pages(&retries);
    }
    let cpu_take = cpu_ns.load(Ordering::Relaxed);
    let npages = late.v.len() + cpu.get().map_or(0, |(f, g)| f.v.len() + g.v.len()) + retries.len();
    sync_split_line(ring_ns + cpu_take, pages_ns, npages);
    for (c, v) in PIPE.iter().zip([
        1,
        started.elapsed().as_nanos() as u64,
        cpu_take,
        idle_ns.load(Ordering::Relaxed),
    ]) {
        c.fetch_add(v, Ordering::Relaxed);
    }
}
