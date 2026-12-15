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
//! `VICTORY_VK_SYNC_PIPE` (default off; `1`: on; in-run A/B-able). Off since
//! house-pan runs 1920 (spinning helpers) and 1923 (two phases, no spin):
//! sync_ms rose to ~9.1-9.2 ms/f from 7.2 (run 1915, serial with early
//! pages) and fast-r/fast-l went 91-102 ms from 86-88. The CPU-watch take
//! beside the helpers costs more than the overlap saves (the take's
//! VirtualProtects and hashes contend with the pages for the same cores).

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use super::{
    BG_SYNC, BgBatch, SHADER_HEAPS, SYNCING, SyncPage, TAKE_SPLIT, drain_bg_batch_held,
    push_retries, sync_pages, sync_split_line, take_own_pages_parts,
};

/// Pages a thread takes at a time.
const CHUNK: usize = 4;

/// `[syncs, their wall ns, the CPU-watch take's ns, ns the submit thread
/// waited for the batch's last chunks]` since the last [`counts`].
static PIPE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`PIPE`], taken (the sync's 10 s line).
pub(super) fn counts() -> [u64; 4] {
    std::array::from_fn(|i| PIPE[i].swap(0, Ordering::Relaxed))
}

pub(super) fn on() -> bool {
    crate::toggled!("VICTORY_VK_SYNC_PIPE")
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

    /// Pages not handed out yet.
    fn left(&self) -> usize {
        self.v
            .len()
            .saturating_sub(self.next.load(Ordering::Relaxed))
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
    // Phase 1: the helpers take what is ready (the batch's pages; the CPU
    // watch's outside the ring once taken; the rest once the batch is done)
    // while the submit thread takes the CPU watch, and leave when nothing is
    // ready: no thread spins for work (run 1920's waiting helpers spun
    // ~2-3 s per 10 s, CPU the title lost).
    let step = || -> bool {
        let mut did = false;
        if let Some(b) = &batch
            && !batch_done.load(Ordering::Acquire)
        {
            // Entered only while it has pages: a thread inside counts as
            // active, and helpers re-entering a spent batch could keep the
            // count above 0 for each other.
            if b.cursor.load(Ordering::Relaxed) < b.pages.len() {
                drain_bg_batch_held(b, false);
                did = true;
            }
            // Every chunk handed out is done once no thread is inside.
            if b.active.load(Ordering::SeqCst) == 0
                && b.cursor.load(Ordering::SeqCst) >= b.pages.len()
            {
                batch_done.store(true, Ordering::Release);
            }
        }
        let cpu_pages = cpu.get();
        if let Some((free, _)) = cpu_pages
            && free.step()
        {
            return true;
        }
        if batch_done.load(Ordering::Acquire) {
            if late.step() {
                return true;
            }
            if let Some((_, gated)) = cpu_pages
                && gated.step()
            {
                return true;
            }
        }
        did
    };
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
        while step() {}
    };
    crate::sync_join::run(threads, job);
    // The batch's last chunks (bg workers inside it): wait, then let it go
    // (as the serial sync's tail does).
    let t_tail = Instant::now();
    if let Some(b) = &batch {
        let mut st = BG_SYNC.state.lock().unwrap_or_else(|e| e.into_inner());
        while b.active.load(Ordering::Acquire) > 0 {
            st = BG_SYNC.done_cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        if st.batch.as_ref().is_some_and(|cur| Arc::ptr_eq(cur, b)) {
            st.batch = None;
        }
    }
    batch_done.store(true, Ordering::Release);
    idle_ns.fetch_add(t_tail.elapsed().as_nanos() as u64, Ordering::Relaxed);
    // Phase 2: whatever is left, all of it ready now.
    let left = late.left() + cpu.get().map_or(0, |(f, g)| f.left() + g.left());
    if left > 0 {
        let rest = || while step() {};
        if left >= super::SYNC_SPLIT_MIN {
            crate::sync_join::run(super::sync_split_threads(left, threads), rest);
        } else {
            rest();
        }
    }
    let pages_ns = t_pages.elapsed().as_nanos() as u64;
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
