//! Pages of records read from the title's memory and handed to
//! [`crate::vkdesc`], on several threads when there are many; a range that
//! could not be read is kept for the next sync.

use super::*;

/// One piece of a page of a claimed heap to sync ([`piece`]).
#[cfg(windows)]
pub(super) struct SyncPage {
    pub(super) at: usize,
    pub(super) start: u64,
    pub(super) step: u64,
    pub(super) from: usize,
    pub(super) to: usize,
    /// `vram_home::DESC_PAGE`, `DESC_FED` or `DESC_REST` (the verifier's
    /// rest: its changed records are reported).
    pub(super) kind: u8,
    /// 8-bit 512 B (16-slot) sub-page dirty chunk mask for a single 4 KiB
    /// descriptor page (`0xFF` = scan all chunks; exact mask from
    /// `desc_ring_hook::drain_ring` when `VICTORY_VK_ARCH_A_SUBPAGE_DIRTY` is on).
    pub(super) subpage_mask: u8,
}

/// Fewest pieces a sync splits over threads.
#[cfg(windows)]
pub(super) const SYNC_SPLIT_MIN: usize = 12;

/// `VICTORY_VK_SYNC_THREADS` (default from the host's topology, 6 on a
/// 12-thread CPU: `victory_mem::cpu`; 1: on the submit thread only).
#[cfg(windows)]
pub(crate) fn sync_threads() -> usize {
    crate::cores::threads(victory_mem::cpu::Pool::Sync)
}

/// Pages a sync's threads take from; one more thread past 6 for every
/// [`SYNC_GRAIN`] pages (`victory_mem::cpu::par_threads`; up to 6: the
/// pages' own count).
#[cfg(windows)]
pub(super) fn sync_split_threads(pages: usize, threads: usize) -> usize {
    victory_mem::cpu::par_threads(pages, SYNC_GRAIN, threads)
}

/// Pages a sync gives one more thread past 6.
#[cfg(windows)]
const SYNC_GRAIN: usize = 8;

/// Wave 7B: per-thread CPU-time split inside `sync_pages` (summed across
/// worker threads, 10 s totals): `[read_ns, unchanged_ns, changed_ns,
/// unchanged_slots, changed_slots]`.
#[cfg(windows)]
pub(super) static SYNC_PAGE_SPLIT: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Records [`look_again`] found written over behind their page's sync
/// (since the last report).
#[cfg(windows)]
pub(super) static OVERTAKEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How often [`look_again`] reads a page before the next sync takes it.
#[cfg(windows)]
const LOOKS: usize = 4;

/// Whether the ring's sync reads `p` again anyway: our own stores and the
/// title's builders mark a ring page after its bytes.
#[cfg(windows)]
fn in_ring(p: &SyncPage) -> bool {
    #[cfg(test)]
    if ALL_IN_RING.load(std::sync::atomic::Ordering::Relaxed) {
        return true;
    }
    crate::vram_home::vk_ring_bounds().is_some_and(|(start, end)| p.from >= start && p.to <= end)
}

/// Every page counts as the ring's (a test process has no ring).
#[cfg(test)]
pub(crate) static ALL_IN_RING: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// The second look at page `p`, whose records the heaps now show as `synced`
/// (its bytes, frozen before they were written one by one).
///
/// Title threads make views meanwhile. A `Create*View` stores its record past
/// the CPU watch, so nothing marks the page, and writes its descriptor at once:
/// if that came between the freezing and the slot's write here, the older
/// record has won, and nothing would look at the page again. So every record
/// that is another one now is written once more, whatever its slot says it saw
/// last, until a look finds the bytes that were written. The title stores a
/// record before its descriptor: one this look still misses gets its
/// descriptor after everything written here.
#[cfg(windows)]
fn look_again(p: &SyncPage, synced: &mut [u8], now: &mut Vec<u8>) {
    // SAFETY: as in `sync_pages`, whose caller holds the heap list.
    let heap = unsafe { &*(p.at as *const Heap) };
    now.resize(synced.len(), 0);
    for _ in 0..LOOKS {
        // What was written here is out before the bytes are read.
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        if !read_heap_bytes(p.from, now) {
            break;
        }
        // As a rule nobody wrote meanwhile.
        if *synced == now[..] {
            return;
        }
        let slots = changed_slots(p.from, p.to, p.start as usize, p.step, heap.desc.count);
        let mut n = 0;
        for (index, words) in overtaken(synced, now, p, slots) {
            crate::vkdesc::mirror_words(heap, index, words);
            n += 1;
        }
        if n == 0 {
            return;
        }
        OVERTAKEN.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
        crate::vkdesc::bindless::mirror_page(p.from, now);
        synced.copy_from_slice(now);
    }
    // Unreadable now, or written faster than read: the next sync's.
    keep_for_retry(p.at, p.from, p.to);
}

/// The `slots` of `p` whose record differs between `was` and `is` (the bytes
/// of `p`), with the words it has in `is`. As in the sync, a record cut by the
/// page's ends is the other page's.
#[cfg(windows)]
pub(super) fn overtaken<'a>(
    was: &'a [u8],
    is: &'a [u8],
    p: &SyncPage,
    slots: std::ops::Range<u64>,
) -> impl Iterator<Item = (u32, [u32; 3])> + 'a {
    let (start, step, from) = (p.start, p.step, p.from);
    slots.filter_map(move |index| {
        let off = ((start + index * step) as usize).checked_sub(from)?;
        let at = off..off + step as usize;
        let words = |bytes: &[u8]| -> Option<[u32; 3]> {
            let (words, _) = bytes.get(at.clone())?.as_chunks::<4>();
            Some(std::array::from_fn(|i| u32::from_le_bytes(words[i])))
        };
        let is = words(is)?;
        (words(was)? != is).then_some((index as u32, is))
    })
}

/// Runs between the reading of a page and the writing of its records, once
/// (what a title thread does then).
#[cfg(test)]
pub(crate) static MEANWHILE: std::sync::Mutex<Option<Box<dyn FnOnce() + Send>>> =
    std::sync::Mutex::new(None);

/// The records of `pages` handed to [`crate::vkdesc::sync_page_fast`].
#[cfg(windows)]
pub(super) fn sync_pages(pages: &[SyncPage]) {
    let mut pages = pages.iter();
    sync_pages_from(&mut || pages.next());
}

/// [`sync_pages`] of the pages that `next` gives, each asked for when the one
/// before it is written. How many there were.
#[cfg(windows)]
pub(super) fn sync_pages_from<'a>(next: &mut dyn FnMut() -> Option<&'a SyncPage>) -> u64 {
    let Some(first) = next() else {
        return 0;
    };
    // vk-desc-micro-opt: one write-combined batch over the run's pages
    // (`VICTORY_VK_DESC_WC_RUN`), settled when this returns.
    let wc_run = crate::vkdesc::wc_run();
    // Wave 31 (`VICTORY_VK_W31_DESC_OPT`): the page buffer is this thread's,
    // kept from call to call, not 4 KiB zeroed on the stack each call (WPR
    // 2160: ~5% of the page sync's time was that `memset`, its lines cold).
    // Every page's bytes are read into it before they are used.
    let w31 = crate::vkdesc::w31::on();
    victory_vk::desc::heap::set_w31(w31);
    let mut kept = if w31 {
        SYNC_BUF.try_with(std::cell::Cell::take).ok().flatten()
    } else {
        None
    };
    let mut zeroed;
    let stack_buf: &mut [u8; crate::watch::PAGE] = match kept.as_deref_mut() {
        Some(b) => b,
        None if w31 => kept.insert(Box::new([0u8; crate::watch::PAGE])),
        None => {
            zeroed = [0u8; crate::watch::PAGE];
            &mut zeroed
        }
    };
    let mut heap_buf: Vec<u8> = Vec::new();
    let mut snap = crate::vkdesc::addr_snapshot();
    let (mut read_ns, mut unch_ns, mut chg_ns, mut unch_n, mut chg_n) =
        (0u64, 0u64, 0u64, 0u64, 0u64);
    let mut mirrored = false;
    // The pages to look at again ([`look_again`]), as they were read.
    let mut again: Vec<(&SyncPage, std::ops::Range<usize>)> = Vec::new();
    let [mut again_bytes, mut now] = LOOK_BUFS
        .try_with(std::cell::Cell::take)
        .unwrap_or_default();
    let batch = sync_slow::Batch::begin();
    let _arch_a_lock_batch = crate::vkdesc::arch_a::LockBatchScope::enter();
    let (mut done, mut longest, mut piece) = (
        0u64,
        sync_slow::Piece::default(),
        sync_slow::Piece::default(),
    );
    let mut began = std::time::Instant::now();
    // The counts when the piece under way began: changed records, views made.
    let views_made =
        || victory_vk::desc::cache::VIEWS_MADE.load(std::sync::atomic::Ordering::Relaxed);
    let mut counts = (0u64, views_made());
    let mut first = Some(first);
    while let Some(p) = first.take().or_else(&mut *next) {
        if done != 0 {
            let t = std::time::Instant::now();
            piece.write = (t - began).as_nanos() as u64;
            let now = (chg_n, views_made());
            (piece.changed, piece.views) = (now.0 - counts.0, now.1.wrapping_sub(counts.1));
            counts = now;
            if longest.ns() < piece.ns() {
                longest = piece;
            }
            piece = sync_slow::Piece::default();
            began = t;
        }
        done += 1;
        #[cfg(test)]
        sync_pull::tests::held_up();
        // SAFETY: registered heaps are live (removed when dropped); the
        // caller holds the list's read lock until every page is done.
        let heap = unsafe { &*(p.at as *const Heap) };
        let (from, to, start, step) = (p.from, p.to, p.start, p.step);
        let len = to - from;
        let page_bytes: &mut [u8] = if len <= stack_buf.len() {
            &mut stack_buf[..len]
        } else {
            heap_buf.resize(len, 0);
            &mut heap_buf[..]
        };
        let timed = {
            static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *ON.get_or_init(|| std::env::var("VICTORY_VK_SYNC_SPLIT").as_deref() == Ok("1"))
        };
        let t0 = timed.then(std::time::Instant::now);
        let ok = read_heap_bytes(from, page_bytes);
        if let Some(t) = t0 {
            read_ns += t.elapsed().as_nanos() as u64;
        }
        let t = std::time::Instant::now();
        piece.read = (t - began).as_nanos() as u64;
        began = t;
        if !ok {
            // B1: the watch's dirty bits were taken already; dropping
            // the range here lost its records for good (a no-access,
            // card-claimed page: claimed=432 in runs 1133/1134).
            keep_for_retry(p.at, from, to);
            continue;
        }
        if !in_ring(p) {
            let at = again_bytes.len();
            again_bytes.extend_from_slice(page_bytes);
            again.push((p, at..again_bytes.len()));
        }
        #[cfg(test)]
        if let Some(f) = MEANWHILE.lock().unwrap_or_else(|e| e.into_inner()).take() {
            f();
        }
        // T3.1: `t251`'s copy of the view heap gets the bytes just read
        // (nothing with the switch off or the heap in the ring's VRAM).
        mirrored |= crate::vkdesc::bindless::mirror_page(from, page_bytes);
        let range = changed_slots(from, to, start as usize, step, heap.desc.count);
        // VICTORY_VK_DESC_FEED_CHECK: a record that changed in the rest
        // (written bytes no held fed range covers) is a miss or a race; its
        // address goes to the next drain to tell (`heap_feed`).
        if p.kind == crate::vram_home::DESC_REST {
            let (mut u, mut c) = (0u64, 0u64);
            let mut changed_at: Vec<u64> = Vec::new();
            for index in range {
                let handle = start + index * step;
                let Some(off) = (handle as usize).checked_sub(from) else {
                    continue;
                };
                if let Some(record) = page_bytes.get(off..off + step as usize) {
                    let changed = crate::vkdesc::sync_record_with_snap(
                        heap,
                        index as u32,
                        record,
                        snap.as_mut(),
                    );
                    if changed {
                        c += 1;
                        changed_at.push(handle);
                    } else {
                        u += 1;
                    }
                }
            }
            unch_n += u;
            chg_n += c;
            use std::sync::atomic::Ordering::Relaxed;
            crate::heap_feed::DESC_SLOTS[2].fetch_add(u + c, Relaxed);
            crate::heap_feed::DESC_SLOTS[3].fetch_add(c, Relaxed);
            if !changed_at.is_empty() {
                let mut v = crate::heap_feed::DESC_REST_CHANGED
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let room = crate::heap_feed::DESC_REST_CAP.saturating_sub(v.len());
                v.extend(changed_at.into_iter().take(room));
            }
            continue;
        }
        if !timed {
            let mut u_tot = 0u64;
            let mut c_tot = 0u64;
            if p.subpage_mask != 0xFF
                && p.kind == crate::vram_home::DESC_PAGE
                && step == 32
                && crate::desc_ring_hook::subpage_dirty_on()
                && len <= 4096
            {
                let page_base = from & !0xfff;
                let mut mask = p.subpage_mask;
                while mask != 0 {
                    let lo = mask.trailing_zeros() as usize;
                    let shifted = mask >> lo;
                    let run_len = (!shifted).trailing_zeros() as usize;
                    let run_bits = ((1u16 << run_len) - 1) << lo;
                    mask &= !(run_bits as u8);
                    let cf = (page_base + lo * 512).max(from);
                    let ct = (page_base + (lo + run_len) * 512).min(to);
                    if cf < ct {
                        let sub_range =
                            changed_slots(cf, ct, start as usize, step, heap.desc.count);
                        if !sub_range.is_empty() {
                            let (u, c) = crate::vkdesc::sync_page_fast(
                                heap,
                                page_bytes,
                                from,
                                start,
                                step,
                                sub_range,
                                snap.as_mut(),
                            );
                            u_tot += u;
                            c_tot += c;
                        }
                    }
                }
            } else {
                let (u, c) = crate::vkdesc::sync_page_fast(
                    heap,
                    page_bytes,
                    from,
                    start,
                    step,
                    range,
                    snap.as_mut(),
                );
                u_tot = u;
                c_tot = c;
            }
            let (u, c) = (u_tot, c_tot);
            unch_n += u;
            chg_n += c;
            if p.kind == crate::vram_home::DESC_FED {
                use std::sync::atomic::Ordering::Relaxed;
                crate::heap_feed::DESC_SLOTS[0].fetch_add(u + c, Relaxed);
                crate::heap_feed::DESC_SLOTS[1].fetch_add(c, Relaxed);
            }
            if p.kind == crate::vram_home::DESC_MISS {
                crate::desc_ring_hook::miss_synced(from, c, page_bytes);
            }
            continue;
        }
        let chg_before = chg_n;
        for index in range {
            // A record that straddles the range's ends is left to
            // the range that holds its first byte.
            let handle = start + index * step;
            let Some(off) = (handle as usize).checked_sub(from) else {
                continue;
            };
            if let Some(record) = page_bytes.get(off..off + step as usize) {
                let ts = std::time::Instant::now();
                let changed =
                    crate::vkdesc::sync_record_with_snap(heap, index as u32, record, snap.as_mut());
                let dt = ts.elapsed().as_nanos() as u64;
                if changed {
                    chg_ns += dt;
                    chg_n += 1;
                } else {
                    unch_ns += dt;
                    unch_n += 1;
                }
            }
        }
        if p.kind == crate::vram_home::DESC_MISS {
            crate::desc_ring_hook::miss_synced(from, chg_n - chg_before, page_bytes);
        }
    }
    if mirrored {
        // The copy is write-combined: drained before the submit reads it.
        victory_vk::desc::view_table::HeapCopy::fence();
    }
    let t = std::time::Instant::now();
    piece.write = (t - began).as_nanos() as u64;
    (piece.changed, piece.views) = (chg_n - counts.0, views_made().wrapping_sub(counts.1));
    use std::sync::atomic::Ordering::Relaxed;
    SYNC_PAGE_SPLIT[0].fetch_add(read_ns, Relaxed);
    SYNC_PAGE_SPLIT[1].fetch_add(unch_ns, Relaxed);
    SYNC_PAGE_SPLIT[2].fetch_add(chg_ns, Relaxed);
    SYNC_PAGE_SPLIT[3].fetch_add(unch_n, Relaxed);
    SYNC_PAGE_SPLIT[4].fetch_add(chg_n, Relaxed);
    // Wave 31: the buffer back for this thread's next run.
    if kept.is_some() {
        let _ = SYNC_BUF.try_with(|c| c.set(kept));
    }
    // The run's batched stores land first: a second look is at what is out.
    drop(wc_run);
    for (p, bytes) in again {
        look_again(p, &mut again_bytes[bytes], &mut now);
    }
    if again_bytes.capacity() <= LOOK_KEEP {
        again_bytes.clear();
        let _ = LOOK_BUFS.try_with(|c| c.set([again_bytes, now]));
    }
    // (With the settling of the stores and the second looks.)
    piece.settle = t.elapsed().as_nanos() as u64;
    if longest.ns() < piece.ns() {
        longest = piece;
    }
    sync_slow::pieces_done(&batch, done, unch_n + chg_n, chg_n, longest);
    done
}

/// Bytes of pages to look at again whose room a thread keeps.
#[cfg(windows)]
const LOOK_KEEP: usize = 256 << 10;

#[cfg(windows)]
std::thread_local! {
    /// Wave 31: this thread's [`sync_pages`] page buffer between runs.
    static SYNC_BUF: std::cell::Cell<Option<Box<[u8; crate::watch::PAGE]>>> =
        const { std::cell::Cell::new(None) };
    /// The pages to look at again as they were read, and the later read.
    static LOOK_BUFS: std::cell::Cell<[Vec<u8>; 2]> =
        const { std::cell::Cell::new([const { Vec::new() }; 2]) };
}

/// B1 (Neon 12-03): a heap range a sync could not read, kept for the next
/// sync (heap object, from, to). At most [`RETRY_KEPT`].
#[cfg(windows)]
static RETRY: std::sync::Mutex<Vec<(usize, usize, usize)>> = std::sync::Mutex::new(Vec::new());
#[cfg(windows)]
const RETRY_KEPT: usize = 16 << 10;

/// `[first reads failed, read through the engine instead, kept for a retry,
/// retries dropped because the list was full]` (the per-600 line).
#[cfg(windows)]
static HEAP_READS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// B1's counters: `[failed, through the engine, kept, dropped]`.
#[cfg(windows)]
pub(crate) fn heap_read_counts() -> [u64; 4] {
    std::array::from_fn(|i| HEAP_READS[i].load(std::sync::atomic::Ordering::Relaxed))
}

/// The title's heap bytes at `from`: as the title sees them (a fault on a
/// card-claimed page fetches it back), else through the memory engine, which
/// reads class B through its page bytes and never faults.
#[cfg(windows)]
pub(crate) fn read_heap_bytes(from: usize, out: &mut [u8]) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    if crate::title_mem::read_into(from as *const u8, out) {
        return true;
    }
    HEAP_READS[0].fetch_add(1, Relaxed);
    let backend = if cfg!(test) {
        crate::backend::vk_if_made()
    } else {
        crate::backend::vk()
    };
    let engine_read = backend.is_some_and(|b| b.engine.read_bytes(from as u64, out));
    if engine_read {
        HEAP_READS[1].fetch_add(1, Relaxed);
    }
    engine_read
}

#[cfg(windows)]
pub(super) fn keep_for_retry(heap: usize, from: usize, to: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    let mut r = RETRY.lock().unwrap_or_else(|e| e.into_inner());
    if r.len() < RETRY_KEPT {
        r.push((heap, from, to));
        HEAP_READS[2].fetch_add(1, Relaxed);
    } else {
        HEAP_READS[3].fetch_add(1, Relaxed);
    }
}

/// The kept ranges of heap `heap`, taken.
#[cfg(windows)]
pub(super) fn heap_retries(heap: usize) -> Vec<(usize, usize)> {
    let mut r = RETRY.lock().unwrap_or_else(|e| e.into_inner());
    if r.is_empty() {
        return Vec::new();
    }
    let mut mine = Vec::new();
    r.retain(|&(h, from, to)| {
        if h == heap {
            mine.push((from, to));
            false
        } else {
            true
        }
    });
    mine
}

/// Title descriptor slots in a changed byte range that have host counterparts.
/// `range_end` is exclusive.
#[cfg(windows)]
pub(super) fn changed_slots(
    range_from: usize,
    range_end: usize,
    heap_start: usize,
    step: u64,
    mirrored_count: u32,
) -> std::ops::Range<u64> {
    let from = (range_from - heap_start) as u64;
    let to = (range_end - heap_start) as u64;
    let first = from / step;
    let last = to.div_ceil(step).min(u64::from(mirrored_count));
    first.min(last)..last
}
