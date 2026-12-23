//! The written pages of a heap, taken from the kernel's write watch, whole or
//! by the ring's written ranges.

use super::*;

#[cfg(windows)]
pub(super) fn take_ring_write_watch_pages() -> Vec<SyncPage> {
    let Some((r_start, r_end)) = crate::vram_home::vk_ring_bounds() else {
        return Vec::new();
    };
    let _one = SYNCING.lock().unwrap_or_else(|e| e.into_inner());
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let mut work: Vec<SyncPage> = Vec::new();
    for &(start, end, at) in heaps.iter() {
        // SAFETY: registered heaps are live while `heaps` is read-locked.
        let heap = unsafe { &*(at as *const Heap) };
        let Some(step) = increment(heap.desc.kind) else {
            continue;
        };
        if !crate::vkdesc::claimed(at, heap.samplers()) || heap.written.is_some() {
            continue;
        }
        let o_from = (start as usize).max(r_start);
        let o_to = (end as usize).min(r_end);
        if o_from >= o_to {
            continue;
        }
        let step = u64::from(step);
        query_ring_write_watch(o_from, o_to, false, |pf, pt, kind| {
            push_sync_pages(&mut work, at, start, end, step, pf, pt, kind);
        });
    }
    work
}

/// `VICTORY_VK_DESC_TAKE_NARROW` (default on; `0`: off). The submit
/// thread's own take asks the write watch about the descriptor heap's
/// overlap with the ring (27 MiB in run 1781) instead of draining the whole
/// 174 MiB ring for the ring's VRAM copy (`VICTORY_VK_RING_SINGLE_WW`).
/// `GetWriteWatch` costs by the range asked, not the pages written (offline,
/// 174 vs 27 MiB: 150-260 µs vs 27-41 µs a call); run 1781's ~1,800 own
/// takes a 10 s cost 707-846 ms of `take_ms` on the submit thread, while the
/// copy's drain (`vk-pipe-submit`'s release) did ~1,800 drains of its own
/// (`ww_ms` 300-480). The ring's other pages keep their write-watch bits for
/// the copy's own drain; the overlap's go to both bitmaps here, as before.
/// The 10 s line's `ring_ww` shows which drain the copy took.
#[cfg(windows)]
pub(super) fn take_narrow_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_DESC_TAKE_NARROW").map_or(true, |v| v.trim() != "0")
    })
}

/// The written ranges of the heap's ring overlap `[o_from, o_to)`: the
/// ring's write watch (through its hub, shared with the ring's VRAM copy),
/// or with the descriptor-table hooks in (`crate::desc_ring_hook`) their
/// marks instead (`VICTORY_VK_DESC_RING_NO_WW`) or beside it, compared
/// (`VICTORY_VK_DESC_RING_HOOK_VERIFY`). Without `GetWriteWatch` here the
/// ring's VRAM copy drains the whole ring itself (no page of it is lost).
#[cfg(windows)]
pub(super) fn query_ring_write_watch(
    o_from: usize,
    o_to: usize,
    drain_full: bool,
    mut on_range: impl FnMut(usize, usize, u8),
) {
    use crate::desc_ring_hook::{self as hook, RingMode};
    match hook::ring_mode(o_from, o_to) {
        RingMode::Ww => {
            crate::vram_home::query_vk_ring_desc_dirty(o_from, o_to, drain_full, on_range);
        }
        RingMode::WwDrain => {
            crate::vram_home::query_vk_ring_desc_dirty(o_from, o_to, drain_full, on_range);
            hook::drop_marks(o_from, o_to);
        }
        RingMode::NoWw => hook::drain_ring(o_from, o_to, |pf, pt| {
            on_range(pf, pt, crate::vram_home::DESC_PAGE);
        }),
        RingMode::Verify => {
            let mut ranges = Vec::new();
            crate::vram_home::query_vk_ring_desc_dirty(o_from, o_to, drain_full, |f, t, k| {
                ranges.push((f, t, k));
            });
            hook::verify_ring(o_from, o_to, &mut ranges);
            for (f, t, k) in ranges {
                on_range(f, t, k);
            }
        }
    }
}

/// Takes the pages of `work` that lie wholly outside `[start, end)` (the
/// ring) out of it. One across an end is part of the ring's.
#[cfg(windows)]
pub(super) fn take_outside(work: &mut Vec<SyncPage>, start: usize, end: usize) -> Vec<SyncPage> {
    let (out, inside) = std::mem::take(work)
        .into_iter()
        .partition(|p| p.to <= start || p.from >= end);
    *work = inside;
    out
}

/// Splits the written range `[pf, pt)` of the heap at `at` (`[start, end)`,
/// records of `step` bytes) into page-sized pieces for `sync_pages`. A range
/// the heap feed announced (`DESC_FED`) is first grown to whole records: it
/// may begin or end inside one.
#[cfg(windows)]
#[allow(clippy::too_many_arguments)]
pub(super) fn push_sync_pages(
    work: &mut Vec<SyncPage>,
    at: usize,
    start: u64,
    end: u64,
    step: u64,
    pf: usize,
    pt: usize,
    kind: u8,
) {
    let (pf, pt) = if kind == crate::vram_home::DESC_FED {
        let r = victory_mem::Range {
            start: pf as u64,
            end: pt as u64,
        };
        match victory_mem::desc_feed::whole_records(r, start, step, end) {
            Some(r) => (r.start as usize, r.end as usize),
            None => return,
        }
    } else {
        (pf, pt)
    };
    let mut page = pf & !(crate::watch::PAGE - 1);
    while page < pt {
        let from = page.max(pf);
        let to = (page + crate::watch::PAGE).min(pt);
        page += crate::watch::PAGE;
        work.push(SyncPage {
            at,
            start,
            step,
            from,
            to,
            kind,
        });
    }
}
