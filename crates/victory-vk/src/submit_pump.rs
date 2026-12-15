//! One memory half per pump (`VICTORY_VK_PUMP_MEM`, on by default; `=0` runs
//! it per batch as before) and fused same-queue batches
//! (`VICTORY_VK_PUMP_FUSE`, on by default with it).
//!
//! **Why** (run 1676, house/city bench, PIPE_SUBMIT=1): `vk-pipe-submit` spent
//! 31.3 ms a frame. The memory half (`MemRelease::before` + the release hook +
//! `MemRelease::after`) ran once per *batch*, 4,733 times in 10 s for 1,040
//! pumps (about 28 a frame), at about 0.54 ms each before the hook. Most of
//! that is per-call: page-table, carry, guard and ownership locks the title's
//! fault handlers contend for, the protect shards, the sparse flush
//! (`vkQueueBindSparse`), the write-log drain, the re-arm syscalls and the
//! texture walk.
//!
//! **What changes.** A pump's batches (`Core::pump`) are planned before any
//! goes out. The first batch with a list segment, the *lead*, runs the
//! memory half for every list of the pump (their names, pushes, fills,
//! binds, card-base reads and the hook's uploads go into its prelude). Later
//! batches with segments, the *followers*, run none; their first item waits
//! on the lead's binds (their transfer value) and, on another queue, on the
//! lead's first item (its prelude) when the prelude wrote memory or read the
//! card's bytes. (Run 1679 also waited on that first item for binds alone:
//! async compute queued behind a whole graphics segment, the card went from
//! 82-93% to 50-70% busy in lot and frames got ~12 ms slower.) The claims of every list (each
//! queue's lists to their last reserved value) and the commits go once, after
//! the pump's last batch is given to Vulkan.
//!
//! **Why it is the same memory model.** It is the release of all the pump's
//! lists as one batch:
//! - The first release of a pump already drained the whole write log and
//!   pushed every CPU write, whichever list reads it, and other queues
//!   already waited on that prelude (`prep_wait`, bug B). Merging moves only
//!   the names, fills and binds of the later lists into it, and the followers
//!   wait on it explicitly.
//! - A follower's own half pushed only writes made during the pump (after
//!   the title's submit that released the work), which the title cannot
//!   expect the card to see; they go with the next pump, as any later write.
//! - The claims cover the same runs (resolved with the binds, WP-M13), at an
//!   epoch no earlier than before on any queue (the end of the pump's handed
//!   values), so a copy-back waits for every write it could read.
//! - Copy-backs (`run_item`) take the submitter's lock, so none runs between
//!   the lead and the claim.
//!
//! **Fusion.** `Core::pump` ends a batch before an item that waits on another
//! queue so that the batch's memory half and hoisted clamps run after the
//! wait (L3, L5). With one memory half per pump (in the lead's first item)
//! only the clamps matter, and they sit in their own item's submit info,
//! after its own wait. So adjacent batches of one queue go in one
//! `vkQueueSubmit2`, each item keeping its wait (a value an earlier batch of
//! the pump gave to Vulkan).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::submit_core::{Batch, Work};

/// `VICTORY_VK_PUMP_MEM` (default on), or what [`set_pump_mem`] said last.
pub(crate) fn pump_mem_on() -> bool {
    match PUMP_MEM_SET.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            static ON: OnceLock<bool> = OnceLock::new();
            *ON.get_or_init(|| std::env::var("VICTORY_VK_PUMP_MEM").map_or(true, |v| v != "0"))
        }
    }
}

/// 0: the environment decides; 1: off; 2: on.
static PUMP_MEM_SET: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Sets [`pump_mem_on`] from the glue's in-run A/B switch (it calls this at
/// each release; a pump plans with the value it reads at its start, so a
/// flip takes effect at the next pump).
pub fn set_pump_mem(on: bool) {
    PUMP_MEM_SET.store(if on { 2 } else { 1 }, Ordering::Relaxed);
}

/// `VICTORY_VK_PUMP_FUSE` (default on; only with [`pump_mem_on`]).
pub(crate) fn pump_fuse_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_PUMP_FUSE").map_or(true, |v| v != "0"))
}

/// How a batch takes part in the pump's memory half.
#[derive(Clone, Copy, Debug)]
pub(crate) enum MemMode<'a> {
    /// Its own memory half (as before): every batch when the pump isn't
    /// merged.
    PerBatch,
    /// The lead: the memory half for every list of the pump; `after` is left
    /// to the end of the pump.
    Lead(&'a [u64]),
    /// A follower: no memory half. Its first item waits on the lead's
    /// binds' transfer value and on the lead's prelude (H17a: its own
    /// prelude signal, or its first item's value as before).
    Follow {
        lead: Option<crate::submit::PrepPoint>,
        binds: Option<u64>,
    },
}

/// A merged pump.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Merged {
    /// The lead's index in the (fused) batches.
    pub lead: usize,
    /// Every list with a segment in the pump, by first appearance.
    pub lists: Vec<u64>,
    /// Per queue, the latest last-segment value of its lists (0: none).
    pub claim_to: [u64; 3],
}

/// Pumps merged, memory halves saved (follower batches), and batches fused
/// away (one `vkQueueSubmit2` each), all time.
pub static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn has_segment(b: &Batch) -> bool {
    b.items
        .iter()
        .any(|p| matches!(p.item.work, Work::Segment { .. }))
}

/// Adjacent batches of one queue in one (the order is kept).
fn fuse(batches: Vec<Batch>) -> (Vec<Batch>, u64) {
    let mut out: Vec<Batch> = Vec::with_capacity(batches.len());
    let mut fused = 0;
    for b in batches {
        match out.last_mut() {
            Some(last) if last.qi == b.qi => {
                last.items.extend(b.items);
                fused += 1;
            }
            _ => out.push(b),
        }
    }
    (out, fused)
}

/// [`fuse`]'s batches (the FIFO deadlock test, `submit_core`).
#[cfg(test)]
pub(crate) fn fuse_for_test(batches: Vec<Batch>) -> Vec<Batch> {
    fuse(batches).0
}

/// Plans the pump's memory half: the batches (fused when on) and, when more
/// than one batch would run a memory half or batches were fused, the merge.
/// `list_last` is the core's last reserved value of a list.
pub(crate) fn plan(
    batches: Vec<Batch>,
    list_last: impl Fn(u64) -> Option<u64>,
) -> (Vec<Batch>, Option<Merged>) {
    if !pump_mem_on() || batches.len() < 2 {
        return (batches, None);
    }
    let with_segments = batches.iter().filter(|b| has_segment(b)).count();
    if with_segments == 0 {
        return (batches, None);
    }
    let (batches, fused) = if pump_fuse_on() {
        fuse(batches)
    } else {
        (batches, 0)
    };
    // A single batch with segments and nothing fused: the per-batch path is
    // this already.
    if with_segments < 2 && fused == 0 {
        return (batches, None);
    }
    let mut lead = None;
    let mut lists: Vec<u64> = Vec::new();
    let mut claim_to = [0u64; 3];
    let mut halves = 0u64;
    for (i, b) in batches.iter().enumerate() {
        let mut any = false;
        for p in &b.items {
            if let Work::Segment { list, .. } = p.item.work {
                any = true;
                if !lists.contains(&list) {
                    lists.push(list);
                    if let Some(v) = list_last(list) {
                        claim_to[b.qi] = claim_to[b.qi].max(v);
                    }
                }
            }
        }
        if any {
            halves += 1;
            lead.get_or_insert(i);
        }
    }
    let lead = lead.expect("a batch with segments");
    COUNTS[0].fetch_add(1, Ordering::Relaxed);
    COUNTS[1].fetch_add(halves.saturating_sub(1), Ordering::Relaxed);
    COUNTS[2].fetch_add(fused, Ordering::Relaxed);
    (
        batches,
        Some(Merged {
            lead,
            lists,
            claim_to,
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::submit_core::{Item, Planned};

    fn item(work: Work, value: u64, wait: Option<(usize, u64)>) -> Planned {
        Planned {
            item: Item {
                cond: None,
                work,
                value,
                queued_ms: 0,
                blocked: false,
                dumped: false,
            },
            wait,
        }
    }

    fn seg(list: u64, value: u64, wait: Option<(usize, u64)>) -> Planned {
        item(Work::Segment { list, seg: 0 }, value, wait)
    }

    fn batch(qi: usize, items: Vec<Planned>) -> Batch {
        Batch { qi, items }
    }

    fn last_of(id: u64) -> Option<u64> {
        // List `id`'s last segment at value `10 * id`.
        Some(10 * id)
    }

    #[test]
    fn one_batch_is_left_alone() {
        let (b, m) = plan(vec![batch(0, vec![seg(1, 1, None)])], last_of);
        assert_eq!(b.len(), 1);
        assert!(m.is_none());
    }

    #[test]
    fn one_batch_with_segments_among_others_is_left_alone() {
        let batches = vec![
            batch(0, vec![seg(1, 1, None)]),
            batch(1, vec![item(Work::Present { id: 1 }, 1, None)]),
        ];
        let (b, m) = plan(batches, last_of);
        assert_eq!(b.len(), 2);
        assert!(m.is_none());
    }

    #[test]
    fn the_first_batch_with_segments_leads_every_list_of_the_pump() {
        let batches = vec![
            batch(1, vec![item(Work::Nothing, 1, None)]),
            batch(0, vec![seg(1, 1, None), seg(2, 2, None)]),
            batch(1, vec![seg(3, 2, Some((0, 2)))]),
            batch(0, vec![seg(2, 3, Some((1, 2))), seg(4, 4, None)]),
        ];
        let (b, m) = plan(batches, last_of);
        let m = m.expect("merged");
        // Nothing fuses: no two adjacent batches share a queue.
        assert_eq!(b.len(), 4);
        assert_eq!(m.lead, 1);
        assert_eq!(m.lists, vec![1, 2, 3, 4]);
        // Queue 0's lists end at 10, 20, 40; queue 1's at 30.
        assert_eq!(m.claim_to, [40, 30, 0]);
    }

    #[test]
    fn adjacent_batches_of_one_queue_fuse_keeping_order_and_waits() {
        let batches = vec![
            batch(1, vec![seg(5, 1, None)]),
            batch(0, vec![seg(1, 1, None)]),
            batch(0, vec![seg(2, 2, Some((1, 1))), seg(3, 3, None)]),
            batch(2, vec![item(Work::Nothing, 1, None)]),
        ];
        let (b, m) = plan(batches, last_of);
        let m = m.expect("merged");
        assert_eq!(b.len(), 3);
        assert_eq!(b[1].qi, 0);
        let values: Vec<u64> = b[1].items.iter().map(|p| p.item.value).collect();
        assert_eq!(values, vec![1, 2, 3]);
        assert_eq!(b[1].items[1].wait, Some((1, 1)));
        assert_eq!(m.lead, 0);
        assert_eq!(m.lists, vec![5, 1, 2, 3]);
        assert_eq!(m.claim_to, [30, 50, 0]);
    }

    #[test]
    fn a_fused_single_batch_is_merged_so_its_half_is_claimed_at_the_end() {
        let batches = vec![
            batch(0, vec![seg(1, 1, None)]),
            batch(0, vec![seg(2, 2, Some((1, 7)))]),
        ];
        let (b, m) = plan(batches, last_of);
        assert_eq!(b.len(), 1);
        let m = m.expect("merged");
        assert_eq!(m.lead, 0);
        assert_eq!(m.lists, vec![1, 2]);
        assert_eq!(m.claim_to, [20, 0, 0]);
    }
}
