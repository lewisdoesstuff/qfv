//! The submitter's decision core (WP-22; core review L12, main 12-02): the
//! holdback FIFOs, wait resolution, the in-flight writes later waits can
//! wait for on a timeline, batch planning, and where `run_item` and the
//! sparse flushes go on the timelines. It is a pure state machine over
//! timeline values: `submit::Shared` drives it under the submitter's lock
//! and makes the Vulkan calls it plans; the tests drive it with fake
//! timelines (CPU, loom and a randomized scheduler), so the most
//! deadlock-prone code is the most tested.
//!
//! Rules it keeps (each one a test below, with its source):
//! - Title order per queue: an item goes to Vulkan only after every item
//!   queued before it on its queue (holdback FIFO, review C1a).
//! - A wait is met in memory, or becomes a timeline wait on an in-flight
//!   write that satisfies it, or holds its queue. A completed write is never
//!   waited on (it is pruned): memory decides (core review L6a).
//! - Every write in flight on a key is kept, not only the last (L6, `==`).
//! - Fence keys carry the slot's generation, so a reused slot never matches
//!   its last owner's signals (L6b).
//! - A batch never runs an item before an earlier item's wait: a batch ends
//!   before any item that waits on a timeline, so each list's hoisted clamps
//!   and the release's memory half run after the waits before them (L3, L5).
//! - Every transfer-queue operation waits on the previous transfer value
//!   (sparse binds and moved `run_item`s; L2).
//! - Values handed to Vulkan only grow, per queue.

use std::collections::{HashMap, VecDeque};

use crate::list::ValueWait;
use crate::submit::{FenceSlot, SubmitStats, holds};

pub(crate) const TRANSFER: usize = 2;

/// What an item waits for.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Cond {
    Title(ValueWait),
    /// A title fence's slot at `value` or more.
    Fence {
        slot: FenceSlot,
        value: u64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Key {
    Title(u64),
    /// Slot id and generation.
    Fence(u32, u32),
}

/// A write handed to Vulkan and not yet completed: its value, and the
/// timeline value on `queue` after which it is done.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Known {
    pub value: u64,
    pub wide: bool,
    pub queue: usize,
    pub at: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Work {
    /// Segment `seg` of list `list`.
    Segment { list: u64, seg: usize },
    /// A title fence's `Signal`: the card stores `value` in `slot`.
    Signal { slot: FenceSlot, value: u64 },
    /// A queue-level wait with nothing else.
    Nothing,
    /// The title's flip `id` (the driver keeps what it blits and presents).
    Present { id: u64 },
}

/// One title operation on a queue, with its reserved timeline value.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Item {
    pub cond: Option<Cond>,
    pub work: Work,
    pub value: u64,
    /// When it was queued (the caller's clock, ms), for the held-age dump.
    pub queued_ms: u64,
    /// Counted in `SubmitStats::held` already.
    pub blocked: bool,
    /// Dumped as held too long already (L7: once per item).
    pub dumped: bool,
}

/// A segment as the core sees it: its wait and its value writes.
#[derive(Clone, Debug, Default)]
pub(crate) struct SegMeta {
    pub wait: Option<ValueWait>,
    /// (title address, value, wide).
    pub writes: Vec<(u64, u64, bool)>,
}

#[derive(Clone, Debug)]
struct ListMeta {
    segs: Vec<SegMeta>,
    /// The reserved value of its last segment.
    last: u64,
}

#[derive(Default)]
struct QState {
    /// The last value handed out (held items included).
    reserved: u64,
    /// The last value given to Vulkan.
    handed: u64,
    held: VecDeque<Item>,
}

/// An item going to Vulkan, with the timeline wait it needs.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Planned {
    pub item: Item,
    pub wait: Option<(usize, u64)>,
}

/// One `vkQueueSubmit2` worth of items on queue `qi`. Only the first item
/// can carry a timeline wait (a batch ends before any other that does).
#[derive(Clone, Debug)]
pub(crate) struct Batch {
    pub qi: usize,
    pub items: Vec<Planned>,
}

/// Where a `run_item` goes: queue `qi` at `value`, after `waits`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Placement {
    pub qi: usize,
    pub value: u64,
    pub waits: Vec<(usize, u64)>,
    pub moved: bool,
}

/// A transfer-queue value for a sparse flush: it signals `value` and waits
/// on `prev` (the previous transfer value, 0 for none; L2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TransferValue {
    pub value: u64,
    pub prev: u64,
}

/// A head item held past the dump age (L7).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Stuck {
    pub qi: usize,
    pub item: Item,
    pub age_ms: u64,
}

#[derive(Default)]
pub(crate) struct Core {
    q: [QState; 3],
    known: HashMap<Key, Vec<Known>>,
    lists: HashMap<u64, ListMeta>,
    next_list: u64,
    /// The values every timeline has completed (from `completed`).
    done: [u64; 3],
    pub stats: SubmitStats,
}

impl Core {
    pub fn reserved(&self, qi: usize) -> u64 {
        self.q[qi].reserved
    }

    pub fn handed(&self) -> [u64; 3] {
        [self.q[0].handed, self.q[1].handed, self.q[2].handed]
    }

    pub fn held(&self, qi: usize) -> usize {
        self.q[qi].held.len()
    }

    pub fn any_held(&self) -> bool {
        self.q.iter().any(|q| !q.held.is_empty())
    }

    /// The epoch of value `v` on `qi`: `v` there and the other queues'
    /// handed values (the guarantee to vk-mem, 12-02).
    pub fn epoch_with(&self, qi: usize, v: u64) -> [u64; 3] {
        let mut e = self.handed();
        e[qi] = v;
        e
    }

    /// The reserved value of list `list`'s last segment (the claim epoch of
    /// its writes, vk-mem 12-02), while the list is known.
    pub fn list_last(&self, list: u64) -> Option<u64> {
        self.lists.get(&list).map(|l| l.last)
    }

    /// Queues a list's segments on `qi`, one item each (FIFO behind what
    /// `qi` holds). Returns the list id and its last segment's value, or
    /// `None` for a list without segments.
    pub fn submit_list(
        &mut self,
        qi: usize,
        segs: Vec<SegMeta>,
        now_ms: u64,
    ) -> Option<(u64, u64)> {
        if segs.is_empty() {
            return None;
        }
        let id = self.next_list;
        self.next_list += 1;
        for (seg, s) in segs.iter().enumerate() {
            self.q[qi].reserved += 1;
            let value = self.q[qi].reserved;
            self.q[qi].held.push_back(Item {
                cond: s.wait.map(Cond::Title),
                work: Work::Segment { list: id, seg },
                value,
                queued_ms: now_ms,
                blocked: false,
                dumped: false,
            });
        }
        let last = self.q[qi].reserved;
        self.lists.insert(id, ListMeta { segs, last });
        Some((id, last))
    }

    /// Queues one item (a signal or a queue-level wait); its value.
    pub fn push(&mut self, qi: usize, cond: Option<Cond>, work: Work, now_ms: u64) -> u64 {
        self.q[qi].reserved += 1;
        let value = self.q[qi].reserved;
        self.q[qi].held.push_back(Item {
            cond,
            work,
            value,
            queued_ms: now_ms,
            blocked: false,
            dumped: false,
        });
        value
    }

    /// The timelines have completed `done`: writes done by then are
    /// forgotten (memory shows them, or a copy-back does; L6a).
    pub fn completed(&mut self, done: [u64; 3]) {
        for i in 0..3 {
            self.done[i] = self.done[i].max(done[i]);
        }
        let d = self.done;
        self.known.retain(|_, v| {
            v.retain(|k| k.at > d[k.queue]);
            !v.is_empty()
        });
    }

    /// In-flight writes to `key` (tests, the held dump).
    pub fn known(&self, key: Key) -> &[Known] {
        self.known.get(&key).map_or(&[], Vec::as_slice)
    }

    fn resolve(&self, c: &Cond, met: &mut dyn FnMut(&Cond) -> bool) -> Res {
        // Neon 12-03 (REVIEW-neon-corruption-1203, bug A): a title word with
        // writes still in flight reads stale in memory (last frame's value),
        // so a wait whose reset is queued but not run was taken as met and
        // the queue ran ahead of the other's work. With writes in flight the
        // last one that satisfies it decides; none: blocked until one does.
        // Memory decides only when nothing is in flight.
        // `VICTORY_VK_INFLIGHT_FIRST=0`: memory first, as before.
        if let Cond::Title(w) = *c
            && inflight_first()
            && let Some(v) = self.known.get(&Key::Title(w.address))
        {
            let live: Vec<&Known> = v.iter().filter(|k| k.at > self.done[k.queue]).collect();
            if !live.is_empty() {
                return live
                    .iter()
                    .rev()
                    .find(|k| (k.wide || !w.wide) && holds(&w, k.value))
                    .map_or(Res::Blocked, |k| Res::After(k.queue, k.at));
            }
        }
        if met(c) {
            return Res::Met;
        }
        let (key, ok): (Key, Box<dyn Fn(&Known) -> bool>) = match *c {
            Cond::Title(w) => (
                Key::Title(w.address),
                Box::new(move |k: &Known| (k.wide || !w.wide) && holds(&w, k.value)),
            ),
            Cond::Fence { slot, value } => (
                Key::Fence(slot.id, slot.generation),
                Box::new(move |k: &Known| k.value >= value),
            ),
        };
        // The earliest in-flight write that satisfies it (a completed one is
        // pruned: memory said no, so it was overwritten since).
        self.known
            .get(&key)
            .and_then(|v| {
                v.iter()
                    .find(|k| k.at > self.done[k.queue] && ok(k))
                    .map(|k| Res::After(k.queue, k.at))
            })
            .unwrap_or(Res::Blocked)
    }

    fn note_known(&mut self, qi: usize, it: &Item) {
        match it.work {
            Work::Segment { list, seg } => {
                let writes = self.lists[&list].segs[seg].writes.clone();
                for (address, value, wide) in writes {
                    self.known
                        .entry(Key::Title(address))
                        .or_default()
                        .push(Known {
                            value,
                            wide,
                            queue: qi,
                            at: it.value,
                        });
                }
            }
            Work::Signal { slot, value } => {
                self.known
                    .entry(Key::Fence(slot.id, slot.generation))
                    .or_default()
                    .push(Known {
                        value,
                        wide: true,
                        queue: qi,
                        at: it.value,
                    });
            }
            Work::Nothing | Work::Present { .. } => {}
        }
    }

    /// Releases every queue's releasable head items, as batches in the
    /// order they must be submitted, marking them handed. `met` says
    /// whether a wait is met in memory now. A list whose last segment is
    /// released is forgotten here (its id stays valid in the batches).
    pub fn pump(&mut self, met: &mut dyn FnMut(&Cond) -> bool) -> Vec<Batch> {
        let mut out = Vec::new();
        loop {
            let mut progress = false;
            for qi in 0..3 {
                let mut cur: Vec<Planned> = Vec::new();
                while let Some(head) = self.q[qi].held.front() {
                    let wait = match head.cond.as_ref().map(|c| self.resolve(c, met)) {
                        None => None,
                        Some(Res::Met) => {
                            self.stats.met_in_memory += 1;
                            None
                        }
                        Some(Res::After(q, v)) => Some((q, v)),
                        Some(Res::Blocked) => {
                            if let Some(h) = self.q[qi].held.front_mut()
                                && !h.blocked
                            {
                                h.blocked = true;
                                self.stats.held += 1;
                            }
                            break;
                        }
                    };
                    // A batch ends before an item that waits on a *different*
                    // queue's timeline: what follows a cross-queue wait never
                    // runs before it (L3, L5). Same-queue waits (`wq == qi`)
                    // stay in the same `Batch` as a later `VkSubmitInfo2` with
                    // their own `wait_semaphore_infos` (Wave 51), avoiding an
                    // extra `vkQueueSubmit2` + `mem.before` + `mem.after`!
                    if let Some((wq, _)) = wait
                        && wq != qi
                        && !cur.is_empty()
                    {
                        self.hand(qi, &mut out, std::mem::take(&mut cur));
                    }
                    if wait.is_some() {
                        self.stats.timeline_waits += 1;
                    }
                    let Some(item) = self.q[qi].held.pop_front() else {
                        break;
                    };
                    self.note_known(qi, &item);
                    cur.push(Planned { item, wait });
                }
                if !cur.is_empty() {
                    self.hand(qi, &mut out, cur);
                    progress = true;
                }
            }
            if !progress {
                break;
            }
        }
        out
    }

    fn hand(&mut self, qi: usize, out: &mut Vec<Batch>, items: Vec<Planned>) {
        let last = items[items.len() - 1].item.value;
        debug_assert!(last > self.q[qi].handed, "handed values only grow");
        self.q[qi].handed = last;
        self.stats.items += items.len() as u64;
        self.stats.submits += 1;
        out.push(Batch { qi, items });
    }

    /// Forgets list `list` (its last segment went out and the driver took
    /// what it needs).
    pub fn forget_list(&mut self, list: u64) {
        self.lists.remove(&list);
    }

    /// Where a `run_item` for `wanted` after `after` goes: on `wanted`
    /// unless it holds title work, then on transfer. `after` is clamped to
    /// handed values (held title work hasn't pushed anything yet). On
    /// transfer it also waits on the previous transfer value (L2).
    pub fn run_item(&mut self, wanted: usize, after: [u64; 3]) -> Placement {
        let mut qi = wanted;
        let moved = !self.q[qi].held.is_empty();
        if moved {
            qi = TRANSFER;
            self.stats.moved_items += 1;
        }
        debug_assert!(
            self.q[qi].held.is_empty(),
            "transfer never holds title work"
        );
        let mut waits: Vec<(usize, u64)> = (0..3)
            .filter_map(|i| {
                let v = after[i].min(self.q[i].handed);
                (v > 0).then_some((i, v))
            })
            .collect();
        if qi == TRANSFER && self.q[TRANSFER].handed > 0 {
            let prev = self.q[TRANSFER].handed;
            match waits.iter_mut().find(|w| w.0 == TRANSFER) {
                Some(w) => w.1 = w.1.max(prev),
                None => waits.push((TRANSFER, prev)),
            }
        }
        self.q[qi].reserved += 1;
        let value = self.q[qi].reserved;
        self.q[qi].handed = value;
        self.stats.items += 1;
        self.stats.submits += 1;
        Placement {
            qi,
            value,
            waits,
            moved,
        }
    }

    /// A transfer value for a sparse flush, handed at once (the flush always
    /// signals, agreed 12-02), chained to the previous one (L2).
    pub fn transfer_value(&mut self) -> TransferValue {
        let prev = self.q[TRANSFER].handed;
        self.q[TRANSFER].reserved += 1;
        let value = self.q[TRANSFER].reserved;
        self.q[TRANSFER].handed = value;
        TransferValue { value, prev }
    }

    /// Head items held for `age_ms` or more and not dumped yet; they are
    /// marked dumped (L7: once per item).
    pub fn stuck(&mut self, now_ms: u64, age_ms: u64) -> Vec<Stuck> {
        let mut out = Vec::new();
        for (qi, q) in self.q.iter_mut().enumerate() {
            if let Some(h) = q.held.front_mut() {
                let age = now_ms.saturating_sub(h.queued_ms);
                if age >= age_ms && !h.dumped {
                    h.dumped = true;
                    out.push(Stuck {
                        qi,
                        item: *h,
                        age_ms: age,
                    });
                }
            }
        }
        out
    }

    /// The value waits standing blocked at a queue's head (for the
    /// watcher's fetch-for-read off the lock, core review L6d).
    pub fn blocked_heads(&self) -> Vec<ValueWait> {
        self.q
            .iter()
            .filter_map(|q| q.held.front())
            .filter(|h| h.blocked)
            .filter_map(|h| match h.cond {
                Some(Cond::Title(w)) => Some(w),
                _ => None,
            })
            .collect()
    }

    /// Every held item, dropped (teardown); the lists they named.
    pub fn clear(&mut self) -> Vec<u64> {
        for q in &mut self.q {
            q.held.clear();
        }
        self.lists.drain().map(|(id, _)| id).collect()
    }
}

enum Res {
    Met,
    After(usize, u64),
    Blocked,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    /// A fake slot: its value lives in a leaked atomic.
    fn slot(id: u32, generation: u32, v: u64) -> FenceSlot {
        let cell: &'static AtomicU64 = Box::leak(Box::new(AtomicU64::new(v)));
        FenceSlot {
            id,
            generation,
            cpu: cell,
            gpu: 0,
        }
    }

    fn wait_eq(address: u64, reference: u64) -> ValueWait {
        ValueWait {
            address,
            comparison: 3,
            reference,
            wide: false,
        }
    }

    fn seg(wait: Option<ValueWait>, writes: &[(u64, u64)]) -> SegMeta {
        SegMeta {
            wait,
            writes: writes.iter().map(|&(a, v)| (a, v, false)).collect(),
        }
    }

    /// Memory as the test says: address → value; fences read their slot.
    fn mem(m: &HashMap<u64, u64>) -> impl FnMut(&Cond) -> bool + '_ {
        move |c| match *c {
            Cond::Title(w) => holds(&w, m.get(&w.address).copied().unwrap_or(0)),
            Cond::Fence { slot, value } => slot.value() >= value,
        }
    }

    fn values(b: &[Batch]) -> Vec<(usize, Vec<u64>)> {
        b.iter()
            .map(|b| (b.qi, b.items.iter().map(|p| p.item.value).collect()))
            .collect()
    }

    #[test]
    fn vk_cpu_core_keeps_title_order_behind_a_held_head() {
        // Holdback FIFO (review C1a): nothing behind a held head goes first.
        let mut c = Core::default();
        let m = HashMap::new();
        c.submit_list(0, vec![seg(Some(wait_eq(0x100, 1)), &[])], 0);
        c.submit_list(0, vec![seg(None, &[])], 0);
        assert!(c.pump(&mut mem(&m)).is_empty());
        assert_eq!((c.held(0), c.handed()[0]), (2, 0));
        let m = HashMap::from([(0x100, 1)]);
        let b = c.pump(&mut mem(&m));
        assert_eq!(values(&b), vec![(0, vec![1, 2])]);
        assert_eq!(c.stats.held, 1);
    }

    #[test]
    fn vk_cpu_a_completed_write_never_satisfies_a_later_wait() {
        // Core review L6a (Neon top 5): frame N writes 1 at graphics 1 and
        // completes; the CPU resets the word to 0; frame N+1 waits for 1. The
        // old core matched the completed write and ran the wait at once.
        let mut c = Core::default();
        let m = HashMap::new();
        c.submit_list(0, vec![seg(None, &[(0x100, 1)])], 0);
        assert_eq!(c.pump(&mut mem(&m)).len(), 1);
        assert_eq!(c.known(Key::Title(0x100)).len(), 1);
        c.completed([1, 0, 0]);
        assert!(c.known(Key::Title(0x100)).is_empty(), "pruned when done");
        c.submit_list(1, vec![seg(Some(wait_eq(0x100, 1)), &[])], 0);
        assert!(c.pump(&mut mem(&m)).is_empty(), "memory says 0: held");
        let m = HashMap::from([(0x100, 1)]);
        let b = c.pump(&mut mem(&m));
        assert_eq!(values(&b), vec![(1, vec![1])]);
        assert!(
            b[0].items[0].wait.is_none(),
            "met in memory, no timeline wait"
        );
    }

    #[test]
    fn vk_cpu_an_equal_wait_matches_an_earlier_in_flight_write() {
        // Core review 2.3 (Neon): graphics writes 1 then 2 to one word; a
        // compute wait for == 1 must wait on the first write, not deadlock
        // because only the last one was kept.
        let mut c = Core::default();
        let m = HashMap::new();
        c.submit_list(0, vec![seg(None, &[(0x100, 1)])], 0);
        c.submit_list(0, vec![seg(None, &[(0x100, 2)])], 0);
        c.submit_list(1, vec![seg(Some(wait_eq(0x100, 1)), &[])], 0);
        let b = c.pump(&mut mem(&m));
        assert_eq!(values(&b), vec![(0, vec![1, 2]), (1, vec![1])]);
        assert_eq!(b[1].items[0].wait, Some((0, 1)), "after the write of 1");
    }

    #[test]
    fn vk_cpu_a_stale_match_in_memory_does_not_pass_a_wait_with_a_reset_in_flight() {
        // Neon 12-03 (bug A): memory still holds last frame's 1; graphics has
        // the reset to 0 in flight; a compute wait for == 1 must not run
        // ahead (it waits for the next write of 1).
        let mut c = Core::default();
        let m = HashMap::from([(0x100, 1)]);
        c.submit_list(0, vec![seg(None, &[(0x100, 0)])], 0);
        c.submit_list(1, vec![seg(Some(wait_eq(0x100, 1)), &[])], 0);
        let b = c.pump(&mut mem(&m));
        assert_eq!(values(&b), vec![(0, vec![1])], "compute held");
        c.submit_list(0, vec![seg(None, &[(0x100, 1)])], 0);
        let b = c.pump(&mut mem(&m));
        assert_eq!(values(&b), vec![(0, vec![2]), (1, vec![1])]);
        assert_eq!(b[1].items[0].wait, Some((0, 2)), "after the new write of 1");
    }

    #[test]
    fn vk_cpu_a_reused_fence_slot_never_matches_its_last_owners_signal() {
        // Core review L6b: slot 3 (generation 0) is signalled 5 on graphics,
        // given back and taken again (generation 1) at 0; a wait for 5 on it
        // must hold until the new owner's signal.
        let mut c = Core::default();
        let m = HashMap::new();
        let old = slot(3, 0, 0);
        c.push(
            0,
            None,
            Work::Signal {
                slot: old,
                value: 5,
            },
            0,
        );
        c.pump(&mut mem(&m));
        let new = slot(3, 1, 0);
        c.push(
            1,
            Some(Cond::Fence {
                slot: new,
                value: 5,
            }),
            Work::Nothing,
            0,
        );
        assert!(
            c.pump(&mut mem(&m)).is_empty(),
            "the old signal doesn't count"
        );
        c.push(
            0,
            None,
            Work::Signal {
                slot: new,
                value: 5,
            },
            0,
        );
        let b = c.pump(&mut mem(&m));
        assert_eq!(values(&b), vec![(0, vec![2]), (1, vec![1])]);
        assert_eq!(b[1].items[0].wait, Some((0, 2)));
    }

    #[test]
    fn vk_cpu_a_batch_ends_before_an_item_that_waits_on_a_timeline() {
        // Core review L3/L5 (Neon top 3): with [L1, L2 (waits on compute)]
        // released together, L2's hoisted clamps and the memory half's
        // pushes would run in the batch's first info, before L2's wait. A
        // batch now ends before any item with a timeline wait, so the
        // driver's per-batch work sits behind it.
        let mut c = Core::default();
        let m = HashMap::new();
        c.submit_list(1, vec![seg(None, &[(0x200, 7)])], 0);
        c.pump(&mut mem(&m));
        c.submit_list(0, vec![seg(None, &[])], 0);
        c.submit_list(0, vec![seg(Some(wait_eq(0x200, 7)), &[])], 0);
        c.submit_list(0, vec![seg(None, &[])], 0);
        let b = c.pump(&mut mem(&m));
        assert_eq!(values(&b), vec![(0, vec![1]), (0, vec![2, 3])]);
        assert_eq!(b[1].items[0].wait, Some((1, 1)));
        assert!(b[1].items[1].wait.is_none());
    }

    #[test]
    fn vk_cpu_transfer_operations_chain_on_the_previous_transfer_value() {
        // Core review L2 (Neon top 2): sparse flushes and moved run_items
        // share the transfer timeline; each waits on the one before.
        let mut c = Core::default();
        let m = HashMap::new();
        let t1 = c.transfer_value();
        assert_eq!(t1, TransferValue { value: 1, prev: 0 });
        // Graphics holds title work: the item moves to transfer.
        c.submit_list(0, vec![seg(Some(wait_eq(0x300, 1)), &[])], 0);
        c.pump(&mut mem(&m));
        let p = c.run_item(0, [0, 0, 0]);
        assert_eq!(
            p,
            Placement {
                qi: TRANSFER,
                value: 2,
                waits: vec![(TRANSFER, 1)],
                moved: true
            }
        );
        let t3 = c.transfer_value();
        assert_eq!(t3, TransferValue { value: 3, prev: 2 });
        // Not moved: no transfer wait.
        let p = c.run_item(1, [0, 0, 0]);
        assert_eq!((p.qi, p.waits.clone()), (1, vec![]));
    }

    #[test]
    fn vk_cpu_run_item_after_is_clamped_to_handed_values() {
        let mut c = Core::default();
        let m = HashMap::new();
        c.submit_list(1, vec![seg(None, &[])], 0);
        c.submit_list(1, vec![seg(Some(wait_eq(0x10, 1)), &[])], 0);
        c.pump(&mut mem(&m));
        let p = c.run_item(0, [0, 2, 0]);
        assert_eq!(
            p.waits,
            vec![(1, 1)],
            "compute's handed value, not its held one"
        );
    }

    #[test]
    fn vk_cpu_a_head_held_past_its_age_is_reported_once() {
        // Core review L7 (BRINGUP rung 1: no held item older than 2 s).
        let mut c = Core::default();
        let m = HashMap::new();
        c.submit_list(2, vec![seg(Some(wait_eq(0x10, 1)), &[])], 1000);
        c.pump(&mut mem(&m));
        assert!(c.stuck(2500, 2000).is_empty());
        let s = c.stuck(3000, 2000);
        assert_eq!((s.len(), s[0].qi, s[0].age_ms), (1, 2, 2000));
        assert!(c.stuck(9000, 2000).is_empty(), "once per item");
    }

    /// A randomized scheduler over three queues and a fake card: title
    /// lists with waits and writes, signals and fence waits, run_items and
    /// flushes, a card that completes handed values in any order a real
    /// one could. Checks: title order per queue, handed values only grow,
    /// every wait is met in memory or after a write that satisfies it, and
    /// everything drains (no deadlock) once the title stops.
    #[test]
    fn vk_cpu_core_holds_its_rules_under_a_randomized_schedule() {
        let mut total = SubmitStats::default();
        for seed in 1..=300u64 {
            let s = run_schedule(seed);
            total.timeline_waits += s.timeline_waits;
            total.held += s.held;
            total.moved_items += s.moved_items;
        }
        // Not vacuous: the schedules held items, waited on timelines and
        // moved run_items.
        assert!(total.timeline_waits > 100, "{total:?}");
        assert!(total.held > 100, "{total:?}");
        assert!(total.moved_items > 10, "{total:?}");
    }

    fn run_schedule(seed: u64) -> SubmitStats {
        let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = |n: u64| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng % n
        };
        let mut c = Core::default();
        // Memory: word → value; the card stores a write when its value
        // completes.
        let mut memory: HashMap<u64, u64> = HashMap::new();
        let mut done = [0u64; 3];
        // Writes handed to the card: (queue, at, address, value).
        let mut pending: Vec<(usize, u64, u64, u64)> = Vec::new();
        // Timeline waits handed: (queue, value) waits on (q, v).
        let mut gates: Vec<(usize, u64, usize, u64)> = Vec::new();
        let mut last_handed = [0u64; 3];
        let mut order: [Vec<u64>; 3] = Default::default();
        let words = [0x10u64, 0x20, 0x30];
        for step in 0..400 {
            let title = step < 300;
            match next(6) {
                0 | 1 if title => {
                    let qi = next(2) as usize;
                    let w = words[next(3) as usize];
                    let v = next(4) + 1;
                    let wait =
                        (next(3) == 0).then(|| wait_eq(words[next(3) as usize], next(4) + 1));
                    c.submit_list(qi, vec![seg(wait, &[(w, v)])], step);
                }
                2 if title => {
                    // The CPU writes a word (as a title does between frames).
                    memory.insert(words[next(3) as usize], next(5));
                }
                3 => {
                    // The card completes one handed value on some queue, if
                    // its timeline waits are met.
                    let qi = next(3) as usize;
                    let h = c.handed()[qi];
                    if done[qi] < h {
                        let v = done[qi] + 1;
                        let ok = gates
                            .iter()
                            .filter(|g| g.0 == qi && g.1 == v)
                            .all(|g| done[g.2] >= g.3);
                        if ok {
                            done[qi] = v;
                            for &(q, at, a, val) in &pending {
                                if q == qi && at == v {
                                    memory.insert(a, val);
                                }
                            }
                            c.completed(done);
                        }
                    }
                }
                4 if title => {
                    let p = c.run_item(next(2) as usize, done);
                    for &(q, v) in &p.waits {
                        gates.push((p.qi, p.value, q, v));
                    }
                }
                _ => {}
            }
            let snapshot = memory.clone();
            let batches = c.pump(&mut mem(&snapshot));
            for b in batches {
                for p in &b.items {
                    let v = p.item.value;
                    assert!(v > last_handed[b.qi], "seed {seed}: handed values grow");
                    last_handed[b.qi] = v;
                    if let Work::Segment { list, seg } = p.item.work {
                        order[b.qi].push(list);
                        let s = &c.lists[&list].segs[seg];
                        if let Some(w) = s.wait {
                            match p.wait {
                                None => assert!(
                                    holds(&w, snapshot.get(&w.address).copied().unwrap_or(0)),
                                    "seed {seed}: released unmet without a timeline wait"
                                ),
                                Some((q, at)) => {
                                    assert!(
                                        at > done[q],
                                        "seed {seed}: waits on a completed write"
                                    );
                                    assert!(
                                        pending.iter().any(|&(pq, pat, a, val)| pq == q
                                            && pat == at
                                            && a == w.address
                                            && holds(&w, val)),
                                        "seed {seed}: waits on a write that doesn't satisfy it"
                                    );
                                    gates.push((b.qi, v, q, at));
                                }
                            }
                        }
                        for &(a, val, _) in &s.writes {
                            pending.push((b.qi, v, a, val));
                        }
                        if c.lists[&list].last == v {
                            c.forget_list(list);
                        }
                    }
                }
            }
        }
        // Title order: list ids on a queue only grow.
        for o in &order {
            assert!(
                o.windows(2).all(|w| w[0] < w[1]),
                "seed {seed}: title order"
            );
        }
        // Drain: make every held wait true in memory and complete all.
        for _ in 0..2000 {
            if !c.any_held() && (0..3).all(|q| done[q] == c.handed()[q]) {
                return c.stats;
            }
            for qi in 0..3 {
                if done[qi] < c.handed()[qi] {
                    let v = done[qi] + 1;
                    if gates
                        .iter()
                        .filter(|g| g.0 == qi && g.1 == v)
                        .all(|g| done[g.2] >= g.3)
                    {
                        done[qi] = v;
                        for &(q, at, a, val) in &pending {
                            if q == qi && at == v {
                                memory.insert(a, val);
                            }
                        }
                    }
                }
            }
            c.completed(done);
            // The title answers held waits (as it would by writing memory).
            for qi in 0..3 {
                if let Some(h) = c.q[qi].held.front()
                    && let Some(Cond::Title(w)) = h.cond
                {
                    memory.insert(w.address, w.reference);
                }
            }
            let snapshot = memory.clone();
            for b in c.pump(&mut mem(&snapshot)) {
                for p in &b.items {
                    if let Some((q, at)) = p.wait {
                        gates.push((b.qi, p.item.value, q, at));
                    }
                    if let Work::Segment { list, seg } = p.item.work {
                        for &(a, val, _) in &c.lists[&list].segs[seg].writes.clone() {
                            pending.push((b.qi, p.item.value, a, val));
                        }
                        if c.lists[&list].last == p.item.value {
                            c.forget_list(list);
                        }
                    }
                }
            }
        }
        panic!("seed {seed}: did not drain (deadlock)");
    }
}

/// `VICTORY_VK_INFLIGHT_FIRST` (on unless `0`): [`Core::resolve`] decides a
/// title wait from its in-flight writes before memory.
fn inflight_first() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_INFLIGHT_FIRST").map_or(true, |v| v != "0"))
}
