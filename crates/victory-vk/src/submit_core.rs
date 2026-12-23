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
    /// Queue `queue` has *completed* `value` (seen by the host, never a
    /// timeline wait): a list executed again while an earlier execution is
    /// pending, its command buffers begun without `SIMULTANEOUS_USE`
    /// (vk-submit-gpu-bubble, 12-10). That execution is ahead in the same
    /// FIFO or already given to Vulkan, so the hold never waits on anything
    /// behind it.
    Done {
        queue: usize,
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

    /// Every queue's items not yet given out (pump hold's look).
    pub fn held_items(&self) -> impl Iterator<Item = &Item> {
        self.q.iter().flat_map(|q| q.held.iter())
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
    #[cfg(test)]
    pub fn submit_list(
        &mut self,
        qi: usize,
        segs: Vec<SegMeta>,
        now_ms: u64,
    ) -> Option<(u64, u64)> {
        self.submit_list_after(qi, segs, now_ms, None)
    }

    /// [`Core::submit_list`], its first segment held until queue `after.0`
    /// completed `after.1` ([`Cond::Done`]; not when that segment has a wait
    /// of its own).
    pub fn submit_list_after(
        &mut self,
        qi: usize,
        segs: Vec<SegMeta>,
        now_ms: u64,
        after: Option<(usize, u64)>,
    ) -> Option<(u64, u64)> {
        if segs.is_empty() {
            return None;
        }
        let id = self.next_list;
        self.next_list += 1;
        for (seg, s) in segs.iter().enumerate() {
            self.q[qi].reserved += 1;
            let value = self.q[qi].reserved;
            let done = after
                .filter(|_| seg == 0)
                .map(|(queue, value)| Cond::Done { queue, value });
            self.q[qi].held.push_back(Item {
                cond: s.wait.map(Cond::Title).or(done),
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
        // A command buffer still pending: only the completed value decides
        // (the watcher pumps as the timelines move).
        if let Cond::Done { queue, value } = *c {
            return if self.done[queue] >= value || met(c) {
                Res::Met
            } else {
                Res::Blocked
            };
        }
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
            Cond::Done { .. } => unreachable!("decided above"),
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
        debug_assert_eq!(
            self.run_item_queue(wanted),
            if moved { TRANSFER } else { wanted }
        );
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

    /// The timeline [`Core::run_item`] would place an item for `wanted` on
    /// now (Wave 10D: the submitter picks the Vulkan queue, and so the
    /// command pool's family, before recording it).
    pub fn run_item_queue(&self, wanted: usize) -> usize {
        if self.q[wanted].held.is_empty() {
            wanted
        } else {
            TRANSFER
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

// ---- ECL coalescing (B1, `VICTORY_VK_ECL_COALESCE=1`) -------------------
//
// The decision half of coalescing the title's `ExecuteCommandLists` calls
// (research-streaming-split-2026-12-07 §2b, roadmap-30fps B1). The glue
// (`victory-gpu/src/vkq/coalesce.rs`) takes each call's recordings at once, on the
// title thread, and parks them here instead of running the whole submit
// pipeline (title entry, descriptor sync, `MemRelease::before`, ring sync,
// `vkQueueSubmit2`, `MemRelease::after`) per call. Parked lists go to the
// submitter together, in title order, on the first flush trigger:
//
// - another queue's `ExecuteCommandLists` (`DiffQueue`): only one queue
//   ever has parked lists, so cross-queue order is the title's;
// - a `Signal` on another queue than the parked one (`Signal`), any queue
//   `Wait`, `Present`, a page-mapping call, a blocking CPU fence wait, a
//   queue's last release (the glue calls `flush`);
// - the parked call count reaching `max_calls`, or the parked list count
//   reaching `max_lists` (`Cap`; 1599: the title gives ~10 lists a call,
//   so the cap counts calls first);
// - a list with an in-list value write, unless `hold_writes` (`Write`);
// - the oldest parked list older than `max_age_ns` at the next call that
//   looks (`Age` at an ECL, `Poll` at a fence poll, `Stall` from the
//   glue's stall breaker).
//
// B1.2 (1599: 60% of flushes were `signal`): a queue `Signal` on the queue
// with parked lists parks too (`park_signals`), behind them. A flush hands
// the submitter the parked lists, then the parked signals in title order,
// on that one queue. A signal can only go later than without coalescing
// (behind lists the title gave after it on the same queue), never earlier,
// and everything that could wait on it flushes first: a queue `Wait` (any
// queue), a CPU wait, and a poll of a fence with a parked signal (the glue).
// A `Signal` with nothing parked goes at once (it never starts a batch).
//
// T1.5 (`per_queue`, glue `VICTORY_VK_ECL_COALESCE_PERQ=1`, default off;
// 12-08: `diff_q` was 55-60% of flushes): each queue parks its own batch
// (lists, signals, `since_ns`). Another queue's call never flushes
// (`DiffQueue` never happens); the cap, writes, a forced reason and a
// non-parking `Signal` apply to that queue's batch only. D3D12 orders
// queues only through fences: a `Signal` parks on its own queue, and
// everything that could wait on one (a queue `Wait` on any queue, a CPU
// wait, a spinning poll, `Present`, pages, release) flushes every queue's
// batch, oldest `since_ns` first, before it goes. An ECL also flushes any
// other queue's batch past `max_age_ns` (`Age`), so a queue the title
// stops calling is not left to the stall breaker.
//
// No thread submits ahead and nothing crosses a frame: `Present` always
// flushes. It is a pure state machine over (queue, call and list counts,
// writes, time); the tests below drive every trigger.

/// Why parked lists were handed to the submitter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlushReason {
    /// Another queue's `ExecuteCommandLists` came.
    DiffQueue = 0,
    /// A queue `Signal` (title fence) that does not park (another queue, or
    /// signal parking off).
    Signal,
    /// A queue `Wait` (title fence).
    Wait,
    /// `PresentX`.
    Present,
    /// The parked call (or list) count reached the cap.
    Cap,
    /// A list with an in-list value write (`hold_writes` off).
    Write,
    /// The oldest parked list passed the age limit at an ECL.
    Age,
    /// ... at a fence poll (`GetCompletedValue`), or a poll of a fence with
    /// a parked signal.
    Poll,
    /// A CPU fence wait (`SetEventOnCompletion`).
    CpuWait,
    /// A page-mapping call on a queue.
    Pages,
    /// A queue's last reference went.
    Release,
    /// The stall breaker: nothing flushed for the stall limit.
    Stall,
    /// The queue's timeline had caught up (the card was idle).
    Idle,
    /// Not coalesced (a queue that never parks, or a nested call).
    Direct,
}

impl FlushReason {
    pub const COUNT: usize = 14;
    pub const ALL: [FlushReason; Self::COUNT] = [
        FlushReason::DiffQueue,
        FlushReason::Signal,
        FlushReason::Wait,
        FlushReason::Present,
        FlushReason::Cap,
        FlushReason::Write,
        FlushReason::Age,
        FlushReason::Poll,
        FlushReason::CpuWait,
        FlushReason::Pages,
        FlushReason::Release,
        FlushReason::Stall,
        FlushReason::Idle,
        FlushReason::Direct,
    ];

    /// The name in the 10 s line.
    pub fn name(self) -> &'static str {
        match self {
            FlushReason::DiffQueue => "diff_q",
            FlushReason::Signal => "signal",
            FlushReason::Wait => "wait",
            FlushReason::Present => "present",
            FlushReason::Cap => "cap",
            FlushReason::Write => "write",
            FlushReason::Age => "age",
            FlushReason::Poll => "poll",
            FlushReason::CpuWait => "cpu_wait",
            FlushReason::Pages => "pages",
            FlushReason::Release => "release",
            FlushReason::Stall => "stall",
            FlushReason::Idle => "idle",
            FlushReason::Direct => "direct",
        }
    }
}

/// The limits of [`EclCoalesce`].
#[derive(Clone, Copy, Debug)]
pub struct CoalesceConfig {
    /// Parked `ExecuteCommandLists` calls that force a flush (0 or 1: every
    /// call flushes).
    pub max_calls: usize,
    /// Parked lists that force a flush (0: no list limit). A backstop: one
    /// call of many lists never trips it alone unless it is that big.
    pub max_lists: usize,
    /// The age of the oldest parked list past which the next look flushes.
    pub max_age_ns: u64,
    /// Lists with in-list value writes park like any other. Off: such a
    /// list flushes at its own call (no in-list write is ever parked).
    pub hold_writes: bool,
    /// A queue `Signal` on the queue with parked lists parks behind them.
    /// Off: every `Signal` flushes (B1 as first landed).
    pub park_signals: bool,
    /// T1.5: one batch per queue; another queue's call never flushes (see
    /// the section notes). Off: one queue ever holds parked lists.
    pub per_queue: bool,
}

/// What [`EclCoalesce`] has seen (cumulative; the glue logs differences).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CoalesceStats {
    /// `ExecuteCommandLists` calls taken (with at least one recording).
    pub calls: u64,
    /// Their lists.
    pub lists: u64,
    /// Calls that returned with their lists parked.
    pub parked: u64,
    /// Flushes (submitter calls), and the lists they carried.
    pub flushes: u64,
    pub flushed_lists: u64,
    /// Flushes by [`FlushReason`].
    pub reasons: [u64; FlushReason::COUNT],
    /// Queue `Signal`s parked behind parked lists, and those that went at
    /// once (nothing parked, another queue, or parking off).
    pub sig_parked: u64,
    pub sig_now: u64,
    /// `per_queue`: calls that parked while another queue had parked lists
    /// (each one a `DiffQueue` flush saved).
    pub perq_parallel_parks: u64,
}

/// Lists to hand to the submitter now, on queue `qi`, in title order, then
/// the signals parked behind them, in title order, on the same queue.
pub struct CoalesceFlush<T, S = ()> {
    pub qi: usize,
    pub items: Vec<T>,
    pub lists: usize,
    pub signals: Vec<S>,
    pub reason: FlushReason,
}

/// What [`EclCoalesce::signal`] decided for a queue `Signal`.
pub enum SignalPark<T, S = ()> {
    /// Parked behind the parked lists (it goes with their flush).
    Parked,
    /// Not parked: run the flush (if any) first, then signal at once.
    Now(Option<CoalesceFlush<T, S>>, S),
}

/// One queue's parked calls and the `Signal`s behind them.
struct QueueBatch<T, S> {
    items: Vec<T>,
    lists: usize,
    signals: Vec<S>,
    /// When the oldest parked call came (the caller's clock).
    since_ns: u64,
}

impl<T, S> QueueBatch<T, S> {
    fn new() -> QueueBatch<T, S> {
        QueueBatch {
            items: Vec::new(),
            lists: 0,
            signals: Vec::new(),
            since_ns: 0,
        }
    }
}

/// The parked `ExecuteCommandLists` calls, and the `Signal`s behind them
/// (see the section notes above), in one batch per queue index. Without
/// `per_queue` at most one batch is non-empty. `T` is one call's payload
/// (its recordings), `S` one signal's (fence and value).
pub struct EclCoalesce<T, S = ()> {
    cfg: CoalesceConfig,
    q: Vec<QueueBatch<T, S>>,
    pub stats: CoalesceStats,
}

impl<T, S> EclCoalesce<T, S> {
    pub fn new(cfg: CoalesceConfig) -> EclCoalesce<T, S> {
        EclCoalesce {
            cfg,
            q: Vec::new(),
            stats: CoalesceStats::default(),
        }
    }

    pub fn config(&self) -> CoalesceConfig {
        self.cfg
    }

    /// Calls parked now (all queues).
    pub fn pending_calls(&self) -> usize {
        self.q.iter().map(|b| b.items.len()).sum()
    }

    /// Lists parked now (all queues).
    pub fn pending_lists(&self) -> usize {
        self.q.iter().map(|b| b.lists).sum()
    }

    /// Signals parked now (all queues).
    pub fn pending_signals(&self) -> usize {
        self.q.iter().map(|b| b.signals.len()).sum()
    }

    /// Calls parked now on queue `qi`.
    pub fn pending_calls_on(&self, qi: usize) -> usize {
        self.q.get(qi).map_or(0, |b| b.items.len())
    }

    /// The queue with the oldest parked lists, if any.
    pub fn pending_queue(&self) -> Option<usize> {
        self.oldest_first().first().copied()
    }

    /// When the oldest parked call came (`None`: nothing parked).
    pub fn since_ns(&self) -> Option<u64> {
        self.q
            .iter()
            .filter(|b| !b.items.is_empty())
            .map(|b| b.since_ns)
            .min()
    }

    /// The queues with parked lists, oldest `since_ns` first (ties: lower
    /// index first).
    fn oldest_first(&self) -> Vec<usize> {
        let mut v: Vec<usize> = (0..self.q.len())
            .filter(|&i| !self.q[i].items.is_empty())
            .collect();
        v.sort_by_key(|&i| (self.q[i].since_ns, i));
        v
    }

    fn batch(&mut self, qi: usize) -> &mut QueueBatch<T, S> {
        if self.q.len() <= qi {
            self.q.resize_with(qi + 1, QueueBatch::new);
        }
        &mut self.q[qi]
    }

    fn take(&mut self, qi: usize, reason: FlushReason) -> CoalesceFlush<T, S> {
        let b = &mut self.q[qi];
        let lists = std::mem::take(&mut b.lists);
        let items = std::mem::take(&mut b.items);
        let signals = std::mem::take(&mut b.signals);
        self.stats.flushes += 1;
        self.stats.flushed_lists += lists as u64;
        self.stats.reasons[reason as usize] += 1;
        CoalesceFlush {
            qi,
            items,
            lists,
            signals,
            reason,
        }
    }

    fn capped(&self, qi: usize) -> bool {
        let b = &self.q[qi];
        b.items.len() >= self.cfg.max_calls
            || (self.cfg.max_lists > 0 && b.lists >= self.cfg.max_lists)
    }

    fn aged(&self, qi: usize, older_ns: u64, now_ns: u64) -> bool {
        self.q
            .get(qi)
            .is_some_and(|b| !b.items.is_empty() && now_ns.saturating_sub(b.since_ns) >= older_ns)
    }

    /// An `ExecuteCommandLists` of `lists` recordings on queue `qi` (`item`
    /// carries them); `writes`: one of them has an in-list value write;
    /// `force`: flush with this call whatever the limits say (the glue's
    /// reasons: a queue that never parks, the idle card). Returns the
    /// flushes to run now, in order: without `per_queue` at most two (the
    /// other queue's parked lists, then this queue's); with it, any other
    /// queue's batch past the age limit (oldest first), then this queue's.
    pub fn execute(
        &mut self,
        qi: usize,
        item: T,
        lists: usize,
        writes: bool,
        force: Option<FlushReason>,
        now_ns: u64,
    ) -> Vec<CoalesceFlush<T, S>> {
        self.stats.calls += 1;
        self.stats.lists += lists as u64;
        let mut out = Vec::new();
        for o in self.oldest_first() {
            if o == qi {
                continue;
            }
            if !self.cfg.per_queue {
                out.push(self.take(o, FlushReason::DiffQueue));
            } else if self.aged(o, self.cfg.max_age_ns, now_ns) {
                out.push(self.take(o, FlushReason::Age));
            }
        }
        let aged = self.aged(qi, self.cfg.max_age_ns, now_ns);
        let b = self.batch(qi);
        if b.items.is_empty() {
            b.since_ns = now_ns;
        }
        b.items.push(item);
        b.lists += lists;
        let reason = if let Some(r) = force {
            Some(r)
        } else if writes && !self.cfg.hold_writes {
            Some(FlushReason::Write)
        } else if self.capped(qi) {
            Some(FlushReason::Cap)
        } else if aged {
            Some(FlushReason::Age)
        } else {
            None
        };
        match reason {
            Some(r) => out.push(self.take(qi, r)),
            None => {
                self.stats.parked += 1;
                if self.pending_calls() > self.pending_calls_on(qi) {
                    self.stats.perq_parallel_parks += 1;
                }
            }
        }
        out
    }

    /// A queue `Signal` on queue `qi` (`sig` carries the fence and value).
    /// It parks behind the parked lists when they are `qi`'s (and
    /// `park_signals`); otherwise it goes at once. Without `per_queue`, the
    /// parked lists of another queue are flushed first (the title gave them
    /// before it); with it, only `qi`'s are (parking off), and other
    /// queues' batches stay parked (queues order only through fences, and
    /// every wait flushes all).
    pub fn signal(&mut self, qi: usize, sig: S) -> SignalPark<T, S> {
        let own = self.pending_calls_on(qi) > 0;
        if self.cfg.park_signals && own {
            self.batch(qi).signals.push(sig);
            self.stats.sig_parked += 1;
            return SignalPark::Parked;
        }
        self.stats.sig_now += 1;
        let victim = if self.cfg.per_queue {
            own.then_some(qi)
        } else {
            self.pending_queue()
        };
        SignalPark::Now(victim.map(|v| self.take(v, FlushReason::Signal)), sig)
    }

    /// Everything parked, now, one flush per queue, oldest `since_ns` first
    /// (empty: nothing is parked).
    pub fn flush(&mut self, reason: FlushReason) -> Vec<CoalesceFlush<T, S>> {
        self.oldest_first()
            .into_iter()
            .map(|qi| self.take(qi, reason))
            .collect()
    }

    /// Every queue's parked batch that is `older_ns` old or more at
    /// `now_ns`, oldest first.
    pub fn flush_if_older(
        &mut self,
        reason: FlushReason,
        older_ns: u64,
        now_ns: u64,
    ) -> Vec<CoalesceFlush<T, S>> {
        self.oldest_first()
            .into_iter()
            .filter(|&qi| self.aged(qi, older_ns, now_ns))
            .collect::<Vec<_>>()
            .into_iter()
            .map(|qi| self.take(qi, reason))
            .collect()
    }
}

#[cfg(test)]
mod coalesce_tests {
    use super::*;

    const G: usize = 0;
    const C: usize = 1;
    const MS: u64 = 1_000_000;

    fn co(max_calls: usize, hold_writes: bool) -> EclCoalesce<u32, u32> {
        EclCoalesce::new(CoalesceConfig {
            max_calls,
            max_lists: 64,
            max_age_ns: 2 * MS,
            hold_writes,
            park_signals: true,
            per_queue: false,
        })
    }

    /// `co` with one batch per queue (T1.5).
    fn perq(max_calls: usize) -> EclCoalesce<u32, u32> {
        EclCoalesce::new(CoalesceConfig {
            per_queue: true,
            ..co(max_calls, true).config()
        })
    }

    /// The one flush of `v`.
    fn one(v: Vec<CoalesceFlush<u32, u32>>) -> CoalesceFlush<u32, u32> {
        assert_eq!(v.len(), 1, "one flush");
        v.into_iter().next().unwrap()
    }

    /// (queue, payloads, reason) of each flush.
    fn shape(f: &[CoalesceFlush<u32, u32>]) -> Vec<(usize, Vec<u32>, FlushReason)> {
        f.iter()
            .map(|f| (f.qi, f.items.clone(), f.reason))
            .collect()
    }

    #[test]
    fn vk_cpu_coalesce_same_queue_calls_park_and_flush_together_in_order() {
        let mut c = co(8, true);
        for i in 0..5 {
            assert!(
                c.execute(G, i, 1, false, None, 0).is_empty(),
                "call {i} parks"
            );
        }
        assert_eq!(c.pending_lists(), 5);
        assert_eq!(c.pending_calls(), 5);
        assert_eq!(c.pending_queue(), Some(G));
        let f = one(c.flush(FlushReason::Wait));
        assert_eq!(f.items, vec![0, 1, 2, 3, 4], "title order");
        assert_eq!(f.lists, 5);
        assert!(f.signals.is_empty());
        assert_eq!(c.pending_lists(), 0);
        assert!(c.flush(FlushReason::Wait).is_empty(), "nothing is left");
        assert_eq!(c.stats.calls, 5);
        assert_eq!(c.stats.parked, 5);
        assert_eq!(c.stats.flushes, 1);
        assert_eq!(c.stats.reasons[FlushReason::Wait as usize], 1);
    }

    #[test]
    fn vk_cpu_coalesce_another_queue_flushes_the_parked_one_first() {
        let mut c = co(8, true);
        assert!(c.execute(G, 1, 1, false, None, 0).is_empty());
        assert!(c.execute(G, 2, 1, false, None, 0).is_empty());
        let f = c.execute(C, 3, 1, false, None, 0);
        assert_eq!(shape(&f), vec![(G, vec![1, 2], FlushReason::DiffQueue)]);
        assert_eq!(c.pending_queue(), Some(C), "the compute call parks");
        // And back: compute goes before the next graphics call.
        let f = c.execute(G, 4, 1, false, None, 0);
        assert_eq!(shape(&f), vec![(C, vec![3], FlushReason::DiffQueue)]);
        assert_eq!(c.pending_queue(), Some(G));
    }

    #[test]
    fn vk_cpu_coalesce_only_one_queue_ever_holds_parked_lists() {
        // Whatever the sequence, a flush carries one queue's lists, and a
        // call's lists are never flushed before an earlier call's.
        let mut c = co(4, true);
        let mut seen = Vec::new();
        let seq = [G, G, C, G, C, C, C, C, C, G, G, G, G, C, G];
        for (i, &q) in seq.iter().enumerate() {
            for f in c.execute(q, i as u32, 1, i % 5 == 0, None, i as u64 * MS / 4) {
                for &p in &f.items {
                    assert_eq!(seq[p as usize], f.qi, "a flush carries one queue's lists");
                }
                seen.extend(f.items);
            }
        }
        for f in c.flush(FlushReason::Present) {
            seen.extend(f.items);
        }
        assert_eq!(seen, (0..seq.len() as u32).collect::<Vec<_>>());
    }

    #[test]
    fn vk_cpu_coalesce_the_cap_counts_calls_not_lists() {
        let mut c = co(3, true);
        assert!(c.execute(G, 1, 1, false, None, 0).is_empty());
        assert!(c.execute(G, 2, 1, false, None, 0).is_empty());
        let f = c.execute(G, 3, 1, false, None, 0);
        assert_eq!(shape(&f), vec![(G, vec![1, 2, 3], FlushReason::Cap)]);
        // 1599: the title gives ~10 lists a call. One such call does not
        // trip a cap of 8 calls; the eighth call does (64 lists: 6 calls of
        // 10, then the list backstop, below).
        let mut c: EclCoalesce<u32, u32> = EclCoalesce::new(CoalesceConfig {
            max_lists: 128,
            ..co(8, true).config()
        });
        for i in 0..7 {
            assert!(
                c.execute(G, i, 10, false, None, 0).is_empty(),
                "call {i} of 10 lists parks"
            );
        }
        assert_eq!(c.pending_lists(), 70);
        let f = c.execute(G, 7, 1, false, None, 0);
        assert_eq!(shape(&f), vec![(G, (0..8).collect(), FlushReason::Cap)]);
        // The list backstop: 64 lists flush whatever the call count.
        let mut c = co(8, true);
        assert!(c.execute(G, 1, 40, false, None, 0).is_empty());
        let f = c.execute(G, 2, 24, false, None, 0);
        assert_eq!(shape(&f), vec![(G, vec![1, 2], FlushReason::Cap)]);
        let mut c = co(8, true);
        for i in 0..6 {
            assert!(c.execute(G, i, 10, false, None, 0).is_empty());
        }
        let f = c.execute(G, 6, 10, false, None, 0);
        assert_eq!(shape(&f), vec![(G, (0..7).collect(), FlushReason::Cap)]);
        // No list limit (0): only calls count.
        let mut c: EclCoalesce<u32, u32> = EclCoalesce::new(CoalesceConfig {
            max_lists: 0,
            ..co(8, true).config()
        });
        assert!(c.execute(G, 1, 1000, false, None, 0).is_empty());
        // A cap of 1 (or 0) parks nothing.
        let mut one = co(1, true);
        assert_eq!(one.execute(G, 9, 1, false, None, 0).len(), 1);
        let mut zero = co(0, true);
        assert_eq!(zero.execute(G, 9, 1, false, None, 0).len(), 1);
        assert_eq!(zero.stats.parked, 0);
    }

    #[test]
    fn vk_cpu_coalesce_a_value_write_flushes_unless_writes_are_held() {
        let mut c = co(8, false);
        assert!(c.execute(G, 1, 1, false, None, 0).is_empty());
        let f = c.execute(G, 2, 1, true, None, 0);
        assert_eq!(
            shape(&f),
            vec![(G, vec![1, 2], FlushReason::Write)],
            "the writer goes with what is parked before it"
        );
        assert_eq!(c.pending_lists(), 0, "an in-list write is never parked");
        let mut h = co(8, true);
        assert!(
            h.execute(G, 1, 1, true, None, 0).is_empty(),
            "held writes park"
        );
    }

    #[test]
    fn vk_cpu_coalesce_age_flushes_at_the_next_call_or_poll() {
        let mut c = co(8, true);
        assert!(c.execute(G, 1, 1, false, None, 0).is_empty());
        assert!(
            c.execute(G, 2, 1, false, None, MS).is_empty(),
            "1 ms: young"
        );
        let f = c.execute(G, 3, 1, false, None, 2 * MS);
        assert_eq!(shape(&f), vec![(G, vec![1, 2, 3], FlushReason::Age)]);
        // The age is the oldest call's: a fresh park starts the clock again.
        assert!(c.execute(G, 4, 1, false, None, 3 * MS).is_empty());
        assert_eq!(c.since_ns(), Some(3 * MS));
        assert!(
            c.flush_if_older(FlushReason::Poll, 2 * MS, 4 * MS)
                .is_empty()
        );
        let f = one(c.flush_if_older(FlushReason::Poll, 2 * MS, 5 * MS));
        assert_eq!((f.items, f.reason), (vec![4], FlushReason::Poll));
        assert!(
            c.flush_if_older(FlushReason::Stall, 0, 9 * MS).is_empty(),
            "nothing parked"
        );
    }

    #[test]
    fn vk_cpu_coalesce_wait_present_and_cpu_waits_flush_everything() {
        for r in [
            FlushReason::Wait,
            FlushReason::Present,
            FlushReason::CpuWait,
            FlushReason::Pages,
            FlushReason::Release,
            FlushReason::Poll,
            FlushReason::Stall,
        ] {
            let mut c = co(8, true);
            assert!(c.execute(C, 1, 2, false, None, 0).is_empty());
            assert!(matches!(c.signal(C, 10), SignalPark::Parked));
            assert!(c.execute(C, 2, 1, false, None, 0).is_empty());
            assert!(matches!(c.signal(C, 11), SignalPark::Parked));
            let f = one(c.flush(r));
            assert_eq!(
                (f.qi, f.items, f.lists, f.signals, f.reason),
                (C, vec![1, 2], 3, vec![10, 11], r),
                "the lists, then the signals in title order"
            );
            assert_eq!(c.stats.reasons[r as usize], 1);
            assert_eq!(c.pending_signals(), 0, "no signal is left behind");
            assert!(c.flush(r).is_empty());
        }
    }

    #[test]
    fn vk_cpu_coalesce_a_same_queue_signal_parks_behind_the_lists() {
        let mut c = co(8, true);
        // Nothing parked: the signal goes at once and starts nothing.
        assert!(matches!(c.signal(G, 100), SignalPark::Now(None, 100)));
        assert_eq!(c.pending_queue(), None);
        // ECL, Signal, ECL, Signal, ECL: nothing flushes.
        assert!(c.execute(G, 1, 5, false, None, 0).is_empty());
        assert!(matches!(c.signal(G, 101), SignalPark::Parked));
        assert!(c.execute(G, 2, 5, false, None, 0).is_empty());
        assert!(matches!(c.signal(G, 102), SignalPark::Parked));
        assert!(c.execute(G, 3, 5, false, None, 0).is_empty());
        assert_eq!((c.pending_calls(), c.pending_signals()), (3, 2));
        assert_eq!(c.stats.flushes, 0, "1599's signal flushes are gone");
        // The cap flush carries the signals too, after every list.
        for i in 4..8 {
            assert!(c.execute(G, i, 5, false, None, 0).is_empty());
        }
        let f = c.execute(G, 8, 5, false, None, 0);
        assert_eq!(f.len(), 1);
        assert_eq!(
            (
                f[0].qi,
                f[0].items.clone(),
                f[0].signals.clone(),
                f[0].reason
            ),
            (G, (1..=8).collect(), vec![101, 102], FlushReason::Cap)
        );
        assert_eq!((c.stats.sig_parked, c.stats.sig_now), (2, 1));
        assert_eq!(c.stats.reasons[FlushReason::Signal as usize], 0);
    }

    #[test]
    fn vk_cpu_coalesce_another_queue_signal_flushes_the_parked_queue_first() {
        let mut c = co(8, true);
        assert!(c.execute(G, 1, 1, false, None, 0).is_empty());
        assert!(matches!(c.signal(G, 101), SignalPark::Parked));
        match c.signal(C, 200) {
            SignalPark::Now(Some(f), s) => {
                assert_eq!(
                    (f.qi, f.items, f.signals, f.reason, s),
                    (G, vec![1], vec![101], FlushReason::Signal, 200),
                    "graphics' lists and signal go first, then compute's signal"
                );
            }
            _ => panic!("a compute signal never parks behind graphics lists"),
        }
        assert_eq!(c.pending_queue(), None);
        // And an ECL on another queue carries the parked signals with it.
        assert!(c.execute(G, 2, 1, false, None, 0).is_empty());
        assert!(matches!(c.signal(G, 102), SignalPark::Parked));
        let f = c.execute(C, 3, 1, false, None, 0);
        assert_eq!(f.len(), 1);
        assert_eq!(
            (
                f[0].qi,
                f[0].items.clone(),
                f[0].signals.clone(),
                f[0].reason
            ),
            (G, vec![2], vec![102], FlushReason::DiffQueue)
        );
        assert_eq!(c.pending_queue(), Some(C));
    }

    #[test]
    fn vk_cpu_coalesce_signal_parking_off_flushes_at_every_signal() {
        let mut c: EclCoalesce<u32, u32> = EclCoalesce::new(CoalesceConfig {
            park_signals: false,
            ..co(8, true).config()
        });
        assert!(c.execute(G, 1, 1, false, None, 0).is_empty());
        match c.signal(G, 101) {
            SignalPark::Now(Some(f), 101) => {
                assert_eq!((f.items, f.reason), (vec![1], FlushReason::Signal));
                assert!(f.signals.is_empty());
            }
            _ => panic!("off: a signal flushes"),
        }
    }

    #[test]
    fn vk_cpu_coalesce_a_forced_call_goes_at_once_behind_what_is_parked() {
        let mut c = co(8, true);
        assert!(c.execute(G, 1, 1, false, None, 0).is_empty());
        let f = c.execute(G, 2, 1, false, Some(FlushReason::Idle), 0);
        assert_eq!(shape(&f), vec![(G, vec![1, 2], FlushReason::Idle)]);
        // A queue that never parks (transfer): the parked queue first.
        assert!(c.execute(G, 3, 1, false, None, 0).is_empty());
        let f = c.execute(2, 4, 1, false, Some(FlushReason::Direct), 0);
        assert_eq!(
            shape(&f),
            vec![
                (G, vec![3], FlushReason::DiffQueue),
                (2, vec![4], FlushReason::Direct)
            ]
        );
        assert_eq!(c.pending_queue(), None);
    }

    /// Deadlock freedom, as a property of the state machine: with
    /// `hold_writes` off no in-list write is ever parked when a call
    /// returns, so a CPU thread that spins on such a write spins on work the
    /// submitter has. With it on, a stall flush (`flush_if_older`, the
    /// glue's stall breaker) always empties what is parked: whatever the
    /// title stops calling, parked work reaches the submitter within the
    /// stall limit. Signals: each one goes exactly once, after every list
    /// the title gave before it on its queue, and a parked one always goes
    /// with the parked lists (none outlives them).
    #[test]
    fn vk_cpu_coalesce_no_write_is_left_parked_and_a_stall_always_empties() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut rnd = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for hold in [false, true] {
            let mut c = co(6, hold);
            let mut now = 0;
            let mut out = Vec::new();
            // Signals: (id, queue, lists the title gave on that queue before it).
            let mut given = [0u32; 2];
            let mut sigs_out: Vec<u32> = Vec::new();
            let mut sig_need = std::collections::HashMap::new();
            // ECL calls handed to the submitter so far, per queue.
            let mut done = [0u32; 2];
            for i in 0..10_000u32 {
                now += rnd() % (MS / 2);
                let q = (rnd() % 3 == 0) as usize;
                if rnd() % 3 == 0 {
                    sig_need.insert(i, (q, given[q]));
                    let check = |done: &[u32; 2], id: u32| {
                        let (sq, need) = sig_need[&id];
                        assert!(done[sq] >= need, "signal {id} never goes before its lists");
                    };
                    match c.signal(q, i) {
                        SignalPark::Parked => {}
                        SignalPark::Now(f, s) => {
                            if let Some(f) = f {
                                done[f.qi] += f.items.len() as u32;
                                out.extend(f.items);
                                for s in f.signals {
                                    check(&done, s);
                                    sigs_out.push(s);
                                }
                            }
                            check(&done, s);
                            sigs_out.push(s);
                        }
                    }
                    continue;
                }
                let w = rnd() % 4 == 0;
                let lists = 1 + (rnd() % 12) as usize;
                given[q] += 1;
                for f in c.execute(q, i, lists, w, None, now) {
                    done[f.qi] += f.items.len() as u32;
                    out.extend(f.items);
                    for s in f.signals {
                        let (sq, need) = sig_need[&s];
                        assert_eq!(sq, f.qi);
                        assert!(done[sq] >= need, "signal {s} never goes before its lists");
                        sigs_out.push(s);
                    }
                }
                if !hold && w {
                    assert_eq!(c.pending_lists(), 0, "a write's call never returns parked");
                }
                assert!(c.pending_calls() < 6, "the call cap holds");
                assert!(c.pending_lists() < 64, "the list cap holds");
                if rnd() % 50 == 0 {
                    for f in c.flush_if_older(FlushReason::Stall, 0, now) {
                        done[f.qi] += f.items.len() as u32;
                        out.extend(f.items);
                        sigs_out.extend(f.signals);
                    }
                    assert_eq!(c.pending_lists(), 0, "a stall flush empties everything");
                    assert_eq!(c.pending_signals(), 0, "... signals too");
                }
                if c.pending_calls() == 0 {
                    assert_eq!(c.pending_signals(), 0, "no signal outlives its lists");
                }
            }
            for f in c.flush(FlushReason::Present) {
                out.extend(f.items);
                sigs_out.extend(f.signals);
            }
            let s = c.stats;
            assert_eq!(s.reasons.iter().sum::<u64>(), s.flushes);
            assert_eq!(s.flushed_lists, s.lists, "every list went exactly once");
            let calls: Vec<u32> = (0..10_000).filter(|i| !sig_need.contains_key(i)).collect();
            assert_eq!(out, calls, "in title order");
            let mut want: Vec<u32> = sig_need.keys().copied().collect();
            want.sort();
            let mut got = sigs_out.clone();
            assert!(
                got.windows(2).all(|w| w[0] < w[1]),
                "signals in title order"
            );
            got.sort();
            assert_eq!(got, want, "every signal went exactly once");
            assert_eq!(s.sig_parked + s.sig_now, want.len() as u64);
        }
    }

    // T1.5: one batch per queue.

    #[test]
    fn vk_cpu_coalesce_perq_interleaved_queues_park_separately() {
        let mut c = perq(8);
        // G C G C G C: legacy flushes at every switch (5 diff_q).
        for (i, q) in [G, C, G, C, G, C].into_iter().enumerate() {
            assert!(
                c.execute(q, i as u32, 1, false, None, i as u64).is_empty(),
                "call {i} parks on its own queue"
            );
        }
        assert_eq!((c.pending_calls_on(G), c.pending_calls_on(C)), (3, 3));
        assert_eq!((c.pending_calls(), c.pending_lists()), (6, 6));
        assert_eq!(c.stats.flushes, 0);
        assert_eq!(c.stats.reasons[FlushReason::DiffQueue as usize], 0);
        assert_eq!(c.stats.parked, 6);
        assert_eq!(
            c.stats.perq_parallel_parks, 5,
            "all but the first park beside another"
        );
        assert_eq!(c.pending_queue(), Some(G), "graphics' batch is the oldest");
        assert_eq!(c.since_ns(), Some(0));
        let f = c.flush(FlushReason::Wait);
        assert_eq!(
            shape(&f),
            vec![
                (G, vec![0, 2, 4], FlushReason::Wait),
                (C, vec![1, 3, 5], FlushReason::Wait)
            ],
            "each queue's calls together, in title order"
        );
        assert_eq!(c.pending_calls(), 0);
        // The legacy coalescer, same calls: a diff_q flush at every switch.
        let mut l = co(8, true);
        let mut n = 0;
        for (i, q) in [G, C, G, C, G, C].into_iter().enumerate() {
            for f in l.execute(q, i as u32, 1, false, None, i as u64) {
                assert_eq!(f.reason, FlushReason::DiffQueue);
                n += 1;
            }
        }
        assert_eq!((n, l.stats.perq_parallel_parks), (5, 0));
    }

    #[test]
    fn vk_cpu_coalesce_perq_a_wait_flushes_a_parked_signal_on_another_queue_first() {
        // Signal(F) parked on G, then a Wait(F) on C: the glue flushes all
        // (`flush(Wait)`) before it issues the wait, so G's lists and F's
        // signal reach the submitter before C's wait does.
        let mut c = perq(8);
        assert!(c.execute(G, 1, 1, false, None, 0).is_empty());
        assert!(matches!(c.signal(G, 100), SignalPark::Parked));
        assert!(c.execute(C, 2, 1, false, None, MS / 2).is_empty());
        assert!(c.execute(G, 3, 1, false, None, MS).is_empty());
        assert_eq!(c.pending_signals(), 1);
        let f = c.flush(FlushReason::Wait);
        assert_eq!(f.len(), 2);
        assert_eq!(
            (f[0].qi, f[0].items.clone(), f[0].signals.clone()),
            (G, vec![1, 3], vec![100]),
            "the signal goes with (after) its queue's lists, first"
        );
        assert_eq!((f[1].qi, f[1].items.clone()), (C, vec![2]));
        assert!(f[1].signals.is_empty());
        assert_eq!((c.pending_calls(), c.pending_signals()), (0, 0));
        // C's batch older than G's: C goes first, and the signal still goes
        // before the wait (every flush runs before it).
        let mut c = perq(8);
        assert!(c.execute(C, 1, 1, false, None, 0).is_empty());
        assert!(c.execute(G, 2, 1, false, None, MS).is_empty());
        assert!(matches!(c.signal(G, 100), SignalPark::Parked));
        let f = c.flush(FlushReason::Wait);
        assert_eq!(
            f.iter()
                .map(|f| (f.qi, f.items.clone(), f.signals.clone()))
                .collect::<Vec<_>>(),
            vec![(C, vec![1], vec![]), (G, vec![2], vec![100])]
        );
        assert_eq!(c.stats.reasons[FlushReason::Wait as usize], 2);
    }

    #[test]
    fn vk_cpu_coalesce_perq_present_and_others_flush_every_queue_oldest_first() {
        for r in [
            FlushReason::Present,
            FlushReason::CpuWait,
            FlushReason::Pages,
            FlushReason::Release,
        ] {
            let mut c = perq(8);
            assert!(c.execute(C, 1, 2, false, None, 3 * MS / 2).is_empty());
            assert!(c.execute(G, 2, 1, false, None, 2 * MS - 1).is_empty());
            assert!(
                c.execute(2, 9, 1, false, None, MS).is_empty(),
                "a parking queue 2"
            );
            assert!(c.execute(C, 3, 1, false, None, 2 * MS - 1).is_empty());
            let f = c.flush(r);
            assert_eq!(
                shape(&f),
                vec![(2, vec![9], r), (C, vec![1, 3], r), (G, vec![2], r)],
                "oldest since_ns first"
            );
            assert_eq!(f[1].lists, 3);
            assert!(c.flush(r).is_empty());
        }
        // Equal ages: lower queue index first.
        let mut c = perq(8);
        assert!(c.execute(C, 1, 1, false, None, 0).is_empty());
        assert!(c.execute(G, 2, 1, false, None, 0).is_empty());
        let f = c.flush(FlushReason::Present);
        assert_eq!(
            shape(&f),
            vec![
                (G, vec![2], FlushReason::Present),
                (C, vec![1], FlushReason::Present)
            ]
        );
    }

    #[test]
    fn vk_cpu_coalesce_perq_the_cap_and_writes_trigger_per_queue() {
        let mut c = perq(3);
        assert!(c.execute(G, 1, 1, false, None, 0).is_empty());
        assert!(c.execute(C, 2, 1, false, None, 0).is_empty());
        assert!(c.execute(G, 3, 1, false, None, 0).is_empty());
        assert!(c.execute(C, 4, 1, false, None, 0).is_empty());
        let f = c.execute(G, 5, 1, false, None, 0);
        assert_eq!(
            shape(&f),
            vec![(G, vec![1, 3, 5], FlushReason::Cap)],
            "graphics' third call caps graphics only"
        );
        assert_eq!((c.pending_calls_on(G), c.pending_calls_on(C)), (0, 2));
        let f = c.execute(C, 6, 1, false, None, 0);
        assert_eq!(shape(&f), vec![(C, vec![2, 4, 6], FlushReason::Cap)]);
        // The list backstop counts one queue's lists.
        let mut c = perq(8);
        assert!(c.execute(G, 1, 40, false, None, 0).is_empty());
        assert!(
            c.execute(C, 2, 40, false, None, 0).is_empty(),
            "80 lists over two queues"
        );
        let f = c.execute(C, 3, 24, false, None, 0);
        assert_eq!(shape(&f), vec![(C, vec![2, 3], FlushReason::Cap)]);
        assert_eq!(c.pending_calls_on(G), 1);
        // A write (writes not held) flushes its own queue only.
        let mut c: EclCoalesce<u32, u32> = EclCoalesce::new(CoalesceConfig {
            per_queue: true,
            ..co(8, false).config()
        });
        assert!(c.execute(G, 1, 1, false, None, 0).is_empty());
        assert!(c.execute(C, 2, 1, false, None, 0).is_empty());
        let f = c.execute(C, 3, 1, true, None, 0);
        assert_eq!(shape(&f), vec![(C, vec![2, 3], FlushReason::Write)]);
        assert_eq!(c.pending_calls_on(G), 1);
        // A forced call (transfer: `Direct`) leaves the others parked.
        let f = c.execute(2, 4, 1, false, Some(FlushReason::Direct), 0);
        assert_eq!(shape(&f), vec![(2, vec![4], FlushReason::Direct)]);
        assert_eq!(c.pending_calls_on(G), 1);
        assert_eq!(c.stats.reasons[FlushReason::DiffQueue as usize], 0);
    }

    #[test]
    fn vk_cpu_coalesce_perq_signals_park_on_their_own_queue() {
        let mut c = perq(8);
        assert!(c.execute(G, 1, 1, false, None, 0).is_empty());
        // C has nothing parked: its signal goes at once; G stays parked.
        assert!(matches!(c.signal(C, 200), SignalPark::Now(None, 200)));
        assert_eq!(c.pending_calls_on(G), 1);
        assert!(c.execute(C, 2, 1, false, None, 0).is_empty());
        assert!(matches!(c.signal(C, 201), SignalPark::Parked));
        assert!(matches!(c.signal(G, 101), SignalPark::Parked));
        assert_eq!(c.pending_signals(), 2);
        assert_eq!(c.stats.flushes, 0);
        let f = c.flush(FlushReason::Present);
        assert_eq!(
            f.iter()
                .map(|f| (f.qi, f.signals.clone()))
                .collect::<Vec<_>>(),
            vec![(G, vec![101]), (C, vec![201])]
        );
        // Signal parking off: a signal flushes its own queue only.
        let mut c: EclCoalesce<u32, u32> = EclCoalesce::new(CoalesceConfig {
            park_signals: false,
            ..perq(8).config()
        });
        assert!(c.execute(G, 1, 1, false, None, 0).is_empty());
        assert!(c.execute(C, 2, 1, false, None, 0).is_empty());
        match c.signal(C, 201) {
            SignalPark::Now(Some(f), 201) => {
                assert_eq!((f.qi, f.items, f.reason), (C, vec![2], FlushReason::Signal));
            }
            _ => panic!("off: a signal flushes its queue"),
        }
        assert_eq!(c.pending_calls_on(G), 1);
    }

    #[test]
    fn vk_cpu_coalesce_perq_age_is_per_queue() {
        let mut c = perq(8);
        assert!(c.execute(G, 1, 1, false, None, 0).is_empty());
        assert!(
            c.execute(C, 2, 1, false, None, MS).is_empty(),
            "G 1 ms old: young"
        );
        // At 2 ms G is old, C is not: a C call flushes G (Age) and parks.
        let f = c.execute(C, 3, 1, false, None, 2 * MS);
        assert_eq!(shape(&f), vec![(G, vec![1], FlushReason::Age)]);
        assert_eq!(c.pending_calls_on(C), 2);
        // C's own age at its next call.
        let f = c.execute(C, 4, 1, false, None, 3 * MS);
        assert_eq!(shape(&f), vec![(C, vec![2, 3, 4], FlushReason::Age)]);
        // A poll flushes each queue past the limit, and only those.
        assert!(c.execute(G, 5, 1, false, None, 4 * MS).is_empty());
        assert!(c.execute(C, 6, 1, false, None, 5 * MS).is_empty());
        assert!(
            c.flush_if_older(FlushReason::Poll, 2 * MS, 5 * MS)
                .is_empty()
        );
        let f = c.flush_if_older(FlushReason::Poll, 2 * MS, 6 * MS);
        assert_eq!(shape(&f), vec![(G, vec![5], FlushReason::Poll)]);
        assert_eq!(c.since_ns(), Some(5 * MS));
        let f = c.flush_if_older(FlushReason::Stall, 0, 6 * MS);
        assert_eq!(shape(&f), vec![(C, vec![6], FlushReason::Stall)]);
    }

    /// The legacy property test, per queue: each queue's calls go in title
    /// order, each signal after every list the title gave before it on its
    /// queue, everything exactly once, no `DiffQueue`, the caps hold per
    /// queue, and a wait or stall empties every queue.
    #[test]
    fn vk_cpu_coalesce_perq_random_calls_keep_per_queue_order() {
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut rnd = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for hold in [false, true] {
            let mut c: EclCoalesce<u32, u32> = EclCoalesce::new(CoalesceConfig {
                per_queue: true,
                ..co(6, hold).config()
            });
            let mut now = 0;
            let mut out: [Vec<u32>; 3] = Default::default();
            let mut want: [Vec<u32>; 3] = Default::default();
            let mut given = [0u32; 3];
            let mut done = [0u32; 3];
            let mut sig_need = std::collections::HashMap::new();
            let mut sigs_out = Vec::new();
            let take = |f: CoalesceFlush<u32, u32>,
                        out: &mut [Vec<u32>; 3],
                        done: &mut [u32; 3],
                        sig_need: &std::collections::HashMap<u32, (usize, u32)>,
                        sigs_out: &mut Vec<u32>| {
                assert_ne!(f.reason, FlushReason::DiffQueue);
                done[f.qi] += f.items.len() as u32;
                out[f.qi].extend(f.items);
                for s in f.signals {
                    let (sq, need) = sig_need[&s];
                    assert_eq!(sq, f.qi, "a signal goes on its own queue");
                    assert!(done[sq] >= need, "signal {s} never goes before its lists");
                    sigs_out.push(s);
                }
            };
            for i in 0..10_000u32 {
                // Strictly later: batch ages never tie.
                now += 1 + rnd() % (MS / 2);
                let q = (rnd() % 3) as usize;
                match rnd() % 8 {
                    0 | 1 => {
                        sig_need.insert(i, (q, given[q]));
                        if let SignalPark::Now(f, s) = c.signal(q, i) {
                            if let Some(f) = f {
                                take(f, &mut out, &mut done, &sig_need, &mut sigs_out);
                            }
                            assert!(done[q] >= given[q], "a signal at once: its lists went");
                            sigs_out.push(s);
                        }
                        continue;
                    }
                    2 if rnd() % 8 == 0 => {
                        // A queue Wait (or Present, CPU wait): all queues go.
                        let fl = c.flush(FlushReason::Wait);
                        let ages: Vec<u32> = fl.iter().map(|f| f.items[0]).collect();
                        assert!(ages.windows(2).all(|w| w[0] < w[1]), "oldest first");
                        for f in fl {
                            take(f, &mut out, &mut done, &sig_need, &mut sigs_out);
                        }
                        assert_eq!((c.pending_calls(), c.pending_signals()), (0, 0));
                        assert_eq!(done, given, "every list before the wait went");
                        continue;
                    }
                    _ => {}
                }
                let w = rnd() % 4 == 0;
                let lists = 1 + (rnd() % 12) as usize;
                given[q] += 1;
                want[q].push(i);
                for f in c.execute(q, i, lists, w, None, now) {
                    take(f, &mut out, &mut done, &sig_need, &mut sigs_out);
                }
                if !hold && w {
                    assert_eq!(
                        c.pending_calls_on(q),
                        0,
                        "a write's call never returns parked"
                    );
                }
                for qi in 0..3 {
                    assert!(c.pending_calls_on(qi) < 6, "the call cap holds per queue");
                }
                if rnd() % 50 == 0 {
                    for f in c.flush_if_older(FlushReason::Stall, 0, now) {
                        take(f, &mut out, &mut done, &sig_need, &mut sigs_out);
                    }
                    assert_eq!(c.pending_lists(), 0, "a stall flush empties every queue");
                    assert_eq!(c.pending_signals(), 0, "... signals too");
                }
            }
            for f in c.flush(FlushReason::Present) {
                take(f, &mut out, &mut done, &sig_need, &mut sigs_out);
            }
            let s = c.stats;
            assert_eq!(s.reasons.iter().sum::<u64>(), s.flushes);
            assert_eq!(s.reasons[FlushReason::DiffQueue as usize], 0);
            assert_eq!(s.flushed_lists, s.lists, "every list went exactly once");
            assert!(s.perq_parallel_parks > 0);
            assert_eq!(out, want, "each queue's calls in title order");
            let mut got = sigs_out.clone();
            got.sort();
            let mut all: Vec<u32> = sig_need.keys().copied().collect();
            all.sort();
            assert_eq!(got, all, "every signal went exactly once");
        }
    }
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
            Cond::Done { .. } => false,
        }
    }

    #[test]
    fn vk_cpu_a_done_hold_releases_only_once_the_queue_completed_its_value() {
        // vk-submit-gpu-bubble (12-10): an execution of a list whose last
        // execution on the queue is pending is held (title order behind it
        // too) until the host sees that value completed; never a timeline
        // wait.
        let mut c = Core::default();
        let none = HashMap::new();
        let (_, l1) = c.submit_list(0, vec![seg(None, &[])], 0).unwrap();
        assert_eq!(values(&c.pump(&mut mem(&none))), vec![(0, vec![l1])]);
        let (_, l2) = c
            .submit_list_after(0, vec![seg(None, &[])], 0, Some((0, l1)))
            .unwrap();
        let s = c.push(0, None, Work::Nothing, 0);
        assert!(c.pump(&mut mem(&none)).is_empty(), "held for {l1}");
        assert_eq!(c.held(0), 2, "the item behind it waits too");
        c.completed([l1, 0, 0]);
        let b = c.pump(&mut mem(&none));
        assert_eq!(values(&b), vec![(0, vec![l2, s])]);
        assert!(
            b[0].items.iter().all(|p| p.wait.is_none()),
            "no timeline wait"
        );
    }

    fn values(b: &[Batch]) -> Vec<(usize, Vec<u64>)> {
        b.iter()
            .map(|b| (b.qi, b.items.iter().map(|p| p.item.value).collect()))
            .collect()
    }

    /// H18b-B (`submit::flush_single_pump`): a flush's lists and its parked
    /// signals pushed with one pump at the end give the same values, the
    /// same items in the same order on each queue, and the same cross-queue
    /// timeline waits (each signal's own value) as one pump after each
    /// call; on the queue with nothing held, one batch (one
    /// `vkQueueSubmit2`) instead of one per call.
    #[test]
    fn vk_cpu_h18b_one_pump_for_lists_and_signals_is_the_separate_pumps_exactly() {
        let m = HashMap::new();
        let (f, g) = (slot(1, 0, 0), slot(2, 0, 0));
        // Compute waits for g >= 2 (the middle signal), then works.
        let prep = |c: &mut Core| {
            c.push(1, Some(Cond::Fence { slot: g, value: 2 }), Work::Nothing, 0);
            c.submit_list(1, vec![seg(None, &[])], 0);
        };
        let sigs = [(f, 1), (g, 2), (f, 3)];
        // Separate: lists then a pump, then each signal and its pump.
        let mut a = Core::default();
        prep(&mut a);
        assert!(a.pump(&mut mem(&m)).is_empty(), "compute held");
        let mut sep: Vec<Batch> = Vec::new();
        a.submit_list(0, vec![seg(None, &[]), seg(None, &[(0x40, 5)])], 0);
        a.submit_list(0, vec![seg(None, &[])], 0);
        sep.extend(a.pump(&mut mem(&m)));
        let mut sep_vals = Vec::new();
        for &(slot, value) in &sigs {
            sep_vals.push(a.push(0, None, Work::Signal { slot, value }, 0));
            sep.extend(a.pump(&mut mem(&m)));
        }
        // One pump: the same pushes, the pump at the end.
        let mut b = Core::default();
        prep(&mut b);
        assert!(b.pump(&mut mem(&m)).is_empty());
        b.submit_list(0, vec![seg(None, &[]), seg(None, &[(0x40, 5)])], 0);
        b.submit_list(0, vec![seg(None, &[])], 0);
        let one_vals: Vec<u64> = sigs
            .iter()
            .map(|&(slot, value)| b.push(0, None, Work::Signal { slot, value }, 0))
            .collect();
        let one = b.pump(&mut mem(&m));
        assert_eq!(sep_vals, one_vals, "the signals' values");
        assert_eq!(one_vals, vec![4, 5, 6]);
        // Per queue, the items in the same order with the same waits.
        let per_q = |bs: &[Batch], q: usize| -> Vec<(u64, Option<(usize, u64)>)> {
            bs.iter()
                .filter(|b| b.qi == q)
                .flat_map(|b| b.items.iter().map(|p| (p.item.value, p.wait)))
                .collect()
        };
        for q in 0..3 {
            assert_eq!(per_q(&sep, q), per_q(&one, q), "queue {q}");
        }
        // Compute's wait names g's own signal (5), never the last (6).
        assert_eq!(per_q(&one, 1)[0], (1, Some((0, 5))));
        // Graphics: one batch (separately, one per call: 4).
        let gfx = |bs: &[Batch]| bs.iter().filter(|b| b.qi == 0).count();
        assert_eq!((gfx(&sep), gfx(&one)), (4, 1));
        assert_eq!(a.handed(), b.handed());
        assert_eq!(a.reserved(0), b.reserved(0));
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

    /// Wave 10D (`single_gr`: graphics and compute timelines on one Vulkan
    /// queue, the copy lane on another): every timeline wait the core hands
    /// out is on a value submitted *earlier in submission order* (an earlier
    /// batch, an earlier item of the same batch, an earlier run_item or
    /// sparse flush). Then the waits never point forward, so any mapping of
    /// timelines onto FIFO queues drains: here two FIFOs (graphics +
    /// compute + moved items; copy lane: flushes and transfer items) whose
    /// card runs each strictly in order and must never stall at a head whose
    /// wait is unmet once the title stops.
    #[test]
    fn vk_cpu_core_batches_never_wait_ahead_on_one_fifo() {
        let mut waits = 0u64;
        for seed in 1..=300u64 {
            waits += run_fifo_schedule(seed);
        }
        assert!(waits > 200, "not vacuous: {waits} timeline waits");
    }

    /// One FIFO entry: its timeline and value, and its timeline waits.
    type Entry = (usize, u64, Vec<(usize, u64)>);

    fn run_fifo_schedule(seed: u64) -> u64 {
        let mut rng = seed.wrapping_mul(0xD1B5_4A32_D192_ED03) | 1;
        let mut next = |n: u64| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng % n
        };
        let mut c = Core::default();
        let mut memory: HashMap<u64, u64> = HashMap::new();
        // Values given to Vulkan so far, in submission order.
        let mut submitted = [0u64; 3];
        let mut waits = 0u64;
        // fifo[0]: the graphics queue; fifo[1]: the copy lane.
        let mut fifo: [VecDeque<Entry>; 2] = Default::default();
        let mut done = [0u64; 3];
        let mut writes: Vec<(usize, u64, u64, u64)> = Vec::new();
        let words = [0x10u64, 0x20, 0x30];
        // Submits one entry: its waits must already be submitted.
        let give = |lane: usize,
                    qi: usize,
                    v: u64,
                    w: Vec<(usize, u64)>,
                    submitted: &mut [u64; 3],
                    fifo: &mut [VecDeque<Entry>; 2],
                    waits: &mut u64| {
            for &(q, at) in &w {
                assert!(
                    at <= submitted[q],
                    "seed {seed}: a wait on {q}@{at} ahead of what was submitted ({})",
                    submitted[q]
                );
                *waits += 1;
            }
            assert!(v > submitted[qi], "seed {seed}: values grow");
            submitted[qi] = v;
            fifo[lane].push_back((qi, v, w));
        };
        // The card: each FIFO runs its head once its waits are done.
        let run = |fifo: &mut [VecDeque<Entry>; 2],
                   done: &mut [u64; 3],
                   memory: &mut HashMap<u64, u64>,
                   writes: &[(usize, u64, u64, u64)],
                   lane: usize|
         -> bool {
            let Some((qi, v, w)) = fifo[lane].front() else {
                return false;
            };
            if !w.iter().all(|&(q, at)| done[q] >= at) {
                return false;
            }
            let (qi, v) = (*qi, *v);
            fifo[lane].pop_front();
            done[qi] = done[qi].max(v);
            for &(q, at, a, val) in writes {
                if q == qi && at == v {
                    memory.insert(a, val);
                }
            }
            true
        };
        for step in 0..400 {
            let title = step < 300;
            match next(7) {
                0 | 1 if title => {
                    let qi = next(2) as usize;
                    let w = words[next(3) as usize];
                    let v = next(4) + 1;
                    let wait =
                        (next(2) == 0).then(|| wait_eq(words[next(3) as usize], next(4) + 1));
                    c.submit_list(qi, vec![seg(wait, &[(w, v)])], step);
                }
                2 if title => {
                    memory.insert(words[next(3) as usize], next(5));
                }
                3 => {
                    let lane = next(2) as usize;
                    if run(&mut fifo, &mut done, &mut memory, &writes, lane) {
                        c.completed(done);
                    }
                }
                4 if title => {
                    // A run_item: graphics, compute, or the transfer timeline
                    // (a copy-back on the copy lane); `after` what completed.
                    let wanted = next(3) as usize;
                    let p = c.run_item(wanted, done);
                    let lane = usize::from(p.qi == TRANSFER && wanted == TRANSFER);
                    give(
                        lane,
                        p.qi,
                        p.value,
                        p.waits,
                        &mut submitted,
                        &mut fifo,
                        &mut waits,
                    );
                }
                5 if title => {
                    // A sparse flush on the copy lane, chained (L2).
                    let t = c.transfer_value();
                    let w = if t.prev > 0 {
                        vec![(TRANSFER, t.prev)]
                    } else {
                        vec![]
                    };
                    give(
                        1,
                        TRANSFER,
                        t.value,
                        w,
                        &mut submitted,
                        &mut fifo,
                        &mut waits,
                    );
                }
                _ => {}
            }
            let snapshot = memory.clone();
            for b in crate::submit_pump::fuse_for_test(c.pump(&mut mem(&snapshot))) {
                for p in &b.items {
                    give(
                        0,
                        b.qi,
                        p.item.value,
                        p.wait.into_iter().collect(),
                        &mut submitted,
                        &mut fifo,
                        &mut waits,
                    );
                    if let Work::Segment { list, seg } = p.item.work {
                        for &(a, val, _) in &c.lists[&list].segs[seg].writes.clone() {
                            writes.push((b.qi, p.item.value, a, val));
                        }
                        if c.lists[&list].last == p.item.value {
                            c.forget_list(list);
                        }
                    }
                }
            }
        }
        // The title stops; held waits are answered in memory; both FIFOs
        // must drain.
        for _ in 0..5000 {
            if !c.any_held() && fifo.iter().all(VecDeque::is_empty) {
                return waits;
            }
            let mut moved = false;
            for lane in 0..2 {
                while run(&mut fifo, &mut done, &mut memory, &writes, lane) {
                    moved = true;
                }
            }
            if moved {
                c.completed(done);
            }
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
                    give(
                        0,
                        b.qi,
                        p.item.value,
                        p.wait.into_iter().collect(),
                        &mut submitted,
                        &mut fifo,
                        &mut waits,
                    );
                    if let Work::Segment { list, seg } = p.item.work {
                        for &(a, val, _) in &c.lists[&list].segs[seg].writes.clone() {
                            writes.push((b.qi, p.item.value, a, val));
                        }
                        if c.lists[&list].last == p.item.value {
                            c.forget_list(list);
                        }
                    }
                }
            }
        }
        panic!(
            "seed {seed}: a FIFO stalled (deadlock): heads {:?} {:?}, done {done:?}",
            fifo[0].front(),
            fifo[1].front()
        );
    }
}

/// `VICTORY_VK_INFLIGHT_FIRST` (on unless `0`): [`Core::resolve`] decides a
/// title wait from its in-flight writes before memory.
fn inflight_first() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_INFLIGHT_FIRST").map_or(true, |v| v != "0"))
}
