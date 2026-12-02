//! vk_submit: timelines, submission order, title fences, value waits, the
//! clamp prelude, retirement, copy-backs. **Hard seam: vk-lead.** (Queues:
//! [`crate::device::queues`].)
//!
//! - **Queues** are graphics (the title's direct lists), compute (its compute
//!   queue) and transfer (sparse binds only), all from **one family**, so no
//!   ownership transfers or concurrent sharing (review C5b). One timeline each;
//!   a [`GpuEpoch`] is the three values.
//! - **Holdback** (review C1a). A segment whose [`ValueWait`] is not yet met
//!   goes to a Vulkan queue only when the write it waits for is already
//!   submitted with a known timeline value (then it becomes a timeline wait
//!   on that queue: no host round trip, Q7), or when the watcher sees the
//!   value in memory. A waiting segment never sits in a Vulkan queue in front
//!   of the work that would satisfy it.
//! - **FIFO per title queue** (re-review 2 C-new-3.2): once a segment of a
//!   queue is held, everything the title submits on that queue after it
//!   (lists, fence signals, fence waits) queues behind it on the host and is
//!   released in order.
//! - **Epochs are reserved at submit.** [`Submitter::submit`] returns the
//!   epoch the work will signal: the queue's next timeline values are
//!   reserved in title order, held or not, and released work signals exactly
//!   those values. So `SetEventOnCompletion`, retire and staging can use the
//!   epoch at once.
//! - **Per release** (the engine's order, `victory_mem::engine`; S2):
//!   1. `engine.begin_submission(frame, named)` (`named` = the released
//!      lists' `Recorded::named`, which include their `gpu_writes`);
//!   2. back `plan.back` (sparse pool), `engine.backed` for each page;
//!   3. `engine.arm(&plan)`: **before any byte is copied**;
//!   4. fills and pushes into the staging ring (whole guard units skipped
//!      when `engine.guards.changed` says unchanged);
//!   5. `engine.take_binds()` → the sparse pool (transfer queue, ordered
//!      before the graphics/compute work by a timeline wait);
//!   6. one command buffer: pushes, fills, the creation prelude, the batched
//!      hoisted clamps; then the lists' segments;
//!   7. `staging.commit(staged, epoch)`, `engine.end_submission(gpu_writes,
//!      epoch)`, the lists' arenas to the retire queue.
//!   A `gpu_writes` range not also named is counted and named before step 1
//!   (S3: never let the card write the shared zero page).
//! - **Title fences** (review C2): values live in a GPU-visible slab
//!   ([`FenceSlab`]), one [`FenceSlot`] per title fence, written by the card
//!   with one aligned 64-bit store (`list::ValueWriter`), visible to the
//!   host, and signalled on the timeline in the same submit. A CPU-side
//!   `Signal` stores to the slot and wakes the watcher. The watcher wakes
//!   `SetEventOnCompletion` events: from the timeline when the value's
//!   signal epoch is known, else by watching the slot (a wait registered
//!   before its `Signal`).
//! - **Copy-backs** (S9): `mem::copyback::CopyBack` (vk-mem, through
//!   [`SubmitHandle`]) is the engine's `CopyBackExec`: one
//!   card item on the graphics queue, ordered after every submission that
//!   holds pushes for those pages: `push_first` runs, then the fetch pages
//!   into the down ring; wait for `after` and the copy; write the bytes into
//!   title memory (one alias); `finish_cpu_acquire`. Called on the faulting
//!   title thread, which blocks until it lands.
//! - **Retirement** (R8): every Vulkan object dies through [`Retire`] after
//!   the epoch of its last use.
//!
//! **How it runs** (vk-lead, 12-02):
//! - One lock over the three queues' state: reserved and handed values, the
//!   held items (segments, fence signals, queue-level waits) in title order,
//!   the known writes, the lists in flight. Every `vkQueueSubmit2`, and the
//!   memory half's sparse flush inside `MemRelease::before`, happens under
//!   it, so the queues are externally synchronised.
//! - An item goes out when it is at its queue's head and its wait is met in
//!   memory (read through [`SubmitDeps::read`]), or when the last write to
//!   that address already went out with a value that meets it (a timeline
//!   wait on the writer's value). A run of items that can go out goes in one
//!   `vkQueueSubmit2`, one submit info per item, each signalling its value.
//! - **The memory half runs at release**, not at the title's submit: held
//!   work has neither pushed nor begun a submission. `after` gets the epoch
//!   of the released lists' last segments.
//! - The watcher thread retires what passed, wakes completion waiters and
//!   releases held items whose values arrived. While anything is held or
//!   waited for it polls every 1 ms (memory values can't be waited on).
//! - [`SubmitHandle::run_item`] (copy-back) clamps `after` to what was
//!   handed to Vulkan and moves off a queue holding title work (to transfer),
//!   so it never waits behind held work and every timeline's values stay in
//!   order.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

use ash::vk;
pub use victory_mem::GpuEpoch;

use crate::device::Device;
use crate::error::{Error, Result};
use crate::list::{CmdArenaPool, Recorded, ValueWait, ValueWriter};
use crate::mem::release::{MemRelease, Prepared, TransferSlot};
use crate::sync::Prelude;

/// Which queue (index into [`GpuEpoch`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QueueKind {
    Graphics = 0,
    Compute = 1,
    Transfer = 2,
}

/// A timeline semaphore and its values.
pub struct Timeline {
    pub semaphore: vk::Semaphore,
}

impl Timeline {
    /// A timeline semaphore at 0.
    pub fn new(dev: &Device) -> Result<Timeline> {
        let mut ty = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        // SAFETY: valid create info; destroyed by `destroy`.
        let semaphore = unsafe {
            dev.device
                .create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ty), None)
        }
        .map_err(|r| crate::error::Error::vk("vkCreateSemaphore (timeline)", r))?;
        Ok(Timeline { semaphore })
    }

    pub fn completed(&self, dev: &Device) -> Result<u64> {
        // SAFETY: our semaphore.
        unsafe { dev.device.get_semaphore_counter_value(self.semaphore) }
            .map_err(|r| crate::error::Error::vk("vkGetSemaphoreCounterValue", r))
    }

    /// Blocks until `value` (with a timeout; device loss is noticed here).
    /// `Ok(false)` on timeout.
    pub fn wait(&self, dev: &Device, value: u64, timeout_ns: u64) -> Result<bool> {
        let sems = [self.semaphore];
        let values = [value];
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&values);
        // SAFETY: our semaphore; `info`'s arrays outlive the call.
        match unsafe { dev.device.wait_semaphores(&info, timeout_ns) } {
            Ok(()) => Ok(true),
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(r) => Err(crate::error::Error::vk("vkWaitSemaphores", r)),
        }
    }

    pub fn destroy(self, dev: &Device) {
        // SAFETY: ours; no wait or signal is pending (the caller waited).
        unsafe { dev.device.destroy_semaphore(self.semaphore, None) };
    }
}

type RetireFn = Box<dyn FnOnce() + Send>;

/// Deferred destruction, run once every queue passes an epoch.
///
/// Task 3 (12-02): a mutex-guarded list. The watcher thread (with
/// `Submitter`) calls [`Retire::reached`] as the timelines move; tests and
/// teardown call [`Retire::run_all`] after a device wait. A closure runs
/// outside the lock, and may call [`Retire::after`] again.
#[derive(Default)]
pub struct Retire {
    pending: std::sync::Mutex<Vec<(GpuEpoch, RetireFn)>>,
    done: std::sync::Mutex<GpuEpoch>,
}

impl Retire {
    pub fn new() -> Retire {
        Retire::default()
    }

    /// Runs `f` (on the watcher thread) once `after` has passed on every queue.
    pub fn after(&self, after: GpuEpoch, f: RetireFn) {
        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((after, f));
    }

    /// The epoch every queue has reached.
    pub fn done(&self) -> GpuEpoch {
        *self.done.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Every queue has reached `reached` (the watcher): runs what passed.
    /// Returns how many ran.
    pub fn reached(&self, reached: GpuEpoch) -> usize {
        let done = {
            let mut d = self.done.lock().unwrap_or_else(|e| e.into_inner());
            *d = d.max(&reached);
            *d
        };
        let ready: Vec<RetireFn> = {
            let mut p = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            let (ready, wait): (Vec<_>, Vec<_>) = std::mem::take(&mut *p)
                .into_iter()
                .partition(|(e, _)| e.passed(&done));
            *p = wait;
            ready.into_iter().map(|(_, f)| f).collect()
        };
        let n = ready.len();
        for f in ready {
            f();
        }
        n
    }

    /// Runs everything (the caller waited for the device: tests, teardown).
    /// Returns how many ran.
    pub fn run_all(&self) -> usize {
        let mut n = 0;
        loop {
            let ready =
                std::mem::take(&mut *self.pending.lock().unwrap_or_else(|e| e.into_inner()));
            if ready.is_empty() {
                return n;
            }
            n += ready.len();
            for (_, f) in ready {
                f();
            }
        }
    }

    /// Closures not yet run.
    pub fn pending(&self) -> usize {
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

/// One title fence's value: where the CPU reads it and where the card
/// writes it (re-review 2 C-new-3.1: one handle ties them).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FenceSlot {
    pub id: u32,
    pub cpu: *const AtomicU64,
    pub gpu: vk::DeviceAddress,
}

// SAFETY: `cpu` points into the slab, which lives as long as the backend;
// the value is only touched atomically.
unsafe impl Send for FenceSlot {}
// SAFETY: as above.
unsafe impl Sync for FenceSlot {}

impl FenceSlot {
    /// The value now (the card's stores are made visible to the host by the
    /// barrier after each one; see [`Submitter::signal_title_fence`]).
    pub fn value(&self) -> u64 {
        // SAFETY: `cpu` points at an 8-aligned slot of the slab's mapping,
        // alive as long as the slab (module notes).
        unsafe { (*self.cpu).load(Ordering::Acquire) }
    }
}

/// A lock that a panicked holder does not poison (the guarded state is
/// consistent between statements).
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// GPU-visible title-fence values: 8-byte slots in one host-visible,
/// host-coherent buffer. The card writes a slot through its device address
/// (the [`ValueWriter`]'s single 64-bit store) and the host reads it
/// atomically. Handed out by the frontend's fence create and returned after
/// the fence's last signal has passed. (A plain host-visible allocation, not
/// a host import: the slab is ours, so nothing needs importing.)
pub struct FenceSlab {
    buf: crate::device::Buf,
    free: Arc<Mutex<Vec<u32>>>,
}

impl FenceSlab {
    pub fn new(dev: &Device, slots: u32) -> Result<FenceSlab> {
        let slots = slots.max(1);
        let buf = dev
            .buffer(
                u64::from(slots) * 8,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .map_err(Error::Other)?;
        // Taken from the end: ids 0, 1, 2, ... in order.
        let free = (0..slots).rev().collect();
        Ok(FenceSlab {
            buf,
            free: Arc::new(Mutex::new(free)),
        })
    }

    /// A slot holding `initial` (`CreateFence(initial_value)`); `Exhausted`
    /// when every slot is out.
    pub fn take(&self, initial: u64) -> Result<FenceSlot> {
        let id = lock(&self.free)
            .pop()
            .ok_or(Error::Exhausted("title-fence slab"))?;
        let off = u64::from(id) * 8;
        let slot = FenceSlot {
            id,
            // SAFETY: inside the mapping (`id` < slots); the mapping is at
            // least 8-aligned (minMemoryMapAlignment is 64 or more).
            cpu: unsafe { self.buf.mapped.add(off as usize) } as *const AtomicU64,
            gpu: self.buf.address + off,
        };
        // SAFETY: as `FenceSlot::value`; nobody else holds this slot.
        unsafe { (*slot.cpu).store(initial, Ordering::Release) };
        Ok(slot)
    }

    /// The fence is released; the slot is reused once `after` has passed.
    pub fn give_back(&self, slot: FenceSlot, after: GpuEpoch, retire: &Retire) {
        let free = self.free.clone();
        retire.after(after, Box::new(move || lock(&free).push(slot.id)));
    }

    /// Slots free now.
    pub fn free(&self) -> usize {
        lock(&self.free).len()
    }

    /// Frees the buffer (after a device wait; no slot is in use).
    pub fn destroy(self, dev: &Device) {
        dev.free(&self.buf);
    }
}

/// Whether `value` (the memory at a wait's address) meets the wait. The
/// comparison codes are the D3D12 path's reading of the console's
/// (`victory-gpu/src/list.rs`, `ValueWait::holds_for`): 1 never, 2 `<`,
/// 3 `==`, 4 `<=`, 5 `>`, 6 `!=`, 7 `>=`, anything else always; the value
/// against the reference; a 32-bit wait compares the low halves.
pub fn holds(w: &ValueWait, value: u64) -> bool {
    let (value, reference) = if w.wide {
        (value, w.reference)
    } else {
        (value & 0xFFFF_FFFF, w.reference & 0xFFFF_FFFF)
    };
    match w.comparison {
        1 => false,
        2 => value < reference,
        3 => value == reference,
        4 => value <= reference,
        5 => value > reference,
        6 => value != reference,
        7 => value >= reference,
        _ => true,
    }
}

/// The device, for the submitter and its watcher thread: the test kit's
/// (`'static`) or the backend's.
#[derive(Clone)]
pub enum DevRef {
    Static(&'static Device),
    Shared(Arc<Device>),
}

impl std::ops::Deref for DevRef {
    type Target = Device;
    fn deref(&self) -> &Device {
        match self {
            DevRef::Static(d) => d,
            DevRef::Shared(d) => d,
        }
    }
}

/// Reads the bytes at a title address for a value wait (`false`: not
/// readable, which counts as met, as in the D3D12 path). The frontend's
/// goes through the engine's page bytes, never the title's own views (a
/// card-owned page is no-access there).
pub type TitleRead = Box<dyn Fn(u64, &mut [u8]) -> bool + Send + Sync>;

/// The glue's part of a release's prelude command buffer: the texture
/// re-uploads of `Prepared::dirty_textures` (recorded after the memory
/// half's copies, before the creation prelude; their staging tickets go
/// into `Prepared::uploads`, committed by `MemRelease::after`).
pub type ReleaseHook = Box<dyn Fn(&ash::Device, vk::CommandBuffer, &mut Prepared) + Send + Sync>;

/// What the submitter works with (the backend's shared pieces). The memory
/// half of a release (engine, staging, sparse) is vk-mem's
/// [`MemRelease`]; `None` only in the submitter's own tests.
pub struct SubmitDeps {
    pub mem: Option<MemRelease>,
    pub prelude: Arc<Prelude>,
    pub arenas: Arc<CmdArenaPool>,
    pub writer: Arc<ValueWriter>,
    pub slab: Arc<FenceSlab>,
    pub read: TitleRead,
    pub on_release: Option<ReleaseHook>,
}

/// The submitter's counters (frame log, tests).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SubmitStats {
    /// Items handed to Vulkan, and the `vkQueueSubmit2` calls that took them.
    pub items: u64,
    pub submits: u64,
    /// Items that stood at the head of a queue with their wait unmet.
    pub held: u64,
    /// Waits found met in memory when their item went out (no Vulkan wait).
    pub met_in_memory: u64,
    /// Waits that became a timeline wait on a known write's queue (Q7).
    pub timeline_waits: u64,
    /// `run_item`s moved to the transfer queue (their queue held title work).
    pub moved_items: u64,
    /// D3 (main 12-02), summed from the lists' `ListCounters`: set-2
    /// records taken because a bounded root view changed, the descriptors
    /// written into them, and the draws and dispatches that ran robust.
    pub root_view_sets: u64,
    pub root_view_writes: u64,
    pub robust_calls: u64,
}

/// What an item waits for.
#[derive(Clone, Copy, Debug)]
enum Cond {
    Title(ValueWait),
    /// A title fence's slot at `value` or more.
    Fence {
        slot: FenceSlot,
        value: u64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Key {
    Title(u64),
    Fence(u32),
}

/// The last write to a key handed to Vulkan: its value, on which queue,
/// and the timeline value after which it is done.
#[derive(Clone, Copy, Debug)]
struct Known {
    value: u64,
    wide: bool,
    queue: usize,
    at: u64,
}

#[derive(Clone, Copy, Debug)]
enum Work {
    /// Segment `seg` of list `list` (`State::lists`).
    Segment { list: u64, seg: usize },
    /// A title fence's `Signal`: the card stores `value` in `slot`.
    Signal { slot: FenceSlot, value: u64 },
    /// A queue-level wait with nothing else.
    Nothing,
}

/// One title operation on a queue, with its reserved timeline value.
struct Item {
    cond: Option<Cond>,
    work: Work,
    value: u64,
    /// Counted in `SubmitStats::held` already.
    blocked: bool,
}

#[derive(Default)]
struct QState {
    /// The last value handed out (held items included).
    reserved: u64,
    /// The last value given to Vulkan.
    handed: u64,
    /// Title items not given to Vulkan yet, in title order.
    held: VecDeque<Item>,
}

struct ListState {
    rec: Recorded,
    frame: u32,
    /// The reserved value of its last segment.
    last: u64,
}

enum Wake {
    Event(usize),
    Fn(Box<dyn FnOnce() + Send>),
}

struct Waiter {
    slot: FenceSlot,
    value: u64,
    wake: Wake,
}

#[derive(Default)]
struct State {
    q: [QState; 3],
    known: HashMap<Key, Known>,
    lists: HashMap<u64, ListState>,
    next_list: u64,
    waiters: Vec<Waiter>,
    stats: SubmitStats,
    /// The first failure; every later call returns it.
    failed: Option<String>,
    /// The watcher has something new to look at.
    kick: bool,
}

/// The epoch of value `v` on queue `qi`: `v` there, and what the other two
/// queues have handed to Vulkan (the guarantee to vk-mem, 12-02).
fn epoch_with(st: &State, qi: usize, v: u64) -> GpuEpoch {
    let mut e = [st.q[0].handed, st.q[1].handed, st.q[2].handed];
    e[qi] = v;
    GpuEpoch(e)
}

/// A one-off command pool for the submitter's own command buffers (a
/// release's prelude, fence stores, `run_item`), recycled through `Retire`.
struct Scratch {
    pool: vk::CommandPool,
    cbs: Vec<vk::CommandBuffer>,
    used: usize,
}

impl Scratch {
    /// The next command buffer, begun (`ONE_TIME_SUBMIT`).
    fn next(&mut self, d: &ash::Device) -> Result<vk::CommandBuffer> {
        let cb = match self.cbs.get(self.used) {
            Some(&cb) => cb,
            None => {
                let ci = vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1);
                // SAFETY: our pool, used under the submitter's lock only.
                let cb = unsafe { d.allocate_command_buffers(&ci) }
                    .map_err(|r| Error::vk("vkAllocateCommandBuffers (submit)", r))?[0];
                self.cbs.push(cb);
                cb
            }
        };
        self.used += 1;
        let info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: fresh or reset with the pool; not in use (retired).
        unsafe { d.begin_command_buffer(cb, &info) }
            .map_err(|r| Error::vk("vkBeginCommandBuffer (submit)", r))?;
        Ok(cb)
    }
}

fn end(d: &ash::Device, cb: vk::CommandBuffer) -> Result<()> {
    // SAFETY: recording, no pass open.
    unsafe { d.end_command_buffer(cb) }.map_err(|r| Error::vk("vkEndCommandBuffer (submit)", r))
}

fn barrier(
    d: &ash::Device,
    cb: vk::CommandBuffer,
    src: (vk::PipelineStageFlags2, vk::AccessFlags2),
    dst: (vk::PipelineStageFlags2, vk::AccessFlags2),
) {
    let mb = [vk::MemoryBarrier2::default()
        .src_stage_mask(src.0)
        .src_access_mask(src.1)
        .dst_stage_mask(dst.0)
        .dst_access_mask(dst.1)];
    // SAFETY: recording outside a render pass.
    unsafe { d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb)) };
}

fn sem(s: vk::Semaphore, v: u64) -> vk::SemaphoreSubmitInfo<'static> {
    vk::SemaphoreSubmitInfo::default()
        .semaphore(s)
        .value(v)
        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
}

/// What a release learns about the writes it hands over (they become the
/// `known` writes later waits can wait for on the timeline).
fn note_known(
    known: &mut HashMap<Key, Known>,
    lists: &HashMap<u64, ListState>,
    qi: usize,
    it: &Item,
) {
    match it.work {
        Work::Segment { list, seg } => {
            for w in &lists[&list].rec.segments[seg].writes {
                known.insert(
                    Key::Title(w.address),
                    Known {
                        value: w.value,
                        wide: w.wide,
                        queue: qi,
                        at: it.value,
                    },
                );
            }
        }
        Work::Signal { slot, value } => {
            known.insert(
                Key::Fence(slot.id),
                Known {
                    value,
                    wide: true,
                    queue: qi,
                    at: it.value,
                },
            );
        }
        Work::Nothing => {}
    }
}

enum Res {
    Met,
    After(usize, u64),
    Blocked,
}

struct Shared {
    dev: DevRef,
    queues: crate::device::queues::Queues,
    tl: [Timeline; 3],
    st: Mutex<State>,
    cv: Condvar,
    retire: Retire,
    mem: Option<MemRelease>,
    prelude: Arc<Prelude>,
    arenas: Arc<CmdArenaPool>,
    writer: Arc<ValueWriter>,
    read: TitleRead,
    on_release: Option<ReleaseHook>,
    scratch: Arc<Mutex<Vec<Scratch>>>,
    stop: AtomicBool,
}

impl Shared {
    fn queue(&self, qi: usize) -> vk::Queue {
        match qi {
            0 => self.queues.graphics,
            1 => self.queues.compute,
            _ => self.queues.transfer,
        }
    }

    fn check(&self, st: &State) -> Result<()> {
        if crate::sync::is_lost() {
            return Err(Error::DeviceLost);
        }
        match &st.failed {
            Some(e) => Err(Error::Other(format!("an earlier submission failed: {e}"))),
            None => Ok(()),
        }
    }

    fn completed(&self) -> Result<GpuEpoch> {
        let mut e = [0; 3];
        for (v, t) in e.iter_mut().zip(&self.tl) {
            *v = t.completed(&self.dev)?;
        }
        Ok(GpuEpoch(e))
    }

    fn scratch(&self) -> Result<Scratch> {
        let d = &self.dev.device;
        let free = lock(&self.scratch).pop();
        if let Some(mut s) = free {
            // SAFETY: retired: nothing of it is pending on the card.
            unsafe { d.reset_command_pool(s.pool, vk::CommandPoolResetFlags::empty()) }
                .map_err(|r| Error::vk("vkResetCommandPool (submit)", r))?;
            s.used = 0;
            return Ok(s);
        }
        let ci = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::TRANSIENT)
            .queue_family_index(self.queues.family);
        // SAFETY: valid create info; destroyed by `Submitter::destroy`.
        let pool = unsafe { d.create_command_pool(&ci, None) }
            .map_err(|r| Error::vk("vkCreateCommandPool (submit)", r))?;
        Ok(Scratch {
            pool,
            cbs: Vec::new(),
            used: 0,
        })
    }

    fn retire_scratch(&self, s: Scratch, after: GpuEpoch) {
        let free = self.scratch.clone();
        self.retire
            .after(after, Box::new(move || lock(&free).push(s)));
    }

    /// Whether `c` is met now, can wait on a known write's timeline value,
    /// or must stay held.
    fn resolve(&self, known: &HashMap<Key, Known>, c: Cond) -> Res {
        match c {
            Cond::Title(w) => {
                // Address 0, and memory that can't be read, count as met
                // (the D3D12 path, `ValueWait::holds`).
                let mut raw = [0u8; 8];
                let n = if w.wide { 8 } else { 4 };
                if w.address == 0
                    || !(self.read)(w.address, &mut raw[..n])
                    || holds(&w, u64::from_le_bytes(raw))
                {
                    return Res::Met;
                }
                match known.get(&Key::Title(w.address)) {
                    Some(k) if (k.wide || !w.wide) && holds(&w, k.value) => {
                        Res::After(k.queue, k.at)
                    }
                    _ => Res::Blocked,
                }
            }
            Cond::Fence { slot, value } => {
                if slot.value() >= value {
                    return Res::Met;
                }
                match known.get(&Key::Fence(slot.id)) {
                    Some(k) if k.value >= value => Res::After(k.queue, k.at),
                    _ => Res::Blocked,
                }
            }
        }
    }

    /// Gives every queue's releasable head items to Vulkan, until nothing
    /// moves. A failure is kept: every later call returns it.
    fn pump(&self, st: &mut State) -> Result<()> {
        self.check(st)?;
        let r = self.pump_inner(st);
        if let Err(e) = &r {
            st.failed.get_or_insert_with(|| e.to_string());
        }
        r
    }

    fn pump_inner(&self, st: &mut State) -> Result<()> {
        loop {
            let mut progress = false;
            for qi in 0..3 {
                let mut batch: Vec<(Item, Option<(usize, u64)>)> = Vec::new();
                while let Some(head) = st.q[qi].held.front() {
                    let cond = head.cond;
                    let wait = match cond.map(|c| self.resolve(&st.known, c)) {
                        None => None,
                        Some(Res::Met) => {
                            st.stats.met_in_memory += 1;
                            None
                        }
                        Some(Res::After(q, v)) => {
                            st.stats.timeline_waits += 1;
                            Some((q, v))
                        }
                        Some(Res::Blocked) => {
                            if let Some(h) = st.q[qi].held.front_mut()
                                && !h.blocked
                            {
                                h.blocked = true;
                                st.stats.held += 1;
                            }
                            break;
                        }
                    };
                    let Some(item) = st.q[qi].held.pop_front() else {
                        break;
                    };
                    note_known(&mut st.known, &st.lists, qi, &item);
                    batch.push((item, wait));
                }
                if !batch.is_empty() {
                    self.release(st, qi, batch)?;
                    progress = true;
                }
            }
            if !progress {
                return Ok(());
            }
        }
    }

    /// Hands `batch` (the head items of queue `qi`, in order) to Vulkan in
    /// one `vkQueueSubmit2`: the release's prelude command buffer first (the
    /// memory half's copies, the glue's uploads, the creation prelude, the
    /// hoisted clamps of the lists that start here), then one submit info
    /// per item, each signalling its reserved value.
    fn release(
        &self,
        st: &mut State,
        qi: usize,
        batch: Vec<(Item, Option<(usize, u64)>)>,
    ) -> Result<()> {
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        let dev: &Device = &self.dev;
        let d = &dev.device;
        let starting: Vec<u64> = batch
            .iter()
            .filter_map(|(it, _)| match it.work {
                Work::Segment { list, seg: 0 } => Some(list),
                _ => None,
            })
            .collect();
        let frame = starting
            .iter()
            .map(|id| st.lists[id].frame)
            .max()
            .unwrap_or(0);
        let mut sc = self.scratch()?;
        let pre = sc.next(d)?;
        let mut binds_at = None;
        let mut prepared = None;
        if let Some(mem) = &self.mem
            && !starting.is_empty()
        {
            let State { q, lists, .. } = &mut *st;
            let refs: Vec<&Recorded> = starting.iter().map(|id| &lists[id].rec).collect();
            let sems = [
                self.tl[0].semaphore,
                self.tl[1].semaphore,
                self.tl[2].semaphore,
            ];
            let transfer = self.queues.transfer;
            // The binds are flushed inside `before`, always signalling
            // (agreed 12-02), so the value is handed as soon as it is given.
            let mut reserve = || {
                q[2].reserved += 1;
                q[2].handed = q[2].reserved;
                TransferSlot {
                    queue: transfer,
                    semaphore: sems[2],
                    value: q[2].reserved,
                    prev: 0, // WP-22: vk-lead wires prev / claim_at
                    readers: [(sems[0], q[0].handed), (sems[1], q[1].handed)],
                }
            };
            let mut p = mem.before(dev, &refs, frame, &mut reserve)?;
            mem.record(d, pre, &p);
            if let Some(h) = &self.on_release {
                h(d, pre, &mut p);
            }
            binds_at = p.binds_at;
            prepared = Some(p);
        }
        self.prelude.record(d, pre);
        let hoisted: Vec<_> = starting
            .iter()
            .filter_map(|id| st.lists[id].rec.hoisted)
            .collect();
        if !hoisted.is_empty() {
            // Earlier submissions' writes (the arguments) before the clamp reads.
            barrier(
                d,
                pre,
                (S::ALL_COMMANDS, A::MEMORY_WRITE),
                (S::COMPUTE_SHADER, A::SHADER_READ),
            );
            let clamp = self.arenas.clamp(dev)?;
            for h in &hoisted {
                clamp.record_batch(d, pre, h.table, h.rows, h.most);
            }
        }
        end(d, pre)?;
        // A title fence's store: after everything before it on the queue,
        // one 64-bit store, then visible to the host and to later work.
        let mut stores = vec![vk::CommandBuffer::null(); batch.len()];
        for (i, (it, _)) in batch.iter().enumerate() {
            if let Work::Signal { slot, value } = it.work {
                let cb = sc.next(d)?;
                barrier(
                    d,
                    cb,
                    (S::ALL_COMMANDS, A::MEMORY_WRITE),
                    (S::COMPUTE_SHADER, A::SHADER_READ | A::SHADER_WRITE),
                );
                self.writer.record(d, cb, slot.gpu, value, true);
                barrier(
                    d,
                    cb,
                    (S::COMPUTE_SHADER, A::SHADER_WRITE),
                    (
                        S::ALL_COMMANDS | S::HOST,
                        A::MEMORY_READ | A::MEMORY_WRITE | A::HOST_READ,
                    ),
                );
                end(d, cb)?;
                stores[i] = cb;
            }
        }
        let mut waits = Vec::with_capacity(batch.len());
        let mut cbs = Vec::with_capacity(batch.len());
        let mut signals = Vec::with_capacity(batch.len());
        for (i, (it, wait)) in batch.iter().enumerate() {
            let mut w = Vec::new();
            if i == 0
                && let Some(v) = binds_at
            {
                w.push(sem(self.tl[2].semaphore, v));
            }
            if let Some((q, v)) = *wait {
                w.push(sem(self.tl[q].semaphore, v));
            }
            let mut c = Vec::new();
            if i == 0 {
                c.push(vk::CommandBufferSubmitInfo::default().command_buffer(pre));
            }
            match it.work {
                Work::Segment { list, seg } => c.push(
                    vk::CommandBufferSubmitInfo::default()
                        .command_buffer(st.lists[&list].rec.segments[seg].cb),
                ),
                Work::Signal { .. } => {
                    c.push(vk::CommandBufferSubmitInfo::default().command_buffer(stores[i]))
                }
                Work::Nothing => {}
            }
            waits.push(w);
            cbs.push(c);
            signals.push([sem(self.tl[qi].semaphore, it.value)]);
        }
        let infos: Vec<vk::SubmitInfo2> = (0..batch.len())
            .map(|i| {
                vk::SubmitInfo2::default()
                    .wait_semaphore_infos(&waits[i])
                    .command_buffer_infos(&cbs[i])
                    .signal_semaphore_infos(&signals[i])
            })
            .collect();
        // SAFETY: the queue is used under the submitter's lock only (with
        // the sparse binds inside `before`, and `with_queue`); every command
        // buffer is ended and alive until its value passes (retire); a
        // semaphore wait in a vkQueueSubmit2 batch also orders every later
        // command in submission order, so later items stay behind it.
        unsafe { d.queue_submit2(self.queue(qi), &infos, vk::Fence::null()) }
            .map_err(|r| Error::vk("vkQueueSubmit2", r))?;
        let last = batch[batch.len() - 1].0.value;
        st.q[qi].handed = last;
        st.stats.items += batch.len() as u64;
        st.stats.submits += 1;
        if let (Some(p), Some(mem)) = (prepared, &self.mem) {
            let to = starting
                .iter()
                .map(|id| st.lists[id].last)
                .max()
                .unwrap_or(last);
            let e = epoch_with(st, qi, to);
            let refs: Vec<&Recorded> = starting.iter().map(|id| &st.lists[id].rec).collect();
            mem.after(p, &refs, e, e, &self.retire); // WP-22: vk-lead wires prev / claim_at
        }
        self.retire_scratch(sc, epoch_with(st, qi, last));
        // Lists whose last segment went out: everything they hold (command
        // memory, tickets) waits for that segment's value.
        for (it, _) in &batch {
            if let Work::Segment { list, .. } = it.work
                && st.lists[&list].last == it.value
                && let Some(l) = st.lists.remove(&list)
            {
                let arenas = self.arenas.clone();
                let rec = l.rec;
                self.retire.after(
                    epoch_with(st, qi, it.value),
                    Box::new(move || {
                        let Recorded { arena, .. } = rec;
                        arenas.give_back(arena);
                    }),
                );
            }
        }
        st.kick = true;
        self.cv.notify_all();
        Ok(())
    }

    /// Wakes the waiters whose slot has reached their value.
    fn fire_waiters(&self) {
        let ready: Vec<Wake> = {
            let mut st = lock(&self.st);
            let (ready, wait): (Vec<_>, Vec<_>) = std::mem::take(&mut st.waiters)
                .into_iter()
                .partition(|w| w.slot.value() >= w.value);
            st.waiters = wait;
            ready.into_iter().map(|w| w.wake).collect()
        };
        for w in ready {
            match w {
                Wake::Event(h) => crate::platform::set_event(h),
                Wake::Fn(f) => f(),
            }
        }
    }
}

/// How long the watcher sleeps between looks while something is held or
/// waited for (memory values have to be polled), and otherwise.
const BUSY_POLL: std::time::Duration = std::time::Duration::from_millis(1);
const IDLE_POLL: std::time::Duration = std::time::Duration::from_millis(20);

/// The watcher thread: retires what passed, wakes completion waiters, and
/// releases held items whose values arrived. It waits on the timelines'
/// next values (any), or on the condition variable when nothing is in
/// flight; while anything is held or waited for it looks every
/// [`BUSY_POLL`].
fn watch(sh: Arc<Shared>) {
    while !sh.stop.load(Ordering::Acquire) {
        match sh.completed() {
            Ok(done) => {
                sh.retire.reached(done);
            }
            Err(e) => {
                lock(&sh.st).failed.get_or_insert_with(|| e.to_string());
                std::thread::sleep(IDLE_POLL);
                continue;
            }
        }
        sh.fire_waiters();
        let (busy, handed) = {
            let mut st = lock(&sh.st);
            if st.q.iter().any(|q| !q.held.is_empty()) {
                // A failure is kept in `failed` for the title's next call.
                let _ = sh.pump(&mut st);
            }
            st.kick = false;
            let busy = st.q.iter().any(|q| !q.held.is_empty()) || !st.waiters.is_empty();
            (busy, [st.q[0].handed, st.q[1].handed, st.q[2].handed])
        };
        let timeout = if busy { BUSY_POLL } else { IDLE_POLL };
        let done = sh.retire.done();
        let (sems, values): (Vec<_>, Vec<_>) = (0..3)
            .filter(|&i| handed[i] > done.0[i])
            .map(|i| (sh.tl[i].semaphore, done.0[i] + 1))
            .unzip();
        if !sems.is_empty() {
            let info = vk::SemaphoreWaitInfo::default()
                .flags(vk::SemaphoreWaitFlags::ANY)
                .semaphores(&sems)
                .values(&values);
            // SAFETY: our semaphores; the arrays outlive the call.
            match unsafe {
                sh.dev
                    .device
                    .wait_semaphores(&info, timeout.as_nanos() as u64)
            } {
                Ok(()) | Err(vk::Result::TIMEOUT) => {}
                Err(r) => {
                    let e = Error::vk("vkWaitSemaphores (watcher)", r);
                    lock(&sh.st).failed.get_or_insert_with(|| e.to_string());
                }
            }
        } else {
            let st = lock(&sh.st);
            if !st.kick && !sh.stop.load(Ordering::Acquire) {
                let _ = sh.cv.wait_timeout(st, timeout);
            }
        }
    }
}

/// The submission side of the backend (see the module notes).
pub struct Submitter {
    sh: Arc<Shared>,
    watcher: Option<std::thread::JoinHandle<()>>,
}

impl Submitter {
    /// Three timelines at 0 and the watcher thread. `dev.queues` are used
    /// from here on under the submitter's lock only (see `with_queue`).
    pub fn new(dev: DevRef, deps: SubmitDeps) -> Result<Submitter> {
        let mut tl = Vec::with_capacity(3);
        for _ in 0..3 {
            match Timeline::new(&dev) {
                Ok(t) => tl.push(t),
                Err(e) => {
                    for t in tl {
                        t.destroy(&dev);
                    }
                    return Err(e);
                }
            }
        }
        let tl: [Timeline; 3] = tl
            .try_into()
            .map_err(|_| Error::Other("three timelines".into()))?;
        let sh = Arc::new(Shared {
            queues: dev.queues,
            dev,
            tl,
            st: Mutex::new(State::default()),
            cv: Condvar::new(),
            retire: Retire::new(),
            mem: deps.mem,
            prelude: deps.prelude,
            arenas: deps.arenas,
            writer: deps.writer,
            read: deps.read,
            on_release: deps.on_release,
            scratch: Arc::new(Mutex::new(Vec::new())),
            stop: AtomicBool::new(false),
        });
        let w = sh.clone();
        let watcher = std::thread::Builder::new()
            .name("vk-submit-watch".into())
            .spawn(move || watch(w))
            .map_err(|e| Error::Other(format!("watcher thread: {e}")))?;
        Ok(Submitter {
            sh,
            watcher: Some(watcher),
        })
    }

    fn push(&self, queue: QueueKind, cond: Option<Cond>, work: Work) -> Result<GpuEpoch> {
        let qi = queue as usize;
        let mut st = lock(&self.sh.st);
        self.sh.check(&st)?;
        st.q[qi].reserved += 1;
        let value = st.q[qi].reserved;
        st.q[qi].held.push_back(Item {
            cond,
            work,
            value,
            blocked: false,
        });
        self.sh.pump(&mut st)?;
        Ok(epoch_with(&st, qi, value))
    }

    /// Submits title lists on `queue` in title order (with holdback for
    /// unmet waits; FIFO behind anything already held on `queue`). Returns
    /// the epoch reserved for the last segment: this queue's reserved value
    /// and the other two queues' last values handed to Vulkan (see the
    /// module notes).
    pub fn submit(
        &self,
        _dev: &Device,
        queue: QueueKind,
        lists: Vec<Recorded>,
        frame: u32,
    ) -> Result<GpuEpoch> {
        let sh = &*self.sh;
        let qi = queue as usize;
        let mut st = lock(&sh.st);
        sh.check(&st)?;
        for rec in lists {
            st.stats.root_view_sets += u64::from(rec.counters.root_view_sets);
            st.stats.root_view_writes += u64::from(rec.counters.root_view_writes);
            st.stats.robust_calls += u64::from(rec.counters.robust_calls);
            if rec.segments.is_empty() {
                sh.arenas.give_back(rec.arena);
                continue;
            }
            let id = st.next_list;
            st.next_list += 1;
            for (seg, s) in rec.segments.iter().enumerate() {
                st.q[qi].reserved += 1;
                let value = st.q[qi].reserved;
                st.q[qi].held.push_back(Item {
                    cond: s.wait.map(Cond::Title),
                    work: Work::Segment { list: id, seg },
                    value,
                    blocked: false,
                });
            }
            let last = st.q[qi].reserved;
            st.lists.insert(id, ListState { rec, frame, last });
        }
        let last = st.q[qi].reserved;
        sh.pump(&mut st)?;
        Ok(epoch_with(&st, qi, last))
    }

    /// The title's `Signal(fence, value)` on `queue`: after the work before
    /// it on that queue (held work included), the card stores `value`
    /// (64-bit, atomic) at `slot.gpu`, then the timeline signals. Returns the
    /// reserved epoch of that point (for `SetEventOnCompletion` and
    /// `SIGNAL_TIMES`).
    pub fn signal_title_fence(
        &self,
        _dev: &Device,
        queue: QueueKind,
        slot: &FenceSlot,
        value: u64,
    ) -> Result<GpuEpoch> {
        self.push(queue, None, Work::Signal { slot: *slot, value })
    }

    /// The title's CPU-side `Signal`: stores `value`, releases what waited
    /// for it and wakes waiters.
    pub fn cpu_signal(&self, slot: &FenceSlot, value: u64) {
        // SAFETY: as `FenceSlot::value`.
        unsafe { (*slot.cpu).store(value, Ordering::Release) };
        {
            let mut st = lock(&self.sh.st);
            // A failure is kept for the title's next call.
            let _ = self.sh.pump(&mut st);
            st.kick = true;
        }
        self.sh.cv.notify_all();
        self.sh.fire_waiters();
    }

    /// The title's queue-level `Wait(fence, value)`: held back like a value
    /// wait (`>=` on the slot's 64-bit value).
    pub fn wait_title_fence(&self, queue: QueueKind, slot: &FenceSlot, value: u64) -> Result<()> {
        self.push(
            queue,
            Some(Cond::Fence { slot: *slot, value }),
            Work::Nothing,
        )
        .map(|_| ())
    }

    /// A memory-value wait the title put at queue level (not in a list).
    pub fn wait_value(&self, queue: QueueKind, w: ValueWait) -> Result<()> {
        self.push(queue, Some(Cond::Title(w)), Work::Nothing)
            .map(|_| ())
    }

    /// Wakes `event` (a Win32 handle as an integer) once `slot` holds
    /// `value` or more (the watcher thread, or at once). Works before or
    /// after the `Signal` that will reach it.
    pub fn on_completion(&self, slot: &FenceSlot, value: u64, event: usize) {
        self.waiter(*slot, value, Wake::Event(event));
    }

    /// As [`Submitter::on_completion`], running `f` instead (the frontend's
    /// own waits; tests).
    pub fn on_completion_fn(&self, slot: &FenceSlot, value: u64, f: Box<dyn FnOnce() + Send>) {
        self.waiter(*slot, value, Wake::Fn(f));
    }

    fn waiter(&self, slot: FenceSlot, value: u64, wake: Wake) {
        {
            let mut st = lock(&self.sh.st);
            st.waiters.push(Waiter { slot, value, wake });
            st.kick = true;
        }
        self.sh.cv.notify_all();
        self.sh.fire_waiters();
    }

    pub fn retire(&self) -> &Retire {
        &self.sh.retire
    }

    pub fn timeline(&self, queue: QueueKind) -> &Timeline {
        &self.sh.tl[queue as usize]
    }

    /// Title items held on `queue` now.
    pub fn held(&self, queue: QueueKind) -> usize {
        lock(&self.sh.st).q[queue as usize].held.len()
    }

    pub fn stats(&self) -> SubmitStats {
        lock(&self.sh.st).stats
    }

    /// A handle on the submitter's queues for work outside the title's
    /// order (copy-back, S9: `mem::copyback::CopyBack::new`).
    pub fn handle(&self) -> SubmitHandle {
        SubmitHandle {
            sh: self.sh.clone(),
        }
    }

    fn stop_watcher(&mut self) {
        if let Some(w) = self.watcher.take() {
            self.sh.stop.store(true, Ordering::Release);
            self.sh.cv.notify_all();
            let _ = w.join();
        }
    }

    /// Stops the watcher and waits for every queue (device teardown). Held
    /// items never run: their lists' command memory goes straight back.
    pub fn destroy(mut self, dev: &Device) {
        self.stop_watcher();
        let sh = &self.sh;
        let handed = {
            let st = lock(&sh.st);
            [st.q[0].handed, st.q[1].handed, st.q[2].handed]
        };
        for (t, v) in sh.tl.iter().zip(handed) {
            let _ = t.wait(dev, v, 10_000_000_000);
        }
        {
            let mut st = lock(&sh.st);
            for q in st.q.iter_mut() {
                q.held.clear();
            }
            for (_, l) in std::mem::take(&mut st.lists) {
                sh.arenas.give_back(l.rec.arena);
            }
            st.waiters.clear();
        }
        sh.retire.run_all();
        for s in std::mem::take(&mut *lock(&sh.scratch)) {
            // SAFETY: idle (waited above); the pool owns its buffers.
            unsafe { dev.device.destroy_command_pool(s.pool, None) };
        }
        for t in &sh.tl {
            // SAFETY: ours; idle.
            unsafe { dev.device.destroy_semaphore(t.semaphore, None) };
        }
    }
}

impl Drop for Submitter {
    fn drop(&mut self) {
        self.stop_watcher();
    }
}

/// The submitter's queues and device, shared (cheap to clone): what
/// copy-back needs on a title thread (agreed with vk-mem 12-02: the handle
/// carries the device, so `run_item` and `wait_epoch` take none).
#[derive(Clone)]
pub struct SubmitHandle {
    sh: Arc<Shared>,
}

impl SubmitHandle {
    /// One card item outside the title's order: `record` fills a command
    /// buffer, submitted once every queue has reached `after` (timeline
    /// waits, no host wait). `after` is clamped per queue to the values
    /// already handed to Vulkan: held title work hasn't pushed anything yet
    /// (the memory half runs at release), and the item never waits behind
    /// it. It goes on `queue` unless `queue` holds title work; then on the
    /// transfer queue, so every timeline's values stay in order. Returns
    /// the epoch it signals (that queue's value, the others' handed ones).
    /// Safe from a title thread.
    pub fn run_item(
        &self,
        queue: QueueKind,
        after: GpuEpoch,
        record: &mut dyn FnMut(&ash::Device, vk::CommandBuffer),
    ) -> Result<GpuEpoch> {
        let sh = &*self.sh;
        let d = &sh.dev.device;
        let mut st = lock(&sh.st);
        sh.check(&st)?;
        let mut qi = queue as usize;
        if !st.q[qi].held.is_empty() {
            qi = QueueKind::Transfer as usize;
            st.stats.moved_items += 1;
        }
        let mut sc = sh.scratch()?;
        let cb = sc.next(d)?;
        record(d, cb);
        end(d, cb)?;
        let waits: Vec<_> = (0..3)
            .filter_map(|i| {
                let v = after.0[i].min(st.q[i].handed);
                (v > 0).then(|| sem(sh.tl[i].semaphore, v))
            })
            .collect();
        let value = st.q[qi].reserved + 1;
        let cbs = [vk::CommandBufferSubmitInfo::default().command_buffer(cb)];
        let signal = [sem(sh.tl[qi].semaphore, value)];
        let info = [vk::SubmitInfo2::default()
            .wait_semaphore_infos(&waits)
            .command_buffer_infos(&cbs)
            .signal_semaphore_infos(&signal)];
        // SAFETY: as `Shared::release`; nothing is held on queue `qi`, so
        // `value` is the next value of its timeline.
        unsafe { d.queue_submit2(sh.queue(qi), &info, vk::Fence::null()) }
            .map_err(|r| Error::vk("vkQueueSubmit2 (item)", r))?;
        st.q[qi].reserved = value;
        st.q[qi].handed = value;
        st.stats.items += 1;
        st.stats.submits += 1;
        let e = epoch_with(&st, qi, value);
        sh.retire_scratch(sc, e);
        st.kick = true;
        sh.cv.notify_all();
        Ok(e)
    }

    /// Blocks until every queue reaches `e` (`Ok(false)` on timeout).
    pub fn wait_epoch(&self, e: GpuEpoch, timeout_ns: u64) -> Result<bool> {
        let sems = [
            self.sh.tl[0].semaphore,
            self.sh.tl[1].semaphore,
            self.sh.tl[2].semaphore,
        ];
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&e.0);
        // SAFETY: our semaphores; the arrays outlive the call.
        match unsafe { self.sh.dev.device.wait_semaphores(&info, timeout_ns) } {
            Ok(()) => Ok(true),
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(r) => Err(Error::vk("vkWaitSemaphores (epoch)", r)),
        }
    }

    /// The epoch every queue has submitted up to (reserved values included):
    /// what copy-back orders after when the engine names no epoch.
    pub fn submitted(&self) -> GpuEpoch {
        let st = lock(&self.sh.st);
        GpuEpoch([st.q[0].reserved, st.q[1].reserved, st.q[2].reserved])
    }

    /// Runs `f` with `queue`'s handle under the submitter's lock (present;
    /// anything else that must use a queue the submitter owns).
    pub fn with_queue<R>(&self, queue: QueueKind, f: impl FnOnce(vk::Queue) -> R) -> R {
        let _st = lock(&self.sh.st);
        f(self.sh.queue(queue as usize))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::list::ValueWrite;
    use std::sync::atomic::{AtomicU32, Ordering};

    #[test]
    fn vk_cpu_retire_runs_what_passed_in_order_and_everything_at_the_end() {
        let r = Arc::new(Retire::new());
        let log = Arc::new(std::sync::Mutex::new(Vec::new()));
        let note = |tag: u32| {
            let log = log.clone();
            Box::new(move || log.lock().unwrap().push(tag)) as Box<dyn FnOnce() + Send>
        };
        r.after(GpuEpoch([5, 0, 0]), note(1));
        r.after(GpuEpoch([3, 2, 0]), note(2));
        r.after(GpuEpoch([0, 0, 9]), note(3));
        assert_eq!(r.pending(), 3);
        // Graphics at 4, compute at 2: only [3, 2, 0] passed.
        assert_eq!(r.reached(GpuEpoch([4, 2, 0])), 1);
        assert_eq!(*log.lock().unwrap(), vec![2]);
        // `done` never goes back.
        r.reached(GpuEpoch([1, 1, 0]));
        assert_eq!(r.done(), GpuEpoch([4, 2, 0]));
        assert_eq!(r.reached(GpuEpoch([5, 2, 0])), 1);
        assert_eq!(*log.lock().unwrap(), vec![2, 1]);
        // A closure may retire more; run_all (after a device wait) runs it too.
        let r2 = r.clone();
        let n = Arc::new(AtomicU32::new(0));
        let n2 = n.clone();
        r.after(
            GpuEpoch([100, 0, 0]),
            Box::new(move || {
                let n3 = n2.clone();
                r2.after(
                    GpuEpoch([200, 0, 0]),
                    Box::new(move || {
                        n3.fetch_add(1, Ordering::Relaxed);
                    }),
                );
                n2.fetch_add(1, Ordering::Relaxed);
            }),
        );
        assert_eq!(
            r.run_all(),
            3,
            "[0,0,9], the nested one's parent, then the nested one"
        );
        assert_eq!(n.load(Ordering::Relaxed), 2);
        assert_eq!(r.pending(), 0);
        assert_eq!(*log.lock().unwrap(), vec![2, 1, 3]);
    }

    #[test]
    fn vk_gpu_timeline_counts_waits_and_times_out() {
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        let t = Timeline::new(dev).unwrap();
        assert_eq!(t.completed(dev).unwrap(), 0);
        assert!(!t.wait(dev, 1, 1_000_000).unwrap(), "times out at 0");
        // SAFETY: our semaphore; a host signal moving it forward.
        unsafe {
            dev.device
                .signal_semaphore(
                    &vk::SemaphoreSignalInfo::default()
                        .semaphore(t.semaphore)
                        .value(7),
                )
                .unwrap()
        };
        assert_eq!(t.completed(dev).unwrap(), 7);
        assert!(t.wait(dev, 5, 0).unwrap());
        assert!(t.wait(dev, 7, 0).unwrap());
        assert!(!t.wait(dev, 8, 0).unwrap());
        t.destroy(dev);
        k.vvl_check().unwrap();
    }

    // ---- The submitter (vk-lead, 12-02). ----

    #[test]
    fn vk_cpu_value_wait_comparisons_follow_the_d3d12_path() {
        // victory-gpu/src/list.rs `ValueWait::holds_for`: 1 never, 2 <, 3 ==,
        // 4 <=, 5 >, 6 !=, 7 >=, else always; a 32-bit wait compares the low
        // halves of both.
        let w = |comparison, reference, wide| ValueWait {
            address: 0x1000,
            comparison,
            reference,
            wide,
        };
        let table = [
            (1, 5, [false, false, false]),
            (2, 5, [true, false, false]),
            (3, 5, [false, true, false]),
            (4, 5, [true, true, false]),
            (5, 5, [false, false, true]),
            (6, 5, [true, false, true]),
            (7, 5, [false, true, true]),
            (0, 5, [true, true, true]),
            (8, 5, [true, true, true]),
        ];
        for (c, r, want) in table {
            for (v, want) in [4u64, 5, 6].into_iter().zip(want) {
                assert_eq!(holds(&w(c, r, true), v), want, "comparison {c}: {v} vs {r}");
            }
        }
        // 32-bit: only the low halves count, on both sides.
        assert!(holds(&w(3, 0xFFFF_FFFF_0000_0007, false), 0x1234_0000_0007));
        assert!(!holds(&w(3, 0xFFFF_FFFF_0000_0007, true), 0x1234_0000_0007));
        assert!(holds(&w(7, 0x1_0000_0000, false), 0), "low half 0 >= 0");
    }

    /// The submitter over the kit's device, with no memory half. Title
    /// addresses in these tests are host pointers into `vals` (read as such).
    struct Rig {
        s: Submitter,
        h: SubmitHandle,
        arenas: Arc<CmdArenaPool>,
        writer: Arc<ValueWriter>,
        slab: Arc<FenceSlab>,
        vals: crate::device::Buf,
    }

    fn rig(k: &'static crate::testkit::Kit) -> Rig {
        let dev = &k.dev;
        let arenas = Arc::new(CmdArenaPool::new(dev));
        let writer = Arc::new(ValueWriter::new(dev).unwrap());
        let slab = Arc::new(FenceSlab::new(dev, 8).unwrap());
        let vals = dev
            .buffer(
                4096,
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .unwrap();
        vals.words().fill(0);
        let read: TitleRead = Box::new(|addr, out| {
            for (i, b) in out.iter_mut().enumerate() {
                // SAFETY: test title addresses point into `vals`' mapping.
                *b = unsafe { std::ptr::read_volatile((addr as *const u8).add(i)) };
            }
            true
        });
        let s = Submitter::new(
            DevRef::Static(dev),
            SubmitDeps {
                mem: None,
                prelude: Arc::new(Prelude::default()),
                arenas: arenas.clone(),
                writer: writer.clone(),
                slab: slab.clone(),
                read,
                on_release: None,
            },
        )
        .unwrap();
        let h = s.handle();
        Rig {
            s,
            h,
            arenas,
            writer,
            slab,
            vals,
        }
    }

    impl Rig {
        /// The title address of `vals` word `i`, and its card address.
        fn at(&self, i: usize) -> (u64, u64) {
            (
                self.vals.mapped as u64 + i as u64 * 4,
                self.vals.address + i as u64 * 4,
            )
        }

        fn set(&self, i: usize, v: u32) {
            // SAFETY: inside the mapping; the card may read it concurrently.
            unsafe { std::ptr::write_volatile((self.vals.mapped as *mut u32).add(i), v) };
        }

        fn get(&self, i: usize) -> u32 {
            // SAFETY: as `set`.
            unsafe { std::ptr::read_volatile((self.vals.mapped as *const u32).add(i)) }
        }

        /// A list of segments: each its wait, its value writes (recorded as
        /// the recorder does: one store between full barriers), and `extra`
        /// recorded before them.
        fn list(
            &self,
            dev: &Device,
            segs: Vec<(
                Option<ValueWait>,
                Vec<ValueWrite>,
                &dyn Fn(vk::CommandBuffer),
            )>,
        ) -> Recorded {
            use vk::AccessFlags2 as A;
            use vk::PipelineStageFlags2 as S;
            let d = &dev.device;
            let arena = self.arenas.checkout(dev).unwrap();
            let mut segments = Vec::new();
            for (wait, writes, extra) in segs {
                let ci = vk::CommandBufferAllocateInfo::default()
                    .command_pool(arena.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1);
                // SAFETY: the arena's pool, this thread; freed with the pool.
                let cb = unsafe { d.allocate_command_buffers(&ci) }.unwrap()[0];
                // SAFETY: a fresh buffer.
                unsafe {
                    d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default())
                        .unwrap()
                };
                extra(cb);
                for w in &writes {
                    barrier(
                        d,
                        cb,
                        (S::ALL_COMMANDS, A::MEMORY_WRITE),
                        (S::COMPUTE_SHADER, A::SHADER_READ | A::SHADER_WRITE),
                    );
                    self.writer.record(d, cb, w.gpu, w.value, w.wide);
                    barrier(
                        d,
                        cb,
                        (S::COMPUTE_SHADER, A::SHADER_WRITE),
                        (
                            S::ALL_COMMANDS | S::HOST,
                            A::MEMORY_READ | A::MEMORY_WRITE | A::HOST_READ,
                        ),
                    );
                }
                end(d, cb).unwrap();
                segments.push(crate::list::Segment { cb, wait, writes });
            }
            Recorded {
                segments,
                clamps: Vec::new(),
                hoisted: None,
                gpu_writes: Vec::new(),
                named: Vec::new(),
                staged: Vec::new(),
                counters: Default::default(),
                arena,
            }
        }

        /// Every arena back (the watcher retired them), within 5 s.
        fn arenas_back(&self) {
            let until = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while self.arenas.counts().0 != self.arenas.counts().1 {
                assert!(std::time::Instant::now() < until, "arenas still out");
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }

        fn end(self, dev: &Device) {
            self.arenas_back();
            self.s.destroy(dev);
            drop(self.h);
            dev.free(&self.vals);
            Arc::into_inner(self.arenas).unwrap().destroy(dev);
            Arc::into_inner(self.writer).unwrap().destroy(dev);
            Arc::into_inner(self.slab).unwrap().destroy(dev);
        }
    }

    const SECOND: u64 = 1_000_000_000;

    fn wait_until(what: &str, f: impl Fn() -> bool) {
        let until = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !f() {
            assert!(std::time::Instant::now() < until, "timed out: {what}");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    #[test]
    fn vk_gpu_submit_epoch_holds_the_reserved_value_and_the_others_handed() {
        // The guarantee to vk-mem (12-02): the epoch submit returns holds this
        // queue's reserved value (held work included) and the other two
        // queues' last values handed to Vulkan. run_item moves off a queue
        // that holds title work and clamps `after` to handed values.
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        let r = rig(k);
        let none = &|_: vk::CommandBuffer| {};
        let et =
            r.h.run_item(QueueKind::Transfer, GpuEpoch::default(), &mut |_, _| {})
                .unwrap();
        assert_eq!(et, GpuEpoch([0, 0, 1]));
        let ec =
            r.h.run_item(QueueKind::Compute, GpuEpoch::default(), &mut |_, _| {})
                .unwrap();
        assert_eq!(ec, GpuEpoch([0, 1, 1]));
        // Two segments; the second waits for a value not there yet.
        let (addr, _) = r.at(0);
        let w = ValueWait {
            address: addr,
            comparison: 3,
            reference: 7,
            wide: false,
        };
        let l = r.list(dev, vec![(None, vec![], none), (Some(w), vec![], none)]);
        let e = r.s.submit(dev, QueueKind::Graphics, vec![l], 0).unwrap();
        assert_eq!(
            e,
            GpuEpoch([2, 1, 1]),
            "graphics: its reserved value 2 (held); compute and transfer: handed"
        );
        assert_eq!(r.h.submitted(), GpuEpoch([2, 1, 1]));
        assert_eq!(r.s.held(QueueKind::Graphics), 1);
        assert!(r.h.wait_epoch(GpuEpoch([1, 1, 1]), 5 * SECOND).unwrap());
        // Graphics holds title work: the item goes to transfer, and `after`
        // naming the held value 2 is clamped to the handed 1.
        let e2 =
            r.h.run_item(QueueKind::Graphics, GpuEpoch([2, 0, 0]), &mut |_, _| {})
                .unwrap();
        assert_eq!(e2, GpuEpoch([1, 1, 2]));
        assert!(
            r.h.wait_epoch(e2, 5 * SECOND).unwrap(),
            "the item ran while graphics still holds value 2"
        );
        assert_eq!(r.s.stats().moved_items, 1);
        assert!(!r.h.wait_epoch(e, 50_000_000).unwrap(), "still held");
        // The value arrives: the watcher releases the segment.
        r.set(0, 7);
        assert!(r.h.wait_epoch(e, 5 * SECOND).unwrap());
        assert_eq!(r.s.held(QueueKind::Graphics), 0);
        let st = r.s.stats();
        assert_eq!((st.held, st.met_in_memory, st.timeline_waits), (1, 1, 0));
        r.end(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_held_work_keeps_title_order_and_fences_signal_after_it() {
        // FIFO per title queue (re-review 2 C-new-3.2): a Signal queued
        // behind a held wait waits with it. Title fences: the card's store
        // reaches the host and wakes on_completion; a queue-level Wait(fence)
        // is released by a CPU Signal; one already met is never held.
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        let r = rig(k);
        let f = r.slab.take(0).unwrap();
        let g = r.slab.take(0).unwrap();
        assert_eq!((f.id, g.id), (0, 1));
        let (addr, _) = r.at(1);
        r.s.wait_value(
            QueueKind::Graphics,
            ValueWait {
                address: addr,
                comparison: 7,
                reference: 1,
                wide: false,
            },
        )
        .unwrap();
        let fired = Arc::new(AtomicBool::new(false));
        let fired2 = fired.clone();
        r.s.on_completion_fn(
            &f,
            5,
            Box::new(move || fired2.store(true, Ordering::Release)),
        );
        let e =
            r.s.signal_title_fence(dev, QueueKind::Graphics, &f, 5)
                .unwrap();
        assert_eq!(e, GpuEpoch([2, 0, 0]));
        assert_eq!(r.s.held(QueueKind::Graphics), 2, "the signal waits behind");
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert!(!fired.load(Ordering::Acquire));
        assert_eq!(f.value(), 0);
        r.set(1, 1);
        assert!(r.h.wait_epoch(e, 5 * SECOND).unwrap());
        assert_eq!(f.value(), 5, "the card's store, visible to the host");
        wait_until("on_completion", || fired.load(Ordering::Acquire));
        // Wait(g >= 3) on compute, then a signal of f behind it; a CPU
        // Signal of g releases both.
        r.s.wait_title_fence(QueueKind::Compute, &g, 3).unwrap();
        let e3 =
            r.s.signal_title_fence(dev, QueueKind::Compute, &f, 9)
                .unwrap();
        assert_eq!(r.s.held(QueueKind::Compute), 2);
        r.s.cpu_signal(&g, 3);
        assert!(r.h.wait_epoch(e3, 5 * SECOND).unwrap());
        assert_eq!(f.value(), 9);
        // Already met: never held.
        r.s.wait_title_fence(QueueKind::Graphics, &g, 2).unwrap();
        assert_eq!(r.s.held(QueueKind::Graphics), 0);
        // A wait registered after its value is there fires at once.
        let now = Arc::new(AtomicBool::new(false));
        let now2 = now.clone();
        r.s.on_completion_fn(&f, 9, Box::new(move || now2.store(true, Ordering::Release)));
        assert!(now.load(Ordering::Acquire));
        r.slab.give_back(f, e3, r.s.retire());
        r.slab.give_back(g, e3, r.s.retire());
        r.end(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_wait_on_a_submitted_write_becomes_a_timeline_wait() {
        // Review C1a/Q7: a wait whose write is held stays held; once the
        // write goes to Vulkan the wait becomes a timeline wait on the
        // writer's queue (no host round trip). The writer is slow (2 GiB of
        // fills first), so memory can't already hold the value.
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        let d = &dev.device;
        let r = rig(k);
        let big = dev
            .buffer(
                256 << 20,
                vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .unwrap();
        let (gate, _) = r.at(2);
        let (x, x_gpu) = r.at(4);
        let (_, z_gpu) = r.at(8);
        let _ = z_gpu;
        r.s.wait_value(
            QueueKind::Compute,
            ValueWait {
                address: gate,
                comparison: 3,
                reference: 1,
                wide: false,
            },
        )
        .unwrap();
        let fill = |cb: vk::CommandBuffer| {
            for _ in 0..8 {
                // SAFETY: recording; `big` is ours.
                unsafe { d.cmd_fill_buffer(cb, big.buffer, 0, vk::WHOLE_SIZE, 0x5A5A_5A5A) };
            }
        };
        let write = ValueWrite {
            address: x,
            gpu: x_gpu,
            value: 9,
            wide: false,
        };
        let l = r.list(dev, vec![(None, vec![write], &fill)]);
        r.s.submit(dev, QueueKind::Compute, vec![l], 0).unwrap();
        // Graphics: wait for x == 9, then copy x to word 8.
        let copy = |cb: vk::CommandBuffer| {
            let region = [vk::BufferCopy2::default()
                .src_offset(16)
                .dst_offset(32)
                .size(4)];
            // SAFETY: recording; `vals` is ours.
            unsafe {
                d.cmd_copy_buffer2(
                    cb,
                    &vk::CopyBufferInfo2::default()
                        .src_buffer(r.vals.buffer)
                        .dst_buffer(r.vals.buffer)
                        .regions(&region),
                )
            };
            dev.host_read_barrier(cb);
        };
        let none = &|_: vk::CommandBuffer| {};
        let w = ValueWait {
            address: x,
            comparison: 3,
            reference: 9,
            wide: false,
        };
        let l = r.list(dev, vec![(None, vec![], none), (Some(w), vec![], &copy)]);
        let eg = r.s.submit(dev, QueueKind::Graphics, vec![l], 0).unwrap();
        assert_eq!(r.s.held(QueueKind::Compute), 2);
        assert_eq!(r.s.held(QueueKind::Graphics), 1, "its write is still held");
        assert_eq!(r.s.stats().timeline_waits, 0);
        r.set(2, 1);
        assert!(r.h.wait_epoch(eg, 5 * SECOND).unwrap());
        assert_eq!(r.get(8), 9, "the copy ran after the write");
        assert_eq!(
            r.s.stats().timeline_waits,
            1,
            "the graphics segment waited on compute's timeline (Q7)"
        );
        dev.free(&big);
        r.end(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_fence_slab_reuses_a_slot_only_after_its_epoch() {
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        let slab = FenceSlab::new(dev, 1).unwrap();
        let retire = Retire::new();
        let a = slab.take(42).unwrap();
        assert_eq!(a.value(), 42, "CreateFence's initial value");
        assert!(matches!(slab.take(0), Err(Error::Exhausted(_))));
        slab.give_back(a, GpuEpoch([3, 0, 0]), &retire);
        assert!(matches!(slab.take(0), Err(Error::Exhausted(_))));
        retire.reached(GpuEpoch([2, 9, 9]));
        assert_eq!(slab.free(), 0);
        retire.reached(GpuEpoch([3, 0, 0]));
        let b = slab.take(7).unwrap();
        assert_eq!((b.id, b.value()), (0, 7));
        slab.destroy(dev);
        k.vvl_check().unwrap();
    }
}
