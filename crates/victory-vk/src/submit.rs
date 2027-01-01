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
//!   it, so the queues are externally synchronised. H24
//!   (`VICTORY_VK_QSUB_ASYNC`, on): a release's own `vkQueueSubmit2` calls
//!   (its batch, the ring DMA) are decided under it and made in that order
//!   by the `vk-qsub` thread under the queues' locks; whatever uses a queue
//!   directly drains that FIFO under `st` first (`crate::submit_qsub`).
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

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

use ash::vk;
pub use victory_mem::GpuEpoch;

use crate::device::Device;
use crate::error::{Error, Result};
use crate::list::{CmdArenaPool, Recorded, ValueWait, ValueWriter};
use crate::mem::release::{MemRelease, Prepared, TransferSlot};
use crate::submit_core::{Batch, Cond, Core, SegMeta, Work};
/// B1: the decision half of parking the
/// title's `ExecuteCommandLists` calls; the glue is `victory-gpu`'s `vkq`.
pub use crate::submit_core::{
    CoalesceConfig, CoalesceFlush, CoalesceStats, EclCoalesce, FlushReason, SignalPark,
};
use crate::submit_present::PresentQueue;
/// The glue's in-run A/B of `VICTORY_VK_PUMP_MEM` (`submit_pump`).
pub use crate::submit_pump::set_pump_mem;
use crate::submit_pump::{self as pump_mem, MemMode};
use crate::submit_scratch::{Scratch, ScratchPools};
use crate::sync::Prelude;

#[cfg(test)]
pub(crate) mod alloc_count;
pub mod fold;
mod spare;

pub(crate) use spare::reuse_vec;
use spare::{InfoPool, Pend, QsubInfo, ReleaseSpare, RetireFn, Retired};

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
        let t0 = std::time::Instant::now();
        // SAFETY: our semaphore; `info`'s arrays outlive the call.
        let r = match unsafe { dev.device.wait_semaphores(&info, timeout_ns) } {
            Ok(()) => Ok(true),
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(r) => Err(crate::error::Error::vk("vkWaitSemaphores", r)),
        };
        SUBMIT_SUB_NS[4].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        r
    }

    pub fn destroy(self, dev: &Device) {
        // SAFETY: ours; no wait or signal is pending (the caller waited).
        unsafe { dev.device.destroy_semaphore(self.semaphore, None) };
    }
}

/// Deferred destruction, run once every queue passes an epoch.
///
/// Task 3 (12-02): a mutex-guarded list. The watcher thread (with
/// `Submitter`) calls [`Retire::reached`] as the timelines move; tests and
/// teardown call [`Retire::run_all`] after a device wait. A closure runs
/// outside the lock, and may call [`Retire::after`] again.
#[derive(Default)]
pub struct Retire {
    pending: std::sync::Mutex<RetireList>,
    done: std::sync::Mutex<GpuEpoch>,
}

#[derive(Default)]
struct RetireList {
    waiting: Vec<(GpuEpoch, Retired)>,
    /// The memory of [`Retire::reached`]'s last ready ones.
    ready: Vec<Retired>,
}

impl Retire {
    pub fn new() -> Retire {
        Retire::default()
    }

    /// Runs `f` (on the watcher thread) once `after` has passed on every queue.
    pub fn after(&self, after: GpuEpoch, f: RetireFn) {
        self.push(after, Retired::Run(f));
    }

    fn push(&self, after: GpuEpoch, r: Retired) {
        lock(&self.pending).waiting.push((after, r));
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
        // Both lists keep their memory: this ran some 330 times a frame, and
        // built three new vectors each time, mostly with nothing ready.
        let mut ready = {
            let RetireList { waiting, ready } = &mut *lock(&self.pending);
            if !waiting.iter().any(|(e, _)| e.passed(&done)) {
                return 0;
            }
            let mut ready = std::mem::take(ready);
            let passed = waiting.extract_if(.., |(e, _)| e.passed(&done));
            ready.extend(passed.map(|(_, r)| r));
            ready
        };
        let n = ready.len();
        ready.drain(..).for_each(Retired::run);
        lock(&self.pending).ready = ready;
        n
    }

    /// Runs everything (the caller waited for the device: tests, teardown).
    /// Returns how many ran.
    pub fn run_all(&self) -> usize {
        let mut n = 0;
        loop {
            let ready = std::mem::take(&mut lock(&self.pending).waiting);
            if ready.is_empty() {
                return n;
            }
            n += ready.len();
            for (_, r) in ready {
                r.run();
            }
        }
    }

    /// Closures not yet run.
    pub fn pending(&self) -> usize {
        lock(&self.pending).waiting.len()
    }
}

/// One title fence's value: where the CPU reads it and where the card
/// writes it (re-review 2 C-new-3.1: one handle ties them).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FenceSlot {
    pub id: u32,
    /// Bumped each time the slot is given back, so waits and known
    /// signals of a reused slot never match its last owner's (core review
    /// L6b).
    pub generation: u32,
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
/// consistent between statements). T2.3 v2: `st` and `gfx_queue` are
/// [`crate::lockrank::Ranked`]: their holder's thread id is noted for the
/// pipe's hang dump, and the rank checker (`VICTORY_LOCK_RANK=1`) sees them.
fn lock<L: Lock + ?Sized>(m: &L) -> L::Guard<'_> {
    m.take()
}

/// What [`lock`] takes: a plain mutex, a ranked one, or either in an `Arc`.
trait Lock {
    type Guard<'a>
    where
        Self: 'a;
    fn take(&self) -> Self::Guard<'_>;
}

impl<T> Lock for Mutex<T> {
    type Guard<'a>
        = MutexGuard<'a, T>
    where
        Self: 'a;
    fn take(&self) -> MutexGuard<'_, T> {
        self.lock().unwrap_or_else(|p| p.into_inner())
    }
}

impl<T> Lock for crate::lockrank::Ranked<T> {
    type Guard<'a>
        = crate::lockrank::RankedGuard<'a, T>
    where
        Self: 'a;
    fn take(&self) -> crate::lockrank::RankedGuard<'_, T> {
        self.lock()
    }
}

impl<L: Lock + ?Sized> Lock for Arc<L> {
    type Guard<'a>
        = L::Guard<'a>
    where
        Self: 'a;
    fn take(&self) -> L::Guard<'_> {
        (**self).take()
    }
}

/// GPU-visible title-fence values: 8-byte slots in one host-visible,
/// host-coherent buffer. The card writes a slot through its device address
/// (the [`ValueWriter`]'s single 64-bit store) and the host reads it
/// atomically. Handed out by the frontend's fence create and returned after
/// the fence's last signal has passed. (A plain host-visible allocation, not
/// a host import: the slab is ours, so nothing needs importing.)
pub struct FenceSlab {
    buf: crate::device::Buf,
    /// Free slots and the generation each takes next.
    free: Arc<Mutex<Vec<(u32, u32)>>>,
    slots: u32,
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
        let free = (0..slots).rev().map(|id| (id, 0)).collect();
        Ok(FenceSlab {
            buf,
            free: Arc::new(Mutex::new(free)),
            slots,
        })
    }

    /// A slot holding `initial` (`CreateFence(initial_value)`); `Exhausted`
    /// when every slot is out.
    pub fn take(&self, initial: u64) -> Result<FenceSlot> {
        let (id, generation) = lock(&self.free)
            .pop()
            .ok_or(Error::Exhausted("title-fence slab"))?;
        let off = u64::from(id) * 8;
        let slot = FenceSlot {
            id,
            generation,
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
        retire.after(
            after,
            Box::new(move || lock(&free).push((slot.id, slot.generation.wrapping_add(1)))),
        );
    }

    /// `out.len()` bytes at host address `at` when they lie inside the slab:
    /// a value wait on a fence's address (`GetGPUVirtualAddress` hands out
    /// the slot's host address) reads the slot, not title memory, which
    /// doesn't hold it (core review L6c). `false`: not a slab address.
    pub fn read_at(&self, at: u64, out: &mut [u8]) -> bool {
        let base = self.buf.mapped as u64;
        let end = base + u64::from(self.slots) * 8;
        let Some(last) = at.checked_add(out.len() as u64) else {
            return false;
        };
        if at < base || last > end {
            return false;
        }
        let slot = (at - base) & !7;
        // SAFETY: inside the mapping, 8-aligned (checked above); the slot is
        // only ever written whole and atomically.
        let v = unsafe {
            (*(self.buf.mapped.add(slot as usize) as *const AtomicU64)).load(Ordering::Acquire)
        };
        let bytes = v.to_le_bytes();
        let from = (at - base - slot) as usize;
        let n = out.len().min(8 - from);
        out[..n].copy_from_slice(&bytes[from..from + n]);
        n == out.len()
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
/// into `Prepared::uploads`, committed by `MemRelease::after`). A hook that
/// records anything else sets `Prepared::wrote`: a prelude that nothing was
/// recorded into is not submitted ([`fold`]).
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

/// The present gate's longest wait for a flip's blit, then the present goes
/// anyway.
const PRESENT_GATE_NS: u64 = 100_000_000;

/// `VICTORY_VK_PRESENT_GATE` (off by default; `=1` on, a diagnostic: run
/// 1866 showed no gain, the stall moves to the hand-off): before
/// `vkQueuePresentKHR`, wait for the card to run the flip's blit
/// ([`Shared::queue_present_on`]). victory-gpu sets it every frame (the
/// in-run A/B flips it); unset, the environment's.
static PRESENT_GATE: AtomicU8 = AtomicU8::new(2);

/// Sets the present gate (see [`PRESENT_GATE`]).
pub fn set_present_gate(on: bool) {
    PRESENT_GATE.store(u8::from(on), Ordering::Relaxed);
}

/// `VICTORY_VK_PRESENT_SKIP` (off by default; `=1` on, a diagnostic only:
/// run 1866 skipped 12-21% of flips for no frame-time gain): a flip that finds
/// the previous present still in the driver is skipped
/// (`Backend::present`). Set every frame by victory-gpu, as the gate.
static PRESENT_SKIP: AtomicU8 = AtomicU8::new(2);

/// Sets the present skip (see [`PRESENT_SKIP`]).
pub fn set_present_skip(on: bool) {
    PRESENT_SKIP.store(u8::from(on), Ordering::Relaxed);
}

/// Whether the present skip is on (see [`PRESENT_SKIP`]).
pub fn present_skip() -> bool {
    match PRESENT_SKIP.load(Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("VICTORY_VK_PRESENT_SKIP").is_ok_and(|v| v != "0");
            PRESENT_SKIP.store(u8::from(on), Ordering::Relaxed);
            on
        }
    }
}

fn present_gate() -> bool {
    match PRESENT_GATE.load(Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("VICTORY_VK_PRESENT_GATE").is_ok_and(|v| v != "0");
            PRESENT_GATE.store(u8::from(on), Ordering::Relaxed);
            on
        }
    }
}

/// H26 `VICTORY_VK_PRESENT_WAIT_BEFORE_KHR` (on by default; `=0` / `off`
/// off): the `vk-present` thread waits on the host for each flip's blit
/// (the graphics timeline at the flip's value, no lock held) before it
/// calls `vkQueuePresentKHR`, and `Backend::present` lets the title run
/// [`Swapchain::present_ahead`](crate::device::present::Swapchain::present_ahead)
/// flips ahead of the driver instead of none.
///
/// **Why** (4K city-drive, e9910beea): NVIDIA's `vkQueuePresentKHR` blocked
/// until the flip's `done` semaphore signalled (`pres_gpu waited=342/352`,
/// `pres_khr_ms` 7.0-8.2 s / 10 s, 22 ms a flip), and the title's next flip
/// waited for that call before its acquire (`present_handoff_ms` 2.5-3.8 s
/// / 10 s, 7.5-10.7 ms a frame), so the next frame's lists reached the card
/// late: 7.6-12.4 ms of idle card after each flip's blit. The present gate
/// alone (run 1866) only moved the wait to the hand-off; the run-ahead is
/// what lets the title go on. victory-gpu sets it every frame (the in-run
/// A/B flips it); unset, the environment's.
static PRESENT_WAIT_BEFORE_KHR: AtomicU8 = AtomicU8::new(2);

/// Sets [`PRESENT_WAIT_BEFORE_KHR`] (takes effect at the next flip).
pub fn set_present_wait_before_khr(on: bool) {
    PRESENT_WAIT_BEFORE_KHR.store(u8::from(on), Ordering::Relaxed);
}

/// What the environment says of [`PRESENT_WAIT_BEFORE_KHR`] (off unless
/// `1`, `on` or `true`: 4K A/B on Windows NVIDIA showed waiting on `tl[GFX]`
/// before `vkQueuePresentKHR` serialized behind DWM's ~14 ms present block
/// and added `Shared::swapchain` lock contention, +2.5 ms mean / +8.4 ms p99),
/// read once.
pub fn present_wait_before_khr_env() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("VICTORY_VK_PRESENT_WAIT_BEFORE_KHR")
                .as_deref()
                .map(str::trim),
            Ok("1") | Ok("on") | Ok("true")
        )
    })
}

/// Whether [`PRESENT_WAIT_BEFORE_KHR`] is on now.
pub fn present_wait_before_khr() -> bool {
    match PRESENT_WAIT_BEFORE_KHR.load(Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = present_wait_before_khr_env();
            // A setter that raced this keeps its value.
            let _ = PRESENT_WAIT_BEFORE_KHR.compare_exchange(
                2,
                u8::from(on),
                Ordering::Relaxed,
                Ordering::Relaxed,
            );
            PRESENT_WAIT_BEFORE_KHR.load(Ordering::Relaxed) == 1
        }
    }
}

/// Sub-phase ns totals (10 s): `[on_release_hook, vk_queue_submit2, mem_after,
/// present, bg_wait_semaphores, present_wait_epoch]`.
static SUBMIT_SUB_NS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static PRES_KHR_NS: AtomicU64 = AtomicU64::new(0);
/// M3: `vkQueueSubmit2` in `Shared::release` split into the wait for the
/// queue locks (`gfx_queue` / `transfer_queue`) and the driver call.
static QSUB_LOCK_NS: AtomicU64 = AtomicU64::new(0);
static QSUB_CALL_NS: AtomicU64 = AtomicU64::new(0);
/// H24: the ring DMA's `vkQueueSubmit2` (lock wait and call; on
/// `vk-qsub` with it on, else inside the release hook's time).
static RING_QSUB_NS: AtomicU64 = AtomicU64::new(0);
/// H24, the 10 s line's `hook_split` (ns on `vk-pipe-submit` inside
/// `hook_ms`): `[the glue's ring sync waiting for the write-watch prefetch,
/// the glue's whole ring sync, ring_dma (its push, or its submit inline),
/// the texture walk with work, the texture walk with none]`; the glue sets
/// its parts (`note_ring_sync`, `note_tex_walk`).
static HOOK_SPLIT_NS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const HS_WW_WAIT: usize = 0;
const HS_RING: usize = 1;
const HS_DMA: usize = 2;
const HS_TEX: usize = 3;
const HS_TEX_EMPTY: usize = 4;

/// H24: the glue's ring sync in the release hook took `total_ns`, of which
/// `wait_ns` waited for the write-watch prefetch (the 10 s line's
/// `hook_split`).
pub fn note_ring_sync(wait_ns: u64, total_ns: u64) {
    HOOK_SPLIT_NS[HS_WW_WAIT].fetch_add(wait_ns, Ordering::Relaxed);
    HOOK_SPLIT_NS[HS_RING].fetch_add(total_ns, Ordering::Relaxed);
    HOOK_FRAME_MAX_NS[HF_WW_WAIT].fetch_max(wait_ns, Ordering::Relaxed);
    HOOK_FRAME_MAX_NS[HF_RING].fetch_max(total_ns, Ordering::Relaxed);
}

/// H24: the glue's texture walk in the release hook took `ns`; `empty`: it
/// had nothing to upload (the 10 s line's `hook_split`).
pub fn note_tex_walk(ns: u64, empty: bool) {
    let i = if empty { HS_TEX_EMPTY } else { HS_TEX };
    HOOK_SPLIT_NS[i].fetch_add(ns, Ordering::Relaxed);
    HOOK_FRAME_MAX_NS[HF_TEX].fetch_max(ns, Ordering::Relaxed);
}

/// H35a (`VICTORY_VK_BIND_DRAIN_PART`, on; `=0`/`off`: every bind drains
/// the whole `vk-qsub` FIFO, as before): a sparse bind batch that is no
/// remap drains the FIFO only up to the last job that uses the transfer
/// queue or signals the transfer timeline.
///
/// **Why it is sound.** Such a batch waits on the transfer timeline's
/// previous value alone (`SparsePool::flush_with`: the card's readers are
/// waited for only by a remap), so "no wait before its signal" and "the
/// transfer queue's operations in order" need exactly those jobs submitted.
/// Graphics and compute batches still queued wait on bind values already
/// given to Vulkan (never on this one: it is reserved now), and a fresh
/// bind was never ordered after them on the card (it does not wait for
/// them; `vk_gpu_a_remap_waits_for_its_readers_and_a_fresh_bind_does_not`).
/// A remap, or a `reserve` outside a bind flush, drains everything.
///
/// **Why.** `drains_by=bind:115:78.4ms` a 10 s on a69f0f0ee (4K
/// `city-drive`): the release's memory half waited for every queued title
/// batch, which waits for the graphics queue's lock while
/// `vkQueuePresentKHR` holds it (4-7 s / 10 s of it), with the release
/// standing under `st`.
pub(crate) fn bind_drain_part() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("VICTORY_VK_BIND_DRAIN_PART")
                .as_deref()
                .map(str::trim),
            Ok("0") | Ok("off")
        )
    })
}

/// H35a: the longest single ring write-watch wait, ring sync and texture
/// walk of the release hook since [`take_hook_frame_max`] (the slow-frame
/// line's `ring_ww` / `ring_sync` / `tex_hook`). One relaxed `fetch_max`
/// beside each add above.
static HOOK_FRAME_MAX_NS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
const HF_WW_WAIT: usize = 0;
const HF_RING: usize = 1;
const HF_TEX: usize = 2;

/// [`HOOK_FRAME_MAX_NS`] as `[ring_ww_wait, ring_sync, tex_walk]` ns, taken
/// (they start again).
pub fn take_hook_frame_max() -> [u64; 3] {
    std::array::from_fn(|i| HOOK_FRAME_MAX_NS[i].swap(0, Ordering::Relaxed))
}

/// H24 Cut 1 / H26 Part 2: the glue's ring write-watch prefetch
/// (`VICTORY_VK_RING_WW_ASYNC`), told when a drain may start and what the
/// release's take needs. Set once; cheap, never blocks, takes no lock
/// ranked before the ring hub.
static RING_PREFETCH_HOOK: std::sync::OnceLock<fn(RingPrefetch)> = std::sync::OnceLock::new();

/// What [`RING_PREFETCH_HOOK`] is told.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RingPrefetch {
    /// H26: a flush was just stamped ([`ring_ww_seq`] reached `stamp`) on
    /// the title's thread as it went to the pipe: every ring byte its lists
    /// read is written. A drain that starts now covers them, and runs while
    /// `vk-pipe-submit` still works on the flush before it.
    Early { stamp: u64 },
    /// At the start of each release that runs the memory half, before
    /// `MemRelease::before`: `want` when this release syncs the ring
    /// (`!skip_ring`), and the newest stamp of any list given to the
    /// submitter so far (`need`; every list of this pump has one at most
    /// that). The take of this release may use a drain that started at a
    /// seq of at least `need`.
    Release { want: bool, need: u64 },
}

/// The glue's early ring sync ([`ring_early_on`]): the copies a release's ring
/// DMA would take in the release hook, on queue `queue_idx`, taken now.
pub enum RingEarly {
    /// The sync is done (`None`: no page was written).
    Taken(Option<crate::mem::release::RingCopies>),
    /// Not now (no ring, or its write-watch drain is still under way): the
    /// release hook does it.
    Later,
}

/// Asked at the start of a release that syncs the ring
/// (`vk_arenas::take_ring_early`).
static RING_EARLY_HOOK: std::sync::OnceLock<fn(usize) -> RingEarly> = std::sync::OnceLock::new();

/// Whether [`RING_EARLY_HOOK`] would find this release's drain done now, or
/// need none (`vram_home::ring_prefetch_ready`). Never blocks.
static RING_READY_HOOK: std::sync::OnceLock<fn() -> bool> = std::sync::OnceLock::new();

/// Sets the [`RING_READY_HOOK`] (the first call wins).
pub fn set_ring_ready_hook(f: fn() -> bool) {
    let _ = RING_READY_HOOK.set(f);
}

/// `VICTORY_VK_RING_OVERLAP=1` (default off): a release whose ring drain
/// is still under way begins its memory half, and sends the ring's DMA between
/// two steps of it, as soon as the drain is done. It waited for the drain
/// first, up to 0.6 ms, with nothing done meanwhile. A drain that outlasts the
/// memory half is the release hook's, as one that outlasted the wait was.
///
/// Off since run 2900: the 1.7 ms a frame that it took off the wait came back as
/// 1.3 ms in the memory half's `begin` (the ring is taken in there), and the DMA
/// went out later, so that the batch waited for it in 42 % of the slow frames
/// and not in 15 %.
///
/// Only with the ring's DMA on a queue and timeline of its own: there no value
/// the memory half's binds take or wait for depends on when the DMA goes. The
/// rest is as [`ring_early_on`] says of a DMA ahead of the memory half.
pub fn ring_overlap_on() -> bool {
    #[cfg(test)]
    if FORCE_RING_OVERLAP.load(Ordering::Relaxed) {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_RING_OVERLAP").is_ok_and(|v| v.trim() == "1"))
}

/// Tests of the overlap.
#[cfg(test)]
static FORCE_RING_OVERLAP: AtomicBool = AtomicBool::new(false);

/// Sets the [`RING_EARLY_HOOK`] (the first call wins).
pub fn set_ring_early_hook(f: fn(usize) -> RingEarly) {
    let _ = RING_EARLY_HOOK.set(f);
}

/// `VICTORY_VK_RING_EARLY` (default on; `=0` off): a release sends its ring
/// DMA before its memory half, not after it from the release hook.
///
/// Why (`drive-heavy`): the memory half takes 9 ms in a slow frame, 44 at the
/// 99th percentile, and the ring's copy, on a queue of its own, stood behind
/// it with the card idle.
///
/// Why it is sound: the memory half neither writes the ring's pages nor its
/// copy on the card, and the DMA reads nothing the memory half decides. Every
/// ring byte the release's lists read was written before the newest of them
/// was stamped ([`ring_ww_seq`]), and the drain the sync uses covers that
/// stamp whenever it is taken in the release. The batch still waits for the
/// DMA's value (`State::ring_tx`), each DMA for the one before it. A page the
/// title writes after the sync is a later one's, as before. On the copy
/// lane's own timeline (no ring lane) the DMA takes the next transfer value
/// before the memory half's binds take theirs, the order
/// `VICTORY_VK_BIND_AFTER_DMA` wants.
pub fn ring_early_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_RING_EARLY").map_or(true, |v| v.trim() != "0"))
}

/// Sets the [`RING_PREFETCH_HOOK`] (the first call wins).
pub fn set_ring_prefetch_hook(f: fn(RingPrefetch)) {
    let _ = RING_PREFETCH_HOOK.set(f);
}

/// H26 Part 2: the ring write-watch sequence. A list's stamp is taken
/// once every ring byte it reads is written (its flush going to the pipe,
/// or its `execute`); a write-watch drain that reads this counter (at
/// least the stamp) before its `GetWriteWatch` sees those bytes' pages.
static RING_WW_SEQ: AtomicU64 = AtomicU64::new(0);

/// The current ring write-watch sequence (a drain reads it right before its
/// `GetWriteWatch`; `SeqCst`, so a stamp it sees happened before the call).
pub fn ring_ww_seq() -> u64 {
    RING_WW_SEQ.load(Ordering::SeqCst)
}

/// A new stamp (see [`RING_WW_SEQ`]): take it only once every ring byte
/// the lists it stands for read is written.
pub fn ring_ww_stamp() -> u64 {
    RING_WW_SEQ.fetch_add(1, Ordering::SeqCst) + 1
}

/// `VICTORY_VK_RING_KICK_ECL` (default on; `=0`: as the flush goes to the
/// pipe): a flush is stamped, and its drain begins, at the start of its title
/// side and not at the end ([`ring_ww_mark`],
/// [`crate::pipe::PipeQueue::push_stamped`]).
///
/// Why (run 2903): the drain takes 0.28 ms, and it began at the moment that
/// `vk-pipe-submit` woke up to use it, which then waited for it, 0.5 s in 10 s.
/// Between the two places stands the descriptor sync, 0.2 to 1 ms.
///
/// Why it is sound: a stamp says that every ring byte the lists read is
/// written. The title calls `ExecuteCommandLists` with those bytes written, and
/// each list of the flush has been executed when its title side begins. Nothing
/// there writes ring bytes for them: the sync reads the title's records and
/// writes the card's descriptors. A byte written meanwhile is a later list's,
/// has its kernel bit set again, and is taken by that list's drain.
pub fn ring_kick_ecl_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_RING_KICK_ECL").map_or(true, |v| v.trim() != "0"))
}

/// H26: a stamp for a flush on its way to the pipe, and the early drain
/// ([`RingPrefetch::Early`]). Only once every ring byte its lists read is
/// written ([`ring_ww_stamp`]).
pub fn ring_ww_mark() -> u64 {
    let stamp = ring_ww_stamp();
    if let Some(kick) = RING_PREFETCH_HOOK.get() {
        kick(RingPrefetch::Early { stamp });
    }
    stamp
}
/// vk-submit-gpu-bubble (12-10), per queue (graphics, compute, transfer),
/// the 10 s line: `[vkQueueSubmit2 calls, submit infos, command buffers,
/// items]` of title batches (`Shared::release`), and `run_item`'s calls.
static QSUB_COUNT: [[AtomicU64; 4]; 3] = [const { [const { AtomicU64::new(0) }; 4] }; 3];
static RUN_ITEM_COUNT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// H27A: `run_item`'s calls handed to the `vk-qsub` FIFO ([`item_fifo_on`]).
static ITEM_FIFO_N: AtomicU64 = AtomicU64::new(0);
/// `run_item`'s `vkQueueSubmit2` (its error's name; the FIFO's calls of it
/// are not counted as the ring's DMA).
const ITEM_WHAT: &str = "vkQueueSubmit2 (item)";

/// H27A (`VICTORY_VK_ITEM_FIFO`, on unless `0` / `off`; read once): with the
/// `vk-qsub` thread on (H24), `run_item`'s submission goes into its FIFO
/// instead of draining it under the submitter's lock and submitting
/// directly. Run 2420 (4K): 96-136 such drains / 10 s, 66-111 ms of the
/// calling thread blocked while holding `st` (`drains_by=item`). Sound for
/// the same reasons as the release's batches (`submit_qsub`): one FIFO in
/// lock order, every wait on a value ahead of it, and the scratch pool
/// retired only once the item's value has passed. Callers that wait on the
/// item do so on the host (`wait_queue` / `wait_epoch`), which may wait for
/// a value not yet submitted.
pub(crate) fn item_fifo_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !matches!(
            std::env::var("VICTORY_VK_ITEM_FIFO").as_deref(),
            Ok("0") | Ok("off")
        );
        tracing::info!(
            on,
            "vk VICTORY_VK_ITEM_FIFO (run_item submissions go through the vk-qsub FIFO, no drain)"
        );
        on
    })
}
/// H18b-B, per queue: `vkQueueSubmit2` calls of title batches that carried
/// only title fence `Signal`s (the 10 s line's `qsub_sig_only=`).
static QSUB_SIG_ONLY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// H18b-B: `[pumps that took several title Signals (or lists and Signals)
/// at once, the Signals they took]` (`single_pump=`).
static SINGLE_PUMP_DIAG: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn note_single_pump(signals: usize) {
    SINGLE_PUMP_DIAG[0].fetch_add(1, Ordering::Relaxed);
    SINGLE_PUMP_DIAG[1].fetch_add(signals as u64, Ordering::Relaxed);
}

/// H18b-B (`VICTORY_VK_FLUSH_SINGLE_PUMP`, default on; `=0`/`off` off): a
/// coalesced flush (`victory-gpu` `vkq::coalesce::run`) gives its lists and
/// its parked title `Signal`s to the submitter in one call
/// ([`Submitter::execute_batches_then_signal`], or
/// [`Submitter::signal_title_fences`] for signals alone): one pump, not one
/// per signal. Run 2408: ~24 `vkQueueSubmit2` a frame for 6.3 flushes,
/// ~13.7 of them a parked signal's own (`sig_parked=4,632`/10 s), ~290 us
/// each.
pub fn flush_single_pump() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_FLUSH_SINGLE_PUMP")
            .map_or(true, |v| !matches!(v.trim(), "0" | "off"))
    })
}
/// `[host waits for a pending command buffer, ns waited, batches split for
/// a command buffer carried twice, executions held in the FIFO for their
/// last one on the queue]` (no `SIMULTANEOUS_USE`, the 10 s line).
static SIM_DIAG: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// `sim_wait` by the queue waited on.
static SIM_WAIT_Q: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Wave 17B: `[waiter][waited]` cross-queue prelude waits handed to Vulkan
/// (`prep_wait`, and a merged pump's follower on its lead).
static PREP_WAIT_DIAG: [[AtomicU64; 3]; 3] = [const { [const { AtomicU64::new(0) }; 3] }; 3];
/// vk-submit-pace (12-10), the 10 s line: `[paced waits, ns waited, waits
/// that ran out]` (`Shared::pace`).
static PACE_DIAG: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Per queue: `[peak, sum, samples]` of the items handed to Vulkan and not
/// yet completed, sampled after each title batch's `vkQueueSubmit2`.
static AHEAD_DIAG: [[AtomicU64; 3]; 3] = [const { [const { AtomicU64::new(0) }; 3] }; 3];
/// `[peak, sum, samples]` of the graphics items in flight when
/// `vkQueuePresentKHR` is called.
static PRES_AHEAD: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn note_ahead(d: &[AtomicU64; 3], ahead: u64) {
    d[0].fetch_max(ahead, Ordering::Relaxed);
    d[1].fetch_add(ahead, Ordering::Relaxed);
    d[2].fetch_add(1, Ordering::Relaxed);
}

/// `[peak, mean]` of a `[peak, sum, samples]` triple, zeroed.
fn take_ahead(d: &[AtomicU64; 3]) -> (u64, f64) {
    let peak = d[0].swap(0, Ordering::Relaxed);
    let sum = d[1].swap(0, Ordering::Relaxed);
    let n = d[2].swap(0, Ordering::Relaxed);
    (peak, if n == 0 { 0.0 } else { sum as f64 / n as f64 })
}

/// vk-submit-pace (12-10), `VICTORY_VK_SUBMIT_MAX_AHEAD` (items; `0` off):
/// before `Submitter::execute` takes the lock, the calling thread (the
/// title's, or `vk-pipe-submit`) sleeps in `vkWaitSemaphores` while more
/// than this many items (submit infos: list segments, fence stores, flips;
/// one timeline value each) of its queue are handed to Vulkan and not yet
/// completed, until `VICTORY_VK_SUBMIT_PACE_LOW` % of the cap are left (85).
///
/// **Why** (runs 1906/1908 against 1916, house-pan): with nothing holding
/// it back the submitter keeps WDDM's queues full, and `vkQueueSubmit2`
/// (1.1-1.4 s / 10 s) and `vkQueuePresentKHR` (1.8-2.2 s / 10 s) spin in
/// the kernel's scheduler lock (WPR 1866). A host wait that held the
/// submitter back by accident (1906) cut them to 0.76 s and 0.2 s and
/// house-fast by 8-10 ms. Every value waited on was handed to Vulkan
/// already, so the wait ends without the title or the submitter; it is
/// bounded anyway (`VICTORY_VK_SUBMIT_PACE_MS`).
fn submit_max_ahead() -> u64 {
    static K: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *K.get_or_init(|| {
        std::env::var("VICTORY_VK_SUBMIT_MAX_AHEAD")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(SUBMIT_MAX_AHEAD)
    })
}

/// Default of [`submit_max_ahead`]: ~1.5 city-drive frames (~210 graphics
/// items each). H26 (4K city-drive, e9910beea): 350 against 160 cut p50
/// 28.4 -> 27.6 ms, `submit_ms` 17.9 -> 13.5 ms a frame and `pace.wait_ms`
/// 804 -> 0 ms / 10 s: at 160 `vk-pipe-submit` slept mid-frame while the
/// card still had work, and the next frame reached it late.
const SUBMIT_MAX_AHEAD: u64 = 320;

/// How far one paced wait drains the queue, in % of the cap
/// (`VICTORY_VK_SUBMIT_PACE_LOW`, 1..=99, default 85): it sleeps until at
/// most `cap * low / 100` items are in flight. A deep drain (50%, run 1926)
/// let the card run dry in house-still (each `vkQueueSubmit2` there costs
/// ~0.7 ms); 85% keeps it near the cap.
fn pace_low_pct() -> u64 {
    static P: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *P.get_or_init(|| {
        std::env::var("VICTORY_VK_SUBMIT_PACE_LOW")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(85)
            .clamp(1, 99)
    })
}

/// The longest one paced wait may take, ns (`VICTORY_VK_SUBMIT_PACE_MS`, 50).
fn pace_limit_ns() -> u64 {
    static NS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *NS.get_or_init(|| {
        std::env::var("VICTORY_VK_SUBMIT_PACE_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(50)
            .clamp(1, 1000)
            * 1_000_000
    })
}

/// `VICTORY_VK_MERGE_INFOS` (on by default, `=0` off): runs of items share
/// one submit info (`Shared::release`). Runs 1902/1904 (12-10, no barrier)
/// cut the infos ~4x but the picture went wrong (magenta tints, 1902; other
/// lighting, 1904): the per-info signal's drain is what orders lists the
/// title leaves without a barrier across an ExecuteCommandLists boundary.
/// With the reused barrier between merged items (`merge_barrier`, run 1977,
/// same exe as 1987): infos 47.2k -> 15.5k / 10 s, `qsub_call_ms` 1676 ->
/// 1111 (with the borderless window 669, run 1983), house-fast 70.6/68.0
/// against 72.8/71.6, house-still 37.1 against 37.0, picture as 1987, no
/// device loss. Only the waits that name an item's own value keep its
/// signal (`closes_prev`), so no cross-queue wait waits for a whole run.
fn merge_infos() -> bool {
    #[cfg(test)]
    if tests::FORCE_MERGE.load(Ordering::Relaxed) {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_MERGE_INFOS").map_or(true, |v| v != "0"))
}

/// Where a merged run (`merge_infos`) puts a full barrier between its items
/// (`VICTORY_VK_MERGE_BARRIER`): the per-info signal it replaces drained the
/// queue and flushed caches between them, and the title leaves some lists
/// unordered across an ExecuteCommandLists boundary that relied on it (runs
/// 1902/1904: magenta, other lighting). The barrier is one pre-recorded
/// `SIMULTANEOUS_USE` command buffer (`Shared::merge_bar`), so it costs no
/// recording and no driver submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MergeBar {
    /// `0`: none (the 1902/1904 picture).
    Off,
    /// `list`: only where a new list (or a non-list item) starts; segments
    /// of one list stay unordered as the title recorded them.
    List,
    /// `ecl` (default): only across `ExecuteCommandLists` boundaries (or for
    /// unbatched/non-list items); lists submitted in the same
    /// `ExecuteCommandLists` call carry their own title barriers and need no
    /// full-GPU drain between them.
    Ecl,
    /// `1`/`all`: before every merged item, as the signals were.
    All,
}

fn merge_barrier() -> MergeBar {
    static M: std::sync::OnceLock<MergeBar> = std::sync::OnceLock::new();
    *M.get_or_init(
        || match std::env::var("VICTORY_VK_MERGE_BARRIER").as_deref() {
            Ok("0") | Ok("off") => MergeBar::Off,
            Ok("list") => MergeBar::List,
            Ok("1") | Ok("all") => MergeBar::All,
            _ => MergeBar::Ecl,
        },
    )
}

/// Barriers put between merged items (`merge_barrier`), and the items
/// merged into an earlier info (signals saved).
static MERGE_DIAG: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// T1.4: ns `Backend::present` waited, before its acquire, for the previous
/// present to return on the `vk-present` thread (the title-side hand-off;
/// 0 with the thread off; `Submitter::wait_presents_issued`).
static PRESENT_HANDOFF_NS: AtomicU64 = AtomicU64::new(0);
/// Wave 24: `[calls, before_pending, waited_gpu, total_gap]` around `vkQueuePresentKHR`.
static PRES_GPU_DIAG: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// H26: ns the `vk-present` thread waited on the host for flips' blits
/// before `vkQueuePresentKHR` (the wait before the driver, or the present
/// gate), the 10 s line's `pres_wait_tl_ms`.
static PRES_WAIT_TL_NS: AtomicU64 = AtomicU64::new(0);
/// H26: ns waited for the `swapchain` lock, by the flip's acquire and by
/// the `vk-present` thread (`pres_sc_lock_ms`).
static PRES_SC_LOCK_NS: AtomicU64 = AtomicU64::new(0);
/// H26: `[peak, sum, samples]` of the flips still un-issued when the
/// title's hand-off returned (`pres_handoff_left`), and the last run-ahead
/// it was allowed.
static PRES_HANDOFF_LEFT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static PRES_HANDOFF_AHEAD: AtomicU64 = AtomicU64::new(0);

/// H26: ns waited for the `swapchain` lock (the 10 s line's
/// `pres_sc_lock_ms`).
pub(crate) fn add_swapchain_lock_ns(ns: u64) {
    PRES_SC_LOCK_NS.fetch_add(ns, Ordering::Relaxed);
}

/// Records main-thread `wait_epoch` time inside `Backend::present`.
pub(crate) fn add_present_wait_ns(ns: u64) {
    SUBMIT_SUB_NS[5].fetch_add(ns, Ordering::Relaxed);
    PRESENT_WAIT_TOTAL_NS.fetch_add(ns, Ordering::Relaxed);
}

/// Every `wait_epoch` ns the presenting thread spent in `Backend::present`
/// since the start (never reset, unlike `SUBMIT_SUB_NS`): the stats overlay's
/// and the frame line's wait for the card, read as a difference around
/// the present call.
static PRESENT_WAIT_TOTAL_NS: AtomicU64 = AtomicU64::new(0);

/// The card's clock (the stats overlay's `GPU % BUSY`, qtop's "GPU q"): ns
/// the card had nothing of ours in flight, that is every queue's completed
/// timeline value had reached the value handed to Vulkan. The watcher thread
/// notes it each turn (it wakes on every submission and on every completion):
/// `IDLE_SINCE_NS` is when the current idle stretch began (0: the card is
/// busy), `IDLE_TOTAL_NS` the stretches that ended. Plain atomics.
static IDLE_TOTAL_NS: AtomicU64 = AtomicU64::new(0);
static IDLE_SINCE_NS: AtomicU64 = AtomicU64::new(0);

/// When the card will have run what it had at the watcher's last look
/// ([`clock_ns`]; 0: not known).
static BUSY_UNTIL_NS: AtomicU64 = AtomicU64::new(0);
/// Approximate maximum in-flight submissions across the 3 queues, updated by
/// the submit path and watcher thread (Wave I adaptive `vk-qsub` batching).
static LAST_IN_FLIGHT: AtomicU64 = AtomicU64::new(0);

/// Approximate maximum in-flight submissions across queues.
#[inline]
pub(crate) fn max_in_flight() -> u64 {
    LAST_IN_FLIGHT.load(Ordering::Relaxed)
}

/// The watcher's look, for [`card_far_ahead`].
fn note_backlog(handed: &[u64; 3], done: &[u64; 3]) {
    let ahead = (0..3)
        .map(|i| handed[i].saturating_sub(done[i]))
        .max()
        .unwrap_or(0);
    LAST_IN_FLIGHT.store(ahead, Ordering::Relaxed);
    let until = match crate::submit_hold::backlog_ns(handed, done) {
        Some(ns) if ns > 0 => clock_ns() + ns,
        _ => 0,
    };
    BUSY_UNTIL_NS.store(until, Ordering::Relaxed);
}

/// Whether the card had so much to do at the watcher's last look that a
/// flush now is likely held for the next one (`submit_hold`), and in any case
/// not waited for by the card.
pub fn card_far_ahead() -> bool {
    crate::submit_hold::on()
        && BUSY_UNTIL_NS
            .load(Ordering::Relaxed)
            .saturating_sub(clock_ns())
            >= crate::submit_hold::hold_ns()
}

/// Nanoseconds since the first call, plus one (never 0).
pub(crate) fn clock_ns() -> u64 {
    static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    EPOCH
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_nanos() as u64
        + 1
}

/// The watcher's look: `handed` and `done` are per queue, as Vulkan was
/// handed work and as it completed. Only the watcher thread writes.
fn note_card_idle(handed: &[u64; 3], done: &[u64; 3]) {
    let idle = (0..3).all(|i| handed[i] <= done[i]);
    let since = IDLE_SINCE_NS.load(Ordering::Relaxed);
    if idle && since == 0 {
        IDLE_SINCE_NS.store(clock_ns(), Ordering::Release);
    } else if !idle && since != 0 {
        IDLE_TOTAL_NS.fetch_add(clock_ns().saturating_sub(since), Ordering::Relaxed);
        IDLE_SINCE_NS.store(0, Ordering::Release);
    }
}

/// W39-3: called by the watcher with a queue's index when that queue has
/// just completed everything handed to Vulkan (it was busy at the
/// watcher's last look). Set once ([`set_queue_dry_hook`]); it must be
/// cheap and never block (it runs on the watcher thread).
static QUEUE_DRY_HOOK: std::sync::OnceLock<fn(usize)> = std::sync::OnceLock::new();

/// Sets the [`QUEUE_DRY_HOOK`] (the first call wins).
pub fn set_queue_dry_hook(f: fn(usize)) {
    let _ = QUEUE_DRY_HOOK.set(f);
}

/// Called by the watcher when any queue's completed value has moved since
/// its last look: the card's stores of title fence values
/// ([`Submitter::signal_title_fence`]) behind those values are visible to
/// the host now. victory-gpu's `fence_wait` (`VICTORY_OPT_FENCE_WAIT`)
/// wakes the title threads that sleep on a fence word with it, as no CPU
/// store does for a value the card wrote. Set once
/// ([`set_completed_hook`]); it must be cheap and never block (it runs on
/// the watcher thread).
static COMPLETED_HOOK: std::sync::OnceLock<fn()> = std::sync::OnceLock::new();

/// Sets the [`COMPLETED_HOOK`] (the first call wins).
pub fn set_completed_hook(f: fn()) {
    let _ = COMPLETED_HOOK.set(f);
}

/// The queues that went dry since the watcher's last look (`was_dry`, then
/// updated): `handed` and `done` as in [`note_card_idle`].
fn dry_edges(was_dry: &mut [bool; 3], handed: &[u64; 3], done: &[u64; 3]) -> [bool; 3] {
    let mut edge = [false; 3];
    for i in 0..3 {
        let dry = handed[i] <= done[i];
        edge[i] = dry && !was_dry[i];
        was_dry[i] = dry;
    }
    edge
}

/// Nanoseconds the card has had nothing of ours in flight since the start,
/// the stretch in progress included (lock-free reads; a stretch that ends
/// between them is read again).
pub fn card_idle_ns() -> u64 {
    loop {
        let since = IDLE_SINCE_NS.load(Ordering::Acquire);
        let total = IDLE_TOTAL_NS.load(Ordering::Relaxed);
        if IDLE_SINCE_NS.load(Ordering::Acquire) != since {
            continue;
        }
        return total
            + if since != 0 {
                clock_ns().saturating_sub(since)
            } else {
                0
            };
    }
}

/// [`PRESENT_WAIT_TOTAL_NS`], a plain atomic load.
pub fn present_wait_total_ns() -> u64 {
    PRESENT_WAIT_TOTAL_NS.load(Ordering::Relaxed)
}

fn maybe_log_submit_sub() {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if let Ok(mut g) = LAST.try_lock() {
        let now = std::time::Instant::now();
        if g.is_none_or(|t| now.duration_since(t).as_secs() >= 10) || crate::stats_due(&SEEN) {
            *g = Some(now);
            let h = SUBMIT_SUB_NS[0].swap(0, Ordering::Relaxed) as f64 / 1e6;
            let q = SUBMIT_SUB_NS[1].swap(0, Ordering::Relaxed) as f64 / 1e6;
            let a = SUBMIT_SUB_NS[2].swap(0, Ordering::Relaxed) as f64 / 1e6;
            let p = SUBMIT_SUB_NS[3].swap(0, Ordering::Relaxed) as f64 / 1e6;
            let w = SUBMIT_SUB_NS[4].swap(0, Ordering::Relaxed) as f64 / 1e6;
            let pw = SUBMIT_SUB_NS[5].swap(0, Ordering::Relaxed) as f64 / 1e6;
            let pk = PRES_KHR_NS.swap(0, Ordering::Relaxed) as f64 / 1e6;
            let ql = QSUB_LOCK_NS.swap(0, Ordering::Relaxed) as f64 / 1e6;
            let qc = QSUB_CALL_NS.swap(0, Ordering::Relaxed) as f64 / 1e6;
            let rq = RING_QSUB_NS.swap(0, Ordering::Relaxed) as f64 / 1e6;
            let hs: [f64; 5] =
                std::array::from_fn(|i| HOOK_SPLIT_NS[i].swap(0, Ordering::Relaxed) as f64 / 1e6);
            // What of `hook_ms` none of the parts above is (the prelude's
            // other hook work, the zero fills, counters).
            let h_other = (h - hs[HS_RING] - hs[HS_DMA] - hs[HS_TEX] - hs[HS_TEX_EMPTY]).max(0.0);
            let ph = PRESENT_HANDOFF_NS.swap(0, Ordering::Relaxed) as f64 / 1e6;
            let pc = PRES_GPU_DIAG[0].swap(0, Ordering::Relaxed);
            let pb = PRES_GPU_DIAG[1].swap(0, Ordering::Relaxed);
            let pg = PRES_GPU_DIAG[2].swap(0, Ordering::Relaxed);
            let pgap = PRES_GPU_DIAG[3].swap(0, Ordering::Relaxed);
            let pwt = PRES_WAIT_TL_NS.swap(0, Ordering::Relaxed) as f64 / 1e6;
            let psl = PRES_SC_LOCK_NS.swap(0, Ordering::Relaxed) as f64 / 1e6;
            let rtx_off = RT_XLIST_OFFLOADED.swap(0, Ordering::Relaxed);
            let rtx_ovl = RT_XLIST_OVERLAPPED_LISTS.swap(0, Ordering::Relaxed);
            let rtx_join = RT_XLIST_JOINS.swap(0, Ordering::Relaxed);
            let pleft = take_ahead(&PRES_HANDOFF_LEFT);
            let qn: [[u64; 4]; 3] = std::array::from_fn(|q| {
                std::array::from_fn(|k| QSUB_COUNT[q][k].swap(0, Ordering::Relaxed))
            });
            let rn: [u64; 3] =
                std::array::from_fn(|q| RUN_ITEM_COUNT[q].swap(0, Ordering::Relaxed));
            let sd: [u64; 4] = std::array::from_fn(|k| SIM_DIAG[k].swap(0, Ordering::Relaxed));
            let cd3: [u64; 3] = std::array::from_fn(|k| {
                crate::mem::staging::CARD_DIAG[k].swap(0, Ordering::Relaxed)
            });
            let pace: [u64; 3] = std::array::from_fn(|k| PACE_DIAG[k].swap(0, Ordering::Relaxed));
            let ah: [(u64, f64); 3] = std::array::from_fn(|q| take_ahead(&AHEAD_DIAG[q]));
            let pa = take_ahead(&PRES_AHEAD);
            let ch = crate::list::CLAMP_DIAG[0].swap(0, Ordering::Relaxed);
            let ci = crate::list::CLAMP_DIAG[1].swap(0, Ordering::Relaxed);
            let cd = crate::list::CLAMP_DIAG[2].swap(0, Ordering::Relaxed);
            let cpart = crate::list::CLAMP_DIAG[crate::list::CD_PART].swap(0, Ordering::Relaxed);
            let csplit = crate::list::CLAMP_DIAG[crate::list::CD_SPLITS].swap(0, Ordering::Relaxed);
            let cbatch =
                crate::list::CLAMP_DIAG[crate::list::CD_PART_BATCHES].swap(0, Ordering::Relaxed);
            let pm: [u64; 3] = std::array::from_fn(|i| pump_mem::COUNTS[i].load(Ordering::Relaxed));
            tracing::info!(
                pump_mem = %format_args!(
                    "on={} fuse={} merged={} halves_saved={} fused={}",
                    pump_mem::pump_mem_on(),
                    pump_mem::pump_fuse_on(),
                    pm[0],
                    pm[1],
                    pm[2]
                ),
                hook_ms = %format_args!("{h:.0}"),
                // H24: `hook_ms` by part (ms / 10 s on `vk-pipe-submit`):
                // the ring sync's wait for the write-watch prefetch and the
                // whole ring sync (Cut 1), the ring DMA's push or inline
                // submit, the texture walk with and without work, the rest.
                hook_split = %format_args!(
                    "ring_ww_wait_ms={:.0} ring_sync_ms={:.0} ring_cmd_ms={:.0} tex_ms={:.0} tex_empty_ms={:.0} other_ms={:.0}",
                    hs[HS_WW_WAIT],
                    hs[HS_RING],
                    hs[HS_DMA],
                    hs[HS_TEX],
                    hs[HS_TEX_EMPTY],
                    h_other
                ),
                // H24: the `vk-qsub` thread (`submit_qsub`): its jobs, the
                // submits and flips it made, drains under `st`, its driver
                // time (all calls) and lock waits, the deepest FIFO; and the
                // ring DMA's own `vkQueueSubmit2` (wherever it ran).
                qsub_async = %crate::submit_qsub::take_report(qsub_async()),
                ring_qsub_ms = %format_args!("{rq:.0}"),
                qsub_ms = %format_args!("{q:.0}"),
                qsub_lock_ms = %format_args!("{ql:.0}"),
                qsub_call_ms = %format_args!("{qc:.0}"),
                after_ms = %format_args!("{a:.0}"),
                present_ms = %format_args!("{p:.0}"),
                pres_khr_ms = %format_args!("{pk:.0}"),
                present_handoff_ms = %format_args!("{ph:.0}"),
                pres_gpu = %format_args!("waited={pg}/{pc} pending={pb} gap={pgap}"),
                // H26: the wait before the driver (`present_wait_before_khr`):
                // the `vk-present` thread's host wait for the blits, the
                // swapchain lock's waits, and the flips still un-issued
                // when the title's hand-off returned (peak/mean; run-ahead
                // allowed).
                pres_wbk = %format_args!(
                    "on={} ahead={} pres_wait_tl_ms={pwt:.0} pres_sc_lock_ms={psl:.1} handoff_left={}/{:.2}",
                    present_wait_before_khr(),
                    PRES_HANDOFF_AHEAD.load(Ordering::Relaxed),
                    pleft.0,
                    pleft.1
                ),
                clamps = %format_args!(
                    "hoisted={ch} inline={ci} direct={cd} part={cpart} part_splits={csplit} part_batches={cbatch} part_on={}",
                    crate::list::part_clamps_on()
                ),
                rt_xlist_offloaded = rtx_off,
                rt_xlist_overlapped_lists = rtx_ovl,
                rt_xlist_joins = rtx_join,
                present_wait_ms = %format_args!("{pw:.0}"),
                bg_wait_ms = %format_args!("{w:.0}"),
                // Per queue g/c/t: vkQueueSubmit2 calls, infos, command
                // buffers and items of title batches; run_item calls.
                qsub_n = %format_args!("{}/{}/{}", qn[0][0], qn[1][0], qn[2][0]),
                qsub_infos = %format_args!("{}/{}/{}", qn[0][1], qn[1][1], qn[2][1]),
                qsub_cbs = %format_args!("{}/{}/{}", qn[0][2], qn[1][2], qn[2][2]),
                qsub_items = %format_args!("{}/{}/{}", qn[0][3], qn[1][3], qn[2][3]),
                // H18b-B: calls carrying only title fence `Signal`s (g/c/t),
                // and the flushes' single pumps (`flush_single_pump`).
                qsub_sig_only = %format_args!(
                    "{}/{}/{}",
                    QSUB_SIG_ONLY[0].swap(0, Ordering::Relaxed),
                    QSUB_SIG_ONLY[1].swap(0, Ordering::Relaxed),
                    QSUB_SIG_ONLY[2].swap(0, Ordering::Relaxed)
                ),
                single_pump = %format_args!(
                    "on={} pumps={} sigs={}",
                    flush_single_pump(),
                    SINGLE_PUMP_DIAG[0].swap(0, Ordering::Relaxed),
                    SINGLE_PUMP_DIAG[1].swap(0, Ordering::Relaxed)
                ),
                run_item_n = %format_args!("{}/{}/{}", rn[0], rn[1], rn[2]),
                item_fifo = %format_args!(
                    "on={} n={}",
                    item_fifo_on(),
                    ITEM_FIFO_N.swap(0, Ordering::Relaxed)
                ),
                merge_infos = merge_infos(),
                merge_bar = %format_args!(
                    "{:?} n={} merged={}",
                    merge_barrier(),
                    MERGE_DIAG[0].swap(0, Ordering::Relaxed),
                    MERGE_DIAG[1].swap(0, Ordering::Relaxed)
                ),
                simultaneous_use = crate::list::simultaneous_use(),
                // Wave 17B: cross-queue prelude waits (graphics on compute,
                // compute on graphics; `prep_wait`), prelude items and depth
                // uploads left for a graphics prelude, graphics-only
                // commands on compute lists, lists skipped for their family,
                // and the barrier guard (`cq`).
                async_q = %format_args!(
                    "mode={} prep_wait_g<c={} c<g={} prelude_deferred={} depth_not_done={} gfx_refused={} family_skips={} {}",
                    crate::device::queues::Mode::from_env().name(),
                    PREP_WAIT_DIAG[0][1].swap(0, Ordering::Relaxed),
                    PREP_WAIT_DIAG[1][0].swap(0, Ordering::Relaxed),
                    crate::sync::PRELUDE_DEFERRED.load(Ordering::Relaxed),
                    crate::tex::NOT_DONE_COMPUTE_DEPTH.load(Ordering::Relaxed),
                    crate::list::ASYNC_COUNTERS[0].load(Ordering::Relaxed),
                    crate::list::ASYNC_COUNTERS[1].load(Ordering::Relaxed),
                    crate::device::cq::report()
                ),
                // H17a: preludes given their own signal, and cross-queue
                // waits that named one (`prelude_signal`).
                prelude_sig = %format_args!(
                    "on={} n={} waits={}",
                    prelude_signal(),
                    PRELUDE_SIG_DIAG[0].swap(0, Ordering::Relaxed),
                    PRELUDE_SIG_DIAG[1].swap(0, Ordering::Relaxed)
                ),
                sim_wait_n = sd[0],
                sim_wait_ms = %format_args!("{:.1}", sd[1] as f64 / 1e6),
                sim_split_n = sd[2],
                sim_hold_n = sd[3],
                sim_wait_q = %format_args!(
                    "{}/{}/{}",
                    SIM_WAIT_Q[0].swap(0, Ordering::Relaxed),
                    SIM_WAIT_Q[1].swap(0, Ordering::Relaxed),
                    SIM_WAIT_Q[2].swap(0, Ordering::Relaxed)
                ),
                // GPU detile rows on the card: pieces, MB, refusals (the
                // ring full, and pieces bigger than a card slab).
                detile_vram = %format_args!(
                    "on={} n={} mb={:.0} refused={} big={} cap_mb={} slab_mb={}",
                    crate::mem::staging::detile_vram(),
                    cd3[0],
                    cd3[1] as f64 / 1048576.0,
                    cd3[2],
                    crate::mem::staging::CARD_BIG.swap(0, Ordering::Relaxed),
                    crate::mem::staging::card_cap() >> 20,
                    crate::mem::staging::card_slab() >> 20
                ),
                // Class B subresources (or rectangles) detiled on the card
                // and their linear MB (`VICTORY_VK_CLASS_B_GPU_DETILE`).
                gpu_detile = %{
                    let (n, b) = crate::tex::take_gpu_detile_counts();
                    format!(
                        "on={} n={} mb={:.0} ways={}",
                        crate::tex::class_b_gpu_detile_on(),
                        n,
                        b as f64 / 1048576.0,
                        crate::tex::take_gpu_detile_ways()
                    )
                },
                // How class C jobs went (`VICTORY_VK_CLASS_C_GPU_DETILE`):
                // `card` detiled from the BAR arena, `linear` copied from
                // it, the rest read by the CPU across the bus, by reason.
                // Their bytes: `class_c` on `vk h31 tex_hook`.
                class_c_detile = %format_args!(
                    "on={} ways={}",
                    crate::tex::class_c_gpu_detile_on(),
                    crate::tex::take_class_c_detile_ways()
                ),
                // vk-submit-pace: the cap (items, 0 off), the waits, and per
                // queue g/c/t the items in flight after a title batch's
                // submit (peak/mean), and graphics' at each present.
                pace = %format_args!(
                    "max_ahead={} low={} wait_n={} wait_ms={:.1} timeouts={}",
                    submit_max_ahead(),
                    pace_low_pct(),
                    pace[0],
                    pace[1] as f64 / 1e6,
                    pace[2]
                ),
                in_flight_peak = %format_args!("{}/{}/{}", ah[0].0, ah[1].0, ah[2].0),
                in_flight_mean = %format_args!("{:.0}/{:.0}/{:.0}", ah[0].1, ah[1].1, ah[2].1),
                pres_ahead = %format_args!("peak={} mean={:.0}", pa.0, pa.1),
                pump_hold = %crate::submit_hold::report(),
                busy_stamps = %crate::submit_busy::report(),
                signal_fold = %fold::report(),
                "vk submit split outside release_before (10 s totals)"
            );
        }
    }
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
    /// Held items reported stuck (at a queue's head with their wait unmet
    /// for 2 s; `dump_stuck`): rung 0.5's "no held item older than 2 s".
    pub stuck: u64,
}

enum Wake {
    Event(usize),
    Fn(Box<dyn FnOnce() + Send>),
}

struct Waiter {
    slot: FenceSlot,
    value: u64,
    wake: Wake,
    /// When it was registered (`Shared::now_ms`).
    at_ms: u64,
    /// The thread that waits, for the card timeline.
    asked: Option<crate::list::card_gap::title::Asked>,
}

/// T2.3 v2 (run 1670): a completion waiter that has waited long with the
/// card idle ([`Submitter::stuck_waiter`]): its fence's signal never reached
/// the submitter.
#[derive(Clone, Debug)]
pub struct StuckWaiter {
    pub slot: u32,
    pub generation: u32,
    /// The value waited for, and the slot's value now.
    pub value: u64,
    pub now: u64,
    pub waited_ms: u64,
    /// Waiters registered now.
    pub waiters: usize,
    pub handed: [u64; 3],
}

/// Cross-list async-compute RT overlap telemetry (`VICTORY_VK_RT_ASYNC_CROSS_LIST`).
static RT_XLIST_OFFLOADED: AtomicU64 = AtomicU64::new(0);
static RT_XLIST_OVERLAPPED_LISTS: AtomicU64 = AtomicU64::new(0);
static RT_XLIST_JOINS: AtomicU64 = AtomicU64::new(0);

/// Pure state machine for cross-list async-compute RT overlap on graphics `(0,0)`
/// vs async compute `(2,0)`. Tracks the latest unjoined `rt_tl` `v_done` value.
#[derive(Debug, Default)]
struct CrossListRtState {
    pending: Option<u64>,
    offloaded: u64,
    overlapped_lists: u64,
    joins: u64,
}

impl CrossListRtState {
    fn on_offload(&mut self, v_done: u64) {
        debug_assert!(self.pending.is_none_or(|p| v_done > p));
        self.pending = Some(v_done);
        self.offloaded += 1;
    }

    fn take_join_if_needed(&mut self, needs_join: bool) -> Option<u64> {
        if needs_join {
            let v = self.pending.take()?;
            self.joins += 1;
            Some(v)
        } else {
            None
        }
    }

    fn note_overlapped_list(&mut self) {
        if self.pending.is_some() {
            self.overlapped_lists += 1;
        }
    }
}

/// A list the core knows (one execution), with what the driver needs of it.
struct ListRec {
    rec: Executable,
    frame: u32,
    /// Non-zero id of the title `ExecuteCommandLists` call that submitted
    /// this execution (`0`: unbatched or runtime-inserted prelude).
    ecl_id: u64,
    /// Max `rt_tl` `v_done` value of any cross-list async RT build launched by
    /// this list execution (`0` if none). Its `CmdArena`/`Executable` stays
    /// held until graphics `(0,0)` has joined `>= rt_xlist_done`.
    rt_xlist_done: u64,
}

/// A finished list that can be executed any number of times: D3D12 runs a
/// closed list again until it is reset, also while an earlier execution is
/// in flight (rung 0, run 1113: the title re-executes a list every frame).
/// Each execution holds a clone until its last segment's value passes; the
/// title's list holds one until Reset or Release. The last drop (by then
/// the card is done with every execution) gives the command memory back,
/// commits the list's upload tickets at its last execution's epoch (or
/// cancels them if it never ran) and drops `keep` (the frontend's holds,
/// e.g. textures the list draws into).
#[derive(Clone)]
pub struct Executable(Arc<ExecInner>);

struct ExecInner {
    /// `None` only inside `drop`.
    rec: Option<Recorded>,
    keep: Option<Box<dyn std::any::Any + Send + Sync>>,
    arenas: Arc<CmdArenaPool>,
    staging: Option<Arc<crate::mem::staging::StagingRing>>,
    /// The latest epoch an execution of it signalled (`None`: never ran).
    last: Mutex<Option<GpuEpoch>>,
    /// Per segment (command buffer), per queue: the last timeline value
    /// whose submission carried it (0: none). Without `SIMULTANEOUS_USE`
    /// ([`crate::list::simultaneous_use`]) a command buffer must not be
    /// handed again before that value completes (`Shared::release`). Per
    /// segment, not per list: run 1910 waited ~2x a frame for an earlier
    /// segment of the *same* execution (another command buffer).
    pend: Pend,
    /// Per queue: the value reserved for its last segment by its latest
    /// execution there (`Submitter::execute`): a later execution on the same
    /// queue is held until it completes ([`Cond::Done`]).
    resv: [AtomicU64; 3],
}

impl Executable {
    pub fn rec(&self) -> &Recorded {
        self.0
            .rec
            .as_ref()
            .expect("a live Executable has its Recorded")
    }

    /// Executions given to the submitter that have not passed yet, plus the
    /// title's own reference (tests).
    pub fn holders(&self) -> usize {
        Arc::strong_count(&self.0)
    }

    fn ran(&self, e: GpuEpoch) {
        let mut l = lock(&self.0.last);
        let m = l.get_or_insert(e);
        for (a, b) in m.0.iter_mut().zip(e.0) {
            *a = (*a).max(b);
        }
    }
}

impl Drop for ExecInner {
    fn drop(&mut self) {
        let Some(rec) = self.rec.take() else {
            return;
        };
        let last = *lock(&self.last);
        if let Some(ring) = &self.staging {
            match last {
                Some(e) => ring.commit(&rec.staged, e),
                None => ring.cancel(&rec.staged),
            }
        }
        self.arenas.give_back(rec.arena);
        drop(self.keep.take());
    }
}

#[derive(Default)]
struct State {
    /// The decisions (holdback, waits, batches, placement): `submit_core`.
    core: Core,
    lists: HashMap<u64, ListRec>,
    /// H26 Part 2: the newest ring write-watch stamp ([`ring_ww_seq`]) of
    /// any list given to the submitter: every list of a pump was stamped
    /// at most this, so a drain from at least it covers the pump's ring
    /// sync ([`RingPrefetch::Release`]).
    ww_seq_max: u64,
    waiters: Vec<Waiter>,
    /// The first failure; every later call returns it.
    failed: Option<String>,
    /// The watcher has something new to look at.
    kick: bool,
    /// Per queue: the last value actually given to Vulkan (a
    /// `vkQueueSubmit2` that returned). The core's `handed` moves when a batch
    /// is *planned*, so during a pump it already counts batches not yet
    /// submitted, this one included. A remap's bind waits for readers: it
    /// must wait on these, or it waits on the very batch that waits on its
    /// bind (rung 0.5, 12-02: graphics 23 waited on transfer 9, which waited
    /// on graphics 23).
    ///
    /// H24: with the `vk-qsub` thread (`submit_qsub`) on, "given" is "in
    /// its FIFO": made in FIFO order after everything it waits on, without
    /// the title or the submitter. Whoever uses a queue directly drains the
    /// FIFO first (`Shared::qsub_drain`), so for it `sent` is in Vulkan's
    /// hands.
    sent: [u64; 3],
    /// Flips pushed and not yet given to Vulkan, by id (`Work::Present`).
    presents: HashMap<u64, crate::device::present::PresentOp>,
    next_present: u64,
    /// Per queue: the value of the last item whose release prelude wrote
    /// memory (pushes, zero fills, uploads, creation transitions). Neon
    /// 12-03 bug B: those writes are global (every queue's lists read
    /// them), but only the queue that carried them ordered behind them.
    /// H17a: where that prelude is done, a [`PrepPoint`] (its own prelude
    /// signal, or the item's value as before).
    prep_at: [PrepPoint; 3],
    /// `[qi][q]`: the `prep_at[q]` queue `qi` has waited on already, on
    /// `tl[q]` (points with `pre: false`).
    prep_waited: [[u64; 3]; 3],
    /// H17a: as `prep_waited`, on queue `q`'s prelude timeline (`pre: true`).
    pre_waited: [[u64; 3]; 3],
    /// H17a: per queue, the last prelude-timeline value handed out, and the
    /// last given to Vulkan (the `vkQueueSubmit2` that carries it returned).
    pre_reserved: [u64; 3],
    pre_sent: [u64; 3],
    /// H18a: the transfer value of the last ring DMA on the copy lane (0:
    /// none yet), and per queue the value its batches have waited on. H33:
    /// with the ring lane (`Shared::ring_tl`), a value on the ring's own
    /// timeline; every value up to it is in Vulkan's hands (or the FIFO).
    ring_tx: u64,
    ring_waited: [u64; 3],
    /// The last value handed out on the binds' own timeline
    /// (`Shared::bind_tl`; 0: none, or no such timeline).
    bind_tx: u64,
    /// The timeline window's `[bind]` timestamps ([`Shared::bind_probe`]),
    /// each with the bind value that its pool may be used again after.
    bind_probes: Vec<(u64, Scratch)>,
    /// Pump hold (`submit_hold`): the deadline of the hold in progress (no
    /// pump has run since it began; the watcher pumps only after it), and
    /// when the oldest flush job whose work it holds was pushed.
    hold_until: Option<std::time::Instant>,
    hold_from: Option<std::time::Instant>,
    /// Batches handed out whose pages are not stamped yet ([`stamps_after_on`]).
    owed: Vec<OwedStamps>,
    /// Memory for the next release, and for the next stamps.
    spare: ReleaseSpare,
    spare_lists: Vec<Vec<Executable>>,
    spare_refs: Vec<&'static Recorded>,
    /// Cross-list async-compute RT state on graphics `(0,0)`.
    rt_xlist: CrossListRtState,
    /// List recordings whose cross-list `rt_cb` on `(2,0)` has not yet been
    /// joined on graphics `(0,0)` (`(v_done, Executable)`).
    rt_held_recs: Vec<(u64, Executable)>,
}

/// `VICTORY_VK_STAMP_AFTER_SUBMIT` (on; `=0`: each batch's right behind it):
/// the stamps of a pump's batches ([`MemRelease::stamp_given`]) once all of
/// them, and their flips, are handed out.
///
/// A batch's stamps are for the remaps of later releases, and only a memory
/// half reads them. In a merged pump there is one, in the lead, so the batches
/// behind it waited half a millisecond each for nothing. [`Shared::pay_stamps`]
/// runs before a memory half and at the end of each pump, under the same hold
/// of the submitter's lock as the hand-outs, so whoever flushes binds finds
/// every stamp. The values are the batches' own; the ranges unpinned meanwhile
/// get what is handed out by then, which covers what was when the batch went.
fn stamps_after_on() -> bool {
    #[cfg(test)]
    match FORCE_STAMPS_AFTER.load(Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_STAMP_AFTER_SUBMIT").map_or(true, |v| v.trim() != "0")
    })
}

/// Tests: `1` off, `2` on, `0` the environment's.
#[cfg(test)]
static FORCE_STAMPS_AFTER: AtomicU8 = AtomicU8::new(0);

#[cfg(test)]
thread_local! {
    /// Each batch stamped on this thread: its queue, its value, what was
    /// handed out by then, and how many lists it was stamped for.
    static PAID: std::cell::RefCell<Vec<(usize, u64, [u64; 2], usize)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// The most of [`State::spare_lists`]: the batches of a pump.
const SPARE_LISTS: usize = 16;

/// A batch whose pages are to be stamped.
struct OwedStamps {
    q: usize,
    /// Its last value.
    v: u64,
    /// What its prelude touches (`mem::release::stamps::own_spans`).
    own: Vec<(u64, u64)>,
    /// Its lists.
    lists: Vec<Executable>,
}

/// H17a: where a release prelude is done, for the waits of other queues
/// (`prep_wait`, bug B) and of a merged pump's followers. `pre: false`:
/// queue `q`'s timeline at `v` (the prelude's first item, as before H17a);
/// `pre: true`: queue `q`'s *prelude* timeline at `v` (`Shared::pre_tl`),
/// signalled by the prelude's own submit info. `v == 0`: none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PrepPoint {
    pub q: usize,
    pub v: u64,
    pub pre: bool,
}

impl PrepPoint {
    /// The point of a batch's prelude on `qi`: its own prelude signal `pre_v`
    /// when it has one, else the batch's first item `item0`.
    fn of(qi: usize, item0: u64, pre_v: Option<u64>) -> PrepPoint {
        match pre_v {
            Some(v) => PrepPoint {
                q: qi,
                v,
                pre: true,
            },
            None => PrepPoint {
                q: qi,
                v: item0,
                pre: false,
            },
        }
    }

    /// Its timeline, as the wait tags name it.
    fn lane(self) -> crate::list::card_gap::waits::Lane {
        use crate::list::card_gap::waits::Lane;
        if self.pre {
            Lane::Prelude(self.q as u8)
        } else {
            Lane::Title(self.q as u8)
        }
    }
}

impl State {
    /// H17a: the next value of queue `qi`'s prelude timeline. Its own
    /// semaphore, so the queue's title timeline keeps exactly one value per
    /// item (values reserved at `execute`, consecutive: pacing, `Known::at`,
    /// `list_last` and the title's epochs count on them).
    fn next_pre(&mut self, qi: usize) -> u64 {
        self.pre_reserved[qi] += 1;
        self.pre_reserved[qi]
    }

    /// H17a: the submit carrying prelude value `v` on `qi` returned.
    fn pre_given(&mut self, qi: usize, v: u64) {
        debug_assert!(v > self.pre_sent[qi], "prelude values only grow");
        debug_assert!(v <= self.pre_reserved[qi]);
        self.pre_sent[qi] = v;
    }

    /// Whether queue `qi`'s next batch still has to wait on `p` (another
    /// queue's prelude, not waited on yet); marks it waited.
    fn prep_need(&mut self, qi: usize, p: PrepPoint) -> bool {
        if p.q == qi || p.v == 0 {
            return false;
        }
        let waited = if p.pre {
            &mut self.pre_waited[qi][p.q]
        } else {
            &mut self.prep_waited[qi][p.q]
        };
        if p.v <= *waited {
            return false;
        }
        *waited = p.v;
        true
    }
}

/// [`given`] for a [`PrepPoint`].
fn given_point(st: &State, p: PrepPoint) {
    if p.pre {
        debug_assert!(
            p.v <= st.pre_sent[p.q],
            "a wait on queue {} prelude value {}, beyond what Vulkan has there ({})",
            p.q,
            p.v,
            st.pre_sent[p.q]
        );
    } else {
        given(st, p.q, p.v);
    }
}

/// `VICTORY_VK_PREP_WAIT=0`: no cross-queue wait on another queue's release
/// prelude (as before 12-03).
fn prep_wait() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_PREP_WAIT").map_or(true, |v| v != "0"))
}

/// H17a `VICTORY_VK_PRELUDE_SIGNAL` (on by default; `=0` / `off` off): a
/// release whose prelude other queues wait on (it wrote memory, `prep_wait`;
/// or a merged pump's lead whose followers wait on it) puts the prelude in a
/// submit info of its own, ahead of its first item's, signalling the queue's
/// prelude timeline (`Shared::pre_tl`); those waits name that signal.
///
/// **Why** (Wave H17 audit): the first item's info carried the prelude, the
/// item's hoisted clamps / fence store / flip and segment 0's title command
/// buffers under one signal, so the other queue waited for graphics' whole
/// first segment, not the prelude's pushes and fills (~40% of compute
/// batches waited `c<g`).
///
/// **Order.** The prelude's info takes every timeline wait of the first item
/// (binds, the lead's prelude, the decoder's batch, other queues' preludes,
/// the item's own title wait), so the prelude runs exactly where it did. The
/// item's info follows it in the same `vkQueueSubmit2` with only a flip's
/// binary wait: a semaphore wait's second scope covers every later command
/// in submission order (as for the batch's later items, L3), and the
/// prelude's barriers order its writes before them as before. A signal's
/// first scope is every earlier command on the queue, so the prelude value
/// done means: everything before item 0 on this queue, and the prelude.
fn prelude_signal() -> bool {
    #[cfg(test)]
    match tests::FORCE_PRELUDE_SIGNAL.load(Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("VICTORY_VK_PRELUDE_SIGNAL").as_deref(),
            Ok("0") | Ok("off")
        )
    })
}

/// H18a `VICTORY_VK_RING_TRANSFER` (on by default; `=0` / `off` off; read
/// once: the ring's buffers are made shared with the copy lane by it): the
/// VRAM ring's dirty-page DMA (`VICTORY_VK_RING_VRAM`, the glue's release
/// hook) runs on the copy lane instead of in the release prelude.
///
/// **Why** (Wave H18 audit, runs 2401/2408): in the prelude the DMA sat
/// between an `ALL_COMMANDS -> TRANSFER` and a `TRANSFER -> ALL_COMMANDS`
/// barrier, ~3.5 a frame: the graphics queue drained everything before it
/// (the previous batch's tail), then waited for ~3 MB of PCIe reads with
/// the GR engine idle, then started the batch.
///
/// **Order.** The copy goes in its own `vkQueueSubmit2` on the copy lane
/// under the submitter's lock, chained behind the transfer timeline's
/// previous value (L2), and signals a new transfer value. The release's
/// first submit info waits for it (its prelude's, H17a), and so does the
/// next batch of every other queue (`State::ring_tx`), so no reader of the
/// VRAM ring on any queue starts before the bytes it reads are copied; a
/// semaphore signal and wait make the copy's writes available and visible.
///
/// **What it no longer waits for** (the dropped `before` barrier): the GPU
/// work released earlier, still reading the VRAM ring. The copy writes only
/// pages the CPU wrote since the last copy (`GetWriteWatch`); a byte the
/// title changed there is one no work in flight reads (the title overwrites
/// ring bytes only after a fence it waits on says their reader is done, and
/// every title fence is a store recorded behind its work, `Work::Signal`),
/// and every other byte of the page is rewritten with the value it has
/// there already. Nothing on the card writes the VRAM ring (its home is
/// `InPlace`: only these copies write it), so there is no write to order
/// against either.
pub fn ring_transfer_on() -> bool {
    #[cfg(test)]
    match tests::FORCE_RING_TRANSFER.load(Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("VICTORY_VK_RING_TRANSFER").as_deref(),
            Ok("0") | Ok("off")
        )
    })
}

/// H18a: the ring's DMA goes on the copy lane: [`ring_transfer_on`] and the
/// copy lane is a queue of its own (`Queues::transfer_is_graphics` false;
/// on the graphics queue it would only move the drain).
pub fn ring_on_copy_lane(dev: &Device) -> bool {
    ring_transfer_on() && !dev.queues.transfer_is_graphics()
}

/// H18a, for the 10 s line: `[ring DMAs on the copy lane, zero fills there,
/// batches of another queue that waited on one, regions copied]`; H33: then
/// `[ring DMAs on the ring lane (of the first), card items that waited on
/// the ring lane]`.
static RING_TX_DIAG: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// [`RING_TX_DIAG`] since the last call.
pub fn ring_tx_counts() -> [u64; 6] {
    std::array::from_fn(|i| RING_TX_DIAG[i].swap(0, Ordering::Relaxed))
}

/// H17a: whether a release splits its prelude off (`prelude_signal`):
/// switched on, something waits on the prelude (`waited_on`), and the first
/// item has command buffers of its own after it (else the item's signal is
/// the prelude's already).
fn prelude_split(on: bool, waited_on: bool, item0_has_cbs: bool) -> bool {
    on && waited_on && item0_has_cbs
}

/// H17a, the 10 s line: `[preludes given their own signal, cross-queue waits
/// on a prelude signal]`.
static PRELUDE_SIG_DIAG: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether other queues wait on a release prelude that wrote memory
/// (`VICTORY_VK_PREP_WAIT`, on by default): B4's card writes of the view
/// heap rely on it.
pub fn prep_wait_on() -> bool {
    prep_wait()
}

/// Debug builds: a timeline wait about to be given to Vulkan is on a value
/// already given to Vulkan on its queue (a `vkQueueSubmit2` that returned,
/// or a bind). Every handed submission then completes without the title or
/// a later submission: the invariant behind rung 0.5's deadlock fix (a bind
/// waited on the very batch that waited on it). Sync validation cannot see
/// it once a sparse bind ran (12-02), so the submitter checks it itself.
fn given(st: &State, q: usize, v: u64) {
    debug_assert!(
        v <= st.sent[q],
        "a wait on queue {q} value {v}, beyond what Vulkan has there ({})",
        st.sent[q]
    );
}

/// The epoch of value `v` on queue `qi`: `v` there, and what the other two
/// queues have handed to Vulkan (the guarantee to vk-mem, 12-02).
fn epoch_with(st: &State, qi: usize, v: u64) -> GpuEpoch {
    GpuEpoch(st.core.epoch_with(qi, v))
}

/// Wave 10D: the Vulkan queue that runs work of a timeline, and the queue
/// locks around each use of it (`Shared::lane`).
#[derive(Clone, Copy, Debug)]
struct Lane {
    queue: vk::Queue,
    /// Take `gfx_queue`.
    gfx: bool,
    /// Take `Device::transfer_queue` (after `gfx_queue` when both).
    tq: bool,
    /// Wave 17B: take `Device::compute_queue` (the compute timeline's own
    /// queue under `async_compute`).
    cq: bool,
    /// H33: take `Device::ring_queue` (the ring DMA's own queue,
    /// `Queues::ring`).
    rq: bool,
    /// Take `Device::bind_queue` (the sparse binds' own queue,
    /// `Queues::binds`).
    bq: bool,
    /// The queue's family (command buffers submitted there come from pools
    /// of it: `Shared::scratch_on`).
    family: u32,
}

/// The locks of a [`Lane`], held for one use of its queue.
struct LaneGuard<'a> {
    _gq: Option<crate::lockrank::RankedGuard<'a, ()>>,
    _cq: Option<MutexGuard<'a, ()>>,
    _tq: Option<MutexGuard<'a, ()>>,
    _rq: Option<MutexGuard<'a, ()>>,
    _bq: Option<MutexGuard<'a, ()>>,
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

/// H24: what the `vk-qsub` thread does, in push order.
#[allow(clippy::large_enum_variant)]
enum QsubJob {
    /// One `vkQueueSubmit2` on `lane` under its locks. `title`: a title
    /// batch (counted in `qsub_lock_ms` / `qsub_call_ms`), else the ring's
    /// DMA. `what`: the call's name for an error.
    Submit {
        lane: Lane,
        infos: Vec<QsubInfo>,
        what: &'static str,
        title: bool,
    },
    /// A flip whose blit is in the submission just before: handed to the
    /// `vk-present` thread.
    Flip(FlipTicket),
    /// `VICTORY_VK_QSUB_BINDS`: the memory half's sparse bind
    /// (`vkQueueBindSparse` on the transfer queue), behind every submission
    /// its waits name; never joined with another job.
    Bind(crate::mem::sparse::BindCall),
}

/// H26: a flip in the `vk-qsub` FIFO, announced to the present queue
/// (`PresentQueue::announce`) when it was pushed: handed on by
/// [`Shared::qsub_job`], or, if the FIFO drops it (a failure, or its worker
/// is gone), abandoned on drop, so the title's hand-off never waits for it.
struct FlipTicket {
    qi: usize,
    op: crate::device::present::PresentOp,
    pq: Option<Arc<PresentQueue<(usize, crate::device::present::PresentOp)>>>,
}

impl Drop for FlipTicket {
    fn drop(&mut self) {
        if let Some(pq) = self.pq.take() {
            pq.abandon();
        }
    }
}

// SAFETY: plain Vulkan handles and values; every `p_next` in the infos is
// null (built by `sem` and `CommandBufferSubmitInfo::default`), and the
// handles stay alive until the submission's values pass (module notes of
// `submit_qsub`). `PresentOp` already crosses to the `vk-present` thread.
unsafe impl Send for QsubJob {}

impl QsubJob {
    /// H29: whether `next`, queued right behind `prev`, may go to Vulkan in
    /// the same `vkQueueSubmit2`: both are submissions to the same queue
    /// under the same locks (a flip never joins: it must follow its blit's
    /// call).
    fn joins(prev: &QsubJob, next: &QsubJob) -> bool {
        match (prev, next) {
            (QsubJob::Submit { lane: a, .. }, QsubJob::Submit { lane: b, .. }) => {
                a.queue == b.queue
                    && a.gfx == b.gfx
                    && a.tq == b.tq
                    && a.cq == b.cq
                    && a.rq == b.rq
                    && a.bq == b.bq
            }
            _ => false,
        }
    }

    /// `VICTORY_VK_QSUB_REGROUP`: whether `next`, queued behind `over`, may
    /// go to Vulkan ahead of it: submissions to two queues, of which `over`
    /// signals nothing that `next` waits for or signals. (A binary semaphore,
    /// value 0, that `over` waits for is not signalled again before it, either.)
    fn passes(next: &QsubJob, over: &QsubJob) -> bool {
        let (
            QsubJob::Submit {
                lane: a, infos: n, ..
            },
            QsubJob::Submit {
                lane: b, infos: o, ..
            },
        ) = (next, over)
        else {
            return false;
        };
        let signalled = |s: &vk::SemaphoreSubmitInfo<'_>| {
            o.iter()
                .flat_map(|i| &i.signals)
                .any(|x| x.semaphore == s.semaphore)
        };
        let binary_waited = |s: &vk::SemaphoreSubmitInfo<'_>| {
            s.value == 0
                && o.iter()
                    .flat_map(|i| &i.waits)
                    .any(|x| x.semaphore == s.semaphore)
        };
        a.queue != b.queue
            && !n.iter().any(|i| {
                i.waits.iter().any(signalled)
                    || i.signals.iter().any(|s| signalled(s) || binary_waited(s))
            })
    }
}

/// H24, tests: `1` forces the `vk-qsub` thread off for submitters made
/// after, `2` on; `0` follows `VICTORY_VK_QSUB_ASYNC`.
#[cfg(test)]
static FORCE_QSUB: AtomicU8 = AtomicU8::new(0);

/// Whether a submitter made now hands its submissions to `vk-qsub`.
fn qsub_async() -> bool {
    #[cfg(test)]
    match FORCE_QSUB.load(Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    crate::submit_qsub::qsub_async_env()
}

struct Shared {
    dev: DevRef,
    queues: crate::device::queues::Queues,
    tl: [Timeline; 3],
    /// H17a: per queue, the prelude timeline (`prelude_signal`): a release's
    /// prelude submit info signals the next value (`State::next_pre`).
    pre_tl: [Timeline; 3],
    /// H33 (`device::queues::ring_lane_on`): the ring DMA's own timeline,
    /// when it has its own queue (`Queues::ring`, [`Shared::ring_lane`]);
    /// `State::ring_tx` is then a value on it, not on the transfer timeline.
    ring_tl: Option<Timeline>,
    /// The sparse binds' own timeline (`device::queues::bind_lane_on`), when
    /// they have their own queue (`Queues::binds`). `State::bind_tx` is its last
    /// value.
    bind_tl: Option<Timeline>,
    /// GPU Wave 1B (`VICTORY_VK_RT_ASYNC`): timeline semaphore ordering
    /// offloaded `vkrt` compute-family CBs (`(2,0)`) between graphics `(0,0)`
    /// `pre_cb` and lazy `join_before_cb`.
    rt_tl: Option<Timeline>,
    rt_next: AtomicU64,
    /// Ranked `St` (T2.3 v2; see [`lock`]).
    st: crate::lockrank::Ranked<State>,
    cv: Condvar,
    retire: Retire,
    /// The submissions' arrays, from whoever pumps to the `vk-qsub` thread and back.
    infos: InfoPool,
    mem: Option<MemRelease>,
    prelude: Arc<Prelude>,
    arenas: Arc<CmdArenaPool>,
    writer: Arc<ValueWriter>,
    read: TitleRead,
    /// Set once (`Submitter::set_release_hook`, or `SubmitDeps::on_release`).
    /// Runs under `st`: it may take the page table and sparse (after `st` in
    /// the lock order), never a lock taken before `st` (the backend's own,
    /// the glue's state) and never the submitter itself.
    on_release: std::sync::OnceLock<ReleaseHook>,
    /// B4 (`VICTORY_VK_GPU_DESC=1`): the view heap's card writer, whose open
    /// batch each release seals into its prelude (`Submitter::set_gpu_desc`).
    /// Its lock is taken under `st` and holds nothing else.
    gpu_desc: std::sync::OnceLock<Arc<crate::desc::gpu::GpuDesc>>,
    /// vk-w24a (`VICTORY_VK_W24A_FIX`): the heaps, a layout over their
    /// sets and the no-op program over it, bound and dispatched at the end
    /// of every release's prelude (`Submitter::set_header_carrier`,
    /// `desc::tic_flush::carrier_on`).
    header_carrier: std::sync::OnceLock<(
        crate::desc::HeapAddrs,
        vk::PipelineLayout,
        Option<vk::Pipeline>,
    )>,
    /// vk-w24a: per queue, `desc::cache::VIEWS_MADE` at its last prelude
    /// flush (`u64::MAX`: none yet).
    carrier_seen: [AtomicU64; 3],
    /// Per queue: title items held there (holdback FIFO non-empty), stored
    /// under `st` after every pump; `SubmitHandle::held` reads it lock-free.
    held_now: [AtomicBool; 3],
    /// Per queue: `State::sent` as of the last pump (stored with
    /// `held_now`); `SubmitHandle::queue_idle` reads it lock-free.
    sent_now: [AtomicU64; 3],
    /// Per queue: `st.core.reserved(q)` updated under `st` before `pump` /
    /// `queue_submit2` so `SubmitHandle::submitted` never blocks behind
    /// `release_before` or `vkQueueSubmit2`. Pure leaf lock (`st` -> `reserved_now`).
    reserved_now: Mutex<[u64; 3]>,
    /// Per queue: the highest completed value seen (stored by every
    /// `completed` query; `SubmitHandle::reached` reads it lock-free).
    done: [AtomicU64; 3],
    scratch: Arc<ScratchPools>,
    /// The merged runs' barrier (`merge_barrier`): its pool and one command
    /// buffer recorded once with `SIMULTANEOUS_USE` (every queue is of one
    /// family), made at the first merge; `None` if that failed (no merging).
    /// Wave 17B: one per family title batches go to (`[graphics, compute]`;
    /// the second only under `async_compute`).
    merge_bar: [std::sync::OnceLock<Option<(vk::CommandPool, vk::CommandBuffer)>>; 2],
    stop: AtomicBool,
    /// Value waits on a fence's address read its slot (core review L6c).
    slab: Arc<FenceSlab>,
    /// Recycled as the timelines advance, and upload tickets committed at
    /// their list's epoch (core review L18 / M1; `Submitter::set_staging`).
    staging: std::sync::OnceLock<Arc<crate::mem::staging::StagingRing>>,
    /// The clock of held-item ages (ms since start).
    t0: std::time::Instant,
    /// The blocking read for a value wait held at a queue's head: a card-
    /// owned class B page is fetched (copy-back) so memory shows the card's
    /// bytes (core review L6d; `Engine::read_for_wait`). Called by the
    /// watcher off the lock only.
    wait_read: std::sync::OnceLock<TitleRead>,
    /// The swapchain functions (the first flip loads them).
    swapchain_fns: std::sync::OnceLock<ash::khr::swapchain::Device>,
    /// A present found the swapchain suboptimal or out of date.
    stale: AtomicBool,
    /// Flips presented, and presents that failed (not lost).
    flips: AtomicU64,
    flip_errors: AtomicU64,
    /// Wave 25A: leaf lock serializing `self.queues.graphics` (`queue_submit2`
    /// on qi=0, `queue_present`, `with_queue(Graphics)`, `with_idle`) so
    /// `vkQueuePresentKHR` can run *after* dropping `self.st`, unblocking
    /// Transfer-queue `copy_back` (`run_item_ex`) and watcher progress.
    /// Lock order: `st` -> `gfx_queue` (never the reverse). Ranked
    /// `GfxQueue`, the last rank (a leaf).
    gfx_queue: crate::lockrank::Ranked<()>,
    /// T1.4 (`submit_present::present_thread_on`): flips go to the
    /// `vk-present` thread, pushed under `st` by `pump` in release order.
    /// The thread takes only `gfx_queue` (and the queue's own leaf lock),
    /// never `st`; `with_idle`/`with_queue` drain it under `st` before
    /// taking `gfx_queue`.
    present_q: Option<Arc<PresentQueue<(usize, crate::device::present::PresentOp)>>>,
    /// H24 (`submit_qsub`, `VICTORY_VK_QSUB_ASYNC`): the release's
    /// submissions go to the `vk-qsub` thread through this FIFO (pushed
    /// under `st` only). `None`: submitted inline, as before.
    qsub: Option<Arc<crate::submit_qsub::QsubQueue<QsubJob>>>,
    /// H35a: the FIFO sequence number of the last job pushed that uses the
    /// transfer queue or signals the transfer timeline (0: none). A bind
    /// that is not a remap waits for that timeline's previous value alone,
    /// so it needs only those jobs in Vulkan's hands ([`bind_drain_part`]).
    qsub_transfer_seq: AtomicU64,
    /// H26: the swapchain's external synchronisation (`VkSwapchainKHR` in
    /// `vkAcquireNextImageKHR` and `vkQueuePresentKHR`): taken around the
    /// driver call only, by the flip's acquire (`Backend::present`, through
    /// [`Submitter::lock_swapchain`]) and by the `vk-present` thread, never
    /// across the present's wait for its blit. Lock order: `swapchain` ->
    /// `gfx_queue`; nothing else is taken under it. A swapchain re-make or
    /// drop runs under `with_idle`, which has drained every present first
    /// (and is on the flip's own thread), so it needs no lock of its own.
    swapchain: crate::lockrank::Ranked<()>,
    /// The card's executing time from GPU timestamps around each submit
    /// info (`submit_busy`, `VICTORY_VK_BUSY_STAMPS`); `None` when off.
    busy: Option<crate::submit_busy::Stamps>,
}

/// Fold adjacent `sig_only` timeline-signal submit infos (empty waits and
/// command buffers, all timeline values > 0, no duplicate semaphore in the
/// preceding info) into the preceding submit info on the same queue.
/// Returns the number of folded infos and pushes recycled empties to `spare`.
fn fold_sig_only_infos(infos: &mut Vec<QsubInfo>, spare: &mut Vec<QsubInfo>) -> u64 {
    if infos.len() < 2 {
        return 0;
    }
    let mut folded = 0u64;
    let mut write = 1usize;
    for read in 1..infos.len() {
        let can_fold = {
            let next = &infos[read];
            let prev = &infos[write - 1];
            next.waits.is_empty()
                && next.cbs.is_empty()
                && !next.signals.is_empty()
                && next.signals.iter().all(|s| {
                    s.value > 0 && !prev.signals.iter().any(|p| p.semaphore == s.semaphore)
                })
        };
        if can_fold {
            let mut sigs = std::mem::take(&mut infos[read].signals);
            infos[write - 1].signals.append(&mut sigs);
            folded += 1;
        } else {
            if write != read {
                infos.swap(write, read);
            }
            write += 1;
        }
    }
    spare.extend(infos.drain(write..));
    folded
}

/// Number of `sig_only` submit infos folded into preceding infos on `vk-qsub`.
static QSUB_SIG_FOLDED: AtomicU64 = AtomicU64::new(0);

impl Shared {
    /// `submit_busy`: the `(timeline, value)` `info` signals on a title
    /// timeline, if any.
    fn title_signal(&self, info: &QsubInfo) -> Option<(usize, u64)> {
        info.signals.iter().find_map(|s| {
            self.tl
                .iter()
                .position(|t| t.semaphore == s.semaphore)
                .map(|t| (t, s.value))
        })
    }

    /// H24: one `vkQueueSubmit2` of `infos` on `lane` under its locks, the
    /// lock wait and the call timed (`title`: a title batch's, the 10 s
    /// line's `qsub_lock_ms` / `qsub_call_ms`). On the `vk-qsub` thread, or
    /// inline under `st` with the thread off.
    fn submit_infos(
        &self,
        lane: &Lane,
        infos: &[QsubInfo],
        what: &'static str,
        title: bool,
    ) -> Result<()> {
        let t_one = std::time::Instant::now();
        let _lk = self.lock_lane(lane);
        // M3: lock wait (a present in the driver holds `gfx_queue`) against
        // the driver call.
        let t_locked = std::time::Instant::now();
        let lock_ns = t_locked.duration_since(t_one).as_nanos() as u64;
        // `submit_busy`: each info bracketed by its timestamp pair, under the
        // queue's lock (the pairs' order is the queue's submission order).
        let stamped = self.busy.as_ref().and_then(|b| {
            b.stamp(lane.queue, infos.iter().map(|i| i.cbs.as_slice()), |i| {
                self.title_signal(&infos[i])
            })
        });
        let info_at = |i: usize| match &stamped {
            Some(lists) => infos[i].info_with(&lists[i]),
            None => infos[i].info(),
        };
        let mut few = [vk::SubmitInfo2::default(); 32];
        let many: Vec<vk::SubmitInfo2<'_>>;
        let vk_infos = match few.get_mut(..infos.len()) {
            Some(few) => {
                for (i, to) in few.iter_mut().enumerate() {
                    *to = info_at(i);
                }
                &*few
            }
            None => {
                many = (0..infos.len()).map(info_at).collect();
                &many[..]
            }
        };
        let t_call = std::time::Instant::now();
        // SAFETY: the lane's queue is used under its lock (and, inline, the
        // submitter's); every command buffer is ended and alive until its
        // value passes (retire), and not pending unless begun
        // `SIMULTANEOUS_USE` (`release` waited); every timeline wait is on a
        // value submitted before this call (in FIFO order, `submit_qsub`).
        let r = unsafe {
            self.dev
                .device
                .queue_submit2(lane.queue, vk_infos, vk::Fence::null())
        };
        let call_ns = t_call.elapsed().as_nanos() as u64;
        // H28: the card timeline's submit stamps (window only).
        if crate::list::card_gap::stamping() {
            use crate::list::card_gap as cg;
            cg::note_submit(
                infos
                    .iter()
                    .flat_map(|i| i.cbs.iter().map(|c| c.command_buffer)),
                t_call,
                std::time::Instant::now(),
            );
            cg::host(cg::Host::QsubLock, t_one);
            cg::host(cg::Host::QsubCall, t_call);
        }
        if title {
            QSUB_LOCK_NS.fetch_add(lock_ns, Ordering::Relaxed);
            crate::pace::add(crate::pace::P::QsubLockNs, lock_ns);
            QSUB_CALL_NS.fetch_add(call_ns, Ordering::Relaxed);
            crate::pace::add(crate::pace::P::QsubCallNs, call_ns);
        } else if what != ITEM_WHAT {
            RING_QSUB_NS.fetch_add(call_ns + lock_ns, Ordering::Relaxed);
        }
        if self.qsub.is_some() {
            use crate::submit_qsub::{D_CALL_NS, D_LOCK_NS, D_SUBMITS, QSUB_DIAG};
            QSUB_DIAG[D_SUBMITS].fetch_add(1, Ordering::Relaxed);
            QSUB_DIAG[D_CALL_NS].fetch_add(call_ns, Ordering::Relaxed);
            QSUB_DIAG[D_LOCK_NS].fetch_add(lock_ns, Ordering::Relaxed);
        }
        r.map_err(|r| Error::vk(what, r))
    }

    /// H24: a submission, to the `vk-qsub` FIFO when it is on (under `st`:
    /// the caller holds it), else made now.
    /// GPU Wave 1B (`VICTORY_VK_RT_ASYNC`) & Wave 7 (`VICTORY_VK_RT_ASYNC_CROSS_LIST`):
    /// submits a graphics chunk whose segments carry offloaded compute-family RT
    /// command buffers (`rt_edges`).
    /// For each edge `{ pre_cb, rt_cb, join_before_cb, cross_list }`:
    ///   1. Graphics submits up to and including `pre_cb`, signaling `rt_tl = v_kick`.
    ///   2. Compute `(2,0)` submits `rt_cb`, waiting on `rt_tl >= v_kick` and
    ///      signaling `rt_tl = v_done`.
    ///   3a. If `cross_list` is `false`: graphics submits any overlapping `post_cb`s
    ///       and waits on `rt_tl >= v_done` before `join_before_cb` or info end.
    ///   3b. If `cross_list` is `true`: leaves `rt_xlist.pending = Some(v_done)`
    ///       and attaches ZERO wait on `(0,0)` so subsequent non-RT lists overlap!
    fn submit_with_rt_async(
        &self,
        qi: usize,
        infos: Vec<QsubInfo>,
        rt_edges: &[(u64, crate::list::RtAsyncEdge)],
        info_reads_rt: &[bool],
        rt_xlist: &mut CrossListRtState,
    ) -> Result<(Vec<(u64, u64)>, Option<u64>)> {
        let Some(rt_tl) = self.rt_tl.as_ref() else {
            self.submit_or_queue(self.lane(qi, false), infos, "vkQueueSubmit2", true)?;
            return Ok((Vec::new(), None));
        };
        let gfx_lane = self.lane(qi, false);
        let cmp_lane = self.lane(QueueKind::Compute as usize, false);
        let rt_sem = rt_tl.semaphore;
        let mut edge_idx = 0usize;
        let mut pending_join: Option<u64> = None;
        let mut pending_join_cb: Option<vk::CommandBuffer> = None;
        let mut xlist_launched: Vec<(u64, u64)> = Vec::new();
        let mut max_joined: Option<u64> = None;
        const RT_JOIN_STAGES: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::from_raw(
            vk::PipelineStageFlags2::COMPUTE_SHADER.as_raw()
                | vk::PipelineStageFlags2::FRAGMENT_SHADER.as_raw()
                | vk::PipelineStageFlags2::RAY_TRACING_SHADER_KHR.as_raw()
                | vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR.as_raw()
                | vk::PipelineStageFlags2::ALL_TRANSFER.as_raw(),
        );
        let make_wait = |value: u64, stage_mask: vk::PipelineStageFlags2| {
            vk::SemaphoreSubmitInfo::default()
                .semaphore(rt_sem)
                .value(value)
                .stage_mask(stage_mask)
        };
        let make_sig = |value: u64| {
            vk::SemaphoreSubmitInfo::default()
                .semaphore(rt_sem)
                .value(value)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        };
        for (info_idx, info) in infos.into_iter().enumerate() {
            let mut cur_waits = info.waits;
            if let Some(v_prev) =
                rt_xlist.take_join_if_needed(info_reads_rt.get(info_idx).copied().unwrap_or(false))
            {
                cur_waits.push(make_wait(v_prev, RT_JOIN_STAGES));
                max_joined = Some(max_joined.map_or(v_prev, |m| m.max(v_prev)));
                RT_XLIST_JOINS.fetch_add(1, Ordering::Relaxed);
            }
            let mut cur_cbs = Vec::with_capacity(info.cbs.len());
            let final_sigs = info.signals;
            for cbi in info.cbs {
                let cb = cbi.command_buffer;
                if let Some(v_done) = pending_join
                    && pending_join_cb == Some(cb)
                {
                    if !cur_cbs.is_empty() {
                        let mut part = self.infos.take(1);
                        part[0].waits = std::mem::take(&mut cur_waits);
                        part[0].cbs = std::mem::take(&mut cur_cbs);
                        self.submit_or_queue(gfx_lane, part, "vkQueueSubmit2 (rt_post)", true)?;
                    }
                    cur_waits.push(make_wait(v_done, RT_JOIN_STAGES));
                    pending_join = None;
                    pending_join_cb = None;
                }
                cur_cbs.push(cbi);
                if edge_idx < rt_edges.len() && rt_edges[edge_idx].1.pre_cb == cb {
                    let (list_id, edge) = rt_edges[edge_idx];
                    edge_idx += 1;
                    let v_kick = self.rt_next.fetch_add(1, Ordering::AcqRel) + 1;
                    let v_done = self.rt_next.fetch_add(1, Ordering::AcqRel) + 1;
                    // 1. Graphics up to `pre_cb`, signaling `v_kick`.
                    let mut pre_part = self.infos.take(1);
                    pre_part[0].waits = std::mem::take(&mut cur_waits);
                    pre_part[0].cbs = std::mem::take(&mut cur_cbs);
                    pre_part[0].signals.push(make_sig(v_kick));
                    self.submit_or_queue(gfx_lane, pre_part, "vkQueueSubmit2 (rt_pre)", true)?;
                    // 2. Compute `(2,0)` runs `rt_cb`: wait `v_kick`, signal `v_done`.
                    let mut rt_part = self.infos.take(1);
                    rt_part[0]
                        .waits
                        .push(make_wait(v_kick, vk::PipelineStageFlags2::ALL_COMMANDS));
                    rt_part[0]
                        .cbs
                        .push(vk::CommandBufferSubmitInfo::default().command_buffer(edge.rt_cb));
                    rt_part[0].signals.push(make_sig(v_done));
                    self.submit_or_queue(cmp_lane, rt_part, "vkQueueSubmit2 (rt_async)", false)?;
                    // 3. Cross-list mode leaves `rt_cb` in flight on `(2,0)`;
                    //    legacy intra-list mode remembers lazy join point.
                    if edge.cross_list {
                        rt_xlist.on_offload(v_done);
                        RT_XLIST_OFFLOADED.fetch_add(1, Ordering::Relaxed);
                        xlist_launched.push((list_id, v_done));
                    } else {
                        pending_join = Some(v_done);
                        pending_join_cb = edge.join_before_cb;
                    }
                }
            }
            // If an intra-list edge ended without a `join_before_cb` inside this info,
            // flush any remaining overlapping `post_cb`s first, then attach
            // the `v_done` wait before the final signals.
            if let Some(v_done) = pending_join.take()
                && pending_join_cb.is_none()
            {
                if !cur_cbs.is_empty() {
                    let mut post_part = self.infos.take(1);
                    post_part[0].waits = std::mem::take(&mut cur_waits);
                    post_part[0].cbs = std::mem::take(&mut cur_cbs);
                    self.submit_or_queue(gfx_lane, post_part, "vkQueueSubmit2 (rt_post)", true)?;
                }
                cur_waits.push(make_wait(v_done, RT_JOIN_STAGES));
            }
            let mut tail = self.infos.take(1);
            tail[0].waits = cur_waits;
            tail[0].cbs = cur_cbs;
            tail[0].signals = final_sigs;
            if !tail[0].cbs.is_empty() || !tail[0].waits.is_empty() || !tail[0].signals.is_empty() {
                self.submit_or_queue(gfx_lane, tail, "vkQueueSubmit2", true)?;
            } else {
                self.infos.give(tail);
            }
        }
        Ok((xlist_launched, max_joined))
    }

    fn submit_or_queue(
        &self,
        lane: Lane,
        infos: Vec<QsubInfo>,
        what: &'static str,
        title: bool,
    ) -> Result<()> {
        match &self.qsub {
            Some(q) => {
                let transfer = self.touches_transfer(&lane, &infos);
                let seq = q.push(QsubJob::Submit {
                    lane,
                    infos,
                    what,
                    title,
                });
                if transfer {
                    // Pushed under `st` only: in order.
                    self.qsub_transfer_seq.fetch_max(seq, Ordering::Relaxed);
                }
                Ok(())
            }
            None => self.submit_and_give(&lane, infos, what, title),
        }
    }

    /// [`submit_infos`](Self::submit_infos), and their arrays back.
    fn submit_and_give(
        &self,
        lane: &Lane,
        infos: Vec<QsubInfo>,
        what: &'static str,
        title: bool,
    ) -> Result<()> {
        let r = self.submit_infos(lane, &infos, what, title);
        self.infos.give(infos);
        r
    }

    /// A submission of `cb` that signals `value` of a timeline, behind `prev` of
    /// it (0: nothing).
    fn one_info(
        &self,
        (timeline, prev): (vk::Semaphore, u64),
        cb: vk::CommandBuffer,
        value: u64,
    ) -> Vec<QsubInfo> {
        let mut infos = self.infos.take(1);
        if prev > 0 {
            infos[0].waits.push(sem(timeline, prev));
        }
        infos[0].push_cb(cb);
        infos[0].signals.push(sem(timeline, value));
        infos
    }

    /// H35a: whether a submission on `lane` uses the transfer queue (the
    /// queue binds go to, or its lock) or signals the transfer timeline.
    fn touches_transfer(&self, lane: &Lane, infos: &[QsubInfo]) -> bool {
        let tl = self.tl[crate::submit_core::TRANSFER].semaphore;
        lane.tq
            || lane.queue == self.queues.transfer
            || infos
                .iter()
                .any(|i| i.signals.iter().any(|s| s.semaphore == tl))
    }

    /// The drain before a sparse bind on the transfer queue (the binds'
    /// `reserve`): everything queued, or (H35a, [`bind_drain_part`], for a
    /// batch that is no remap) only up to the last job that uses the
    /// transfer queue or signals its timeline.
    fn qsub_drain_bind(&self) {
        let Some(q) = &self.qsub else {
            return;
        };
        if bind_drain_part() && crate::mem::release::reserving_bind_remap() == Some(false) {
            let seq = self.qsub_transfer_seq.load(Ordering::Relaxed);
            q.drain_to(seq, crate::submit_qsub::DS_BIND_PART);
        } else {
            q.drain_at(crate::submit_qsub::DS_BIND);
        }
    }

    /// H29 (`submit_qsub::run_regrouped`): the `vk-qsub` thread's step for
    /// a run of jobs. One job is [`qsub_job`](Self::qsub_job); several are
    /// submissions to one lane ([`QsubJob::joins`]), made in one
    /// `vkQueueSubmit2` with their infos in FIFO order.
    fn qsub_jobs(&self, mut jobs: Vec<QsubJob>) -> std::result::Result<(), String> {
        if jobs.len() == 1 {
            return self.qsub_job(jobs.pop().expect("one job"));
        }
        let mut lane = None;
        let mut what = "vkQueueSubmit2 (coalesced)";
        let mut title = false;
        let mut infos: Vec<QsubInfo> = Vec::new();
        for job in jobs {
            match job {
                QsubJob::Submit {
                    lane: l,
                    infos: mut i,
                    what: w,
                    title: t,
                } => {
                    if lane.is_none() {
                        lane = Some(l);
                        what = w;
                        infos = i;
                    } else {
                        infos.append(&mut i);
                        self.infos.give(i);
                    }
                    title |= t;
                }
                // `joins` never puts a flip in a run of several.
                QsubJob::Flip(t) => {
                    debug_assert!(false, "a flip in a coalesced run");
                    drop(t);
                }
                // Nor a bind (its value must be signalled all the same).
                QsubJob::Bind(call) => {
                    debug_assert!(false, "a bind in a coalesced run");
                    call.call(&self.dev).map_err(|e| e.to_string())?;
                }
            }
        }
        match lane {
            Some(lane) => {
                if crate::submit_qsub::qsub_sig_fold_on() && infos.len() > 1 {
                    let mut spare = Vec::new();
                    let folded = fold_sig_only_infos(&mut infos, &mut spare);
                    if folded > 0 {
                        QSUB_SIG_FOLDED.fetch_add(folded, Ordering::Relaxed);
                        self.infos.give(spare);
                    }
                }
                self.submit_and_give(&lane, infos, what, title)
                    .map_err(|e| e.to_string())
            }
            None => Ok(()),
        }
    }

    /// H24: the `vk-qsub` thread's step for one job.
    fn qsub_job(&self, job: QsubJob) -> std::result::Result<(), String> {
        match job {
            QsubJob::Submit {
                lane,
                infos,
                what,
                title,
            } => self
                .submit_and_give(&lane, infos, what, title)
                .map_err(|e| e.to_string()),
            QsubJob::Flip(mut t) => {
                crate::submit_qsub::QSUB_DIAG[crate::submit_qsub::D_FLIPS]
                    .fetch_add(1, Ordering::Relaxed);
                if let Some(pq) = t.pq.take() {
                    pq.push_announced((t.qi, t.op));
                }
                Ok(())
            }
            QsubJob::Bind(call) => {
                crate::submit_qsub::QSUB_BINDS.fetch_add(1, Ordering::Relaxed);
                call.call(&self.dev).map_err(|e| e.to_string())
            }
        }
    }

    /// `VICTORY_VK_QSUB_BINDS`: whether this submitter's memory halves queue
    /// their binds into the `vk-qsub` FIFO (no `qsub_drain_bind`).
    fn qsub_binds(&self) -> bool {
        self.qsub.is_some() && crate::mem::sparse::qsub_binds_on()
    }

    /// The bind calls this thread's memory half queued
    /// (`sparse::take_bind_outbox`), into the `vk-qsub` FIFO in order (under
    /// `st`: behind every submission `sent` counts). Made now without the
    /// thread.
    fn post_binds(&self) -> Result<()> {
        let calls = crate::mem::sparse::take_bind_outbox();
        let mut first_err = None;
        for call in calls {
            if let Err(e) = self.post_bind(call) {
                first_err.get_or_insert(e);
            }
        }
        first_err.map_or(Ok(()), Err)
    }

    /// One of them: into the FIFO, or made now without the thread.
    fn post_bind(&self, call: crate::mem::sparse::BindCall) -> Result<()> {
        match &self.qsub {
            Some(q) => {
                let seq = q.push(QsubJob::Bind(call));
                // On the transfer queue and timeline (H35a's partial drain).
                self.qsub_transfer_seq.fetch_max(seq, Ordering::Relaxed);
                Ok(())
            }
            None => call.call(&self.dev),
        }
    }

    /// H24: every queued submission made (and queued flip handed on). Call
    /// under `st` (nothing new is pushed) before using a queue directly or
    /// relying on `sent` being in Vulkan's hands; the `vk-qsub` thread never
    /// takes `st`, so this ends. A no-op with the thread off.
    fn qsub_drain(&self, site: usize) {
        if let Some(q) = &self.qsub {
            q.drain_at(site);
        }
    }

    /// H24: a failure the `vk-qsub` thread parked, into `st.failed`.
    fn fold_qsub_failed(&self, st: &mut State) {
        if let Some(q) = &self.qsub
            && let Some(e) = q.take_failed()
        {
            st.failed.get_or_insert(e);
        }
    }
    /// The queue title work and items of timeline `qi` run on (never the
    /// copy lane of another family: see [`Shared::lane`]).
    fn queue(&self, qi: usize) -> vk::Queue {
        self.lane(qi, false).queue
    }

    /// Wave 10D: where work of timeline `qi` runs and which locks guard it.
    /// `copy_ok`: the work only copies buffers, with TRANSFER / HOST /
    /// ALL_COMMANDS stages (copy-backs): it may run on the copy lane of the
    /// copy family. Anything else on the transfer timeline (residency's
    /// image copies, items moved off a queue holding title work: RT builds,
    /// fills, dispatches) runs on a graphics-family queue.
    ///
    /// - legacy: graphics, compute, transfer as before (family 0 each).
    /// - single modes: graphics and compute on the graphics queue; transfer
    ///   on the copy lane when `copy_ok` and the copy lane is its own queue,
    ///   else on the graphics queue. Every timeline's values stay ordered:
    ///   transfer work always waits on the previous transfer value (L2), on
    ///   whichever queue it runs.
    /// - `async_compute` (Wave 17B): as the single modes, but compute on its
    ///   own queue of the compute-only family, under `Device::compute_queue`.
    ///   Cross-timeline order is the timeline semaphores' alone (as in
    ///   legacy, whose three queues never shared a FIFO either).
    fn lane(&self, qi: usize, copy_ok: bool) -> Lane {
        let q = &self.queues;
        let shared = q.transfer_is_graphics();
        let gr = Lane {
            queue: q.graphics,
            gfx: true,
            tq: shared,
            cq: false,
            rq: false,
            bq: false,
            family: q.family,
        };
        if q.mode == crate::device::queues::Mode::Legacy {
            return match qi {
                0 => Lane { tq: false, ..gr },
                1 => Lane {
                    queue: q.compute,
                    gfx: false,
                    tq: false,
                    ..gr
                },
                _ => Lane {
                    queue: q.transfer,
                    gfx: false,
                    tq: true,
                    ..gr
                },
            };
        }
        if qi == QueueKind::Compute as usize && q.compute_apart() {
            return Lane {
                queue: q.compute,
                gfx: false,
                tq: false,
                cq: true,
                rq: false,
                bq: false,
                family: q.compute_family,
            };
        }
        if qi == crate::submit_core::TRANSFER && copy_ok && !shared {
            return Lane {
                queue: q.transfer,
                gfx: false,
                tq: true,
                cq: false,
                rq: false,
                bq: false,
                family: q.transfer_family,
            };
        }
        gr
    }

    /// H33: the ring DMA's own lane (`Queues::ring`, a second queue of the
    /// copy family), when the submitter keeps its timeline (`ring_tl`).
    fn ring_lane(&self) -> Option<Lane> {
        let queue = self.queues.ring.filter(|_| self.ring_tl.is_some())?;
        Some(Lane {
            queue,
            gfx: false,
            tq: false,
            cq: false,
            rq: true,
            bq: false,
            family: self.queues.transfer_family,
        })
    }

    /// The binds' own queue and timeline (`queues::bind_lane_on`), when the
    /// submitter keeps the timeline.
    fn bind_lane(&self) -> Option<(Lane, &Timeline)> {
        let lane = Lane {
            queue: self.queues.binds?,
            gfx: false,
            tq: false,
            cq: false,
            rq: false,
            bq: true,
            family: self.queues.family,
        };
        Some((lane, self.bind_tl.as_ref()?))
    }

    /// The semaphore that the sparse binds signal.
    fn bind_sem(&self) -> vk::Semaphore {
        self.bind_tl
            .as_ref()
            .unwrap_or(&self.tl[crate::submit_core::TRANSFER])
            .semaphore
    }

    /// The bind value the card has reached (the transfer timeline's without
    /// a timeline of their own), read now; the landing times are noted.
    fn binds_done(&self) -> u64 {
        let done = match &self.bind_tl {
            Some(t) => t.completed(&self.dev).unwrap_or(0),
            None => self.done[crate::submit_core::TRANSFER].load(Ordering::Acquire),
        };
        crate::list::card_gap::waits::bind_landed(done);
        crate::mem::sparse::land::landed(done);
        done
    }

    /// The slot of the next bind flush: its value, what is before it, and
    /// its readers (`given`: what Vulkan has on each title timeline).
    fn bind_slot(&self, core: &mut Core, bind_tx: &mut u64, given: [u64; 3]) -> TransferSlot {
        let readers = [
            (self.tl[0].semaphore, given[0]),
            (self.tl[1].semaphore, given[1]),
        ];
        let transfer = self.tl[crate::submit_core::TRANSFER].semaphore;
        match self.bind_lane() {
            Some((lane, tl)) => {
                let prev = *bind_tx;
                *bind_tx += 1;
                TransferSlot {
                    queue: lane.queue,
                    semaphore: tl.semaphore,
                    value: *bind_tx,
                    prev,
                    readers,
                    done: self.done_now(),
                    items: Some(transfer),
                }
            }
            None => {
                let t = core.transfer_value();
                TransferSlot {
                    queue: self.queues.transfer,
                    semaphore: transfer,
                    value: t.value,
                    prev: t.prev,
                    readers,
                    done: self.done_now(),
                    items: None,
                }
            }
        }
    }

    /// While the card timeline's window is open: a timestamp on the binds'
    /// queue behind bind value `v`, so that its landing is on the timeline.
    /// It signals the next bind value, which the next bind waits for (no
    /// batch does).
    fn bind_probe(
        &self,
        bind_tx: &mut u64,
        probes: &mut Vec<(u64, Scratch)>,
        v: u64,
    ) -> Result<()> {
        use crate::list::card_gap as cg;
        if !probes.is_empty() {
            let done = self.binds_done();
            let (landed, left): (Vec<_>, Vec<_>) = std::mem::take(probes)
                .into_iter()
                .partition(|p| p.0 <= done);
            for (_, s) in landed {
                self.scratch.give_back(s);
            }
            *probes = left;
        }
        let Some((lane, tl)) = self.bind_lane().filter(|_| cg::active()) else {
            return Ok(());
        };
        debug_assert_eq!(v, *bind_tx, "right behind its bind");
        let d = &self.dev.device;
        let mut sc = self.scratch_on(lane.family)?;
        let cb = sc.next(d)?;
        let span = cg::begin(
            d,
            cb,
            lane.family,
            cg::Kind::Bind,
            crate::submit_core::TRANSFER,
            0,
        );
        cg::end(d, cb, span);
        end(d, cb)?;
        cg::note_signal(cb, cg::waits::Lane::Bind, v);
        *bind_tx += 1;
        let infos = self.one_info((tl.semaphore, v), cb, *bind_tx);
        self.submit_or_queue(lane, infos, "vkQueueSubmit2 (bind probe)", false)?;
        probes.push((*bind_tx, sc));
        Ok(())
    }

    /// Notes what the prelude `pre` waits for (the timeline's window), and
    /// counts the waits not met yet (the slow-frame line).
    fn note_batch_waits(
        &self,
        pre: vk::CommandBuffer,
        waits: &[crate::list::card_gap::waits::WaitOn],
    ) {
        use crate::list::card_gap as cg;
        use cg::waits::Lane as L;
        cg::note_waits(pre, waits);
        if !cg::frame_on() {
            return;
        }
        for w in waits {
            let t = match w.lane {
                L::Title(q) => {
                    if self.done[usize::from(q)].load(Ordering::Acquire) >= w.value {
                        continue;
                    }
                    Some(&self.tl[usize::from(q)])
                }
                L::Prelude(q) => Some(&self.pre_tl[usize::from(q)]),
                L::Ring => self.ring_tl.as_ref(),
                L::Bind => self.bind_tl.as_ref(),
                // Its timeline is the decoder's: counted when it is waited on.
                L::Decode => None,
            };
            if t.is_none_or(|t| t.completed(&self.dev).is_ok_and(|v| v < w.value)) {
                cg::waits::note_unmet(w);
            }
        }
    }

    /// Takes `l`'s locks (`gfx_queue` first: the lock order; then the
    /// compute queue's, then the transfer queue's, then the ring queue's).
    fn lock_lane(&self, l: &Lane) -> LaneGuard<'_> {
        let _gq = l.gfx.then(|| lock(&self.gfx_queue));
        let _cq = l.cq.then(|| lock(&self.dev.compute_queue));
        let _tq = l.tq.then(|| lock(&self.dev.transfer_queue));
        let _rq = l.rq.then(|| lock(&self.dev.ring_queue));
        let _bq = l.bq.then(|| lock(&self.dev.bind_queue));
        LaneGuard {
            _gq,
            _cq,
            _tq,
            _rq,
            _bq,
        }
    }

    /// The locks around a present on the graphics queue: `gfx_queue`, and
    /// the transfer lock too when the copy lane is the graphics queue.
    fn lock_present(&self) -> LaneGuard<'_> {
        let _gq = Some(lock(&self.gfx_queue));
        let _tq = self
            .queues
            .transfer_is_graphics()
            .then(|| lock(&self.dev.transfer_queue));
        LaneGuard {
            _gq,
            _cq: None,
            _tq,
            _rq: None,
            _bq: None,
        }
    }

    /// `vkQueuePresentKHR` of `op` on queue `qi` (under the lock, right
    /// after the submit that signals `op.done`). Suboptimal or out of date
    /// marks the swapchain stale for the next `Backend::present`; a lost
    /// device fails the submitter; anything else is counted and skipped.
    ///
    /// Takes the graphics queue's locks ([`Shared::lock_present`]) around
    /// the driver call only, not the present gate's wait for the card
    /// (Wave 10D: with presents on the graphics queue, a gate wait under
    /// `gfx_queue` would hold off every graphics and compute submit).
    fn queue_present(&self, qi: usize, op: &crate::device::present::PresentOp) -> Result<()> {
        self.queue_present_on(qi, self.queue(qi), op, true)
    }

    /// `locked`: take [`Shared::lock_present`] around `vkQueuePresentKHR`
    /// (`false` on the dedicated present queue, owned by the present thread).
    fn queue_present_on(
        &self,
        qi: usize,
        queue: vk::Queue,
        op: &crate::device::present::PresentOp,
        locked: bool,
    ) -> Result<()> {
        let fns = self
            .swapchain_fns
            .get_or_init(|| ash::khr::swapchain::Device::new(&self.dev.instance, &self.dev.device));
        let waits = [op.done];
        let swaps = [op.swapchain];
        let indices = [op.index];
        let mut info = vk::PresentInfoKHR::default()
            .wait_semaphores(&waits)
            .swapchains(&swaps)
            .image_indices(&indices);
        // DLSS Frame Generation (`crate::fg`): a metered present names its
        // batch (`VK_NV_present_metering`, only where the device has it on).
        let meter = op
            .pace
            .filter(|p| {
                p.batch != 0
                    && self
                        .dev
                        .enabled
                        .iter()
                        .any(|e| e == crate::fg::PRESENT_METERING_EXT)
            })
            .map(|p| crate::fg::SetPresentConfig::new(p.batch));
        if let Some(m) = &meter {
            info.p_next = std::ptr::from_ref(m).cast();
        }
        // When it reaches the screen (`present_timing`). Not for a metered
        // present: the driver spaces those itself, and `FG_STATS` counts them.
        let timing = self.dev.present_timing.as_ref();
        let mut chain = timing
            .filter(|_| meter.is_none())
            .and_then(|t| t.chain(op.swapchain));
        if let Some(c) = chain.as_mut() {
            info.p_next = c.link(info.p_next);
        }
        // SAFETY: `queue` is either under `gfx_queue` or the dedicated
        // `present` queue owned exclusively by the `vk-present` thread; the
        // swapchain and the semaphore are live (`Backend::present` re-makes or
        // drops a swapchain only once its flips have passed), and `info` and
        // its arrays outlive the call.
        // Frame pacing (12-09): the present gate. NVIDIA's
        // `vkQueuePresentKHR` blocks, every few frames, until the card has
        // run the flip (13-28 ms, runs 1854/1857), and while it does the
        // driver holds `vkQueueSubmit2` on the submit thread too: the
        // title's next lists wait, the card goes idle, and the frame is
        // 13-29 ms long. Waiting for the blit here first (no driver lock
        // held) leaves the present nothing to block on.
        //
        // H26 (`present_wait_before_khr`, on): the same wait, every flip, so
        // the driver call returns at once; the title meanwhile runs flips
        // ahead (`Backend::present`). The blit's value was handed to Vulkan
        // before this flip reached the thread (the `vk-qsub` FIFO keeps it
        // behind its submission), so the wait ends by itself; it is bounded
        // anyway (`PRESENT_GATE_NS`, then the present goes as before).
        let mut ready_ns = 0;
        let fg_cpu_pace = op.pace.is_some() && meter.is_none();
        if (op.paced || fg_cpu_pace || present_gate() || present_wait_before_khr()) && op.value != 0
        {
            let t_gate = std::time::Instant::now();
            let _ = self.tl[qi].wait(&self.dev, op.value, PRESENT_GATE_NS)?;
            ready_ns = crate::pace::clock_ns();
            crate::list::card_gap::host(crate::list::card_gap::Host::PresentGate, t_gate);
            PRES_WAIT_TL_NS.fetch_add(t_gate.elapsed().as_nanos() as u64, Ordering::Relaxed);
            crate::pace::add_since(crate::pace::P::PresentGateNs, t_gate);
        }
        // DLSS Frame Generation: CPU spacing (no metering) waits for this
        // present's turn once the card has run its blit (the gate above).
        match &op.pace {
            Some(p) if meter.is_none() => crate::fg::wait_turn(
                p,
                self.present_q.as_ref().map_or(0, |q| q.unissued()),
                || self.present_q.as_ref().is_some_and(|q| q.title_waiting()),
            ),
            Some(_) => {}
            None => crate::fg::unpaced(),
        }
        // The other flips' turn (`present_pace`), no lock held.
        let hold = if op.paced && ready_ns != 0 {
            crate::present_pace::hold(ready_ns)
        } else {
            crate::present_pace::unpaced();
            0
        };
        let sent_last = self.tl[qi].completed(&self.dev).unwrap_or(0);
        note_ahead(
            &PRES_AHEAD,
            self.sent_now[qi]
                .load(Ordering::Acquire)
                .saturating_sub(sent_last),
        );
        // H26: the swapchain's external synchronisation against the flip's
        // acquire (lock order: `swapchain`, then `gfx_queue`).
        let t_sc = std::time::Instant::now();
        let sc = lock(&self.swapchain);
        add_swapchain_lock_ns(t_sc.elapsed().as_nanos() as u64);
        crate::pace::add_since(crate::pace::P::PresLockNs, t_sc);
        let lk = locked.then(|| self.lock_present());
        let t_khr = std::time::Instant::now();
        let call_ns = crate::pace::clock_ns();
        // SAFETY: see above; `op.swapchain` is used under `swapchain`.
        let res = unsafe { fns.queue_present(queue, &info) };
        let back_ns = crate::pace::clock_ns();
        crate::list::card_gap::host(crate::list::card_gap::Host::PresentKhr, t_khr);
        drop(lk);
        crate::cadence::sent(crate::cadence::Sent {
            id: chain.as_ref().map_or(0, |c| c.id()),
            flip: op.flip_ns,
            ready: ready_ns,
            call: call_ns,
            back: back_ns,
            hold,
            paced: op.paced,
        });
        // After `sent`: a held flip's times can be back already. The swapchain
        // is still ours (`sc`).
        if let Some(t) = timing {
            t.poll(op.swapchain, crate::cadence::times);
        }
        drop(sc);
        if let Some(p) = &op.pace {
            let p = if meter.is_none() {
                crate::fg::Pace { batch: 0, ..*p }
            } else {
                *p
            };
            // Pace from `t_khr` (the send time before `vkQueuePresentKHR`),
            // not the return time after it: on Windows/NVIDIA `vkQueuePresentKHR`
            // blocks 3-15 ms on many flips, and pacing from return time adds
            // that block onto every interval, making `vk-present` fall behind
            // the base frame rate and oscillate 12 ms / 25 ms.
            crate::fg::presented(&p, t_khr);
        }
        PRES_KHR_NS.fetch_add(t_khr.elapsed().as_nanos() as u64, Ordering::Relaxed);
        crate::pace::add_since(crate::pace::P::PresKhrNs, t_khr);
        crate::pace::add(crate::pace::P::PresKhrCalls, 1);
        crate::pace::shown();
        let after_khr = self.tl[qi].completed(&self.dev).unwrap_or(0);
        PRES_GPU_DIAG[0].fetch_add(1, Ordering::Relaxed);
        if after_khr > sent_last {
            PRES_GPU_DIAG[2].fetch_add(1, Ordering::Relaxed);
            PRES_GPU_DIAG[3].fetch_add(after_khr - sent_last, Ordering::Relaxed);
        }
        match res {
            Ok(false) => {
                self.flips.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
            Ok(true) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.flips.fetch_add(1, Ordering::Relaxed);
                self.stale.store(true, Ordering::Release);
                Ok(())
            }
            Err(vk::Result::ERROR_DEVICE_LOST) => Err(Error::vk(
                "vkQueuePresentKHR",
                vk::Result::ERROR_DEVICE_LOST,
            )),
            Err(r) => {
                self.flip_errors.fetch_add(1, Ordering::Relaxed);
                self.stale.store(true, Ordering::Release);
                static SAID: std::sync::atomic::AtomicBool =
                    std::sync::atomic::AtomicBool::new(false);
                if !SAID.swap(true, Ordering::Relaxed) {
                    eprintln!("victory-vk: a present failed: {r:?} (said once)");
                }
                Ok(())
            }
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

    /// H29 (`mem::release::bind_after_dma_on`): whether graphics or compute
    /// still has work handed to Vulkan (`sent`) that the card has not
    /// completed (a remap's bind would wait for it).
    /// H30: the graphics and compute values the card has reached, read now
    /// (`vkGetSemaphoreCounterValue`; the cached value on an error): a
    /// narrowed remap wait at or below one is dropped.
    fn done_now(&self) -> [u64; 2] {
        std::array::from_fn(|q| match self.tl[q].completed(&self.dev) {
            Ok(now) => self.done[q].fetch_max(now, Ordering::AcqRel).max(now),
            Err(_) => self.done[q].load(Ordering::Acquire),
        })
    }

    fn card_busy(&self, sent: &[u64; 3]) -> bool {
        (0..2).any(|q| {
            if sent[q] <= self.done[q].load(Ordering::Acquire) {
                return false;
            }
            match self.tl[q].completed(&self.dev) {
                Ok(now) => {
                    self.done[q].fetch_max(now, Ordering::AcqRel);
                    sent[q] > now
                }
                Err(_) => false,
            }
        })
    }

    fn completed(&self) -> Result<GpuEpoch> {
        let mut e = [0; 3];
        for ((v, t), d) in e.iter_mut().zip(&self.tl).zip(&self.done) {
            *v = t.completed(&self.dev)?;
            d.fetch_max(*v, Ordering::AcqRel);
        }
        Ok(GpuEpoch(e))
    }

    /// Blocks until every queue `q` completed `need[q]` (0: nothing): a
    /// command buffer begun without `SIMULTANEOUS_USE` is pending until then
    /// and must not be handed again (`release`). Each value was given to
    /// Vulkan already, so it completes without the title or the submitter.
    fn wait_pending(&self, need: [u64; 3]) -> Result<()> {
        for (q, &v) in need.iter().enumerate() {
            if v == 0 || self.done[q].load(Ordering::Acquire) >= v {
                continue;
            }
            let now = self.tl[q].completed(&self.dev)?;
            self.done[q].fetch_max(now, Ordering::AcqRel);
            if now >= v {
                continue;
            }
            SIM_DIAG[0].fetch_add(1, Ordering::Relaxed);
            SIM_WAIT_Q[q].fetch_add(1, Ordering::Relaxed);
            let t0 = std::time::Instant::now();
            let sems = [self.tl[q].semaphore];
            let vals = [v];
            let info = vk::SemaphoreWaitInfo::default()
                .semaphores(&sems)
                .values(&vals);
            loop {
                // SAFETY: our semaphore; the arrays outlive the call.
                match unsafe { self.dev.device.wait_semaphores(&info, 1_000_000_000) } {
                    Ok(()) => break,
                    Err(vk::Result::TIMEOUT) if t0.elapsed().as_secs() < 30 => {
                        tracing::warn!(
                            queue = q,
                            value = v,
                            waited_ms = t0.elapsed().as_millis() as u64,
                            "vk: still waiting for a pending command buffer (no SIMULTANEOUS_USE)"
                        );
                    }
                    Err(vk::Result::TIMEOUT) => {
                        return Err(Error::Other(format!(
                            "a pending command buffer: queue {q} value {v} not reached in 30 s"
                        )));
                    }
                    Err(r) => return Err(Error::vk("vkWaitSemaphores (pending)", r)),
                }
            }
            self.done[q].fetch_max(v, Ordering::AcqRel);
            SIM_DIAG[1].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        Ok(())
    }

    /// vk-submit-pace ([`submit_max_ahead`]): sleeps while more than `k`
    /// items of queue `qi` are handed to Vulkan and not yet completed, until
    /// at most `VICTORY_VK_SUBMIT_PACE_LOW` % of `k` are (or [`pace_limit_ns`] runs out). Called without
    /// `st`: the watcher, the present thread and other queues go on. Only
    /// values Vulkan has are waited for, so the wait ends by itself; a
    /// failure is left for the caller's next look at the device.
    fn pace(&self, qi: usize) {
        self.pace_to(qi, submit_max_ahead(), pace_low_pct());
    }

    /// [`pace`](Self::pace) with the cap `k` (`0`: none), draining to
    /// `k * low / 100`. Whether it slept.
    fn pace_to(&self, qi: usize, k: u64, low: u64) -> bool {
        if k == 0 {
            return false;
        }
        let sent = self.sent_now[qi].load(Ordering::Acquire);
        if sent.saturating_sub(self.done[qi].load(Ordering::Acquire)) <= k {
            return false;
        }
        let Ok(now) = self.tl[qi].completed(&self.dev) else {
            return false;
        };
        self.done[qi].fetch_max(now, Ordering::AcqRel);
        if sent.saturating_sub(now) <= k {
            return false;
        }
        let target = sent - (k * low / 100).min(k);
        let t0 = std::time::Instant::now();
        let sems = [self.tl[qi].semaphore];
        let vals = [target];
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&vals);
        // SAFETY: our semaphore; the arrays outlive the call.
        match unsafe { self.dev.device.wait_semaphores(&info, pace_limit_ns()) } {
            Ok(()) => {
                self.done[qi].fetch_max(target, Ordering::AcqRel);
            }
            Err(vk::Result::TIMEOUT) => {
                PACE_DIAG[2].fetch_add(1, Ordering::Relaxed);
            }
            Err(_) => {}
        }
        PACE_DIAG[0].fetch_add(1, Ordering::Relaxed);
        PACE_DIAG[1].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        crate::pace::add_since(crate::pace::P::SubmitPaceNs, t0);
        crate::pace::add(crate::pace::P::SubmitPaces, 1);
        true
    }

    /// A scratch pool of queue family `family` (the graphics family; the
    /// copy lane's, Wave 10D; the compute-only family's, Wave 17B): the
    /// family of the [`Lane`] its command buffers go to.
    fn scratch_on(&self, family: u32) -> Result<Scratch> {
        self.scratch.take(family)
    }

    /// H18a: `zero`'s fills, then `copies`, in one command buffer on the
    /// copy lane, in a `vkQueueSubmit2` of its own that waits for the
    /// transfer timeline's previous value (L2) and signals the next one
    /// (taken from `core`, given at once). Under the submitter's lock (the
    /// caller's); takes the copy lane's lock around the driver call. The
    /// scratch pool is the caller's to retire once the value passes.
    ///
    /// H33 (`device::queues::ring_lane_on`, [`Shared::ring_lane`]): on the
    /// ring's own queue and timeline instead, waiting only for the previous
    /// ring DMA (`ring_prev`, the caller's `State::ring_tx`) and signalling
    /// the next ring value; the transfer timeline and `core` are untouched.
    /// The caller then retires the scratch pool at its batch's epoch (that
    /// batch waits for this value). There `transfer` (`core` and what is sent)
    /// may be `None`.
    fn ring_dma(
        &self,
        d: &ash::Device,
        transfer: Option<(&mut Core, &mut [u64; 3])>,
        ring_prev: u64,
        zero: &[(vk::Buffer, u64)],
        copies: &[crate::mem::release::RingCopies],
    ) -> Result<(Scratch, u64)> {
        use crate::submit_core::TRANSFER;
        let ring_lane = self.ring_lane();
        let lane = ring_lane.unwrap_or_else(|| self.lane(TRANSFER, true));
        let mut sc = self.scratch_on(lane.family)?;
        let cb = sc.next(d)?;
        // H28: the DMA on the card timeline (window only).
        let span = crate::list::card_gap::begin(
            d,
            cb,
            lane.family,
            crate::list::card_gap::Kind::RingDma,
            TRANSFER,
            transfer.as_ref().map_or(0, |(_, sent)| {
                sent[TRANSFER].saturating_sub(self.done[TRANSFER].load(Ordering::Acquire))
            }),
        );
        for &(buf, len) in zero {
            // SAFETY: recording; a live buffer of the copy lane's family.
            unsafe { d.cmd_fill_buffer(cb, buf, 0, len, 0) };
        }
        if !zero.is_empty() {
            // The fills before the copies over them (same command buffer).
            barrier(
                d,
                cb,
                (
                    vk::PipelineStageFlags2::ALL_TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                ),
                (
                    vk::PipelineStageFlags2::ALL_TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                ),
            );
            RING_TX_DIAG[1].fetch_add(zero.len() as u64, Ordering::Relaxed);
        }
        for c in copies.iter().filter(|c| !c.regions.is_empty()) {
            // SAFETY: recording; both buffers live and shared with the copy
            // lane's family (`RingVram::new`, `sparse::fill_lane`).
            unsafe { d.cmd_copy_buffer(cb, c.src, c.dst, &c.regions) };
            RING_TX_DIAG[0].fetch_add(1, Ordering::Relaxed);
            RING_TX_DIAG[3].fetch_add(c.regions.len() as u64, Ordering::Relaxed);
        }
        crate::list::card_gap::end(d, cb, span);
        end(d, cb)?;
        {
            use crate::list::card_gap::{note_signal, waits::Lane as L};
            match (&ring_lane, &transfer) {
                (None, Some((core, _))) => {
                    // `core.transfer_value()` below: the next one.
                    note_signal(cb, L::Title(2), core.reserved(TRANSFER) + 1)
                }
                _ => note_signal(cb, L::Ring, ring_prev + 1),
            }
        }
        // H33: the ring lane, behind the previous ring DMA only.
        if let (Some(lane), Some(rt)) = (ring_lane, self.ring_tl.as_ref()) {
            let value = ring_prev + 1;
            let infos = self.one_info((rt.semaphore, ring_prev), cb, value);
            // The ring queue, under its lock (and the submitter's, or in FIFO
            // order on `vk-qsub`); the wait is on the ring value handed just
            // before this one, so it is in Vulkan's hands (or ahead in the
            // FIFO). The command buffer stays alive until the batch that
            // waits on `value` passes (the caller retires its pool there).
            let t_sub = std::time::Instant::now();
            self.submit_or_queue(lane, infos, "vkQueueSubmit2 (ring dma, ring lane)", false)?;
            HOOK_SPLIT_NS[HS_DMA].fetch_add(t_sub.elapsed().as_nanos() as u64, Ordering::Relaxed);
            RING_TX_DIAG[4].fetch_add(1, Ordering::Relaxed);
            return Ok((sc, value));
        }
        let Some((core, sent)) = transfer else {
            return Err(Error::Other("a ring DMA with no lane to go to".into()));
        };
        let t = {
            let mut r = lock(&self.reserved_now);
            let t = core.transfer_value();
            r[TRANSFER] = core.reserved(TRANSFER);
            t
        };
        debug_assert!(
            t.prev <= sent[TRANSFER],
            "a wait on transfer value {}, beyond what Vulkan has there ({})",
            t.prev,
            sent[TRANSFER]
        );
        let infos = self.one_info((self.tl[TRANSFER].semaphore, t.prev), cb, t.value);
        // The copy lane, under its lock (and the submitter's, or in FIFO
        // order on `vk-qsub`, H24); the command buffer is ended and alive
        // until `t.value` passes (the caller retires its pool there); the
        // wait is on a value given before it (L2).
        let t_sub = std::time::Instant::now();
        self.submit_or_queue(lane, infos, "vkQueueSubmit2 (ring dma)", false)?;
        HOOK_SPLIT_NS[HS_DMA].fetch_add(t_sub.elapsed().as_nanos() as u64, Ordering::Relaxed);
        sent[TRANSFER] = t.value;
        Ok((sc, t.value))
    }

    /// The merged runs' barrier command buffer ([`MergeBar`]), made once:
    /// `ALL_COMMANDS`/`MEMORY_WRITE` -> `ALL_COMMANDS`/`MEMORY_READ |
    /// MEMORY_WRITE`, begun `SIMULTANEOUS_USE` so any number of pending
    /// submissions (on any queue of `family`) may carry it, several times
    /// each. `None` if it could not be made (the caller does not merge).
    fn merge_bar(&self, family: u32) -> Option<vk::CommandBuffer> {
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        let slot = usize::from(family != self.queues.family);
        let made = self.merge_bar[slot].get_or_init(|| {
            let d = &self.dev.device;
            let ci = vk::CommandPoolCreateInfo::default().queue_family_index(family);
            // SAFETY: valid create info; destroyed by `Submitter::destroy`.
            let pool = unsafe { d.create_command_pool(&ci, None) }.ok()?;
            let make = || -> Result<vk::CommandBuffer> {
                let ai = vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1);
                // SAFETY: our pool, used here once.
                let cb = unsafe { d.allocate_command_buffers(&ai) }
                    .map_err(|r| Error::vk("vkAllocateCommandBuffers (merge barrier)", r))?[0];
                let bi = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE);
                // SAFETY: fresh.
                unsafe { d.begin_command_buffer(cb, &bi) }
                    .map_err(|r| Error::vk("vkBeginCommandBuffer (merge barrier)", r))?;
                barrier(
                    d,
                    cb,
                    (S::ALL_COMMANDS, A::MEMORY_WRITE),
                    (S::ALL_COMMANDS, A::MEMORY_READ | A::MEMORY_WRITE),
                );
                end(d, cb)?;
                Ok(cb)
            };
            match make() {
                Ok(cb) => Some((pool, cb)),
                Err(e) => {
                    tracing::warn!(error = %e, "vk: no merge barrier; submit infos stay unmerged");
                    // SAFETY: nothing of it was submitted.
                    unsafe { d.destroy_command_pool(pool, None) };
                    None
                }
            }
        });
        made.map(|(_, cb)| cb)
    }

    fn retire_scratch(&self, s: Scratch, after: GpuEpoch) {
        self.retire
            .push(after, Retired::Pool(self.scratch.clone(), s));
    }

    fn now_ms(&self) -> u64 {
        self.t0.elapsed().as_millis() as u64
    }

    /// Whether a wait is met in memory now. Address 0, and memory that
    /// can't be read, count as met (the D3D12 path, `ValueWait::holds`);
    /// a fence's address reads its slot (L6c).
    fn met(&self, c: &Cond) -> bool {
        match *c {
            Cond::Title(w) => {
                let mut raw = [0u8; 8];
                let n = if w.wide { 8 } else { 4 };
                if w.address == 0 {
                    return true;
                }
                let read = self.slab.read_at(w.address, &mut raw[..n])
                    || (self.read)(w.address, &mut raw[..n]);
                !read || holds(&w, u64::from_le_bytes(raw))
            }
            Cond::Fence { slot, value } => slot.value() >= value,
            Cond::Done { queue, value } => self.done[queue].load(Ordering::Acquire) >= value,
        }
    }

    /// Pump hold (`submit_hold`): why the flush job's pump must go now, or
    /// `None` to hold it.
    fn hold_deny(&self, st: &State) -> Option<crate::submit_hold::Deny> {
        use crate::submit_hold::{Deny, Look};
        if st.failed.is_some() {
            return Some(Deny::Off);
        }
        let mut present_held = false;
        let mut waited_signal = false;
        for it in st.core.held_items() {
            match it.work {
                Work::Present { .. } => present_held = true,
                Work::Signal { slot, value } => {
                    waited_signal |= st.waiters.iter().any(|w| {
                        w.slot.id == slot.id
                            && w.slot.generation == slot.generation
                            && w.value <= value
                    });
                }
                _ => {}
            }
        }
        if !waited_signal {
            thread_local! {
                static WORDS: std::cell::RefCell<Vec<usize>> =
                    const { std::cell::RefCell::new(Vec::new()) };
            }
            waited_signal = WORDS.with_borrow_mut(|words| {
                words.clear();
                words.extend(st.core.held_items().filter_map(|it| match it.work {
                    Work::Signal { slot, .. } => Some(slot.cpu as usize),
                    _ => None,
                }));
                !words.is_empty() && crate::submit_hold::title_sleeps_on(words)
            });
        }
        let done: [u64; 3] = std::array::from_fn(|q| self.done[q].load(Ordering::Acquire));
        let look = Look {
            backlog_ns: crate::submit_hold::backlog_ns(&st.sent, &done),
            present_held,
            waited_signal,
            deadline_passed: st
                .hold_until
                .is_some_and(|d| std::time::Instant::now() >= d),
        };
        crate::submit_hold::decide(&look, crate::submit_hold::hold_ns())
    }

    /// Gives every queue's releasable head items to Vulkan, until nothing
    /// moves. Returns any `PresentOp`s to flip *after* dropping `st` via
    /// [`flip_presents`](Self::flip_presents). A failure is kept: every later
    /// call returns it.
    fn pump(&self, st: &mut State) -> Result<Vec<(usize, crate::device::present::PresentOp)>> {
        let r = self.pump_out(st);
        // Whether or not it went well: what was handed out is on its way.
        if let Some(mem) = self.mem.as_ref().filter(|_| !st.owed.is_empty()) {
            let t = std::time::Instant::now();
            self.pay_stamps(st, mem);
            use crate::list::card_gap::sub;
            sub::note(sub::Sub::Release, "stamp", t, std::time::Instant::now());
        }
        r
    }

    fn pump_out(&self, st: &mut State) -> Result<Vec<(usize, crate::device::present::PresentOp)>> {
        crate::pipe::phase(crate::pipe::Phase::Pump);
        // Whoever pumps hands out what a hold kept back.
        st.hold_until = None;
        if let Some(from) = st.hold_from.take() {
            crate::submit_hold::note_latency(from.elapsed().as_nanos() as u64);
        }
        if let Some(pq) = &self.present_q
            && let Some(e) = pq.take_failed()
        {
            st.failed.get_or_insert(e);
        }
        self.fold_qsub_failed(st);
        let r = self.pump_batches(st);
        self.publish_held(st);
        match (&self.present_q, &self.qsub, r) {
            // H24: behind their blits' submissions in the `vk-qsub` FIFO,
            // which hands them to the `vk-present` thread in this order.
            // H26: announced now, so the title's hand-off counts them.
            (Some(pq), Some(q), Ok(flips)) => {
                for (qi, op) in flips {
                    pq.announce();
                    q.push(QsubJob::Flip(FlipTicket {
                        qi,
                        op,
                        pq: Some(pq.clone()),
                    }));
                }
                Ok(Vec::new())
            }
            // T1.4: queued here, under `st`, so presents keep release order
            // whichever thread pumped; the callers' `flip_presents` gets none.
            (Some(pq), None, Ok(flips)) => {
                for f in flips {
                    pq.push(f);
                }
                Ok(Vec::new())
            }
            // No present thread: the caller presents after dropping `st`, so
            // the blits must be in Vulkan's hands first.
            (None, Some(_), Ok(flips)) => {
                if !flips.is_empty() {
                    self.qsub_drain(crate::submit_qsub::DS_PUMP);
                    self.fold_qsub_failed(st);
                    if let Some(e) = &st.failed {
                        return Err(Error::Other(format!("an earlier submission failed: {e}")));
                    }
                }
                Ok(flips)
            }
            (_, _, r) => r,
        }
    }

    /// T1.4: every queued present issued and returned (a no-op with the
    /// thread off). Call under `st` (no new pushes) and before taking
    /// `gfx_queue` (the thread needs it).
    fn drain_presents(&self) {
        // H24: first the flips still in the `vk-qsub` FIFO (and the
        // submissions ahead of them), so every flip pushed is in the present
        // thread's queue.
        self.qsub_drain(crate::submit_qsub::DS_PRESENTS);
        if let Some(pq) = &self.present_q {
            pq.drain();
        }
    }

    fn pump_batches(
        &self,
        st: &mut State,
    ) -> Result<Vec<(usize, crate::device::present::PresentOp)>> {
        self.check(st)?;
        let batches = st.core.pump(&mut |c| self.met(c));
        // One memory half per pump (`VICTORY_VK_PUMP_MEM`): planned before any
        // batch goes out, while every list of the pump is still known.
        let (batches, merged) = if self.mem.is_some() {
            pump_mem::plan(batches, |id| st.core.list_last(id))
        } else {
            (batches, None)
        };
        // The lead's prepared memory half, claimed once the pump is out.
        let mut lead: Option<(Prepared, Option<PrepPoint>)> = None;
        let mut flips = Vec::new();
        let mut r = Ok(());
        // Wave 50: track the timeline value of the batch that hashed & pushed
        // `carry.hot` on each queue during this `pump_batches` call. A later
        // batch in the same call may skip re-hashing `carry.hot` ONLY if it
        // runs on the same queue (submission-ordered after the flushed batch)
        // OR explicitly waits on a timeline value `>= hot_flushed_val[wq]`
        // (guaranteed ordered after that queue's staging copies on the GPU).
        static SKIP_HOT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let skip_hot_on = *SKIP_HOT
            .get_or_init(|| std::env::var("VICTORY_VK_SKIP_HOT").map_or(true, |v| v != "0"));
        let mut hot_flushed_val = [0u64; 3];
        let mut ring_flushed_val = [0u64; 3];
        // H18a: with the ring's DMA on the copy lane, one ring sync a pump,
        // whatever the queue. Every batch of this pump was ready before it
        // began (its title writes, its met waits), so before the first
        // batch's `GetWriteWatch`; and every batch waits for the last ring
        // DMA on the transfer timeline (`State::ring_tx`), not on the queue
        // that carried it.
        let ring_lane = ring_on_copy_lane(&self.dev);
        let mut ring_synced = false;
        for (bi, b) in batches.into_iter().enumerate() {
            if r.is_ok() {
                let qi = b.qi;
                let last_val = b.items.last().map_or(0, |p| p.item.value);
                let first_wait = b.items.first().and_then(|p| p.wait);
                let wait_flushed = first_wait.is_some_and(|(wq, v)| {
                    let fv = hot_flushed_val[wq];
                    fv != 0 && v >= fv
                });
                let ring_wait_flushed = first_wait.is_some_and(|(wq, v)| {
                    let fv = ring_flushed_val[wq];
                    fv != 0 && v >= fv
                });
                let skip_hot = skip_hot_on && (hot_flushed_val[qi] != 0 || wait_flushed);
                let skip_ring =
                    ring_flushed_val[qi] != 0 || ring_wait_flushed || (ring_lane && ring_synced);
                let mode = match &merged {
                    Some(m) if bi == m.lead => MemMode::Lead(&m.lists),
                    Some(m) if bi > m.lead => MemMode::Follow {
                        lead: lead.as_ref().and_then(|l| l.1),
                        binds: lead.as_ref().and_then(|l| {
                            use crate::list::card_gap::waits::Tag;
                            let v = l.0.binds_at?;
                            Some(match l.0.binds_sent {
                                Some((s, what)) if s == v => (v, Tag::bind(what)),
                                _ => (v, Tag::SparseHeld),
                            })
                        }),
                    },
                    _ => MemMode::PerBatch,
                };
                match self.release(st, b, skip_hot, skip_ring, mode) {
                    Ok((mut ops, did_mem, led)) => {
                        if did_mem && !skip_ring && last_val != 0 {
                            ring_flushed_val[qi] = last_val;
                        }
                        ring_synced |= did_mem && !skip_ring;
                        if did_mem && !skip_hot && last_val != 0 {
                            hot_flushed_val[qi] = last_val;
                        }
                        if led.is_some() {
                            lead = led;
                        }
                        flips.append(&mut ops);
                    }
                    Err(e) => r = Err(e),
                }
            }
        }
        // The merged memory half's claims and commits, once every batch of the
        // pump is given to Vulkan: the claim covers each queue's lists up to
        // their last reserved value, the commit everything handed.
        if r.is_ok()
            && let (Some((p, _)), Some(m), Some(mem)) = (lead, &merged, &self.mem)
        {
            let handed = st.core.handed();
            let claim_at = GpuEpoch(std::array::from_fn(|q| m.claim_to[q].max(handed[q])));
            let commit_at = GpuEpoch(handed);
            let t_after = std::time::Instant::now();
            crate::pipe::phase(crate::pipe::Phase::After);
            mem.after(p, &[], claim_at, commit_at, &self.retire);
            SUBMIT_SUB_NS[2].fetch_add(t_after.elapsed().as_nanos() as u64, Ordering::Relaxed);
            maybe_log_submit_sub();
        }
        if let Err(e) = &r {
            st.failed.get_or_insert_with(|| e.to_string());
        }
        r.map(|()| flips)
    }

    /// Runs `vkQueuePresentKHR` for flips collected by [`pump`](Self::pump),
    /// with `self.st` already dropped (holding only the leaf `gfx_queue` lock).
    fn flip_presents(&self, ops: Vec<(usize, crate::device::present::PresentOp)>) -> Result<()> {
        if ops.is_empty() {
            return Ok(());
        }
        crate::pipe::phase(crate::pipe::Phase::FlipPresents);
        for (qi, op) in ops {
            // The queue's locks around the driver call only (`queue_present`).
            if let Err(e) = self.queue_present(qi, &op) {
                lock(&self.st).failed.get_or_insert_with(|| e.to_string());
                return Err(e);
            }
        }
        Ok(())
    }

    /// Stamps what the batches handed out may touch ([`stamps_after_on`]).
    fn pay_stamps(&self, st: &mut State, mem: &MemRelease) {
        use crate::mem::release::stamps::{last_on, stamped_later};
        let sent = [st.sent[0], st.sent[1]];
        let mut owed = std::mem::take(&mut st.owed);
        let last = last_on();
        for i in 0..owed.len() {
            let own = &mut std::mem::take(&mut owed[i].own);
            let (o, after) = (&owed[i], &owed[i + 1..]);
            debug_assert!(after.iter().all(|a| a.q != o.q || a.v > o.v));
            let has =
                |l: &Executable, of: &OwedStamps| of.lists.iter().any(|m| Arc::ptr_eq(&m.0, &l.0));
            // (A list whose segments wait for another queue is in several.)
            let later =
                |l: &Executable| last && stamped_later(o.q, after.iter().map(|a| (a.q, has(l, a))));
            let mut lists: Vec<&Recorded> = std::mem::take(&mut st.spare_refs);
            lists.extend((o.lists.iter()).filter(|l| !later(l)).map(Executable::rec));
            #[cfg(test)]
            PAID.with_borrow_mut(|p| p.push((o.q, o.v, sent, lists.len())));
            mem.stamp_batch(o.q, o.v, own, &lists, sent);
            st.spare_refs = reuse_vec(lists);
        }
        // Its memory, and that of its lists, for the next pump's.
        for mut o in owed.drain(..) {
            o.lists.clear();
            if st.spare_lists.len() < SPARE_LISTS {
                st.spare_lists.push(o.lists);
            }
        }
        st.owed = owed;
    }

    /// Stores each queue's "holds title work" for `SubmitHandle::held`.
    fn publish_held(&self, st: &State) {
        for (qi, f) in self.held_now.iter().enumerate() {
            f.store(st.core.held(qi) > 0, Ordering::Release);
            self.sent_now[qi].store(st.sent[qi], Ordering::Release);
        }
    }

    /// [`given`] for bind value `v`.
    fn given_bind(&self, st: &State, v: u64) {
        if self.bind_tl.is_some() {
            debug_assert!(
                v <= st.bind_tx,
                "a wait on bind value {v}, beyond what Vulkan has there ({})",
                st.bind_tx
            );
        } else {
            given(st, crate::submit_core::TRANSFER, v);
        }
    }

    /// The semaphore a [`PrepPoint`] is on (H17a).
    fn point_sem(&self, p: PrepPoint) -> vk::Semaphore {
        if p.pre {
            self.pre_tl[p.q].semaphore
        } else {
            self.tl[p.q].semaphore
        }
    }

    /// Hands one planned batch (the head items of queue `b.qi`, in order;
    /// only the first can wait on a timeline) to Vulkan in one
    /// `vkQueueSubmit2`. The first submit info carries the release's prelude
    /// (the memory half for every list with a segment here, the glue's
    /// uploads, the creation prelude); a list starting here gets its hoisted
    /// clamps at the front of its own info, behind everything before it
    /// (L3); each info signals its item's value. H17a (`prelude_signal`):
    /// when another queue waits on the prelude, it goes in an info of its
    /// own ahead of the first item's, with that item's timeline waits,
    /// signalling the queue's prelude timeline.
    #[allow(clippy::type_complexity)]
    fn release(
        &self,
        st: &mut State,
        b: Batch,
        skip_hot: bool,
        skip_ring: bool,
        mode: MemMode<'_>,
    ) -> Result<(
        Vec<(usize, crate::device::present::PresentOp)>,
        bool,
        Option<(Prepared, Option<PrepPoint>)>,
    )> {
        use crate::list::card_gap as cg;
        use cg::waits::Lane as L;
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        let t_release = std::time::Instant::now();
        let mut laps = cg::sub::Laps::new();
        let qi = b.qi;
        let dev: &Device = &self.dev;
        let d = &dev.device;
        // H28: items in flight on this queue's timeline now (the card
        // timeline's `ahead`; 0: the queue ran dry before this batch).
        let ahead = if cg::active() {
            st.sent[qi].saturating_sub(self.done[qi].load(Ordering::Acquire))
        } else {
            0
        };
        // (An error on the way drops them: the submitter has failed for good.)
        let ReleaseSpare {
            mut seen,
            refs: mut spare_refs,
            mut sig_runs,
            mut extra,
            items: mut built,
            mut pre_waits,
            mut tags,
            mut bar,
            mut groups,
            mut chunk_at,
            mut batch_cbs,
            mut ring_dma,
        } = std::mem::take(&mut st.spare);
        for p in &b.items {
            if let Work::Segment { list, .. } = p.item.work
                && !seen.contains(&list)
            {
                seen.push(list);
            }
        }
        // The lists the memory half runs for: this batch's, every list of the
        // pump for its lead, none for a follower (the lead ran it).
        let mem_lists: &[u64] = match mode {
            MemMode::PerBatch => &seen,
            MemMode::Lead(all) => all,
            MemMode::Follow { .. } => &[],
        };
        let frame = mem_lists
            .iter()
            .map(|id| st.lists[id].frame)
            .max()
            .unwrap_or(0);
        // Wave 17B: the prelude and the items' own command buffers come from
        // a pool of the family of the queue they go to (title work: never
        // the copy lane), and under `async_compute` the compute timeline's
        // prelude records only what that family can run.
        let lane_family = self.lane(qi, false).family;
        let compute_only = lane_family != self.queues.family;
        let mut sc = self.scratch_on(lane_family)?;
        let pre = sc.next(d)?;
        let pre_span = cg::begin(d, pre, lane_family, cg::Kind::Prelude, qi, ahead);
        // The steps dump (`list::card_time`): what each part of the prelude
        // took on the card and how much it did.
        let dump = cg::active() && crate::list::card_time::dumps();
        let part = |what: &'static str, n: [usize; 3]| {
            if dump {
                barrier(
                    d,
                    pre,
                    (S::ALL_COMMANDS, A::MEMORY_WRITE),
                    (S::ALL_COMMANDS, A::MEMORY_READ | A::MEMORY_WRITE),
                );
                let n = [qi as u32, n[0] as u32, n[1] as u32, n[2] as u32];
                crate::list::card_time::rt_stamp(d, pre, what, n);
            }
        };
        part("pre:begin", [0; 3]);
        laps.lap("open");
        let mut binds_at = None;
        let mut prepared = None;
        let mut prep_wrote = false;
        // Whether the prelude has a command in it (the steps dump's stamps
        // count).
        let mut recorded = dump;
        // H18a: `ring_dma` gets the copy lane's scratch pool and the transfer
        // value of this release's ring DMA, if it makes one.
        // (Two: one before the memory half, and the hook's, for a ring made
        // meanwhile.)
        // The memory half runs for every released segment's list (L4): a
        // later segment pushes the CPU writes made while it was held, and
        // claims again.
        if let Some(mem) = &self.mem
            && !mem_lists.is_empty()
        {
            // This half may flush binds.
            self.pay_stamps(st, mem);
            laps.lap("stamp");
            let ww_need = st.ww_seq_max;
            let State {
                core,
                lists,
                sent,
                ring_tx,
                bind_tx,
                bind_probes,
                ..
            } = &mut *st;
            debug_assert!(
                sent[qi] < b.items[0].item.value,
                "this batch is not given to Vulkan yet"
            );
            let mut refs: Vec<&Recorded> = std::mem::take(&mut spare_refs);
            refs.extend(mem_lists.iter().map(|id| lists[id].rec.rec()));
            // H24 Cut 1: the ring's write-watch drain starts now, on the
            // glue's helper, beside the memory half below (only when this
            // release syncs the ring; told either way). H26: unless one
            // that covers every list of this pump was started already,
            // when the flush went to the pipe (`RingPrefetch::Early`).
            if let Some(kick) = RING_PREFETCH_HOOK.get() {
                kick(RingPrefetch::Release {
                    want: !skip_ring,
                    need: ww_need,
                });
            }
            // The ring's DMA first ([`ring_early_on`]). Its zero fill is taken
            // after the copies: a ring they are for was queued for it before.
            let mut ring_early = false;
            let ring_take = (!skip_ring && ring_early_on() && ring_on_copy_lane(dev))
                .then(|| RING_EARLY_HOOK.get())
                .flatten();
            // The hot units' hash beside it (`release::hot_early`).
            let hot = (ring_take.is_some() && !skip_hot)
                .then(|| crate::mem::release::hot_early::start(mem.engine()))
                .flatten();
            laps.lap("kick");
            // Takes the ring's copies and sends their DMA: whether it was not
            // too soon, and the DMA's pool and value.
            let sync_ring = |take: fn(usize) -> RingEarly,
                             transfer: Option<(&mut Core, &mut [u64; 3])>,
                             ring_tx: &mut u64,
                             dma: &mut Vec<(Scratch, u64)>|
             -> Result<bool> {
                let t = std::time::Instant::now();
                let took = take(qi);
                cg::sub::note(
                    cg::sub::Sub::Hook,
                    "ring_take",
                    t,
                    std::time::Instant::now(),
                );
                let RingEarly::Taken(copies) = took else {
                    return Ok(false);
                };
                let zero = crate::mem::host_import::take_ring_zero();
                if !zero.is_empty() || copies.is_some() {
                    let t_dma = std::time::Instant::now();
                    let (tsc, v) =
                        self.ring_dma(d, transfer, *ring_tx, &zero, copies.as_slice())?;
                    *ring_tx = v;
                    dma.push((tsc, v));
                    cg::host(cg::Host::RingEarly, t_dma);
                }
                Ok(true)
            };
            // The drain is still under way: the memory half goes on beside it.
            let ready = RING_READY_HOOK
                .get()
                .filter(|_| ring_overlap_on() && self.ring_lane().is_some());
            let mut beside = ring_take.zip(ready).filter(|(_, ready)| !ready());
            if let Some(take) = ring_take.filter(|_| beside.is_none()) {
                ring_early = sync_ring(*take, Some((core, sent)), ring_tx, &mut ring_dma)?;
            }
            laps.skip();
            // The binds are flushed inside `before`, always signalling
            // (agreed 12-02), so the value is handed as soon as it is given.
            let given = *sent;
            // `VICTORY_VK_QSUB_BINDS`: the bind goes into the `vk-qsub` FIFO
            // behind every submission `given` counts (FIFO order is the
            // drain's guarantee), and `vkQueueBindSparse` runs there.
            let qbinds = self.qsub_binds();
            mem.note_lanes(crate::mem::sparse::hold::Lanes {
                done: self.done_now(),
                items: given[2],
                items_done: self.done[2].load(Ordering::Acquire),
                binds_done: self.binds_done(),
            });
            // (A DMA beside the memory half is on its own lane.)
            let ring_first = ring_early || beside.is_some();
            // The ring's DMA between two steps of the memory half: on its own
            // lane it touches neither `core` nor `sent`.
            let mut ring_failed = None;
            let mut between = || {
                let Some((take, _)) = beside.filter(|(_, ready)| ready()) else {
                    return;
                };
                beside = None;
                match sync_ring(*take, None, ring_tx, &mut ring_dma) {
                    Ok(took) => ring_early = took,
                    Err(e) => ring_failed = Some(e),
                }
            };
            let mut reserve = || {
                // H24: the bind goes to the transfer queue directly, waiting
                // on `given` and the transfer timeline's previous value:
                // every queued submission first, so those are in Vulkan's
                // hands (no wait before its signal). Called only when binds
                // are pending: the release's, then held ones behind them.
                if !qbinds {
                    self.qsub_drain_bind();
                }
                // What Vulkan has (never this batch: it waits on the bind).
                self.bind_slot(core, bind_tx, given)
            };
            // H29: a remap's bind after this release's ring DMA, while the
            // card has work to drain (`bind_after_dma_on`). A DMA sent already
            // (`ring_early_on`) has the bind behind it as it is.
            // Not on a queue of their own, where no bind holds the DMA up: they
            // go as soon as they are known (`bind_early_on`), in the FIFO if
            // that is where binds go (`reserve` has drained it if not).
            let send = |call: crate::mem::sparse::BindCall| {
                if qbinds {
                    self.post_bind(call)
                } else {
                    call.call(&self.dev)
                }
            };
            let early = crate::mem::release::bind_early_on() && self.bind_lane().is_some();
            let opts = crate::mem::release::BeforeOpts {
                skip_hot,
                defer_remap_flush: !early
                    && !ring_first
                    && crate::mem::release::bind_after_dma_on()
                    && self.card_busy(&given),
                early: early.then_some(&send),
                hot,
                fill_lane: self.ring_lane().is_some(),
                between: Some(&mut between),
            };
            laps.lap("lanes");
            let t_before = std::time::Instant::now();
            let r = if qbinds {
                crate::mem::sparse::with_bind_outbox(|| {
                    mem.before_opts(dev, &refs, frame, opts, &mut reserve)
                })
            } else {
                mem.before_opts(dev, &refs, frame, opts, &mut reserve)
            };
            spare_refs = reuse_vec(refs);
            // Queued even when `before` failed: its value is reserved.
            let posted = self.post_binds();
            let mut p = r?;
            posted?;
            if let Some(e) = ring_failed {
                return Err(e);
            }
            cg::host(cg::Host::MemBefore, t_before);
            laps.skip();
            p.skip_ring_sync = skip_ring || ring_early;
            p.queue_idx = qi as u8;
            p.ring_transfer = ring_on_copy_lane(dev);
            if let Some(v) = p.binds_last {
                // The bind went to Vulkan inside `before`.
                if self.bind_tl.is_none() {
                    sent[2] = v;
                }
                self.bind_probe(bind_tx, bind_probes, v)?;
            }
            // Before anything else on the ring's lane: they run while the bind
            // lands (`sparse::fill_lane`), and this batch waits for both.
            if !p.fill_dma.is_empty() {
                let (tsc, v) = self.ring_dma(d, None, *ring_tx, &[], &p.fill_dma)?;
                *ring_tx = v;
                ring_dma.push((tsc, v));
            }
            mem.record(d, pre, &p);
            if dump {
                part("pre:mem", p.pushed());
            }
            prep_wrote |= mem.writes_anything(&p);
            recorded |= prep_wrote || p.reads_card();
            // WP-M20b: the creation prelude (each new image's UNDEFINED ->
            // GENERAL transition and zero fill) goes before the hook's
            // uploads. A texture is marked whole at its create, so the hook
            // of the very release that first uses it uploads it: recorded
            // before the transition it is an upload to an UNDEFINED image,
            // and the zero fill after it would wipe it. A texture marked in
            // this release was created before the plan drained its mark, so
            // its prelude item is in what this records.
            let made = if dump { self.prelude.pending() } else { 0 };
            let made_any = self.prelude.record_any_on(d, pre, compute_only);
            recorded |= made_any;
            prep_wrote |= made_any;
            part("pre:create", [made, 0, 0]);
            laps.lap("record");
            let t_hook = std::time::Instant::now();
            if let Some(h) = self.on_release.get() {
                let before = p.uploads.len();
                crate::pipe::phase(crate::pipe::Phase::HookBegin);
                // Wave 17B: depth uploads wait for a graphics-family prelude
                // (`tex::compute_prelude`); the hook runs under `st`, one at
                // a time.
                crate::tex::set_compute_prelude(compute_only);
                h(d, pre, &mut p);
                crate::tex::set_compute_prelude(false);
                crate::pipe::phase(crate::pipe::Phase::HookEnd);
                let wrote = p.wrote || p.uploads.len() != before;
                recorded |= wrote;
                prep_wrote |= wrote || !p.dirty_textures.is_empty();
                part(
                    "pre:hook",
                    [p.uploads.len() - before, p.dirty_textures.len(), 0],
                );
            }
            // H18a: the hook's ring DMA (and a VRAM ring's first zero fill)
            // on the copy lane, ahead of this batch (`ring_transfer_on`).
            let zero = crate::mem::host_import::take_ring_zero();
            let copies = p.ring_copies.take();
            if !zero.is_empty() || copies.is_some() {
                let (tsc, v) =
                    self.ring_dma(d, Some((core, sent)), *ring_tx, &zero, copies.as_slice())?;
                *ring_tx = v;
                ring_dma.push((tsc, v));
            }
            // H29: the remap binds `before` left queued, now behind the ring
            // DMA on the transfer timeline and ahead of this batch (its waits
            // are built below from `binds_at`).
            let deferred = {
                let given = *sent;
                let mut reserve = || {
                    // As above: every queued submission first (the ring DMA
                    // just pushed among them), then the bind on the transfer
                    // queue, waiting on what Vulkan has (or, with
                    // `VICTORY_VK_QSUB_BINDS`, behind them in the FIFO).
                    if !qbinds {
                        self.qsub_drain_bind();
                    }
                    self.bind_slot(core, bind_tx, given)
                };
                let before = p.binds_last;
                let r = if qbinds {
                    crate::mem::sparse::with_bind_outbox(|| {
                        mem.flush_deferred(dev, &mut p, &mut reserve)
                    })
                } else {
                    mem.flush_deferred(dev, &mut p, &mut reserve)
                };
                let posted = self.post_binds();
                r?;
                posted?;
                p.binds_last != before
            };
            if let Some(v) = p.binds_last.filter(|_| deferred) {
                if self.bind_tl.is_none() {
                    sent[2] = sent[2].max(v);
                }
                self.bind_probe(bind_tx, bind_probes, v)?;
            }
            SUBMIT_SUB_NS[0].fetch_add(t_hook.elapsed().as_nanos() as u64, Ordering::Relaxed);
            crate::pace::add_since(crate::pace::P::ReleaseHookNs, t_hook);
            cg::host(cg::Host::Hook, t_hook);
            laps.skip();
            binds_at = p.binds_at;
            prepared = Some(p);
        }
        let ring_made = !ring_dma.is_empty();
        // H33: a ring-lane DMA's pool, retired once this batch passes (its
        // first item waits for the DMA's ring value, below).
        if self.ring_tl.is_none() {
            for (tsc, v) in ring_dma.drain(..) {
                self.retire_scratch(tsc, epoch_with(st, crate::submit_core::TRANSFER, v));
            }
        }
        // Not a repeat of the record before the hook: this takes what was
        // added since (images made on other title threads while the memory
        // half ran, or by the hook itself), so those wait no further batch.
        // With nothing new it returns at once.
        let made = if dump { self.prelude.pending() } else { 0 };
        let made_any = self.prelude.record_any_on(d, pre, compute_only);
        recorded |= made_any;
        prep_wrote |= made_any;
        part("pre:create2", [made, 0, 0]);
        // B4: the view heap's card writes pushed so far (every list of this
        // batch was synced before it was executed), before the lists; other
        // queues' next batches wait on this prelude (`prep_wrote`).
        if let Some(g) = self.gpu_desc.get() {
            let heap = g.record(pre, qi as u32, b.items[0].item.value);
            recorded |= heap;
            prep_wrote |= heap;
            part("pre:heap", [0; 3]);
        }
        // T2.5: texture uploads the hook served from the BCPack decoder's
        // slab (`crate::produced`) wait for the decoder's batch that wrote
        // what they read (its own timeline, on the background queue; a
        // value Vulkan has: inserted after its submit, so no cycle).
        let decoded_wait = crate::produced::take_upload_wait();
        // vk-w24a: the texture-header flush for this batch's lists (a bind
        // and a no-op dispatch, so the driver validates it), recorded last
        // (after every view their sync made) and run before them on this
        // queue (`desc::tic_flush::carrier_on`). None when no view was made
        // since this queue's last one: that one ran before this batch.
        if let (Some(&(addrs, layout, noop)), Some(dbuf)) =
            (self.header_carrier.get(), dev.dbuf.as_ref())
            && crate::desc::tic_flush::carrier_on()
        {
            let made = crate::desc::cache::VIEWS_MADE.load(Ordering::SeqCst);
            if self.carrier_seen[qi].swap(made, Ordering::Relaxed) != made {
                crate::desc::tic_flush::record_carrier(dbuf, d, pre, &addrs, layout, noop);
                recorded = true;
            } else {
                crate::desc::tic_flush::note_carrier_skipped();
            }
        }
        part("pre:carrier", [0; 3]);
        let timed = pre_span.is_some();
        cg::end(d, pre, pre_span);
        end(d, pre)?;
        // An empty prelude is left out, and no queue waits for it. (One that the
        // card timeline times has its stamps in it.)
        let no_prelude = !recorded && !timed && fold::skip_empty_on();
        fold::note_prelude(no_prelude);
        if no_prelude {
            prep_wrote = false;
        }
        laps.lap("record2");
        // vk-submit-merge: whether items share infos, and the barrier ahead
        // of a merged one.
        let bar_mode = merge_barrier();
        let bar_cb = if merge_infos() && bar_mode != MergeBar::Off {
            self.merge_bar(lane_family)
        } else {
            None
        };
        let merge = merge_infos() && (bar_mode == MergeBar::Off || bar_cb.is_some());
        // Signals in a row share a command buffer ([`fold`]).
        let folding = merge && fold::fold_on();
        fold::runs(&b.items, folding, &mut sig_runs);
        // Per item: its hoisted clamps (a list's first segment) and a title
        // fence's store.
        extra.resize(b.items.len(), vk::CommandBuffer::null());
        for (i, p) in b.items.iter().enumerate() {
            match p.item.work {
                Work::Segment { list, seg: 0 } => {
                    if let Some(h) = st.lists[&list].rec.rec().hoisted {
                        let cb = sc.next(d)?;
                        let span = cg::begin(d, cb, lane_family, cg::Kind::Clamp, qi, ahead);
                        // Everything before it on the queue (earlier lists of
                        // this batch included) and its wait, before the reads.
                        barrier(
                            d,
                            cb,
                            (S::ALL_COMMANDS, A::MEMORY_WRITE),
                            (S::COMPUTE_SHADER, A::SHADER_READ),
                        );
                        let clamp = self.arenas.clamp(dev)?;
                        clamp.record_batch(d, cb, h.table, h.rows, h.most, h.audit);
                        cg::end(d, cb, span);
                        end(d, cb)?;
                        extra[i] = cb;
                    }
                }
                Work::Signal { .. } if sig_runs[i] > 0 => {
                    let cb = sc.next(d)?;
                    let span = cg::begin(d, cb, lane_family, cg::Kind::Signal, qi, ahead);
                    let stores =
                        b.items[i..i + sig_runs[i]]
                            .iter()
                            .filter_map(|p| match p.item.work {
                                Work::Signal { slot, value } => Some((slot.gpu, value)),
                                _ => None,
                            });
                    fold::record_signals(d, cb, &self.writer, folding, stores);
                    fold::note_signals(sig_runs[i]);
                    cg::end(d, cb, span);
                    end(d, cb)?;
                    extra[i] = cb;
                }
                Work::Present { id } => {
                    let cb = sc.next(d)?;
                    let span = cg::begin(d, cb, lane_family, cg::Kind::Flip, qi, ahead);
                    crate::device::present::record_flip(d, cb, &st.presents[&id]);
                    if let Some(b) = &self.busy {
                        b.frame();
                    }
                    cg::end(d, cb, span);
                    end(d, cb)?;
                    extra[i] = cb;
                }
                _ => {}
            }
        }
        // H17a: the prelude in its own submit info, signalling this queue's
        // prelude timeline, when another queue waits on it: other queues'
        // next batches (it wrote memory, `prep_wait`) or a merged pump's
        // followers (the lead's prelude wrote memory or read the card's
        // bytes). Only when the first item has command buffers after it.
        let lead_ordered = matches!(mode, MemMode::Lead(_))
            && (prep_wrote || prepared.as_ref().is_some_and(|p| p.reads_card()));
        let item0_has_cbs = extra[0] != vk::CommandBuffer::null()
            || match b.items[0].item.work {
                Work::Segment { list, seg } => {
                    !st.lists[&list].rec.rec().segments[seg].cbs().is_empty()
                }
                _ => false,
            };
        let pre_v = prelude_split(
            prelude_signal(),
            (prep_wrote && prep_wait()) || lead_ordered,
            item0_has_cbs,
        )
        .then(|| st.next_pre(qi));
        // The prelude's own info (with `pre_v`): every timeline wait of the
        // first item (`pre_waits`), the prelude, its signal.
        let pre_cbi = [vk::CommandBufferSubmitInfo::default().command_buffer(pre)];
        let pre_sig = [sem(self.pre_tl[qi].semaphore, pre_v.unwrap_or(0))];
        if built.len() < b.items.len() {
            built.resize_with(b.items.len(), QsubInfo::default);
        }
        // `tags`: the first item's waits by name (`card_gap::waits`).
        let mut tag = |lane: cg::waits::Lane, value: u64, tag: cg::waits::Tag| {
            tags.push(cg::waits::WaitOn { lane, value, tag });
        };
        // A wait on bind value `v`; `of`: the release that waits for it.
        let bind_tag = |v: u64, of: Option<&Prepared>| match of.and_then(|p| p.binds_sent) {
            Some((s, what)) if s == v => cg::waits::Tag::bind(what),
            _ => cg::waits::Tag::SparseHeld,
        };
        for (i, p) in b.items.iter().enumerate() {
            let own = &mut built[i];
            own.clear();
            let w = &mut own.waits;
            if i == 0 {
                if let Some(v) = binds_at {
                    self.given_bind(st, v);
                    w.push(sem(self.bind_sem(), v));
                    tag(L::Bind, v, bind_tag(v, prepared.as_ref()));
                }
                // A follower of a merged pump: behind the lead's binds (its
                // lists use the pages they bound) and, on another queue,
                // behind the lead's prelude (its pushes, fills, uploads and
                // card-base reads), whatever `prep_wait` says.
                if let MemMode::Follow { lead, binds } = mode {
                    if let Some((v, t)) = binds {
                        self.given_bind(st, v);
                        w.push(sem(self.bind_sem(), v));
                        tag(L::Bind, v, t);
                    }
                    if let Some(pt) = lead
                        && st.prep_need(qi, pt)
                    {
                        given_point(st, pt);
                        PREP_WAIT_DIAG[qi][pt.q].fetch_add(1, Ordering::Relaxed);
                        PRELUDE_SIG_DIAG[1].fetch_add(u64::from(pt.pre), Ordering::Relaxed);
                        w.push(sem(self.point_sem(pt), pt.v));
                        tag(pt.lane(), pt.v, cg::waits::Tag::queue(pt.q));
                    }
                }
                if let Some((s, v)) = decoded_wait {
                    w.push(sem(s, v));
                    tag(L::Decode, v, cg::waits::Tag::BcpackDecode);
                }
                // H18a: behind the last ring DMA on the copy lane (this
                // release's, or another queue's since this queue last
                // waited): once per value, a value Vulkan has.
                if st.ring_tx > st.ring_waited[qi] {
                    let v = st.ring_tx;
                    if !ring_made {
                        RING_TX_DIAG[2].fetch_add(1, Ordering::Relaxed);
                    }
                    st.ring_waited[qi] = v;
                    let ring = match &self.ring_tl {
                        Some(_) => L::Ring,
                        None => L::Title(2),
                    };
                    tag(ring, v, cg::waits::Tag::RingDma);
                    // H33: on the ring lane's own timeline (every value up to
                    // `ring_tx` was handed in order), else the transfer one.
                    match &self.ring_tl {
                        Some(rt) => w.push(sem(rt.semaphore, v)),
                        None => {
                            given(st, crate::submit_core::TRANSFER, v);
                            w.push(sem(self.tl[crate::submit_core::TRANSFER].semaphore, v));
                        }
                    }
                }
                // Bug B: behind every other queue's last prelude that wrote
                // memory (once per value; a value Vulkan has, so no cycle).
                if prep_wait() {
                    for q in (0..3).filter(|&q| q != qi) {
                        let pt = st.prep_at[q];
                        if st.prep_need(qi, pt) {
                            given_point(st, pt);
                            PREP_WAIT_DIAG[qi][q].fetch_add(1, Ordering::Relaxed);
                            PRELUDE_SIG_DIAG[1].fetch_add(u64::from(pt.pre), Ordering::Relaxed);
                            w.push(sem(self.point_sem(pt), pt.v));
                            tag(pt.lane(), pt.v, cg::waits::Tag::queue(q));
                        }
                    }
                }
                if let Some((q, v)) = p.wait {
                    tag(L::Title(q as u8), v, cg::waits::Tag::queue(q));
                }
            }
            if let Some((q, v)) = p.wait {
                if i == 0 {
                    given(st, q, v);
                } else if q != qi {
                    // Only a fused batch (`pump_mem::plan`) carries a
                    // cross-queue wait past its first item: the wait is on a
                    // value an earlier batch of the pump gave to Vulkan, and
                    // the batch has no memory half of its own after the first
                    // item (its lists' half ran ahead, in the lead).
                    debug_assert!(
                        !matches!(mode, MemMode::PerBatch) || seen.is_empty(),
                        "cross-queue waits must start a new batch"
                    );
                    given(st, q, v);
                } else {
                    debug_assert!(v < p.item.value, "same-queue wait must precede item");
                }
                w.push(sem(self.tl[q].semaphore, v));
            }
            if i == 0 && pre_v.is_some() {
                // H17a: the prelude waits for all of it (it ran behind these
                // before); the item's own info only for a flip's binary wait.
                pre_waits.append(w);
            }
            let s = &mut own.signals;
            s.push(sem(self.tl[qi].semaphore, p.item.value));
            if let Work::Present { id } = p.item.work {
                // The swapchain image is ready (binary; only the blit waits).
                let op = &st.presents[&id];
                w.push(
                    vk::SemaphoreSubmitInfo::default()
                        .semaphore(op.acquired)
                        .stage_mask(crate::device::present::FLIP_STAGE),
                );
                s.push(
                    vk::SemaphoreSubmitInfo::default()
                        .semaphore(op.done)
                        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
                );
            }
            if i == 0 && pre_v.is_none() && !no_prelude {
                own.push_cb(pre);
            }
            if extra[i] != vk::CommandBuffer::null() {
                own.push_cb(extra[i]);
            }
            if let Work::Segment { list, seg } = p.item.work {
                // Wave 37: a segment's parts and their batched clamps.
                for &cb in st.lists[&list].rec.rec().segments[seg].cbs() {
                    own.push_cb(cb);
                    // H28: the list's timeline segment takes its queue.
                    cg::register_list(cb, qi, ahead);
                }
            }
        }
        // By its first command buffer with a span of its own.
        self.note_batch_waits(if no_prelude { extra[0] } else { pre }, &tags);
        if let Some(v) = pre_v {
            cg::note_signal(pre, L::Prelude(qi as u8), v);
        }
        // vk-submit-gpu-bubble (12-10): the infos. With `VICTORY_VK_MERGE_INFOS=1`
        // (on by default, see `merge_infos`) a run of items shares one `VkSubmitInfo2` that
        // signals only its last item's value: each signal is a driver-side
        // fence and a drain of the queue before it, and a batch had one per
        // item (a list segment, a fence store, a flip). A timeline wait for an
        // item's own value is met by the run's larger signal (its first scope
        // is every earlier command on the queue), only later. Kept as their
        // own signal, for the waits that name them: the first item (its
        // prelude: other queues' prep waits, a merged pump's followers), a
        // title fence's `Signal` (the title's cross-queue waits), a segment
        // with value writes (title waits resolved to them, `Res::After`) and a
        // flip (its binary semaphores). An item with a wait starts a new info
        // (a wait is never moved ahead of earlier work).
        //
        // Without `SIMULTANEOUS_USE` (`crate::list::simultaneous_use`) an
        // execution of a list still pending on the same queue was held in the
        // FIFO already (`Cond::Done`, `Submitter::execute`); the safety net
        // for the rest (another queue): a title list's command buffer still
        // pending from an earlier execution is
        // waited for on the host first (`sim_wait`), and a batch that carries
        // the same command buffer twice is split there into two
        // `vkQueueSubmit2`, the second after the first's last value
        // completes (`sim_split`). Every wait is on a value Vulkan has (an
        // earlier submission, whose waits were on values Vulkan had), so it
        // ends without the title or the submitter.
        //
        // vk-submit-merge (12-10): a merged item goes behind a full barrier
        // (`merge_barrier`, default before every merged item): the drain and
        // cache flush its own signal gave, without the driver submission.
        let sim = crate::list::simultaneous_use();
        // Per item: the barrier goes before its command buffers.
        bar.resize(b.items.len(), false);
        let mut prev_work: Option<Work> = None;
        // (first item, last item) per info; the info index where each
        // `vkQueueSubmit2` starts.
        chunk_at.push(0);
        let mut need = [0u64; 3];
        let mut closes_prev = true;
        for (i, p) in b.items.iter().enumerate() {
            let mut dup = false;
            let mut writes = false;
            let mut rt_barrier = false;
            if let Work::Segment { list, seg } = p.item.work {
                let exec = &st.lists[&list].rec;
                let sg = &exec.rec().segments[seg];
                writes = !sg.writes.is_empty();
                // Keep cross-list RT build segments separate from consumer
                // segments so `submit_with_rt_async` places the `v_done` wait
                // cleanly on the consumer's `vkQueueSubmit2` info.
                rt_barrier = !sg.rt_async.is_empty() || sg.reads_rt;
                if !sim {
                    for (n, v) in need.iter_mut().zip(&exec.0.pend[seg]) {
                        *n = (*n).max(v.load(Ordering::Acquire));
                    }
                    if batch_cbs.contains(&sg.cb) {
                        dup = true;
                        batch_cbs.clear();
                    }
                    batch_cbs.push(sg.cb);
                }
            }
            let present = matches!(p.item.work, Work::Present { .. });
            if dup && !groups.is_empty() {
                chunk_at.push(groups.len());
                SIM_DIAG[2].fetch_add(1, Ordering::Relaxed);
            }
            // A signal ends the info ahead of it, whose own value may then
            // come a store later; not behind a flip.
            let folds = folding
                && matches!(p.item.work, Work::Signal { .. })
                && !matches!(prev_work, Some(Work::Present { .. }));
            let starts = !merge
                || groups.is_empty()
                || (closes_prev && !folds)
                || rt_barrier
                || dup
                || present
                || !built[i].waits.is_empty();
            match groups.last_mut() {
                Some(g) if !starts => {
                    g.1 = i;
                    MERGE_DIAG[1].fetch_add(1, Ordering::Relaxed);
                    // The next segment of the list just before it continues
                    // that list's own order (its barriers cover the earlier
                    // segments: submission order spans command buffers).
                    let continues = match (prev_work, p.item.work) {
                        (
                            Some(Work::Segment { list: l0, seg: s0 }),
                            Work::Segment { list: l1, seg: s1 },
                        ) => l0 == l1 && s1 == s0 + 1,
                        _ => false,
                    };
                    // Lists from the same `ExecuteCommandLists` call have no
                    // implicit cross-call drain between them under D3D12.
                    let same_ecl = match (prev_work, p.item.work) {
                        (Some(Work::Segment { list: l0, .. }), Work::Segment { list: l1, .. }) => {
                            let e0 = st.lists.get(&l0).map_or(0, |r| r.ecl_id);
                            let e1 = st.lists.get(&l1).map_or(0, |r| r.ecl_id);
                            e0 != 0 && e0 == e1
                        }
                        _ => false,
                    };
                    bar[i] = match bar_mode {
                        // Its own barriers do for it.
                        _ if folds => false,
                        MergeBar::Off => false,
                        MergeBar::All => true,
                        MergeBar::List => !continues,
                        MergeBar::Ecl => !continues && !same_ecl,
                    };
                }
                _ => groups.push((i, i)),
            }
            closes_prev = i == 0
                || present
                || writes
                || rt_barrier
                || matches!(p.item.work, Work::Signal { .. });
            prev_work = Some(p.item.work);
        }
        chunk_at.push(groups.len());
        let bar_info = bar_cb.map(|cb| vk::CommandBufferSubmitInfo::default().command_buffer(cb));
        MERGE_DIAG[0].fetch_add(bar.iter().filter(|&&x| x).count() as u64, Ordering::Relaxed);
        if !sim {
            let t_wp = std::time::Instant::now();
            self.wait_pending(need)?;
            cg::host(cg::Host::WaitPending, t_wp);
        }
        laps.lap("build");
        let t_qsub = std::time::Instant::now();
        let mut rt_joined_epoch: Option<(u64, GpuEpoch)> = None;
        for c in 0..chunk_at.len() - 1 {
            let gs = &groups[chunk_at[c]..chunk_at[c + 1]];
            // H17a: the prelude's own info first (the first part holds the
            // first item: its group is `groups[0]`).
            let pre_here = c == 0 && pre_v.is_some();
            let n_infos = gs.len() + usize::from(pre_here);
            let mut infos = self.infos.take(n_infos);
            if pre_here {
                infos[0].waits.append(&mut pre_waits);
                infos[0].cbs.extend(pre_cbi);
                infos[0].signals.extend(pre_sig);
            }
            let mut n_cbs = 0;
            for (&(a, z), to) in gs.iter().zip(&mut infos[usize::from(pre_here)..]) {
                to.waits.extend_from_slice(&built[a].waits);
                for i in a..=z {
                    to.cbs.extend(bar_info.filter(|_| bar[i]));
                    to.cbs.extend_from_slice(&built[i].cbs);
                }
                to.signals.extend_from_slice(&built[z].signals);
                n_cbs += to.cbs.len() as u64;
            }
            // The queue is used under its lock (and the submitter's, or in
            // FIFO order on `vk-qsub`, H24: `submit_qsub`); every command
            // buffer is ended and alive until its value passes (retire), and
            // not pending unless begun `SIMULTANEOUS_USE` (waited above); a
            // semaphore wait in a vkQueueSubmit2 batch also orders every later
            // command in submission order, so later items stay behind it.
            crate::pipe::phase(crate::pipe::Phase::QueueSubmit);
            // GPU Wave 1B (`VICTORY_VK_RT_ASYNC`) & Wave 7 (`VICTORY_VK_RT_ASYNC_CROSS_LIST`):
            // collect any async-compute RT handoff edges and check `reads_rt`/`Present` joins.
            let mut rt_edges: Vec<(u64, crate::list::RtAsyncEdge)> = Vec::new();
            let mut info_reads_rt: Vec<bool> = Vec::with_capacity(n_infos);
            if pre_here {
                info_reads_rt.push(false);
            }
            let is_gfx = qi == QueueKind::Graphics as usize;
            if self.rt_tl.is_some() && is_gfx {
                for &(a, z) in gs {
                    let mut group_reads_rt = false;
                    for i in a..=z {
                        match b.items[i].item.work {
                            Work::Segment { list, seg } => {
                                let s = &st.lists[&list].rec.rec().segments[seg];
                                if s.reads_rt {
                                    group_reads_rt = true;
                                }
                                if !s.rt_async.is_empty() {
                                    for &edge in &s.rt_async {
                                        rt_edges.push((list, edge));
                                    }
                                }
                            }
                            Work::Present { .. } => {
                                group_reads_rt = true;
                            }
                            _ => {}
                        }
                    }
                    info_reads_rt.push(group_reads_rt);
                }
            }
            if rt_edges.is_empty() {
                if is_gfx
                    && let Some(rt_tl) = self.rt_tl.as_ref()
                    && st.rt_xlist.pending.is_some()
                {
                    let mut overlapped_here = 0u64;
                    let mut joined_here: Option<(u64, u64)> = None;
                    for (idx, &(a, z)) in gs.iter().enumerate() {
                        let needs_join = info_reads_rt[idx + usize::from(pre_here)];
                        if let Some(v_done) = st.rt_xlist.take_join_if_needed(needs_join) {
                            const RT_JOIN_STAGES: vk::PipelineStageFlags2 =
                                vk::PipelineStageFlags2::from_raw(
                                    vk::PipelineStageFlags2::COMPUTE_SHADER.as_raw()
                                        | vk::PipelineStageFlags2::FRAGMENT_SHADER.as_raw()
                                        | vk::PipelineStageFlags2::RAY_TRACING_SHADER_KHR.as_raw()
                                        | vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
                                            .as_raw()
                                        | vk::PipelineStageFlags2::ALL_TRANSFER.as_raw(),
                                );
                            infos[idx + usize::from(pre_here)].waits.push(
                                vk::SemaphoreSubmitInfo::default()
                                    .semaphore(rt_tl.semaphore)
                                    .value(v_done)
                                    .stage_mask(RT_JOIN_STAGES),
                            );
                            RT_XLIST_JOINS.fetch_add(1, Ordering::Relaxed);
                            joined_here = Some((v_done, b.items[z].item.value));
                        } else if st.rt_xlist.pending.is_some() {
                            for i in a..=z {
                                if matches!(b.items[i].item.work, Work::Segment { .. }) {
                                    st.rt_xlist.note_overlapped_list();
                                    overlapped_here += 1;
                                }
                            }
                        }
                    }
                    if overlapped_here > 0 {
                        RT_XLIST_OVERLAPPED_LISTS.fetch_add(overlapped_here, Ordering::Relaxed);
                    }
                    if let Some((jv, jval)) = joined_here {
                        let je = epoch_with(st, qi, jval);
                        rt_joined_epoch = Some(match rt_joined_epoch {
                            Some((pv, pe)) if pv >= jv => (pv, pe),
                            _ => (jv, je),
                        });
                    }
                }
                // Title work: never the copy family's lane (Wave 10D).
                self.submit_or_queue(self.lane(qi, false), infos, "vkQueueSubmit2", true)?;
            } else {
                let (xlist_launched, max_joined) = self.submit_with_rt_async(
                    qi,
                    infos,
                    &rt_edges,
                    &info_reads_rt,
                    &mut st.rt_xlist,
                )?;
                for (list_id, v_done) in xlist_launched {
                    if let Some(lr) = st.lists.get_mut(&list_id) {
                        lr.rt_xlist_done = lr.rt_xlist_done.max(v_done);
                    }
                }
                if let Some(jv) = max_joined {
                    let je = epoch_with(st, qi, b.items[gs[gs.len() - 1].1].item.value);
                    rt_joined_epoch = Some(match rt_joined_epoch {
                        Some((pv, pe)) if pv >= jv => (pv, pe),
                        _ => (jv, je),
                    });
                }
            }
            let items = gs[gs.len() - 1].1 + 1 - gs[0].0;
            QSUB_COUNT[qi][0].fetch_add(1, Ordering::Relaxed);
            QSUB_COUNT[qi][1].fetch_add(n_infos as u64, Ordering::Relaxed);
            QSUB_COUNT[qi][2].fetch_add(n_cbs + u64::from(pre_here), Ordering::Relaxed);
            if pre_here && let Some(v) = pre_v {
                st.pre_given(qi, v);
                PRELUDE_SIG_DIAG[0].fetch_add(1, Ordering::Relaxed);
            }
            QSUB_COUNT[qi][3].fetch_add(items as u64, Ordering::Relaxed);
            // H18b-B: a call that carried only title fence `Signal`s.
            if b.items[gs[0].0..=gs[gs.len() - 1].1]
                .iter()
                .all(|p| matches!(p.item.work, Work::Signal { .. }))
            {
                QSUB_SIG_ONLY[qi].fetch_add(1, Ordering::Relaxed);
            }
            let v = b.items[gs[gs.len() - 1].1].item.value;
            st.sent[qi] = v;
            let ahead = v.saturating_sub(self.done[qi].load(Ordering::Acquire));
            LAST_IN_FLIGHT.store(ahead, Ordering::Relaxed);
            note_ahead(&AHEAD_DIAG[qi], ahead);
            if c + 2 < chunk_at.len() {
                // The next part carries a command buffer this one does.
                let mut w = [0; 3];
                w[qi] = v;
                self.wait_pending(w)?;
            }
        }
        SUBMIT_SUB_NS[1].fetch_add(t_qsub.elapsed().as_nanos() as u64, Ordering::Relaxed);
        crate::pipe::phase(crate::pipe::Phase::QueueSubmitted);
        laps.lap("submit");
        let last = b.items[b.items.len() - 1].item.value;
        debug_assert_eq!(st.sent[qi], last);
        // H33: the ring-lane DMA's pool, once this batch (which waited for
        // it) passes.
        for (sc, _) in ring_dma.drain(..) {
            debug_assert!(st.ring_waited[qi] >= st.ring_tx, "the batch waited");
            self.retire_scratch(sc, epoch_with(st, qi, last));
        }
        // H30 (`mem::sparse::sparse_narrow_wait_on`): the sparse pool pages
        // this batch may touch, stamped with `last` (its prelude's copies and
        // its lists' named ranges), before any later flush reads them.
        if let Some(mem) = &self.mem
            && crate::mem::sparse::sparse_narrow_wait_on()
        {
            let own = prepared
                .as_ref()
                .map(crate::mem::release::stamps::own_spans);
            let mut lists = st.spare_lists.pop().unwrap_or_default();
            lists.extend(seen.iter().map(|id| st.lists[id].rec.clone()));
            let owed = OwedStamps {
                q: qi,
                v: last,
                own: own.unwrap_or_default(),
                lists,
            };
            st.owed.push(owed);
            if !stamps_after_on() {
                self.pay_stamps(st, mem);
            }
        }
        laps.lap("stamp");
        for p in &b.items {
            if let Work::Segment { list, seg } = p.item.work {
                st.lists[&list].rec.0.pend[seg][qi].fetch_max(p.item.value, Ordering::AcqRel);
            }
        }
        // H17a: other queues wait on the prelude's own signal when it has one,
        // else on the first item (as before).
        let prep_point = PrepPoint::of(qi, b.items[0].item.value, pre_v);
        if prep_wrote {
            st.prep_at[qi] = prep_point;
        }
        // Collect flips to run via `flip_presents` *after* dropping `st` (Wave 25A).
        let mut flips = Vec::new();
        for p in &b.items {
            if let Work::Present { id } = p.item.work
                && let Some(op) = st.presents.remove(&id)
            {
                // The value the flip's blit signals (the present gate).
                let value = p.item.value;
                flips.push((qi, crate::device::present::PresentOp { value, ..op }));
            }
        }
        let did_mem = prepared.is_some();
        let mut led = None;
        if let MemMode::Lead(_) = mode
            && let Some(p) = prepared.take()
        {
            // The pump's followers on another queue wait on this prelude's
            // first item when it wrote memory or read the card's bytes (the
            // binds they wait on by their own transfer value: run 1679, a
            // wait on the whole first segment for binds alone serialized
            // async compute behind graphics, card 82-93% -> 50-70% busy).
            // H17a: `lead_ordered`; on the prelude's own signal when split.
            let ordered = prep_wrote || p.reads_card();
            debug_assert_eq!(ordered, lead_ordered);
            led = Some((p, ordered.then_some(prep_point)));
        }
        if let (Some(p), Some(mem)) = (prepared, &self.mem) {
            // Claimed at the lists' last reserved values (vk-mem 12-02: a
            // copy-back waits for every segment's writes); the release's
            // own work (tickets, freed backings) is done at `last`.
            let to = seen
                .iter()
                .filter_map(|id| st.core.list_last(*id))
                .max()
                .unwrap_or(last)
                .max(last);
            let claim_at = epoch_with(st, qi, to);
            let commit_at = epoch_with(st, qi, last);
            let mut refs: Vec<&Recorded> = std::mem::take(&mut spare_refs);
            refs.extend(seen.iter().map(|id| st.lists[id].rec.rec()));
            let t_after = std::time::Instant::now();
            crate::pipe::phase(crate::pipe::Phase::After);
            mem.after(p, &refs, claim_at, commit_at, &self.retire);
            spare_refs = reuse_vec(refs);
            SUBMIT_SUB_NS[2].fetch_add(t_after.elapsed().as_nanos() as u64, Ordering::Relaxed);
            maybe_log_submit_sub();
        }
        laps.lap("after");
        self.retire_scratch(sc, epoch_with(st, qi, last));
        // Lists whose last segment went out: their command memory and
        // upload tickets wait for that segment's value (L18).
        for p in &b.items {
            if let Work::Segment { list, .. } = p.item.work
                && st.core.list_last(list) == Some(p.item.value)
            {
                st.core.forget_list(list);
                if let Some(l) = st.lists.remove(&list) {
                    let e = epoch_with(st, qi, p.item.value);
                    l.rec.ran(e);
                    if l.rt_xlist_done != 0 {
                        if let Some((jv, je)) = rt_joined_epoch
                            && jv >= l.rt_xlist_done
                        {
                            self.retire.push(je, Retired::Ran(l.rec));
                        } else {
                            st.rt_held_recs.push((l.rt_xlist_done, l.rec));
                        }
                    } else {
                        // This execution's hold goes once its value passes; the
                        // last holder's drop returns the memory (`Executable`).
                        self.retire.push(e, Retired::Ran(l.rec));
                    }
                }
            }
        }
        if let Some((jv, je)) = rt_joined_epoch {
            let mut i = 0;
            while i < st.rt_held_recs.len() {
                if st.rt_held_recs[i].0 <= jv {
                    let (_, rec) = st.rt_held_recs.swap_remove(i);
                    self.retire.push(je, Retired::Ran(rec));
                } else {
                    i += 1;
                }
            }
        }
        st.spare = ReleaseSpare {
            seen,
            refs: spare_refs,
            sig_runs,
            extra,
            items: built,
            pre_waits,
            tags,
            bar,
            groups,
            chunk_at,
            batch_cbs,
            ring_dma,
        }
        .cleared();
        st.kick = true;
        self.cv.notify_all();
        laps.lap("retire");
        cg::host(cg::Host::Release, t_release);
        Ok((flips, did_mem, led))
    }

    /// Prints the held queues (L7): each stuck head with its condition, the
    /// value in memory now, the in-flight writes to it, and every queue's
    /// handed and completed values.
    fn dump_stuck(&self, st: &mut State, done: GpuEpoch) {
        const AGE_MS: u64 = 2000;
        let now = self.now_ms();
        let stuck = st.core.stuck(now, AGE_MS);
        st.core.stats.stuck += stuck.len() as u64;
        for s in stuck {
            let (what, key) = match s.item.cond {
                Some(Cond::Title(w)) => {
                    let mut raw = [0u8; 8];
                    let n = if w.wide { 8 } else { 4 };
                    let read = self.slab.read_at(w.address, &mut raw[..n])
                        || (self.read)(w.address, &mut raw[..n]);
                    (
                        format!(
                            "value wait at {:#x} cmp {} ref {:#x} wide {}: memory {}",
                            w.address,
                            w.comparison,
                            w.reference,
                            w.wide,
                            if read {
                                format!("{:#x}", u64::from_le_bytes(raw))
                            } else {
                                "unreadable".into()
                            }
                        ),
                        Some(crate::submit_core::Key::Title(w.address)),
                    )
                }
                Some(Cond::Fence { slot, value }) => (
                    format!(
                        "fence slot {} generation {} >= {value}: slot {}",
                        slot.id,
                        slot.generation,
                        slot.value()
                    ),
                    Some(crate::submit_core::Key::Fence(slot.id, slot.generation)),
                ),
                Some(Cond::Done { queue, value }) => (
                    format!(
                        "queue {queue} completed {value} (a pending command buffer): done {}",
                        self.done[queue].load(Ordering::Acquire)
                    ),
                    None,
                ),
                None => ("no wait".into(), None),
            };
            let known = key.map(|k| st.core.known(k).to_vec()).unwrap_or_default();
            eprintln!(
                "victory-vk: queue {} held {} ms at value {}: {what}; in-flight writes {known:?}; handed {:?} completed {:?}",
                s.qi,
                s.age_ms,
                s.item.value,
                st.core.handed(),
                done.0
            );
        }
    }

    /// Wakes every waiter (device loss: their values never come).
    fn wake_all(&self) {
        let all: Vec<Waiter> = std::mem::take(&mut lock(&self.st).waiters);
        for w in all {
            match w.wake {
                Wake::Event(h) => crate::platform::set_event(h),
                Wake::Fn(f) => f(),
            }
        }
    }

    /// Wakes the waiters whose slot has reached their value.
    fn fire_waiters(&self) {
        let ready: Vec<Wake> = {
            let mut st = lock(&self.st);
            let wake = |w: Waiter| {
                if let Some(a) = w.asked {
                    a.met();
                }
                w.wake
            };
            st.waiters
                .extract_if(.., |w| w.slot.value() >= w.value)
                .map(wake)
                .collect()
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
/// `VICTORY_VK_SUBMIT_WATCH_COALESCE_US` (default `0` = off; `>0` opts in):
/// when `st.waiters.is_empty()` and nothing is held, coalesce timeline
/// completion wakes in `vk-submit-watch` via `cv.wait_timeout`. Defaulted off
/// after live bisect (#3314 vs #3316) proved Windows `wait_timeout(300us)`
/// sleeps ~0.5-1.5 ms, inflating compute `us_per_item` 4x (116 -> 502 us) and
/// triggering 2.3x more `pump_hold`s (+2-3 ms GPU exec/idle).
fn watch_coalesce() -> std::time::Duration {
    static D: std::sync::OnceLock<std::time::Duration> = std::sync::OnceLock::new();
    *D.get_or_init(|| {
        let us = std::env::var("VICTORY_VK_SUBMIT_WATCH_COALESCE_US")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(0);
        std::time::Duration::from_micros(us)
    })
}

/// Pure helper used by `vk-submit-watch` and its unit test.
#[inline]
pub(crate) fn should_coalesce_watch(
    waiters_empty: bool,
    any_held: bool,
    coalesce: std::time::Duration,
) -> bool {
    waiters_empty && !any_held && !coalesce.is_zero()
}

fn watch(sh: Arc<Shared>) {
    // W39-3: each queue's dryness at the last look (all dry at the start).
    let mut was_dry = [true; 3];
    // The completed values at the last look ([`COMPLETED_HOOK`]).
    let mut was_done = [0u64; 3];
    // Pump hold: the card's ns per item, per queue.
    let mut rate = crate::submit_hold::RateMeter::new();
    let mut spare = crate::mem::staging::spare::Maker::default();
    while !sh.stop.load(Ordering::Acquire) {
        // It wakes the title's fence waits and holds the submitter's lock.
        crate::feed_prio::apply_shared(crate::submit_thread_priority());
        let done = match sh.completed() {
            Ok(done) => {
                sh.retire.reached(done);
                done
            }
            Err(e) => {
                lock(&sh.st).failed.get_or_insert_with(|| e.to_string());
                if crate::sync::is_lost() {
                    // L10: nothing will complete. Wake every waiter (their
                    // values never come; the title sees the device loss on
                    // its next call) and stop.
                    sh.wake_all();
                    return;
                }
                std::thread::sleep(IDLE_POLL);
                continue;
            }
        };
        // The binds' landing times.
        let _ = sh.binds_done();
        sh.fire_waiters();
        if done.0 != was_done {
            was_done = done.0;
            if let Some(hook) = COMPLETED_HOOK.get() {
                hook();
            }
        }
        if let Some(ring) = sh.staging.get() {
            ring.recycle(done);
            spare.turn(ring);
        }
        if let Some(b) = &sh.busy {
            b.harvest(&done.0);
        }
        let (busy, handed, blocked, flips, failed) = {
            let mut st = lock(&sh.st);
            if let Some(pq) = &sh.present_q
                && let Some(e) = pq.take_failed()
            {
                st.failed.get_or_insert(e);
            }
            sh.fold_qsub_failed(&mut st);
            st.core.completed(done.0);
            let mut flips = Vec::new();
            if st.core.any_held() {
                // Pump hold: not before its deadline (the held flush job's
                // own pump, or the next one, hands its work out).
                if st.hold_until.is_some_and(|d| std::time::Instant::now() < d) {
                    crate::submit_hold::note_watch_skip();
                } else if let Ok(ops) = sh.pump(&mut st) {
                    // A failure is kept in `failed` for the title's next call.
                    flips = ops;
                }
                sh.dump_stuck(&mut st, done);
            }
            st.kick = false;
            let busy = st.core.any_held() || !st.waiters.is_empty();
            (
                busy,
                st.core.handed(),
                st.core.blocked_heads(),
                flips,
                st.failed.clone(),
            )
        };
        if let Some(err) = failed {
            static LOGGED_FAIL: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !LOGGED_FAIL.swap(true, Ordering::Relaxed) {
                tracing::error!(
                    error = %err,
                    handed = ?handed,
                    completed = ?done.0,
                    "vk-submit-watch: submitter failed; timelines may never advance"
                );
            }
            if crate::sync::is_lost() {
                sh.wake_all();
                return;
            }
        }
        rate.note(&handed, &done.0);
        note_backlog(&handed, &done.0);
        let _ = sh.flip_presents(flips);
        note_card_idle(&handed, &done.0);
        let edges = dry_edges(&mut was_dry, &handed, &done.0);
        if let Some(hook) = QUEUE_DRY_HOOK.get() {
            for (qi, _) in edges.iter().enumerate().filter(|(_, e)| **e) {
                hook(qi);
            }
        }
        // Wave 18B: proactive streaming readback of hot card-owned pages whose
        // GPU epoch has already completed. Runs off `sh.st` in one batched
        // Transfer DMA so title threads never hit `NoAccess` faults on
        // recurring double-buffered readback pages.
        if let Some(mem) = &sh.mem {
            let ready = mem.engine().ready_hot_pages(done);
            if !ready.is_empty() {
                mem.engine().prefetch_ready(&ready);
            }
        }
        // Off the lock: blocked value waits read through the fetch path, so
        // a card-owned class B page comes back to memory (L6d); the next
        // pump sees it.
        if let Some(read) = sh.wait_read.get() {
            let mut any = false;
            for w in blocked {
                let mut raw = [0u8; 8];
                let n = if w.wide { 8 } else { 4 };
                any |= read(w.address, &mut raw[..n]) && holds(&w, u64::from_le_bytes(raw));
            }
            if any {
                let flips = {
                    let mut st = lock(&sh.st);
                    sh.pump(&mut st).unwrap_or_default()
                };
                let _ = sh.flip_presents(flips);
            }
        }
        let timeout = if busy { BUSY_POLL } else { IDLE_POLL };
        let (mut sems, mut values, mut n) = ([vk::Semaphore::null(); 3], [0; 3], 0);
        for i in (0..3).filter(|&i| handed[i] > done.0[i]) {
            (sems[n], values[n]) = (sh.tl[i].semaphore, done.0[i] + 1);
            n += 1;
        }
        let coalesce = watch_coalesce();
        let mut waited_ok = false;
        if n > 0 {
            let info = vk::SemaphoreWaitInfo::default()
                .flags(vk::SemaphoreWaitFlags::ANY)
                .semaphores(&sems[..n])
                .values(&values[..n]);
            // SAFETY: our semaphores; the arrays outlive the call.
            match unsafe {
                sh.dev
                    .device
                    .wait_semaphores(&info, timeout.as_nanos() as u64)
            } {
                Ok(()) => waited_ok = true,
                Err(vk::Result::TIMEOUT) => {}
                Err(r) => {
                    let e = Error::vk("vkWaitSemaphores (watcher)", r);
                    lock(&sh.st).failed.get_or_insert_with(|| e.to_string());
                }
            }
        } else {
            let st = lock(&sh.st);
            if !st.kick && !sh.stop.load(Ordering::Acquire) {
                let _ = st.wait_timeout(&sh.cv, timeout);
            }
        }
        if waited_ok && !busy && !coalesce.is_zero() {
            let st = lock(&sh.st);
            if should_coalesce_watch(st.waiters.is_empty(), st.core.any_held(), coalesce)
                && !st.kick
                && !sh.stop.load(Ordering::Acquire)
            {
                let _ = st.wait_timeout(&sh.cv, coalesce);
            }
        }
    }
}

/// The submitter's part of a device-fault report (core review L1): per
/// queue the values handed to Vulkan and completed, and what is held. No
/// Vulkan call and no blocking lock: the losing thread may hold `st`.
fn fault_dump(w: &std::sync::Weak<Shared>) -> String {
    let Some(sh) = w.upgrade() else {
        return "  (submitter gone)
"
        .into();
    };
    let done = sh.retire.done();
    match sh.st.try_lock() {
        Ok(st) => {
            let handed = st.core.handed();
            let mut out = String::new();
            for q in 0..3 {
                out.push_str(&format!(
                    "  queue {q}: handed {} completed {} held {}
",
                    handed[q],
                    done.0[q],
                    st.core.held(q)
                ));
            }
            out
        }
        Err(_) => format!(
            "  (submitter busy: completed {:?}; the held dump follows from the watcher)
",
            done.0
        ),
    }
}

/// The submission side of the backend (see the module notes).
pub struct Submitter {
    sh: Arc<Shared>,
    watcher: Option<std::thread::JoinHandle<()>>,
    /// T1.4's `vk-present` thread (`None` with it off).
    presenter: Option<std::thread::JoinHandle<()>>,
    /// H24's `vk-qsub` thread (`None` with it off).
    qsubber: Option<std::thread::JoinHandle<()>>,
}

impl Submitter {
    /// Three timelines at 0 and the watcher thread. `dev.queues` are used
    /// from here on under the submitter's lock only (see `with_queue`).
    pub fn new(dev: DevRef, deps: SubmitDeps) -> Result<Submitter> {
        // The three title timelines, then the three prelude timelines (H17a).
        let mut tl = Vec::with_capacity(6);
        for _ in 0..6 {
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
        let pre_tl: [Timeline; 3] = tl
            .split_off(3)
            .try_into()
            .map_err(|_| Error::Other("three prelude timelines".into()))?;
        let tl: [Timeline; 3] = tl
            .try_into()
            .map_err(|_| Error::Other("three timelines".into()))?;
        // H33: the ring DMA's own timeline, with its own queue (the ring on
        // the copy lane and `VICTORY_VK_RING_LANE` on at device creation).
        let ring_tl = if dev.queues.ring.is_some() && ring_on_copy_lane(&dev) {
            match Timeline::new(&dev) {
                Ok(t) => Some(t),
                Err(e) => {
                    for t in tl.into_iter().chain(pre_tl) {
                        t.destroy(&dev);
                    }
                    return Err(e);
                }
            }
        } else {
            None
        };
        // The sparse binds' own timeline, with their own queue.
        let bind_tl = if dev.queues.binds.is_some() {
            match Timeline::new(&dev) {
                Ok(t) => Some(t),
                Err(e) => {
                    for t in tl.into_iter().chain(pre_tl).chain(ring_tl) {
                        t.destroy(&dev);
                    }
                    return Err(e);
                }
            }
        } else {
            None
        };
        // H28: the card timeline's clock, when a timeline is asked for.
        let rt_tl = if dev.queues.compute_apart() {
            match Timeline::new(&dev) {
                Ok(t) => Some(t),
                Err(e) => {
                    for t in tl.into_iter().chain(pre_tl).chain(ring_tl).chain(bind_tl) {
                        t.destroy(&dev);
                    }
                    return Err(e);
                }
            }
        } else {
            None
        };
        crate::list::card_gap::init(&dev);
        let busy = crate::submit_busy::Stamps::new(&dev);
        let scratch = ScratchPools::new(dev.clone());
        let sh = Arc::new(Shared {
            queues: dev.queues,
            dev,
            tl,
            pre_tl,
            ring_tl,
            bind_tl,
            rt_tl,
            rt_next: AtomicU64::new(0),
            st: crate::lockrank::Ranked::new(crate::lockrank::Rank::St, State::default()),
            cv: Condvar::new(),
            retire: Retire::new(),
            infos: InfoPool::default(),
            mem: deps.mem,
            prelude: deps.prelude,
            arenas: deps.arenas,
            writer: deps.writer,
            read: deps.read,
            on_release: {
                let hook = std::sync::OnceLock::new();
                if let Some(h) = deps.on_release {
                    let _ = hook.set(h);
                }
                hook
            },
            gpu_desc: std::sync::OnceLock::new(),
            header_carrier: std::sync::OnceLock::new(),
            carrier_seen: std::array::from_fn(|_| AtomicU64::new(u64::MAX)),
            held_now: Default::default(),
            sent_now: Default::default(),
            reserved_now: Mutex::new([0; 3]),
            done: Default::default(),
            scratch,
            merge_bar: [std::sync::OnceLock::new(), std::sync::OnceLock::new()],
            stop: AtomicBool::new(false),
            slab: deps.slab,
            staging: std::sync::OnceLock::new(),
            t0: std::time::Instant::now(),
            wait_read: std::sync::OnceLock::new(),
            swapchain_fns: std::sync::OnceLock::new(),
            stale: AtomicBool::new(false),
            flips: AtomicU64::new(0),
            flip_errors: AtomicU64::new(0),
            gfx_queue: crate::lockrank::Ranked::new(crate::lockrank::Rank::GfxQueue, ()),
            present_q: crate::submit_present::present_thread_on()
                .then(|| Arc::new(PresentQueue::new())),
            qsub: qsub_async().then(|| Arc::new(crate::submit_qsub::QsubQueue::new())),
            qsub_transfer_seq: AtomicU64::new(0),
            swapchain: crate::lockrank::Ranked::new(crate::lockrank::Rank::Swapchain, ()),
            busy,
        });
        let weak = Arc::downgrade(&sh);
        crate::sync::set_fault_dump(Box::new(move || fault_dump(&weak)));
        let w = sh.clone();
        let watcher = std::thread::Builder::new()
            .name("vk-submit-watch".into())
            .spawn(move || {
                // Wave 35: keep epoch retire + copy-back prefetch raised
                // (`VICTORY_VK_SUBMIT_PRIO`, default HIGHEST).
                crate::raise_gating_thread();
                watch(w)
            })
            .map_err(|e| Error::Other(format!("watcher thread: {e}")))?;
        let mut s = Submitter {
            sh,
            watcher: Some(watcher),
            presenter: None,
            qsubber: None,
        };
        if let Some(q) = s.sh.qsub.clone() {
            let w = s.sh.clone();
            tracing::info!("vk: vk-qsub thread started (VICTORY_VK_QSUB_ASYNC)");
            let t = std::thread::Builder::new()
                .name("vk-qsub".into())
                .spawn(move || {
                    // As the submitting thread it stands in for.
                    crate::raise_gating_thread();
                    // H29: adjacent submissions to one queue in one call.
                    crate::feed_prio::apply(crate::submit_thread_priority());
                    let regroup = crate::submit_qsub::regroup_on();
                    let batch_us_explicit = crate::submit_qsub::qsub_batch_us_explicit();
                    let adaptive_batch = crate::submit_qsub::qsub_adaptive_batch_on();
                    crate::submit_qsub::run_regrouped_batched_adaptive(
                        &q,
                        crate::submit_qsub::qsub_coalesce_max(),
                        move || {
                            if let Some(us) = batch_us_explicit {
                                return us;
                            }
                            if adaptive_batch
                                && max_in_flight() >= crate::submit_qsub::DEEP_IN_FLIGHT
                            {
                                crate::submit_qsub::DEEP_BATCH_US
                            } else {
                                crate::submit_qsub::BASE_BATCH_US
                            }
                        },
                        |job| !matches!(job, QsubJob::Submit { .. }),
                        card_far_ahead,
                        QsubJob::joins,
                        |next, over| regroup && QsubJob::passes(next, over),
                        |jobs| {
                            let r = w.qsub_jobs(jobs);
                            if let Err(ref e) = r {
                                tracing::error!(error = %e, "vk-qsub: submission failed");
                            }
                            // Its priority for the next wait (vk-record-idle).
                            crate::feed_prio::apply(crate::submit_thread_priority());
                            r
                        },
                    )
                })
                .map_err(|e| Error::Other(format!("vk-qsub thread: {e}")))?;
            s.qsubber = Some(t);
        }
        if let Some(pq) = s.sh.present_q.clone() {
            let w = s.sh.clone();
            let dedicated = w.dev.queues.present;
            tracing::info!(
                dedicated_queue = dedicated.is_some(),
                "vk: present thread started"
            );
            let t = std::thread::Builder::new()
                .name("vk-present".into())
                .spawn(move || {
                    // As the title's submitting thread it stands in for.
                    crate::raise_gating_thread();
                    crate::submit_present::run(&pq, |(qi, op)| {
                        crate::feed_prio::apply_present(crate::submit_thread_priority());
                        let r = if let Some(pres_q) = dedicated {
                            w.queue_present_on(qi, pres_q, &op, false)
                                .map_err(|e| e.to_string())
                        } else {
                            // `gfx_queue` around the driver call only.
                            w.queue_present(qi, &op).map_err(|e| e.to_string())
                        };
                        if let Err(ref e) = r {
                            tracing::error!(error = %e, "vk-present: present failed");
                        }
                        r
                    })
                })
                .map_err(|e| Error::Other(format!("present thread: {e}")))?;
            s.presenter = Some(t);
        }
        Ok(s)
    }

    fn push(&self, queue: QueueKind, cond: Option<Cond>, work: Work) -> Result<GpuEpoch> {
        let qi = queue as usize;
        let mut st = lock(&self.sh.st);
        self.sh.check(&st)?;
        let now = self.sh.now_ms();
        let value = {
            let mut r = lock(&self.sh.reserved_now);
            let value = st.core.push(qi, cond, work, now);
            r[qi] = st.core.reserved(qi);
            value
        };
        let flips = self.sh.pump(&mut st)?;
        let epoch = epoch_with(&st, qi, value);
        drop(st);
        self.sh.flip_presents(flips)?;
        Ok(epoch)
    }

    /// The blocking read the watcher uses, off its lock, for value waits
    /// held at a queue's head (`Engine::read_for_wait`: it fetches a
    /// card-owned class B page, so the next look sees the card's write;
    /// core review L6d). Once (`false` if already set).
    pub fn set_wait_read(&self, read: TitleRead) -> bool {
        self.sh.wait_read.set(read).is_ok()
    }

    /// The glue's part of each release's prelude (P2b: the dirty textures'
    /// re-uploads). Once (`false` if already set, by this or by
    /// `SubmitDeps::on_release`). The hook runs under the submitter's lock:
    /// page table and sparse are fine (after it in the lock order); the
    /// backend's own locks, the glue's state and the submitter are not.
    pub fn set_release_hook(&self, hook: ReleaseHook) -> bool {
        self.sh.on_release.set(hook).is_ok()
    }

    /// Recycles `ring` as the timelines advance and commits each list's
    /// upload tickets (`Recorded::staged`) at its last segment's epoch
    /// (core review L18 / M1). Once, after `new` (`false` if already set).
    pub fn set_staging(&self, ring: Arc<crate::mem::staging::StagingRing>) -> bool {
        self.sh.staging.set(ring).is_ok()
    }

    /// Submits title lists on `queue` in title order (with holdback for
    /// unmet waits; FIFO behind anything already held on `queue`). Returns
    /// the epoch reserved for the last segment: this queue's reserved value
    /// and the other two queues' last values handed to Vulkan (see the
    /// module notes).
    pub fn submit(
        &self,
        dev: &Device,
        queue: QueueKind,
        lists: Vec<Recorded>,
        frame: u32,
    ) -> Result<GpuEpoch> {
        let lists = lists
            .into_iter()
            .map(|r| self.executable(r, None))
            .collect();
        self.execute(dev, queue, lists, frame)
    }

    /// `rec` as a list that can be executed any number of times, holding
    /// `keep` until its last execution has passed and every clone is gone.
    pub fn executable(
        &self,
        rec: Recorded,
        keep: Option<Box<dyn std::any::Any + Send + Sync>>,
    ) -> Executable {
        let pend = Pend::new(rec.segments.len());
        Executable(Arc::new(ExecInner {
            rec: Some(rec),
            keep,
            arenas: self.sh.arenas.clone(),
            staging: self.sh.staging.get().cloned(),
            last: Mutex::new(None),
            pend,
            resv: Default::default(),
        }))
    }

    /// [`Submitter::submit`] of lists that may run again (each element is
    /// one execution; the same list may appear more than once).
    pub fn execute(
        &self,
        dev: &Device,
        queue: QueueKind,
        lists: Vec<Executable>,
        frame: u32,
    ) -> Result<GpuEpoch> {
        let paired = lists.into_iter().map(|e| (e, 0)).collect();
        self.execute_batches(dev, queue, paired, frame)
    }

    /// [`Submitter::execute`] where each list carries the non-zero id of the
    /// title `ExecuteCommandLists` call that submitted it (`0` for unbatched
    /// lists or runtime preludes), so [`MergeBar::Ecl`] only emits a
    /// full-GPU merge barrier across `ExecuteCommandLists` boundaries.
    pub fn execute_batches(
        &self,
        dev: &Device,
        queue: QueueKind,
        lists: Vec<(Executable, u64)>,
        frame: u32,
    ) -> Result<GpuEpoch> {
        self.execute_batches_then_signal(dev, queue, lists, frame, &[])
            .map(|(e, _)| e)
    }

    /// H18b-B ([`flush_single_pump`]): the title's `Signal`s `signals` (in
    /// order, on `queue`), as [`signal_title_fence`](Self::signal_title_fence)
    /// each, behind everything `queue` holds, in one pump: one `vkQueueSubmit2`
    /// for all of them where the queue holds nothing ahead (each still its
    /// own submit info, signalling its own value: `closes_prev`; or folded,
    /// [`fold`]). Returns
    /// each signal's epoch.
    pub fn signal_title_fences(
        &self,
        queue: QueueKind,
        signals: &[(FenceSlot, u64)],
    ) -> Result<Vec<GpuEpoch>> {
        let sh = &*self.sh;
        let qi = queue as usize;
        let mut st = lock(&sh.st);
        sh.check(&st)?;
        let now = sh.now_ms();
        // Their values follow on it, one each.
        let last = {
            let mut r = lock(&sh.reserved_now);
            let last = st.core.reserved(qi);
            for (i, &(slot, value)) in (1..).zip(signals) {
                let v = st.core.push(qi, None, Work::Signal { slot, value }, now);
                debug_assert_eq!(v, last + i);
            }
            r[qi] = st.core.reserved(qi);
            last
        };
        note_single_pump(signals.len());
        let flips = sh.pump(&mut st)?;
        let epochs = (last + 1..)
            .take(signals.len())
            .map(|v| epoch_with(&st, qi, v))
            .collect();
        drop(st);
        sh.flip_presents(flips)?;
        Ok(epochs)
    }

    /// H18b-B: [`execute_batches`](Self::execute_batches), then the title's
    /// `Signal`s `signals` on the same queue behind the lists (as
    /// [`signal_title_fence`](Self::signal_title_fence) each, in order),
    /// with **one** pump for all of it: the lists and the signals reach
    /// Vulkan in the same `vkQueueSubmit2` where nothing holds them. Values
    /// are reserved exactly as the separate calls reserve them (the lists'
    /// segments, then each signal, in order), every signal keeps its own
    /// submit info and timeline value (`closes_prev`), and its store is
    /// behind every earlier command of the queue (its barrier), so the
    /// queue's order, the values cross-queue waits name and the card's
    /// fence stores are those of the separate calls. Returns the lists'
    /// epoch and each signal's.
    pub fn execute_batches_then_signal(
        &self,
        _dev: &Device,
        queue: QueueKind,
        lists: Vec<(Executable, u64)>,
        frame: u32,
        signals: &[(FenceSlot, u64)],
    ) -> Result<(GpuEpoch, Vec<GpuEpoch>)> {
        let sh = &*self.sh;
        let qi = queue as usize;
        // H26 Part 2: these lists' ring write-watch stamp: the pipe job's,
        // taken as the flush went to the pipe (and its early drain kicked
        // then); else now (every ring byte they read is written: they are
        // being executed).
        let ww_seq = match crate::pipe::job_ring_stamp() {
            0 => ring_ww_stamp(),
            s => s,
        };
        // vk-submit-pace: off the lock, before this execution's work goes out.
        sh.pace(qi);
        let mut st = lock(&sh.st);
        crate::pipe::phase(crate::pipe::Phase::ExecLocked);
        sh.check(&st)?;
        let now = sh.now_ms();
        // Executions with nothing to run: dropped after the lock, as their
        // drop may be a list's last (it drops the frontend's holds, which
        // must never run under the submitter's lock).
        let mut idle = Vec::new();
        // Wave 17B: command buffers go only to a queue of their pool's
        // family (`Recorder::begin_on` with the queue the list is executed
        // on); one of another family is skipped (said once, counted).
        let family = sh.lane(qi, false).family;
        let last = {
            let mut r = lock(&sh.reserved_now);
            for (exec, ecl_id) in lists {
                let rec = exec.rec();
                if rec.arena.family != family && !rec.segments.is_empty() {
                    crate::list::ASYNC_COUNTERS[1].fetch_add(1, Ordering::Relaxed);
                    static SAID: AtomicBool = AtomicBool::new(false);
                    if !SAID.swap(true, Ordering::Relaxed) {
                        tracing::error!(
                            queue = qi,
                            list_family = rec.arena.family,
                            queue_family = family,
                            "vk: a list recorded for another queue family is skipped (Wave 17B)"
                        );
                    }
                    idle.push(exec);
                    continue;
                }
                st.core.stats.root_view_sets += u64::from(rec.counters.root_view_sets);
                st.core.stats.root_view_writes += u64::from(rec.counters.root_view_writes);
                st.core.stats.robust_calls += u64::from(rec.counters.robust_calls);
                let segs: Vec<SegMeta> = rec
                    .segments
                    .iter()
                    .map(|s| SegMeta {
                        wait: s.wait,
                        writes: s
                            .writes
                            .iter()
                            .map(|w| (w.address, w.value, w.wide))
                            .collect(),
                    })
                    .collect();
                // No SIMULTANEOUS_USE: an execution of the same list still
                // pending on this queue (or held ahead of this one) holds this
                // one in the FIFO until it completes, off the title's thread
                // (`sim_hold`); `release` waits on the host only for one on
                // another queue (`sim_wait`).
                // Another queue's execution only once given to Vulkan (it then
                // completes without anything here; one still held there is
                // covered by `release`'s wait when it goes out after this one).
                let after = if crate::list::simultaneous_use() {
                    None
                } else {
                    let pending = |q: usize| {
                        let v = exec.0.resv[q].load(Ordering::Acquire);
                        (v > sh.done[q].load(Ordering::Acquire) && (q == qi || v <= st.sent[q]))
                            .then_some((q, v))
                    };
                    pending(qi).or_else(|| (0..3).filter(|&q| q != qi).find_map(pending))
                };
                match st.core.submit_list_after(qi, segs, now, after) {
                    Some((id, last)) => {
                        if after.is_some() {
                            SIM_DIAG[3].fetch_add(1, Ordering::Relaxed);
                        }
                        exec.0.resv[qi].store(last, Ordering::Release);
                        st.ww_seq_max = st.ww_seq_max.max(ww_seq);
                        st.lists.insert(
                            id,
                            ListRec {
                                rec: exec,
                                frame,
                                ecl_id,
                                rt_xlist_done: 0,
                            },
                        );
                    }
                    // Nothing to run: this execution's hold just goes (an
                    // unused list's last drop cancels its tickets).
                    None => idle.push(exec),
                }
            }
            let last = st.core.reserved(qi);
            // H18b-B: the signals behind the lists, before the one pump. Their
            // values follow on `last`, one each.
            for (i, &(slot, value)) in (1..).zip(signals) {
                let v = st.core.push(qi, None, Work::Signal { slot, value }, now);
                debug_assert_eq!(v, last + i);
            }
            r[qi] = st.core.reserved(qi);
            last
        };
        if !signals.is_empty() {
            note_single_pump(signals.len());
        }
        // Pump hold (`submit_hold`): with the card well ahead, the next
        // pumping job may carry this work (one memory half for both).
        let carried = if crate::submit_hold::on() && crate::pipe::may_hold() {
            // Before the look at title waiters: a nudge after it ends the hold.
            let g0 = crate::pipe::hold_gen();
            let pushed = crate::pipe::job_pushed_at();
            if let Some(p) = pushed {
                st.hold_from = Some(st.hold_from.map_or(p, |f| f.min(p)));
            }
            match sh.hold_deny(&st) {
                Some(d) => {
                    crate::submit_hold::note_deny(d);
                    false
                }
                None => {
                    let deadline = *st.hold_until.get_or_insert_with(|| {
                        std::time::Instant::now() + crate::submit_hold::wait()
                    });
                    drop(st);
                    let t = std::time::Instant::now();
                    crate::pipe::phase(crate::pipe::Phase::Hold);
                    let end = crate::pipe::hold_wait(deadline, g0);
                    st = lock(&sh.st);
                    crate::pipe::phase(crate::pipe::Phase::ExecLocked);
                    // Carried only if no pump ran meanwhile (it took the
                    // hold) and nothing now forbids it.
                    let carried = end == crate::pipe::HoldEnd::Follows
                        && st.hold_until.is_some()
                        && sh.hold_deny(&st).is_none();
                    crate::submit_hold::note_hold(end, t.elapsed(), carried);
                    carried
                }
            }
        } else {
            false
        };
        let r = if carried {
            Ok(Vec::new())
        } else {
            sh.pump(&mut st)
        };
        let r = r.map(|flips| {
            let sigs: Vec<GpuEpoch> = (last + 1..)
                .take(signals.len())
                .map(|v| epoch_with(&st, qi, v))
                .collect();
            (epoch_with(&st, qi, last), sigs, flips)
        });
        drop(st);
        drop(idle);
        match r {
            Ok((epoch, sigs, flips)) => {
                sh.flip_presents(flips)?;
                Ok((epoch, sigs))
            }
            Err(e) => Err(e),
        }
    }

    /// The title's flip, in its queue's order (held behind held title work
    /// like any item): `op`'s blit, then its present (`queue` must be the
    /// graphics queue: its family presents). `keep` (the source image's
    /// holds) drops once the flip's value passes. Returns the flip's epoch.
    pub fn present(
        &self,
        queue: QueueKind,
        op: crate::device::present::PresentOp,
        keep: Option<Box<dyn std::any::Any + Send + Sync>>,
    ) -> Result<GpuEpoch> {
        assert!(
            matches!(queue, QueueKind::Graphics),
            "flips go on the graphics queue"
        );
        let t0 = std::time::Instant::now();
        let sh = &*self.sh;
        let qi = queue as usize;
        let mut st = lock(&sh.st);
        sh.check(&st)?;
        let id = st.next_present;
        st.next_present += 1;
        st.presents.insert(id, op);
        let now = sh.now_ms();
        let value = {
            let mut r = lock(&sh.reserved_now);
            let value = st.core.push(qi, None, Work::Present { id }, now);
            r[qi] = st.core.reserved(qi);
            value
        };
        let r = sh
            .pump(&mut st)
            .map(|flips| (epoch_with(&st, qi, value), flips));
        drop(st);
        let r = match r {
            Ok((epoch, flips)) => sh.flip_presents(flips).map(|()| epoch),
            Err(e) => Err(e),
        };
        SUBMIT_SUB_NS[3].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if let Ok(e) = &r {
            // A frame the card finished: what the image arena's quarantine
            // waits for besides its time (`mem::grace`).
            sh.retire.after(
                *e,
                Box::new(move || {
                    crate::mem::grace::frame_done();
                    // W35: the quarantine is judged while the title idles
                    // (at most every 250 ms; never waits for the arena).
                    crate::mem::image_arena::idle_tick();
                    drop(keep);
                }),
            );
        }
        r
    }

    /// T1.4: blocks until at most `ahead` flips handed on by the submitter
    /// (in the `vk-qsub` FIFO, queued for the `vk-present` thread, or in its
    /// hand) have not yet returned from `vkQueuePresentKHR` (at most
    /// `limit`; `false` if it ran out). `Backend::present` calls it before
    /// its acquire. `true` at once with the thread off.
    ///
    /// `ahead` 0 (`VICTORY_VK_PRESENT_WAIT_BEFORE_KHR=0`) is the old run-ahead
    /// of one: the previous present has returned, its out-of-date result is
    /// in `take_stale`. H26: with the wait before the driver a flip sits in
    /// the thread's hand until the card has run its blit, so `Backend::present`
    /// passes the swapchain's spare images (`Swapchain::present_ahead`) and
    /// the title goes on; the acquire and the present are kept apart by the
    /// `swapchain` lock instead ([`Submitter::lock_swapchain`]), and an
    /// out-of-date result is seen a flip later (an acquire of an out-of-date
    /// swapchain says so itself).
    pub fn wait_presents_issued(&self, limit: std::time::Duration, ahead: u64) -> bool {
        let Some(pq) = &self.sh.present_q else {
            return true;
        };
        // H24/H26: a flip still in the `vk-qsub` FIFO was announced to the
        // present queue when it was pushed, so it counts here too.
        let ns = pq.wait_ahead(ahead, limit);
        PRESENT_HANDOFF_NS.fetch_add(ns, Ordering::Relaxed);
        let left = pq.unissued();
        note_ahead(&PRES_HANDOFF_LEFT, left);
        PRES_HANDOFF_AHEAD.store(ahead, Ordering::Relaxed);
        left <= ahead
    }

    /// H26: the swapchain's external synchronisation, for the flip's
    /// `vkAcquireNextImageKHR` (`Backend::present`) against the `vk-present`
    /// thread's `vkQueuePresentKHR`. Hold it around the driver call only;
    /// take no submitter lock under it.
    pub fn lock_swapchain(&self) -> crate::lockrank::RankedGuard<'_, ()> {
        let t0 = std::time::Instant::now();
        let g = lock(&self.sh.swapchain);
        add_swapchain_lock_ns(t0.elapsed().as_nanos() as u64);
        crate::pace::add_since(crate::pace::P::FlipLockNs, t0);
        g
    }

    /// [`Submitter::lock_swapchain`] if no present has it now.
    pub(crate) fn try_lock_swapchain(&self) -> Option<crate::lockrank::RankedGuard<'_, ()>> {
        self.sh.swapchain.try_lock().ok()
    }

    /// Waits until a present returns from the driver, for at most `limit`.
    pub(crate) fn wait_present_returned(&self, limit: std::time::Duration) {
        if let Some(pq) = &self.sh.present_q {
            pq.wait_returned(limit);
        }
    }

    /// H26: flips handed on and not yet returned from `vkQueuePresentKHR`
    /// (0 with the present thread off).
    pub fn presents_unissued(&self) -> u64 {
        self.sh.present_q.as_ref().map_or(0, |pq| pq.unissued())
    }

    /// Whether a present since the last call found the swapchain suboptimal
    /// or out of date (clears it).
    pub fn take_stale(&self) -> bool {
        self.sh.stale.swap(false, Ordering::AcqRel)
    }

    /// Marks the swapchain stale, as a present that found it out of date
    /// does (`Backend::present` re-makes it next).
    pub fn mark_stale(&self) {
        self.sh.stale.store(true, Ordering::Release);
    }

    /// Flips presented, and presents that failed (not lost).
    pub fn flips(&self) -> (u64, u64) {
        (
            self.sh.flips.load(Ordering::Relaxed),
            self.sh.flip_errors.load(Ordering::Relaxed),
        )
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
        let flips = {
            let mut st = lock(&self.sh.st);
            // A failure is kept for the title's next call.
            let f = self.sh.pump(&mut st).unwrap_or_default();
            st.kick = true;
            f
        };
        let _ = self.sh.flip_presents(flips);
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
        let at_ms = self.sh.now_ms();
        // (A callback is a wait of ours, which its caller times.)
        let asked = matches!(wake, Wake::Event(_))
            .then(crate::list::card_gap::title::ask)
            .flatten();
        {
            let mut st = lock(&self.sh.st);
            st.waiters.push(Waiter {
                slot,
                value,
                wake,
                at_ms,
                asked,
            });
            st.kick = true;
        }
        // A held pump may carry the signal this waits for: it goes now.
        crate::pipe::nudge_hold();
        self.sh.cv.notify_all();
        self.sh.fire_waiters();
    }

    pub fn retire(&self) -> &Retire {
        &self.sh.retire
    }

    pub fn timeline(&self, queue: QueueKind) -> &Timeline {
        &self.sh.tl[queue as usize]
    }

    /// The three queues' timeline semaphores (graphics, compute, transfer).
    pub fn timeline_semaphores(&self) -> [vk::Semaphore; 3] {
        std::array::from_fn(|i| self.sh.tl[i].semaphore)
    }

    /// B4: hands the view heap's card writer to every later release (once;
    /// `false` if already set).
    pub fn set_gpu_desc(&self, g: Arc<crate::desc::gpu::GpuDesc>) -> bool {
        self.sh.gpu_desc.set(g).is_ok()
    }

    /// vk-w24a: the heaps every later release's prelude binds, and the
    /// no-op program it dispatches after (once; `false` if already set).
    /// `layout` is over the heaps' sets 0 and 1, `noop` over `layout`
    /// (`desc::tic_flush::carrier_pipeline`); they and the heaps outlive the
    /// submitter's work.
    pub fn set_header_carrier(
        &self,
        addrs: crate::desc::HeapAddrs,
        layout: vk::PipelineLayout,
        noop: Option<vk::Pipeline>,
    ) -> bool {
        self.sh.header_carrier.set((addrs, layout, noop)).is_ok()
    }

    /// Title items held on `queue` now.
    pub fn held(&self, queue: QueueKind) -> usize {
        lock(&self.sh.st).core.held(queue as usize)
    }

    /// T2.3 v2: the submitter's part of the pipe's hang dump. Never blocks
    /// (the hung thread may hold `st`): per queue the values handed to
    /// Vulkan, completed and held, and the completion waiters; or, with `st`
    /// taken, who holds it.
    pub fn hang_summary(&self) -> String {
        let done = self.sh.retire.done();
        // H24: jobs still in the `vk-qsub` FIFO (its own lock, never `st`).
        let qsub = self.sh.qsub.as_ref().map_or_else(
            || "off".to_string(),
            |q| match q.peek_failed() {
                Some(e) => format!("backlog {} failed={e:?}", q.backlog()),
                None => format!("backlog {}", q.backlog()),
            },
        );
        match self.sh.st.try_lock() {
            Ok(st) => format!(
                "handed {:?} completed {:?} held [{} {} {}] waiters {} failed {:?} qsub {qsub}",
                st.core.handed(),
                done.0,
                st.core.held(0),
                st.core.held(1),
                st.core.held(2),
                st.waiters.len(),
                st.failed
            ),
            Err(_) => format!(
                "st is held by tid {} (completed {:?})",
                crate::lockrank::owner(crate::lockrank::Rank::St),
                done.0
            ),
        }
    }

    /// T2.3 v2 (run 1670): the completion waiter registered longest ago, if
    /// it has waited `older_ms` or more while nothing handed to Vulkan is
    /// still running (the card idle: its signal is not in the submitter).
    /// Never blocks: `None` also when `st` is taken.
    pub fn stuck_waiter(&self, older_ms: u64) -> Option<StuckWaiter> {
        let done = self.sh.retire.done();
        let st = self.sh.st.try_lock().ok()?;
        let handed = st.core.handed();
        if (0..3).any(|q| handed[q] > done.0[q]) {
            return None;
        }
        let now_ms = self.sh.now_ms();
        let w = st
            .waiters
            .iter()
            .filter(|w| w.slot.value() < w.value)
            .min_by_key(|w| w.at_ms)?;
        let waited_ms = now_ms.saturating_sub(w.at_ms);
        (waited_ms >= older_ms).then(|| StuckWaiter {
            slot: w.slot.id,
            generation: w.slot.generation,
            value: w.value,
            now: w.slot.value(),
            waited_ms,
            waiters: st.waiters.len(),
            handed,
        })
    }

    pub fn stats(&self) -> SubmitStats {
        lock(&self.sh.st).core.stats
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
        // H24: after the watcher (which may still pump): what is queued is
        // submitted (its flips handed to the present thread), then the
        // thread exits; before the present thread stops.
        if let Some(q) = &self.sh.qsub {
            q.stop();
        }
        if let Some(t) = self.qsubber.take() {
            let _ = t.join();
        }
        // T1.4: after the watcher (which may still queue a flip): what is
        // queued is presented, then the thread exits.
        if let Some(pq) = &self.sh.present_q {
            pq.stop();
        }
        if let Some(p) = self.presenter.take() {
            let _ = p.join();
        }
        self.sh.scratch.stop();
    }

    /// Stops the watcher and waits for every queue (device teardown). Held
    /// items never run: their lists' command memory goes straight back.
    pub fn destroy(mut self, dev: &Device) {
        self.stop_watcher();
        let sh = &self.sh;
        let (handed, pre_sent, ring_tx, bind_tx, probes) = {
            let mut st = lock(&sh.st);
            (
                st.core.handed(),
                st.pre_sent,
                st.ring_tx,
                st.bind_tx,
                std::mem::take(&mut st.bind_probes),
            )
        };
        for (t, v) in sh.tl.iter().zip(handed) {
            let _ = t.wait(dev, v, 10_000_000_000);
        }
        for (t, v) in sh.pre_tl.iter().zip(pre_sent) {
            let _ = t.wait(dev, v, 10_000_000_000);
        }
        // H33: the ring lane's last DMA (its own timeline).
        if let Some(t) = &sh.ring_tl {
            let _ = t.wait(dev, ring_tx, 10_000_000_000);
        }
        if let Some(t) = &sh.bind_tl {
            let _ = t.wait(dev, bind_tx, 10_000_000_000);
        }
        if let Some(t) = &sh.rt_tl {
            let rt_last = sh.rt_next.load(Ordering::Acquire);
            if rt_last > 0 {
                let _ = t.wait(dev, rt_last, 10_000_000_000);
            }
        }
        for (_, s) in probes {
            sh.scratch.give_back(s);
        }
        let (dead, held) = {
            let mut st = lock(&sh.st);
            st.core.clear();
            sh.publish_held(&st);
            st.waiters.clear();
            (
                std::mem::take(&mut st.lists),
                std::mem::take(&mut st.rt_held_recs),
            )
        };
        // Never fully submitted: these executions' holds go (the queues are
        // idle, waited above), outside the lock as in `execute`.
        drop(dead);
        drop(held);
        sh.retire.run_all();
        sh.scratch.destroy();
        for m in &sh.merge_bar {
            if let Some(Some((pool, _))) = m.get() {
                // SAFETY: idle (waited above); the pool owns the barrier's buffer.
                unsafe { dev.device.destroy_command_pool(*pool, None) };
            }
        }
        let own = sh.ring_tl.iter().chain(&sh.bind_tl).chain(&sh.rt_tl);
        for t in sh.tl.iter().chain(&sh.pre_tl).chain(own) {
            // SAFETY: ours; idle.
            unsafe { dev.device.destroy_semaphore(t.semaphore, None) };
        }
        // H28: the card timeline's clock (every queue idle, waited above).
        crate::list::card_gap::shutdown(&dev.device);
        // `submit_busy`'s stamps (idle, waited above).
        if let Some(b) = &sh.busy {
            b.destroy();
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

/// A [`SubmitHandle`] that does not keep the submitter's shared state alive
/// (the engine holds the copy-back, which holds one: a strong handle would
/// make the engine, the device and the submitter one cycle).
#[derive(Clone)]
pub struct WeakSubmitHandle {
    sh: std::sync::Weak<Shared>,
}

impl WeakSubmitHandle {
    /// The handle, or `None` once the submitter's state is gone.
    pub fn upgrade(&self) -> Option<SubmitHandle> {
        self.sh.upgrade().map(|sh| SubmitHandle { sh })
    }
}

impl SubmitHandle {
    /// A handle that holds nothing alive.
    pub fn downgrade(&self) -> WeakSubmitHandle {
        WeakSubmitHandle {
            sh: Arc::downgrade(&self.sh),
        }
    }

    /// Whether `queue` holds title work now (P2c's counter of maps landing
    /// while the calling queue holds work). Lock-free: stored under the
    /// submitter's lock after every pump, so it may be one push or pump
    /// stale.
    pub fn held(&self, queue: QueueKind) -> bool {
        self.sh.held_now[queue as usize].load(Ordering::Acquire)
    }

    /// Whether `queue` has run everything given to Vulkan on it and holds
    /// no title work (the card waits for the title there): B1's optional
    /// idle bypass (`VICTORY_VK_ECL_COALESCE_IDLE=1`). Lock-free: the values
    /// stored at the last pump and the completed values seen; on a miss one
    /// `vkGetSemaphoreCounterValue` per queue (never the submitter's lock).
    /// May be one pump stale either way; a lost device reads as not idle.
    pub fn queue_idle(&self, queue: QueueKind) -> bool {
        let qi = queue as usize;
        if self.sh.held_now[qi].load(Ordering::Acquire) {
            return false;
        }
        let sent = self.sh.sent_now[qi].load(Ordering::Acquire);
        let seen = |sh: &Shared| sh.done[qi].load(Ordering::Acquire) >= sent;
        seen(&self.sh) || (self.sh.completed().is_ok() && seen(&self.sh))
    }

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
        self.run_item_ex(queue, after, record).map(|(_, _, e)| e)
    }

    /// Like [`run_item`](Self::run_item), also returning the actual queue and
    /// timeline value this item signals (which may be `QueueKind::Transfer`
    /// when `queue` held title work). Waiting on just `(ran_queue, ran_value)`
    /// via [`wait_queue`](Self::wait_queue) waits only for this item and its
    /// `after` dependencies — never for unrelated later work on other queues.
    pub fn run_item_ex(
        &self,
        queue: QueueKind,
        after: GpuEpoch,
        record: &mut dyn FnMut(&ash::Device, vk::CommandBuffer),
    ) -> Result<(QueueKind, u64, GpuEpoch)> {
        self.run_item_on(queue, false, after, record)
    }

    /// The timeline for an item that writes images nothing uses yet
    /// (`mem::residency`: a streamed texture's new levels) and needs no other
    /// work done first.
    ///
    /// `VICTORY_VK_IMAGE_ITEM_GFX` (on by default; `=0` / `off`: the transfer
    /// timeline, as before). An image copy cannot run on the copy lane
    /// ([`Shared::lane`]), so on the transfer timeline it goes to the
    /// *graphics queue*, and waits there for the transfer value before it
    /// (L2): often a copy-back that waits for graphics itself, or a bind.
    /// Every batch behind it on that queue waits too, whatever it needs
    /// (run 2880: `[item]` up to 13 ms before a prelude submitted long
    /// before). On the graphics timeline the item runs on the same queue in
    /// the same order, with nothing to wait for.
    pub(crate) fn image_item_queue(&self) -> QueueKind {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| {
            !matches!(
                std::env::var("VICTORY_VK_IMAGE_ITEM_GFX")
                    .as_deref()
                    .map(str::trim),
                Ok("0") | Ok("off")
            )
        });
        let same = self.sh.queue(crate::submit_core::TRANSFER) == self.sh.queues.graphics;
        if on && same {
            QueueKind::Graphics
        } else {
            QueueKind::Transfer
        }
    }

    /// Wave 10D: [`run_item_ex`](Self::run_item_ex) for an item that only
    /// copies buffers made shareable with the copy lane (the sparse pool,
    /// the staging slabs) with TRANSFER / HOST / ALL_COMMANDS stages in its
    /// barriers: on the transfer timeline it runs on the copy lane
    /// (`Queues::transfer`, the copy engines in `single_gr`), off the GR
    /// engine. Copy-backs.
    pub fn run_copy_item_ex(
        &self,
        queue: QueueKind,
        after: GpuEpoch,
        record: &mut dyn FnMut(&ash::Device, vk::CommandBuffer),
    ) -> Result<(QueueKind, u64, GpuEpoch)> {
        self.run_item_on(queue, true, after, record)
    }

    fn run_item_on(
        &self,
        queue: QueueKind,
        copy_ok: bool,
        after: GpuEpoch,
        record: &mut dyn FnMut(&ash::Device, vk::CommandBuffer),
    ) -> Result<(QueueKind, u64, GpuEpoch)> {
        let sh = &*self.sh;
        let d = &sh.dev.device;
        let mut st = lock(&sh.st);
        // H27A (`item_fifo_on`): with the `vk-qsub` thread on, the item goes
        // into its FIFO behind every queued submission, as the release's
        // batches and the ring DMA do; no drain. Off: H24, it is submitted
        // here, directly, waiting on handed values: every queued submission
        // first (under `st`, nothing new comes).
        let fifo = sh.qsub.is_some() && item_fifo_on();
        if !fifo {
            sh.qsub_drain(crate::submit_qsub::DS_ITEM);
        }
        sh.fold_qsub_failed(&mut st);
        sh.check(&st)?;
        // The queue it will run on, before recording: a copy-lane item of
        // another family records into a pool of that family.
        let item_q = st.core.run_item_queue(queue as usize);
        let lane = sh.lane(item_q, copy_ok);
        let mut sc = sh.scratch_on(lane.family)?;
        let cb = sc.next(d)?;
        // H28: the item on the card timeline (window only).
        let span = crate::list::card_gap::begin(
            d,
            cb,
            lane.family,
            crate::list::card_gap::Kind::Item,
            item_q,
            st.sent[item_q].saturating_sub(sh.done[item_q].load(Ordering::Acquire)),
        );
        record(d, cb);
        crate::list::card_gap::end(d, cb, span);
        end(d, cb)?;
        let p = {
            let mut r = lock(&sh.reserved_now);
            let p = st.core.run_item(queue as usize, after.0);
            r[p.qi] = st.core.reserved(p.qi);
            p
        };
        let qi = p.qi;
        let value = p.value;
        let mut infos = sh.infos.take(1);
        let waits = &mut infos[0].waits;
        waits.extend(p.waits.iter().map(|&(i, v)| {
            given(&st, i, v);
            sem(sh.tl[i].semaphore, v)
        }));
        // H33: an item used to follow every earlier transfer operation, the
        // ring DMA among them (L2); on the ring lane it waits for the last
        // ring value itself (a value handed already; the ring DMA waits for
        // nothing but the ring DMA before it, so no cycle).
        if let Some(rt) = &sh.ring_tl
            && st.ring_tx > 0
        {
            waits.push(sem(rt.semaphore, st.ring_tx));
            RING_TX_DIAG[5].fetch_add(1, Ordering::Relaxed);
        }
        // A copy-back copies pool pages that earlier binds put there, and used
        // to follow them on the transfer timeline (L2). So does an item that
        // asked for that timeline's work. No other item touches the pool: it
        // must not wait for a bind, least of all on the graphics queue, where
        // everything behind it would wait too. No cycle: a bind waits only for
        // items handed out before it.
        if let Some(bt) = &sh.bind_tl
            && (copy_ok || after.0[crate::submit_core::TRANSFER] > 0)
            && st.bind_tx > 0
        {
            waits.push(sem(bt.semaphore, st.bind_tx));
        }
        crate::list::card_gap::note_signal(
            cb,
            crate::list::card_gap::waits::Lane::Title(qi as u8),
            value,
        );
        debug_assert_eq!(lane.queue, sh.lane(qi, copy_ok).queue);
        infos[0].push_cb(cb);
        infos[0].signals.push(sem(sh.tl[qi].semaphore, value));
        if fifo {
            // As the ring DMA (`submit_or_queue`): every wait names a value
            // in the FIFO ahead of it or one Vulkan has (`given`), and the
            // values of `qi` stay in submission order, the item's after
            // every queued one. The command buffer is ended and its pool is
            // retired only once `value` passes (below), which needs this
            // submission. A failure is parked and fails the submitter for
            // good at the next pump or drain, as for the release's batches.
            sh.submit_or_queue(lane, infos, ITEM_WHAT, false)?;
            ITEM_FIFO_N.fetch_add(1, Ordering::Relaxed);
        } else {
            let info = [infos[0].info()];
            let _lk = sh.lock_lane(&lane);
            let t_call = std::time::Instant::now();
            // SAFETY: as `Shared::release`; nothing is held on queue `qi`, so
            // `value` is the next value of its timeline; on transfer it waits
            // on the previous transfer value (L2). Every wait is on a value
            // already given to Vulkan (the FIFO was drained), so on a shared
            // queue it is never ahead of its signal. The lane was chosen for
            // `qi` above (same lock, same core).
            let r = unsafe { d.queue_submit2(lane.queue, &info, vk::Fence::null()) };
            // H28: the card timeline's submit stamp (window only).
            crate::list::card_gap::note_submit(
                std::iter::once(cb),
                t_call,
                std::time::Instant::now(),
            );
            if let Err(r) = r {
                // The value is reserved and will never signal: fail for good.
                let e = Error::vk(ITEM_WHAT, r);
                st.failed.get_or_insert_with(|| e.to_string());
                return Err(e);
            }
            sh.infos.give(infos);
        }
        st.sent[qi] = value;
        RUN_ITEM_COUNT[qi].fetch_add(1, Ordering::Relaxed);
        let e = epoch_with(&st, qi, value);
        sh.retire_scratch(sc, e);
        st.kick = true;
        sh.cv.notify_all();
        let ran_q = match qi {
            0 => QueueKind::Graphics,
            1 => QueueKind::Compute,
            _ => QueueKind::Transfer,
        };
        Ok((ran_q, value, e))
    }

    /// Blocks until `queue`'s timeline reaches `value` (`Ok(false)` on timeout).
    /// Unlike `wait_epoch`, does not wait on unrelated later work on other queues.
    pub fn wait_queue(&self, queue: QueueKind, value: u64, timeout_ns: u64) -> Result<bool> {
        let sems = [self.sh.tl[queue as usize].semaphore];
        let vals = [value];
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&vals);
        let t0 = std::time::Instant::now();
        // SAFETY: our semaphore; the arrays outlive the call.
        let r = match unsafe { self.sh.dev.device.wait_semaphores(&info, timeout_ns) } {
            Ok(()) => Ok(true),
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(r) => Err(Error::vk("vkWaitSemaphores (queue)", r)),
        };
        SUBMIT_SUB_NS[4].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        r
    }

    /// Blocks until every queue reaches `e` (`Ok(false)` on timeout).
    /// Whether every queue has completed `e` (WP-20b's phase 2 check).
    /// Lock-free: the completed values the watcher and earlier queries saw,
    /// and on a miss one `vkGetSemaphoreCounterValue` per queue (never the
    /// submitter's lock). A lost device reads as not reached.
    pub fn reached(&self, e: GpuEpoch) -> bool {
        let seen = |sh: &Shared| {
            sh.done
                .iter()
                .zip(e.0)
                .all(|(d, v)| d.load(Ordering::Acquire) >= v)
        };
        seen(&self.sh) || (self.sh.completed().is_ok() && seen(&self.sh))
    }

    pub fn wait_epoch(&self, e: GpuEpoch, timeout_ns: u64) -> Result<bool> {
        let sems = [
            self.sh.tl[0].semaphore,
            self.sh.tl[1].semaphore,
            self.sh.tl[2].semaphore,
        ];
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&e.0);
        let t0 = std::time::Instant::now();
        // SAFETY: our semaphores; the arrays outlive the call.
        let r = match unsafe { self.sh.dev.device.wait_semaphores(&info, timeout_ns) } {
            Ok(()) => Ok(true),
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(r) => Err(Error::vk("vkWaitSemaphores (epoch)", r)),
        };
        SUBMIT_SUB_NS[4].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        r
    }

    /// The epoch every queue has submitted up to (reserved values included):
    /// what copy-back orders after when the engine names no epoch.
    /// Reads the leaf `reserved_now` copy updated before `pump` / `queue_submit2`,
    /// so title threads and `vk-dead-drain` never stall behind `release_before`.
    pub fn submitted(&self) -> GpuEpoch {
        GpuEpoch(*lock(&self.sh.reserved_now))
    }

    /// Runs `f` with `queue`'s handle under the submitter's lock (present;
    /// anything else that must use a queue the submitter owns).
    pub fn with_queue<R>(&self, queue: QueueKind, f: impl FnOnce(vk::Queue) -> R) -> R {
        let _st = lock(&self.sh.st);
        // H24: every queued submission made first (`f` may wait on or follow
        // anything handed), before any queue lock.
        self.sh.qsub_drain(crate::submit_qsub::DS_QUEUE);
        // Transfer: the copy lane itself (`Queues::transfer`).
        let lane = self.sh.lane(queue as usize, true);
        if lane.gfx {
            // T1.4: under `st` (no new pushes), before `gfx_queue`.
            self.sh.drain_presents();
        }
        let _lk = self.sh.lock_lane(&lane);
        f(lane.queue)
    }

    /// Runs `f` with the device idle, under the submitter's lock (every
    /// queue it owns is ours meanwhile): re-making or dropping a swapchain.
    /// Everything handed to Vulkan waits only on values already handed, so
    /// the wait ends without the title.
    pub fn with_idle<R>(&self, f: impl FnOnce() -> R) -> Result<R> {
        let _st = lock(&self.sh.st);
        // T1.4: every present the `vk-present` thread has (queued or in the
        // driver) returns before the swapchain or the device is touched.
        // Under `st` nothing new is queued; the thread never takes `st`, and
        // needs `gfx_queue`, so this comes before taking it.
        self.sh.drain_presents();
        let _gq = lock(&self.sh.gfx_queue);
        let _cq = lock(&self.sh.dev.compute_queue);
        let _tq = lock(&self.sh.dev.transfer_queue);
        let _rq = lock(&self.sh.dev.ring_queue);
        let _bq = lock(&self.sh.dev.bind_queue);
        // SAFETY: the submitter's queues are used under this lock only.
        unsafe { self.sh.dev.device.device_wait_idle() }
            .map_err(|r| Error::vk("vkDeviceWaitIdle (flip)", r))?;
        Ok(f())
    }
}

#[cfg(test)]
#[path = "submit_regroup_tests.rs"]
mod regroup_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::list::ValueWrite;
    use std::sync::atomic::{AtomicU32, Ordering};

    // W39-3: the watcher reports a queue once, when it goes from work in
    // flight to everything handed completed; not while it stays dry, and
    // again after new work.
    #[test]
    fn vk_cpu_dry_edges_fire_once_per_busy_to_dry_change() {
        let mut was = [true; 3];
        // Graphics busy, compute busy: nothing went dry.
        assert_eq!(dry_edges(&mut was, &[5, 3, 0], &[4, 2, 0]), [false; 3]);
        // Graphics completes everything: one edge.
        assert_eq!(
            dry_edges(&mut was, &[5, 3, 0], &[5, 2, 0]),
            [true, false, false]
        );
        // Still dry: no edge again.
        assert_eq!(dry_edges(&mut was, &[5, 3, 0], &[5, 2, 0]), [false; 3]);
        // Compute completes; graphics gets new work.
        assert_eq!(
            dry_edges(&mut was, &[6, 3, 0], &[5, 3, 0]),
            [false, true, false]
        );
        // Graphics completes the new work: an edge again.
        assert_eq!(
            dry_edges(&mut was, &[6, 3, 0], &[6, 3, 0]),
            [true, false, false]
        );
    }

    // Frame pacing (12-09): the present gate and skip follow what the glue
    // sets each frame (the in-run A/B), whatever the environment said.
    #[test]
    fn vk_cpu_present_gate_and_skip_follow_the_glue() {
        set_present_gate(false);
        set_present_skip(false);
        assert!(!present_gate() && !present_skip());
        set_present_gate(true);
        set_present_skip(true);
        assert!(present_gate() && present_skip());
    }

    // H26: the wait before the driver follows the glue's setting each
    // frame (the in-run A/B), and the environment's reading takes `0`,
    // `off` and `false`. Left on (the default) for the other tests.
    #[test]
    fn vk_cpu_present_wait_before_khr_follows_the_glue() {
        set_present_wait_before_khr(false);
        assert!(!present_wait_before_khr());
        set_present_wait_before_khr(true);
        assert!(present_wait_before_khr());
    }

    /// H26 Part 2: every [`RingPrefetch`] the submitter told the glue (a
    /// process-wide recorder: the hook is set once).
    static PREFETCH_SEEN: Mutex<Vec<RingPrefetch>> = Mutex::new(Vec::new());

    fn record_prefetch(k: RingPrefetch) {
        let mut g = PREFETCH_SEEN.lock().unwrap_or_else(|p| p.into_inner());
        if g.len() > 4096 {
            g.clear();
        }
        g.push(k);
    }

    // H26 Part 2 on the card: a release with a memory half asks the glue
    // for a ring drain covering every list it may carry: `need` is at least
    // the stamp of the pipe job its lists came in (taken at that job's push,
    // with the early kick), and for lists executed off the pipe at least
    // the sequence when they were executed. VVL clean.
    #[test]
    fn vk_gpu_h26_release_need_covers_the_stamps_of_its_lists() {
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        set_ring_prefetch_hook(record_prefetch);
        if RING_PREFETCH_HOOK.get() != Some(&(record_prefetch as fn(RingPrefetch))) {
            eprintln!("note: another prefetch hook is set; nothing to check");
            return;
        }
        let mr =
            crate::mem::release::tests::Rig::new(k, 62, crate::mem::release::tests::RING, false);
        let mem = MemRelease::new(mr.engine.clone(), mr.staging.clone(), mr.pool.clone());
        let r = rig_with(k, Some(mem), None);
        let releases = |from: usize| -> Vec<u64> {
            PREFETCH_SEEN.lock().unwrap()[from..]
                .iter()
                .filter_map(|p| match *p {
                    RingPrefetch::Release { need, .. } => Some(need),
                    RingPrefetch::Early { .. } => None,
                })
                .collect()
        };
        for round in 0..4u32 {
            let i = round as usize;
            // As the pipe does: stamped (and the early drain kicked) as the
            // flush is pushed, the lists executed in the job.
            let from = PREFETCH_SEEN.lock().unwrap().len();
            let stamp = ring_ww_mark();
            assert!(
                PREFETCH_SEEN.lock().unwrap()[from..].contains(&RingPrefetch::Early { stamp }),
                "round {round}: the early kick"
            );
            let (title, card) = r.at(i);
            let l = r.list(
                dev,
                vec![(
                    None,
                    vec![ValueWrite {
                        address: title,
                        gpu: card,
                        value: u64::from(round + 1),
                        wide: false,
                    }],
                    &|_| {},
                )],
            );
            let e = crate::pipe::with_ring_stamp(stamp, || {
                r.s.submit(dev, QueueKind::Graphics, vec![l], 0).unwrap()
            });
            assert!(r.h.wait_epoch(e, 5 * SECOND).unwrap(), "round {round} ran");
            let needs = releases(from);
            assert!(
                !needs.is_empty(),
                "round {round}: a release with a memory half"
            );
            assert!(
                needs.iter().all(|&n| n >= stamp),
                "round {round}: need {needs:?} below the job's stamp {stamp}"
            );
            // Off the pipe: stamped as it is executed.
            let from = PREFETCH_SEEN.lock().unwrap().len();
            let seq0 = ring_ww_seq();
            let (title, card) = r.at(i + 8);
            let l = r.list(
                dev,
                vec![(
                    None,
                    vec![ValueWrite {
                        address: title,
                        gpu: card,
                        value: u64::from(round + 1),
                        wide: false,
                    }],
                    &|_| {},
                )],
            );
            let e = r.s.submit(dev, QueueKind::Graphics, vec![l], 0).unwrap();
            assert!(r.h.wait_epoch(e, 5 * SECOND).unwrap());
            let needs = releases(from);
            assert!(!needs.is_empty());
            assert!(
                needs.iter().all(|&n| n > seq0),
                "round {round}: need {needs:?} not past {seq0}"
            );
            assert_eq!(r.get(i), round + 1);
            assert_eq!(r.get(i + 8), round + 1);
        }
        r.end(dev);
        mr.finish();
        k.vvl_check().unwrap();
    }

    // vk-lead 12-02: the wait check (`given`): a wait on a value Vulkan has is fine; one beyond
    // it (rung 0.5's deadlock shape) is caught in debug builds.
    #[test]
    fn vk_cpu_a_wait_beyond_what_vulkan_has_is_caught() {
        let st = State {
            sent: [5, 0, 3],
            ..State::default()
        };
        given(&st, 0, 5);
        given(&st, 2, 3);
        if cfg!(debug_assertions) {
            let beyond =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| given(&st, 2, 4)));
            assert!(
                beyond.is_err(),
                "a wait on transfer 4 with 3 given is caught"
            );
        }
    }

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
        /// The submitter's creation prelude (H17a: a zero fill there is a
        /// prelude that wrote memory).
        prelude: Arc<Prelude>,
    }

    fn rig(k: &'static crate::testkit::Kit) -> Rig {
        rig_with(k, None, None)
    }

    /// [`rig`] with a memory half and a release hook (H18a's card test: the
    /// hook runs only in a release with a memory half).
    fn rig_with(
        k: &'static crate::testkit::Kit,
        mem: Option<MemRelease>,
        on_release: Option<ReleaseHook>,
    ) -> Rig {
        let dev = &k.dev;
        let arenas = Arc::new(CmdArenaPool::new(dev));
        let writer = Arc::new(ValueWriter::new(dev).unwrap());
        let slab = Arc::new(FenceSlab::new(dev, 8).unwrap());
        // Shared with the copy lane (the copy-lane card test copies it there).
        let vals = dev
            .buffer_copy_lane(
                4096,
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .unwrap();
        vals.words().fill(0);
        let (base, end) = (vals.mapped as u64, vals.mapped as u64 + 4096);
        let read: TitleRead = Box::new(move |addr, out| {
            // As `Engine::read_bytes`: title memory only; anything else
            // (a fence slot's address) is unreadable here.
            if addr < base || addr + out.len() as u64 > end {
                return false;
            }
            for (i, b) in out.iter_mut().enumerate() {
                // SAFETY: inside `vals`' mapping (checked above).
                *b = unsafe { std::ptr::read_volatile((addr as *const u8).add(i)) };
            }
            true
        });
        let prelude = Arc::new(Prelude::default());
        let s = Submitter::new(
            DevRef::Static(dev),
            SubmitDeps {
                mem,
                prelude: prelude.clone(),
                arenas: arenas.clone(),
                writer: writer.clone(),
                slab: slab.clone(),
                read,
                on_release,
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
            prelude,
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
            self.list_on(dev, QueueKind::Graphics, segs)
        }

        /// [`Rig::list`] for execution on `queue` (Wave 17B: from that
        /// queue's family, `CmdArenaPool::for_queue`).
        fn list_on(
            &self,
            dev: &Device,
            queue: QueueKind,
            segs: Vec<(
                Option<ValueWait>,
                Vec<ValueWrite>,
                &dyn Fn(vk::CommandBuffer),
            )>,
        ) -> Recorded {
            use vk::AccessFlags2 as A;
            use vk::PipelineStageFlags2 as S;
            let d = &dev.device;
            let arena = self.arenas.for_queue(dev, queue).checkout(dev).unwrap();
            let mut segments = Vec::new();
            for (wait, writes, extra) in segs {
                let ci = vk::CommandBufferAllocateInfo::default()
                    .command_pool(arena.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1);
                // SAFETY: the arena's pool, this thread; freed with the pool.
                let cb = unsafe { d.allocate_command_buffers(&ci) }.unwrap()[0];
                // As the recorder begins them (`list::begin_cb`).
                let flags = if crate::list::simultaneous_use() {
                    vk::CommandBufferUsageFlags::SIMULTANEOUS_USE
                } else {
                    vk::CommandBufferUsageFlags::empty()
                };
                // SAFETY: a fresh buffer.
                unsafe {
                    d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(flags))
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
                segments.push(crate::list::Segment {
                    cb,
                    wait,
                    writes,
                    run: Vec::new(),
                    rt_async: Vec::new(),
                    reads_rt: false,
                });
            }
            Recorded {
                segments,
                clamps: Vec::new(),
                hoisted: None,
                gpu_writes: Vec::new(),
                named: Vec::new(),
                named_exact: None,
                named_weak: Vec::new(),
                staged: Vec::new(),
                counters: Default::default(),
                arena,
                seq: 0,
                has_rt_build: false,
                reads_rt: false,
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
    fn vk_gpu_the_lock_free_held_read_follows_a_held_head_and_its_release() {
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        let r = rig(k);
        let none = &|_: vk::CommandBuffer| {};
        for q in [QueueKind::Graphics, QueueKind::Compute, QueueKind::Transfer] {
            assert!(!r.h.held(q), "nothing held at start");
        }
        let (addr, _) = r.at(0);
        let w = ValueWait {
            address: addr,
            comparison: 3,
            reference: 7,
            wide: false,
        };
        let l = r.list(dev, vec![(Some(w), vec![], none)]);
        let e = r.s.submit(dev, QueueKind::Graphics, vec![l], 0).unwrap();
        assert_eq!(r.s.held(QueueKind::Graphics), 1);
        assert!(r.h.held(QueueKind::Graphics), "graphics holds its list");
        assert!(!r.h.held(QueueKind::Compute));
        assert!(!r.h.held(QueueKind::Transfer));
        r.set(0, 7);
        assert!(r.h.wait_epoch(e, 5 * SECOND).unwrap());
        assert!(
            !r.h.held(QueueKind::Graphics),
            "stored by the pump that released it, before the card ran it"
        );
        r.end(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_reached_is_lock_free_and_follows_the_timelines() {
        // WP-20b (vk-mem 12-02): phase 2 asks `reached(E_copy)` at title
        // entry points, never under the submitter's lock.
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        let r = rig(k);
        let e =
            r.h.run_item(QueueKind::Compute, GpuEpoch::default(), &mut |_, _| {})
                .unwrap();
        assert!(!r.h.reached(GpuEpoch([0, e.0[1] + 5, 0])), "not yet given");
        assert!(r.h.wait_epoch(e, 5 * SECOND).unwrap());
        // Held lock: `reached` still answers (it never takes `st`).
        {
            let _st = lock(&r.s.sh.st);
            assert!(r.h.reached(e));
        }
        assert!(r.h.reached(GpuEpoch::default()));
        r.end(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_the_release_hook_is_set_once() {
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        let r = rig(k);
        assert!(r.s.set_release_hook(Box::new(|_, _, _| {})));
        assert!(
            !r.s.set_release_hook(Box::new(|_, _, _| {})),
            "a second hook is refused"
        );
        r.end(dev);
        k.vvl_check().unwrap();
    }

    /// vk-w24a: with the heaps handed over, every release's prelude ends with
    /// their bind and a no-op dispatch (the texture-header flush before the
    /// batch's lists), and the batch runs clean (VVL); a second set is
    /// refused.
    #[test]
    fn vk_gpu_w24a_each_release_prelude_binds_and_dispatches() {
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        if dev.dbuf.is_none() {
            eprintln!("skipped: no VK_EXT_descriptor_buffer");
            return;
        }
        let dir = std::env::temp_dir().join(format!("vk-w24a-carrier-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let heap = crate::desc::Heap::new(dev, 1024).unwrap();
        let samplers = crate::desc::SamplerHeap::new(dev, 16, &dir).unwrap();
        let layouts = crate::shader::pipeline::Layouts::new(
            dev,
            heap.set_layout,
            samplers.set_layout,
            heap.root_views.set_layout,
        );
        let layout = layouts.for_push_bytes(&dev.device, 0).unwrap();
        // The heap's own set-up (its packers' self-check with made-up
        // addresses) is not what this test checks: its messages go here.
        let _ = crate::device::take_messages();
        let addrs = heap.addrs(&samplers);
        let noop = crate::desc::tic_flush::carrier_pipeline(dev, addrs.resource, layout);
        if dev.props.vendor_id == 0x10de
            || std::env::var("VICTORY_VK_TIC_FLUSH").as_deref() == Ok("1")
        {
            assert!(
                noop.is_some(),
                "the no-op program is made where the flush is"
            );
            assert_eq!(
                crate::desc::tic_flush::carrier_pipeline(dev, addrs.resource, layout),
                noop,
                "made once a layout"
            );
        }
        let no_pipe = crate::desc::tic_flush::CARRIER_NO_PIPE.load(Ordering::Relaxed);
        let r = rig(k);
        assert!(r.s.set_header_carrier(addrs, layout, noop));
        assert!(
            !r.s.set_header_carrier(addrs, layout, noop),
            "a second carrier is refused"
        );
        let f = r.slab.take(0).unwrap();
        let before = crate::desc::tic_flush::CARRIER_FLUSHES.load(Ordering::Relaxed);
        let mut epochs = Vec::new();
        for (i, q) in [QueueKind::Graphics, QueueKind::Compute, QueueKind::Graphics]
            .into_iter()
            .enumerate()
        {
            // A view made since the queue's last flush (as the sync's are).
            crate::desc::cache::VIEWS_MADE.fetch_add(1, Ordering::SeqCst);
            let e = r.s.signal_title_fence(dev, q, &f, i as u64 + 1).unwrap();
            assert!(r.h.wait_epoch(e, 5 * SECOND).unwrap());
            epochs.push(e);
        }
        assert_eq!((f.value(), epochs.len()), (3, 3));
        let flushed = crate::desc::tic_flush::CARRIER_FLUSHES.load(Ordering::Relaxed) - before;
        if crate::desc::tic_flush::carrier_on() {
            assert!(flushed >= 3, "one prelude flush a release: {flushed}");
        } else {
            assert_eq!(flushed, 0, "VICTORY_VK_W24A_FIX=0: none");
        }
        if noop.is_some() {
            assert_eq!(
                crate::desc::tic_flush::CARRIER_NO_PIPE.load(Ordering::Relaxed),
                no_pipe,
                "every flush dispatched"
            );
        }
        // No view made since: the next release on the queue needs none (a
        // test beside this one may make views: then it flushes).
        let seen = |c: &AtomicU64| c.load(Ordering::Relaxed);
        let (fl, sk) = (
            seen(&crate::desc::tic_flush::CARRIER_FLUSHES),
            seen(&crate::desc::tic_flush::CARRIER_SKIPPED),
        );
        let last =
            r.s.signal_title_fence(dev, QueueKind::Graphics, &f, 4)
                .unwrap();
        assert!(r.h.wait_epoch(last, 5 * SECOND).unwrap());
        assert_eq!(f.value(), 4);
        if crate::desc::tic_flush::carrier_on() {
            assert!(
                seen(&crate::desc::tic_flush::CARRIER_FLUSHES)
                    + seen(&crate::desc::tic_flush::CARRIER_SKIPPED)
                    > fl + sk,
                "the release's prelude flushed or skipped"
            );
        }
        r.slab.give_back(f, last, r.s.retire());
        r.end(dev);
        layouts.destroy(dev);
        heap.destroy(dev);
        samplers.destroy(dev);
        let _ = std::fs::remove_dir_all(&dir);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_h18b_lists_and_signals_in_one_pump_keep_values_and_order() {
        // H18b-B: a list and three title Signals given in one call go out in
        // one vkQueueSubmit2 with the values the separate calls reserve
        // (the list's segment, then each signal in order); each signal keeps
        // its own value (a compute Wait on the middle one is released by it,
        // not by the last); every store lands after the list's commands (a
        // completion hook of the first signal reads the list's write); and
        // signals alone share one call too.
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        let r = rig(k);
        let f = r.slab.take(0).unwrap();
        let g = r.slab.take(0).unwrap();
        let h = r.slab.take(0).unwrap();
        // The separate calls first: their values.
        let none = &|_: vk::CommandBuffer| {};
        let e_list =
            r.s.submit(
                dev,
                QueueKind::Graphics,
                vec![r.list(dev, vec![(None, vec![], none)])],
                0,
            )
            .unwrap();
        let e_f =
            r.s.signal_title_fence(dev, QueueKind::Graphics, &f, 1)
                .unwrap();
        let e_g =
            r.s.signal_title_fence(dev, QueueKind::Graphics, &g, 1)
                .unwrap();
        assert!(r.h.wait_epoch(e_g, 5 * SECOND).unwrap());
        assert_eq!((e_f.0[0], e_g.0[0]), (e_list.0[0] + 1, e_list.0[0] + 2));
        assert_eq!((f.value(), g.value()), (1, 1));
        // Compute: Wait(g >= 2), then Signal(h, 9): held behind the wait.
        r.s.wait_title_fence(QueueKind::Compute, &g, 2).unwrap();
        let e_h =
            r.s.signal_title_fence(dev, QueueKind::Compute, &h, 9)
                .unwrap();
        assert_eq!(r.s.held(QueueKind::Compute), 2);
        // The list writes word 2 = 7; f's hook reads it when f reaches 2.
        let (w, w_gpu) = r.at(2);
        let write = ValueWrite {
            address: w,
            gpu: w_gpu,
            value: 7,
            wide: false,
        };
        let seen = Arc::new(AtomicU64::new(u64::MAX));
        let seen2 = seen.clone();
        let word = w as usize;
        r.s.on_completion_fn(
            &f,
            2,
            Box::new(move || {
                // SAFETY: `vals` outlives the test's waits (the hook runs
                // before `wait_until` below returns).
                let v = unsafe { std::ptr::read_volatile(word as *const u32) };
                seen2.store(u64::from(v), Ordering::Release);
            }),
        );
        let q0: [u64; 4] = std::array::from_fn(|k| QSUB_COUNT[0][k].load(Ordering::Relaxed));
        let sig0 = QSUB_SIG_ONLY[0].load(Ordering::Relaxed);
        let exec =
            r.s.executable(r.list(dev, vec![(None, vec![write], none)]), None);
        let (e_l2, sigs) =
            r.s.execute_batches_then_signal(
                dev,
                QueueKind::Graphics,
                vec![(exec, 1)],
                0,
                &[(f, 2), (g, 2), (f, 3)],
            )
            .unwrap();
        let base = e_g.0[0];
        assert_eq!(e_l2.0[0], base + 1, "the list's value as a separate submit");
        let vals: Vec<u64> = sigs.iter().map(|e| e.0[0]).collect();
        assert_eq!(
            vals,
            vec![base + 2, base + 3, base + 4],
            "each signal its own value"
        );
        assert!(r.h.wait_epoch(sigs[2], 5 * SECOND).unwrap());
        assert_eq!((f.value(), g.value(), r.get(2)), (3, 2, 7));
        wait_until("f's hook", || seen.load(Ordering::Acquire) != u64::MAX);
        assert_eq!(
            seen.load(Ordering::Acquire),
            7,
            "the store is after the list's"
        );
        let q1: [u64; 4] = std::array::from_fn(|k| QSUB_COUNT[0][k].load(Ordering::Relaxed));
        if q1[0] >= q0[0] {
            assert_eq!(
                q1[0] - q0[0],
                1,
                "one vkQueueSubmit2 for the list and its signals"
            );
            if merge_infos() && fold::fold_on() {
                assert_eq!(q1[1] - q0[1], 1, "the signals end the list's info");
            } else {
                assert!(q1[1] - q0[1] >= 3, "each signal closes its own info");
            }
            assert_eq!(QSUB_SIG_ONLY[0].load(Ordering::Relaxed), sig0);
        }
        // The compute wait named g's own value: released, h stored.
        assert!(r.h.wait_epoch(e_h, 5 * SECOND).unwrap());
        assert_eq!(h.value(), 9);
        assert_eq!(r.s.held(QueueKind::Compute), 0);
        // Signals alone: one call, consecutive values.
        let q0: [u64; 4] = std::array::from_fn(|k| QSUB_COUNT[0][k].load(Ordering::Relaxed));
        let sig0 = QSUB_SIG_ONLY[0].load(Ordering::Relaxed);
        let es =
            r.s.signal_title_fences(QueueKind::Graphics, &[(f, 4), (g, 5), (f, 6)])
                .unwrap();
        let vals: Vec<u64> = es.iter().map(|e| e.0[0]).collect();
        assert_eq!(vals, vec![base + 5, base + 6, base + 7]);
        assert!(r.h.wait_epoch(es[2], 5 * SECOND).unwrap());
        assert_eq!((f.value(), g.value()), (6, 5));
        let q1: [u64; 4] = std::array::from_fn(|k| QSUB_COUNT[0][k].load(Ordering::Relaxed));
        let sig1 = QSUB_SIG_ONLY[0].load(Ordering::Relaxed);
        if q1[0] >= q0[0] && sig1 >= sig0 {
            assert_eq!((q1[0] - q0[0], sig1 - sig0), (1, 1), "one signal-only call");
        }
        let last = es[2];
        r.slab.give_back(f, last, r.s.retire());
        r.slab.give_back(g, last, r.s.retire());
        r.slab.give_back(h, e_h, r.s.retire());
        r.end(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_h28_card_gap_times_the_prelude_and_stamps_the_lists() {
        // H28: with the card timeline's window open, a release times its
        // prelude (a span on the graphics timeline, stamped with its
        // vkQueueSubmit2) and registers its list's command buffer with the
        // queue and the stamp; the submitter's destroy drops the clock.
        use crate::list::card_gap as cg;
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        let r = rig(k);
        cg::test_open(dev);
        let noop: &dyn Fn(vk::CommandBuffer) = &|_| {};
        let l = r.list(dev, vec![(None, vec![], noop)]);
        let seg_cb = l.segments[0].cb;
        let e = r.s.submit(dev, QueueKind::Graphics, vec![l], 0).unwrap();
        assert!(r.h.wait_epoch(e, 5 * SECOND).unwrap());
        let reg = cg::list_sub(seg_cb).expect("the list was registered");
        assert_eq!(reg.q, 0);
        assert!(reg.sub.is_some(), "stamped by its vkQueueSubmit2");
        cg::close();
        let t = cg::take().expect("a clock");
        assert!(
            t.spans
                .iter()
                .any(|s| s.kind == cg::Kind::Prelude && s.q == 0 && s.sub.is_some()),
            "the prelude was timed and stamped ({} spans, {} unread)",
            t.spans.len(),
            t.unread
        );
        r.end(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_busy_stamps_bracket_infos_and_count_executing_time() {
        // vk-submit-idle: each submit info on the graphics queue goes out
        // between two timestamp command buffers; once its value completes
        // the watcher harvests the pair and the executing time grows. The
        // stamp buffers are reused only after harvest (many releases, more
        // than one turn of a small part of the ring), VVL clean.
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        if !crate::submit_busy::on() {
            return;
        }
        let dev = &k.dev;
        use crate::submit_busy::tests::FORCE_SAMPLE;
        FORCE_SAMPLE.store(1, Ordering::Relaxed);
        let r = rig(k);
        FORCE_SAMPLE.store(u64::MAX, Ordering::Relaxed);
        assert!(r.s.sh.busy.is_some(), "stamps made on this card");
        let before = crate::submit_busy::card_exec_ns();
        let fill: &dyn Fn(vk::CommandBuffer) = &|_| {};
        let mut last = None;
        for _ in 0..64 {
            let l = r.list(dev, vec![(None, vec![], fill)]);
            last = Some(r.s.submit(dev, QueueKind::Graphics, vec![l], 0).unwrap());
        }
        assert!(r.h.wait_epoch(last.unwrap(), 5 * SECOND).unwrap());
        // The watcher harvests at its next looks.
        let t = std::time::Instant::now();
        while r.s.sh.busy.as_ref().unwrap().pending_len() > 0
            && t.elapsed() < std::time::Duration::from_secs(5)
        {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(
            r.s.sh.busy.as_ref().unwrap().pending_len(),
            0,
            "every pair harvested"
        );
        assert!(
            crate::submit_busy::card_exec_ns() > before,
            "executing time counted"
        );
        r.end(dev);
        k.vvl_check().unwrap();
    }

    /// `submit_busy`'s card cost (run by name, `--ignored`): 64 items of
    /// small independent fills (no barrier between items, so the card may
    /// overlap them), submit to completion, best of 5, in ms.
    #[test]
    #[ignore]
    fn vk_gpu_busy_stamps_cost() {
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        let d = &dev.device;
        let r = rig(k);
        let bufs: Vec<_> = (0..64)
            .map(|_| {
                dev.buffer(
                    32 << 20,
                    vk::BufferUsageFlags::TRANSFER_DST,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                )
                .unwrap()
            })
            .collect();
        let mut best = f64::MAX;
        for _ in 0..5 {
            let fills: Vec<Box<dyn Fn(vk::CommandBuffer)>> = bufs
                .iter()
                .map(|b| {
                    let buf = b.buffer;
                    Box::new(move |cb: vk::CommandBuffer| {
                        // SAFETY: recording; the buffer is ours.
                        unsafe { d.cmd_fill_buffer(cb, buf, 0, vk::WHOLE_SIZE, 7) };
                    }) as Box<dyn Fn(vk::CommandBuffer)>
                })
                .collect();
            let lists = fills
                .iter()
                .map(|f| r.list(dev, vec![(None, vec![], f.as_ref())]))
                .collect();
            let t = std::time::Instant::now();
            let e = r.s.submit(dev, QueueKind::Graphics, lists, 0).unwrap();
            assert!(r.h.wait_epoch(e, 5 * SECOND).unwrap());
            best = best.min(t.elapsed().as_secs_f64() * 1e3);
        }
        eprintln!(
            "busy stamps cost: 64 items in {best:.3} ms (stamps {})",
            r.s.sh.busy.is_some()
        );
        for b in &bufs {
            dev.free(b);
        }
        r.end(dev);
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
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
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
            for i in 0..8 {
                if i > 0 {
                    // Each fill after the last (sync validation: two fills
                    // of one buffer are a write-after-write hazard).
                    barrier(
                        d,
                        cb,
                        (S::CLEAR, A::TRANSFER_WRITE),
                        (S::CLEAR, A::TRANSFER_WRITE),
                    );
                }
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
        let l = r.list_on(dev, QueueKind::Compute, vec![(None, vec![write], &fill)]);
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

    /// Wave 10D: a graphics segment that waits on a compute write the title
    /// gives *later* (graphics first in title order) is held on the host
    /// until the compute list goes to Vulkan, then waits on compute's
    /// timeline behind it. With graphics and compute on one Vulkan queue
    /// (`single_gr`) a wait handed ahead of its signal would hang the queue
    /// for good; this finishes in order in every mode.
    #[test]
    fn vk_gpu_a_wait_on_later_compute_work_never_sits_ahead_on_a_shared_queue() {
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        let d = &dev.device;
        let r = rig(k);
        let (x, x_gpu) = r.at(4);
        let copy = |cb: vk::CommandBuffer| {
            let region = [vk::BufferCopy2::default()
                .src_offset(16)
                .dst_offset(40)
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
        // Graphics first: wait for x == 9, then copy x to word 10.
        let lg = r.list(dev, vec![(Some(w), vec![], &copy)]);
        let eg = r.s.submit(dev, QueueKind::Graphics, vec![lg], 0).unwrap();
        assert_eq!(r.s.held(QueueKind::Graphics), 1, "nothing writes x yet");
        // Then compute writes x = 9 (and a wait on graphics' handed value 0:
        // none), given at once; the graphics segment follows it.
        let write = ValueWrite {
            address: x,
            gpu: x_gpu,
            value: 9,
            wide: false,
        };
        let lc = r.list_on(dev, QueueKind::Compute, vec![(None, vec![write], none)]);
        let ec = r.s.submit(dev, QueueKind::Compute, vec![lc], 0).unwrap();
        assert!(r.h.wait_epoch(ec, 5 * SECOND).unwrap(), "compute ran");
        assert!(
            r.h.wait_epoch(eg, 5 * SECOND).unwrap(),
            "graphics ran after the compute write (no queue deadlock)"
        );
        assert_eq!(r.get(10), 9, "the copy read compute's write");
        assert_eq!(r.s.held(QueueKind::Graphics), 0);
        // Mode layout: one queue for graphics and compute unless legacy or
        // async_compute.
        let q = dev.queues;
        if q.mode != crate::device::queues::Mode::Legacy && !q.compute_apart() {
            assert_eq!(q.graphics, q.compute);
        }
        r.end(dev);
        k.vvl_check().unwrap();
    }

    /// Wave 10D: a copy item (`run_copy_item_ex`) on the transfer timeline
    /// runs on the copy lane (`Queues::transfer`: the copy family in
    /// `single_gr`), after the graphics work it names, while graphics holds
    /// title work; a moved non-copy item runs on a graphics-family queue.
    /// Buffers shared with the copy lane (`buffer_copy_lane`).
    #[test]
    fn vk_gpu_a_copy_item_runs_on_the_copy_lane_after_graphics_work() {
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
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
        // Graphics: slow fills, then x = 9.
        let fill = |cb: vk::CommandBuffer| {
            for i in 0..8 {
                if i > 0 {
                    barrier(
                        d,
                        cb,
                        (S::CLEAR, A::TRANSFER_WRITE),
                        (S::CLEAR, A::TRANSFER_WRITE),
                    );
                }
                // SAFETY: recording; `big` is ours.
                unsafe { d.cmd_fill_buffer(cb, big.buffer, 0, vk::WHOLE_SIZE, 0x5A5A_5A5A) };
            }
        };
        let (x, x_gpu) = r.at(4);
        let write = ValueWrite {
            address: x,
            gpu: x_gpu,
            value: 9,
            wide: false,
        };
        let lg = r.list(dev, vec![(None, vec![write], &fill)]);
        let eg = r.s.submit(dev, QueueKind::Graphics, vec![lg], 0).unwrap();
        // Graphics now holds title work (a wait nothing meets yet).
        let (gate, _) = r.at(2);
        let none = &|_: vk::CommandBuffer| {};
        let held = r.list(
            dev,
            vec![(
                Some(ValueWait {
                    address: gate,
                    comparison: 3,
                    reference: 1,
                    wide: false,
                }),
                vec![],
                none,
            )],
        );
        let eh = r.s.submit(dev, QueueKind::Graphics, vec![held], 0).unwrap();
        assert!(r.h.held(QueueKind::Graphics));
        // The copy item: word 4 -> word 12, then visible to the host. Only
        // transfer stages and HOST: valid on a transfer-only queue.
        let vals = r.vals.buffer;
        let (ran_q, ran_v, _) =
            r.h.run_copy_item_ex(QueueKind::Transfer, eg, &mut |d, cb| {
                barrier(
                    d,
                    cb,
                    (S::ALL_TRANSFER, A::MEMORY_WRITE),
                    (S::ALL_TRANSFER, A::TRANSFER_READ | A::TRANSFER_WRITE),
                );
                let region = [vk::BufferCopy::default()
                    .src_offset(16)
                    .dst_offset(48)
                    .size(4)];
                // SAFETY: recording; `vals` is ours.
                unsafe { d.cmd_copy_buffer(cb, vals, vals, &region) };
                barrier(
                    d,
                    cb,
                    (S::ALL_TRANSFER, A::TRANSFER_WRITE),
                    (S::HOST, A::HOST_READ),
                );
            })
            .unwrap();
        assert_eq!(ran_q, QueueKind::Transfer);
        assert!(r.h.wait_queue(ran_q, ran_v, 5 * SECOND).unwrap());
        assert_eq!(r.get(12), 9, "the copy ran after graphics' write");
        // A moved non-copy item (graphics holds title work): the transfer
        // timeline, on a graphics-family queue (a fill: not a copy-lane op
        // on every family; here only to show it runs).
        let small = r.vals.buffer;
        let (mq, mv, _) =
            r.h.run_item_ex(QueueKind::Graphics, GpuEpoch::default(), &mut |d, cb| {
                // SAFETY: recording; `vals` is ours.
                unsafe { d.cmd_fill_buffer(cb, small, 64, 4, 7) };
                dev.host_read_barrier(cb);
            })
            .unwrap();
        assert_eq!(mq, QueueKind::Transfer, "moved off graphics");
        assert!(r.h.wait_queue(mq, mv, 5 * SECOND).unwrap());
        assert_eq!(r.get(16), 7);
        let q = dev.queues;
        if q.mode == crate::device::queues::Mode::SingleGr && q.transfer_family != q.family {
            assert_eq!(r.s.sh.lane(2, true).queue, q.transfer, "the copy lane");
            assert_eq!(r.s.sh.lane(2, true).family, q.transfer_family);
            assert_eq!(r.s.sh.lane(2, false).queue, q.graphics, "moved items");
        }
        r.set(2, 1);
        assert!(r.h.wait_epoch(eh, 5 * SECOND).unwrap());
        dev.free(&big);
        r.end(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_a_list_executed_again_while_pending_waits_and_merges_infos() {
        // vk-submit-gpu-bubble (12-10): without SIMULTANEOUS_USE (the rig's
        // command buffers have no flag, as the recorder's by default) a list
        // executed again while its last execution on the queue is pending
        // (twice in one call, or again at once) is held in the FIFO until
        // that one completes; VVL finds no pending command buffer handed
        // again. Lists with no wait
        // and no value write share submit infos.
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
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
        // Slow, so the last execution is still pending at the next.
        let fill = |cb: vk::CommandBuffer| {
            for _ in 0..8 {
                barrier(
                    d,
                    cb,
                    (S::ALL_COMMANDS, A::MEMORY_WRITE),
                    (S::CLEAR, A::TRANSFER_WRITE),
                );
                // SAFETY: recording; `big` is ours.
                unsafe { d.cmd_fill_buffer(cb, big.buffer, 0, vk::WHOLE_SIZE, 0x5A5A_5A5A) };
            }
        };
        let (x, x_gpu) = r.at(4);
        let write = ValueWrite {
            address: x,
            gpu: x_gpu,
            value: 3,
            wide: false,
        };
        let l = r.list(dev, vec![(None, vec![write], &fill)]);
        let ex = r.s.executable(l, None);
        let sim = crate::list::simultaneous_use();
        let hold0 = SIM_DIAG[3].load(Ordering::Relaxed);
        let e1 =
            r.s.execute(dev, QueueKind::Graphics, vec![ex.clone(), ex.clone()], 0)
                .unwrap();
        let e2 =
            r.s.execute(dev, QueueKind::Graphics, vec![ex.clone()], 0)
                .unwrap();
        if !sim {
            assert!(
                SIM_DIAG[3].load(Ordering::Relaxed) >= hold0 + 2,
                "the second and third executions are held for the one before"
            );
        }
        assert!(r.h.wait_epoch(e1, 5 * SECOND).unwrap());
        assert!(r.h.wait_epoch(e2, 5 * SECOND).unwrap());
        assert_eq!(r.get(4), 3);
        // On another queue while pending (handed) on compute: held too.
        // (Wave 17B: one list on two queues needs them of one family.)
        if !dev.queues.compute_apart() {
            let hold1 = SIM_DIAG[3].load(Ordering::Relaxed);
            let ec =
                r.s.execute(dev, QueueKind::Compute, vec![ex.clone()], 0)
                    .unwrap();
            let eg =
                r.s.execute(dev, QueueKind::Graphics, vec![ex.clone()], 0)
                    .unwrap();
            if !sim {
                assert!(
                    SIM_DIAG[3].load(Ordering::Relaxed) > hold1,
                    "held for the execution on compute"
                );
            }
            assert!(r.h.wait_epoch(ec, 5 * SECOND).unwrap());
            assert!(r.h.wait_epoch(eg, 5 * SECOND).unwrap());
        }
        wait_until("the executions' holds go", || ex.holders() == 1);
        drop(ex);
        // A later segment of one execution released while an earlier one
        // (another command buffer) is still pending: no host wait (run 1910).
        let (gate, _) = r.at(10);
        let w = ValueWait {
            address: gate,
            comparison: 3,
            reference: 1,
            wide: false,
        };
        let none = &|_: vk::CommandBuffer| {};
        let two = r.list(dev, vec![(None, vec![], &fill), (Some(w), vec![], none)]);
        let waits0 = SIM_DIAG[0].load(Ordering::Relaxed);
        let et = r.s.submit(dev, QueueKind::Graphics, vec![two], 0).unwrap();
        r.set(10, 1);
        assert!(r.h.wait_epoch(et, 5 * SECOND).unwrap());
        assert_eq!(
            SIM_DIAG[0].load(Ordering::Relaxed),
            waits0,
            "no wait for another segment of the same execution"
        );
        // Merging: four one-segment lists with no wait (the second writes a
        // value, so it keeps its own signal); everything runs, in order.
        let none = &|_: vk::CommandBuffer| {};
        let (y, y_gpu) = r.at(6);
        let wy = ValueWrite {
            address: y,
            gpu: y_gpu,
            value: 11,
            wide: false,
        };
        let q0: [u64; 4] = std::array::from_fn(|k| QSUB_COUNT[0][k].load(Ordering::Relaxed));
        let lists = vec![
            r.list(dev, vec![(None, vec![], none)]),
            r.list(dev, vec![(None, vec![wy], none)]),
            r.list(dev, vec![(None, vec![], none)]),
            r.list(dev, vec![(None, vec![], none)]),
            r.list(dev, vec![(None, vec![], none)]),
        ];
        let e3 = r.s.submit(dev, QueueKind::Graphics, lists, 0).unwrap();
        assert!(r.h.wait_epoch(e3, 5 * SECOND).unwrap());
        assert_eq!(r.get(6), 11);
        let q1: [u64; 4] = std::array::from_fn(|k| QSUB_COUNT[0][k].load(Ordering::Relaxed));
        let (infos, items) = (q1[1] - q0[1], q1[3] - q0[3]);
        assert!(items >= 5, "five items went out ({items})");
        if merge_infos() {
            assert!(infos < items, "items share infos ({infos} for {items})");
        } else {
            assert_eq!(infos, items);
        }
        dev.free(&big);
        r.end(dev);
        k.vvl_check().unwrap();
    }

    mod alloc_tests;
    mod fill_lane_tests;
    mod fold_tests;

    /// Forces [`merge_infos`] on for the merged-run test (card tests run one
    /// at a time, `--test-threads=1`).
    pub(super) static FORCE_MERGE: std::sync::atomic::AtomicBool =
        std::sync::atomic::AtomicBool::new(false);

    /// H17a: [`prelude_signal`] for the card test (0: the environment; 1:
    /// off; 2: on).
    pub(super) static FORCE_PRELUDE_SIGNAL: std::sync::atomic::AtomicU8 =
        std::sync::atomic::AtomicU8::new(0);

    /// H17a: the bookkeeping `Shared::release` does for one batch on `qi`
    /// whose first item is `item0` (the helpers it calls, in its order): the
    /// prelude points its first item waits on (a follower's lead, then other
    /// queues' writing preludes), and the point its own prelude publishes.
    fn h17a_release(
        st: &mut State,
        qi: usize,
        item0: u64,
        prep_wrote: bool,
        on: bool,
        item0_has_cbs: bool,
        lead: Option<PrepPoint>,
    ) -> (Vec<PrepPoint>, PrepPoint) {
        let mut waits = Vec::new();
        if let Some(pt) = lead
            && st.prep_need(qi, pt)
        {
            given_point(st, pt);
            waits.push(pt);
        }
        for q in (0..3).filter(|&q| q != qi) {
            let pt = st.prep_at[q];
            if st.prep_need(qi, pt) {
                given_point(st, pt);
                waits.push(pt);
            }
        }
        let pre_v = prelude_split(on, prep_wrote, item0_has_cbs).then(|| st.next_pre(qi));
        // The `vkQueueSubmit2` returned.
        if let Some(v) = pre_v {
            st.pre_given(qi, v);
        }
        st.sent[qi] = st.sent[qi].max(item0);
        let point = PrepPoint::of(qi, item0, pre_v);
        if prep_wrote {
            st.prep_at[qi] = point;
        }
        (waits, point)
    }

    // H17a: the split is taken only switched on, waited on and with command
    // buffers after the prelude.
    #[test]
    fn vk_cpu_h17a_prelude_split_needs_switch_waiter_and_title_cbs() {
        for on in [false, true] {
            for waited in [false, true] {
                for cbs in [false, true] {
                    assert_eq!(prelude_split(on, waited, cbs), on && waited && cbs);
                }
            }
        }
    }

    // H17a: preludes take values of their own timeline (1, 2, 3, ...), and
    // the title timeline keeps exactly one value per item, consecutive, as
    // the core reserved them (no gap, no duplicate).
    #[test]
    fn vk_cpu_h17a_prelude_values_grow_apart_from_the_item_timeline() {
        let mut st = State::default();
        let mut items = Vec::new();
        let mut pres = Vec::new();
        for round in 0..4u64 {
            // Two items a batch on graphics (a segment-like item and a signal).
            st.core.push(0, None, Work::Nothing, round);
            st.core.push(0, None, Work::Nothing, round);
            let batches = st.core.pump(&mut |_| true);
            assert_eq!(batches.len(), 1);
            let b = &batches[0];
            let vals: Vec<u64> = b.items.iter().map(|p| p.item.value).collect();
            let (_, pt) = h17a_release(&mut st, 0, vals[0], true, true, true, None);
            st.sent[0] = *vals.last().unwrap();
            assert!(pt.pre, "split: the prelude's own signal");
            pres.push(pt.v);
            items.extend(vals);
        }
        assert_eq!(
            pres,
            vec![1, 2, 3, 4],
            "prelude values strictly grow, no gap"
        );
        assert_eq!(
            items,
            (1..=8).collect::<Vec<u64>>(),
            "item values untouched"
        );
        assert_eq!(
            st.core.reserved(0),
            8,
            "no title-timeline value for a prelude"
        );
        assert_eq!(st.core.handed()[0], 8);
        assert_eq!((st.pre_reserved[0], st.pre_sent[0]), (4, 4));
        assert_eq!(st.pre_reserved[1], 0, "per queue");
    }

    // H17a: other queues wait on the prelude's own signal when it is split
    // (not on the first item), once per value; with the switch off, or no
    // title command buffers after the prelude, on the first item as before;
    // a prelude that wrote nothing moves nothing.
    #[test]
    fn vk_cpu_h17a_prep_waits_name_the_prelude_signal_or_the_first_item() {
        let mut st = State::default();
        // Graphics batch at items 10..: its prelude wrote, split.
        let (w, pt) = h17a_release(&mut st, 0, 10, true, true, true, None);
        assert!(w.is_empty());
        assert_eq!(
            st.prep_at[0],
            PrepPoint {
                q: 0,
                v: 1,
                pre: true
            }
        );
        assert_eq!(pt, st.prep_at[0]);
        // Compute's next batch waits on graphics' prelude value 1, not item 10.
        let (w, _) = h17a_release(&mut st, 1, 1, false, true, true, None);
        assert_eq!(
            w,
            vec![PrepPoint {
                q: 0,
                v: 1,
                pre: true
            }]
        );
        // Waited once: the batch after waits on nothing new.
        let (w, _) = h17a_release(&mut st, 1, 2, false, true, true, None);
        assert!(w.is_empty());
        // A graphics prelude that wrote nothing: `prep_at` stays.
        h17a_release(&mut st, 0, 20, false, true, true, None);
        assert_eq!(
            st.prep_at[0],
            PrepPoint {
                q: 0,
                v: 1,
                pre: true
            }
        );
        // Switch off: the first item's value, on graphics' title timeline.
        h17a_release(&mut st, 0, 30, true, false, true, None);
        assert_eq!(
            st.prep_at[0],
            PrepPoint {
                q: 0,
                v: 30,
                pre: false
            }
        );
        let (w, _) = h17a_release(&mut st, 1, 3, false, false, true, None);
        assert_eq!(
            w,
            vec![PrepPoint {
                q: 0,
                v: 30,
                pre: false
            }]
        );
        // No command buffers after the prelude: the item's value is the
        // prelude's (no split).
        h17a_release(&mut st, 0, 40, true, true, false, None);
        assert_eq!(
            st.prep_at[0],
            PrepPoint {
                q: 0,
                v: 40,
                pre: false
            }
        );
        // Back on: the next prelude value (2), and compute waits on it
        // although it waited on a larger title-timeline value (30) before:
        // the two timelines are tracked apart. Item 40's point was replaced
        // before compute looked: prelude 2's signal covers it (a signal's
        // first scope is every earlier command on the queue).
        h17a_release(&mut st, 0, 50, true, true, true, None);
        assert_eq!(
            st.prep_at[0],
            PrepPoint {
                q: 0,
                v: 2,
                pre: true
            }
        );
        let (w, _) = h17a_release(&mut st, 1, 4, false, true, true, None);
        assert_eq!(
            w,
            vec![PrepPoint {
                q: 0,
                v: 2,
                pre: true
            }]
        );
        assert_eq!(st.pre_waited[1][0], 2);
        assert_eq!(st.prep_waited[1][0], 30);
        // Graphics never waits on its own prelude.
        let (w, _) = h17a_release(&mut st, 0, 60, false, true, true, None);
        assert!(w.is_empty());
    }

    // H17a: a merged pump's follower on another queue waits on the lead's
    // prelude point exactly once (and the bug-B wait on the same point is
    // not repeated); one on the lead's queue waits on nothing (submission
    // order).
    #[test]
    fn vk_cpu_h17a_followers_wait_on_the_leads_prelude_point_once() {
        let mut st = State::default();
        let (_, lead) = h17a_release(&mut st, 0, 7, true, true, true, None);
        assert_eq!(
            lead,
            PrepPoint {
                q: 0,
                v: 1,
                pre: true
            }
        );
        // A follower on graphics (the lead's queue): nothing.
        let (w, _) = h17a_release(&mut st, 0, 8, false, true, true, Some(lead));
        assert!(w.is_empty());
        // A follower on compute: the lead's point, once (not again for
        // `prep_at`, the same point).
        let (w, _) = h17a_release(&mut st, 1, 1, false, true, true, Some(lead));
        assert_eq!(w, vec![lead]);
        // A second compute follower in the same pump: already waited.
        let (w, _) = h17a_release(&mut st, 1, 2, false, true, true, Some(lead));
        assert!(w.is_empty());
        // Switch off: the lead's first item, as before H17a.
        let mut st = State::default();
        let (_, lead) = h17a_release(&mut st, 0, 7, true, false, true, None);
        assert_eq!(
            lead,
            PrepPoint {
                q: 0,
                v: 7,
                pre: false
            }
        );
        let (w, _) = h17a_release(&mut st, 1, 1, false, false, true, Some(lead));
        assert_eq!(w, vec![lead]);
    }

    // H17a: a wait on a prelude value Vulkan doesn't have yet is caught (the
    // rung 0.5 invariant, for the prelude timeline).
    #[test]
    fn vk_cpu_h17a_a_wait_beyond_the_given_prelude_value_is_caught() {
        let mut st = State::default();
        let v = st.next_pre(0);
        let pt = PrepPoint { q: 0, v, pre: true };
        if cfg!(debug_assertions) {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| given_point(&st, pt)));
            assert!(r.is_err(), "reserved, not given");
        }
        st.pre_given(0, v);
        given_point(&st, pt);
    }

    /// H17a on the card: a graphics release whose prelude zero-fills a word
    /// (a prelude that wrote memory) gives the prelude its own submit info
    /// and signal; compute's next batch waits on that signal and reads the
    /// fill; with the switch off it waits on graphics' first item as before.
    /// Both ways the title timelines keep one value per item.
    #[test]
    fn vk_gpu_h17a_prelude_signals_on_its_own_and_compute_waits_on_it() {
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        let d = &dev.device;
        let r = rig(k);
        let copy = |src: u64, dst: u64| {
            move |cb: vk::CommandBuffer| {
                let region = [vk::BufferCopy2::default()
                    .src_offset(src)
                    .dst_offset(dst)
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
            }
        };
        for (round, on) in [(0u64, true), (1, false)] {
            FORCE_PRELUDE_SIGNAL.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            // Word `w` = 7; graphics' prelude zeroes it; graphics copies it to
            // `w + 1`, compute to `w + 2`.
            let w = 20 + 4 * round as usize;
            let off = w as u64 * 4;
            r.set(w, 7);
            r.set(w + 1, 5);
            r.set(w + 2, 5);
            r.prelude.add_buffer_zero(r.vals.buffer, off, 4);
            let splits = PRELUDE_SIG_DIAG[0].load(Ordering::Relaxed);
            let (g_before, pre_before) = {
                let st = lock(&r.s.sh.st);
                (st.core.reserved(0), st.pre_sent[0])
            };
            let gc = copy(off, off + 4);
            let lg = r.list(dev, vec![(None, vec![], &gc)]);
            let eg = r.s.submit(dev, QueueKind::Graphics, vec![lg], 0).unwrap();
            let point = lock(&r.s.sh.st).prep_at[0];
            let cc = copy(off, off + 8);
            let lc = r.list_on(dev, QueueKind::Compute, vec![(None, vec![], &cc)]);
            let ec = r.s.submit(dev, QueueKind::Compute, vec![lc], 0).unwrap();
            assert!(r.h.wait_epoch(eg, 5 * SECOND).unwrap(), "graphics ran");
            assert!(r.h.wait_epoch(ec, 5 * SECOND).unwrap(), "compute ran");
            assert_eq!(r.get(w), 0, "the prelude's fill");
            assert_eq!(r.get(w + 1), 0, "graphics read the fill");
            assert_eq!(r.get(w + 2), 0, "compute read the fill (its prep wait)");
            let st = lock(&r.s.sh.st);
            assert_eq!(
                st.core.reserved(0),
                g_before + 1,
                "one title value for the one graphics item"
            );
            if on {
                assert_eq!(
                    point,
                    PrepPoint {
                        q: 0,
                        v: pre_before + 1,
                        pre: true
                    }
                );
                assert_eq!(st.pre_sent[0], pre_before + 1);
                assert!(PRELUDE_SIG_DIAG[0].load(Ordering::Relaxed) > splits);
                if prep_wait() {
                    assert_eq!(st.pre_waited[1][0], point.v, "compute waited on it");
                }
            } else {
                assert_eq!(
                    point,
                    PrepPoint {
                        q: 0,
                        v: g_before + 1,
                        pre: false
                    }
                );
                assert_eq!(st.pre_sent[0], pre_before, "no prelude value");
                if prep_wait() {
                    assert_eq!(st.prep_waited[1][0], point.v);
                }
            }
        }
        FORCE_PRELUDE_SIGNAL.store(0, Ordering::Relaxed);
        r.end(dev);
        k.vvl_check().unwrap();
    }

    /// H24: sets `FORCE_QSUB` for the submitters made meanwhile, back to the
    /// environment's on drop (a failed test leaves no setting behind).
    struct QsubForced;

    impl QsubForced {
        fn set(on: bool) -> QsubForced {
            FORCE_QSUB.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            QsubForced
        }
    }

    impl Drop for QsubForced {
        fn drop(&mut self) {
            FORCE_QSUB.store(0, Ordering::Relaxed);
        }
    }

    /// H24 on the card: the submitter's ordering tests with the `vk-qsub`
    /// thread forced off (every submission inline under `st`, as before) and
    /// forced on (the release's submissions in the FIFO): cross-queue
    /// timeline waits made from in-flight writes, held work and fence
    /// signals in title order, a copy item after graphics work (a direct
    /// submit after a drain), a pending list executed again (the host waits
    /// for a value in the FIFO), the prelude's own signal waited on by
    /// compute, the ring DMA on the copy lane before both queues' readers,
    /// lists and signals in one pump, a value wait on a fence address, and
    /// upload tickets held to their epochs. (The pace test is left out: it
    /// times a 50 ms wait against the card's fills, which sync validation
    /// can stretch past it with either setting.) With `VICTORY_VK_VVL=1` (and
    /// `VICTORY_VK_VVL_SYNC=1`) each ends with no validation message.
    #[test]
    fn vk_gpu_h24_qsub_off_and_on_keep_every_ordering_test() {
        if crate::testkit::Kit::for_test().is_none() {
            return;
        }
        for on in [false, true] {
            let _f = QsubForced::set(on);
            eprintln!("h24: qsub_async {on}");
            vk_gpu_submit_epoch_holds_the_reserved_value_and_the_others_handed();
            vk_gpu_held_work_keeps_title_order_and_fences_signal_after_it();
            vk_gpu_wait_on_a_submitted_write_becomes_a_timeline_wait();
            vk_gpu_a_wait_on_later_compute_work_never_sits_ahead_on_a_shared_queue();
            vk_gpu_a_copy_item_runs_on_the_copy_lane_after_graphics_work();
            vk_gpu_a_list_executed_again_while_pending_waits_and_merges_infos();
            vk_gpu_h17a_prelude_signals_on_its_own_and_compute_waits_on_it();
            vk_gpu_h18a_ring_dma_on_the_copy_lane_is_seen_by_graphics_and_compute();
            vk_gpu_h18b_lists_and_signals_in_one_pump_keep_values_and_order();
            vk_gpu_a_value_wait_on_a_fence_address_holds_until_the_signal();
            vk_gpu_upload_tickets_are_held_until_their_lists_epoch_then_recycled();
        }
    }

    /// H24 on the card, `vk-qsub` on: a backlog in the FIFO. 24 rounds of
    /// graphics and compute lists played ping-pong through title value
    /// waits on each other's in-flight writes (each round's lists wait on
    /// the other queue's last one, which the core turns into timeline waits
    /// on values only in the FIFO yet), every list slowed by fills so the
    /// FIFO fills up. Then, with the FIFO still busy: a copy item (H27A:
    /// into the FIFO behind the backlog; `VICTORY_VK_ITEM_FIFO=0`, a direct
    /// submit after a drain) after the last compute write, and
    /// a host wait (`wait_epoch`) on the last value, both see every write;
    /// then 8 more lists and at once the submitter's teardown, which submits
    /// what is queued before it waits for the queues: every write lands, no
    /// hang. No validation message. (And the same with the thread off.)
    #[test]
    fn vk_gpu_h24_qsub_ping_pong_backlog_then_copy_item_and_teardown() {
        h24_ping_pong(true);
    }

    #[test]
    fn vk_gpu_h24_qsub_off_ping_pong_then_copy_item_and_teardown() {
        h24_ping_pong(false);
    }

    fn h24_ping_pong(on: bool) {
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        let d = &dev.device;
        let _f = QsubForced::set(on);
        let r = rig(k);
        assert_eq!(r.s.sh.qsub.is_some(), on, "the vk-qsub thread is {on}");
        let big = || {
            dev.buffer(
                64 << 20,
                vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .unwrap()
        };
        // One fill buffer per queue (no write-after-write across queues).
        let (big_g, big_c) = (big(), big());
        let fill = |buf: vk::Buffer| {
            move |cb: vk::CommandBuffer| {
                for i in 0..2 {
                    if i > 0 {
                        barrier(
                            d,
                            cb,
                            (S::CLEAR, A::TRANSFER_WRITE),
                            (S::CLEAR, A::TRANSFER_WRITE),
                        );
                    }
                    // SAFETY: recording; the buffer is ours.
                    unsafe { d.cmd_fill_buffer(cb, buf, 0, vk::WHOLE_SIZE, 0x3C3C_3C3C) };
                }
            }
        };
        let (fg, fc) = (fill(big_g.buffer), fill(big_c.buffer));
        const ROUNDS: u32 = 24;
        let g_slot = |i: u32| 16 + i as usize;
        let c_slot = |i: u32| 64 + i as usize;
        let mut last = GpuEpoch::default();
        for i in 0..ROUNDS {
            // Graphics: after compute's previous write, write g[i] = i + 1.
            let wait_c = (i > 0).then(|| ValueWait {
                address: r.at(c_slot(i - 1)).0,
                comparison: 3,
                reference: u64::from(i),
                wide: false,
            });
            let (ga, gg) = r.at(g_slot(i));
            let wg = ValueWrite {
                address: ga,
                gpu: gg,
                value: u64::from(i + 1),
                wide: false,
            };
            let lg = r.list(dev, vec![(wait_c, vec![wg], &fg)]);
            last = r.s.submit(dev, QueueKind::Graphics, vec![lg], 0).unwrap();
            // Compute: after that write, write c[i] = i + 1.
            let wait_g = ValueWait {
                address: ga,
                comparison: 3,
                reference: u64::from(i + 1),
                wide: false,
            };
            let (ca, cg) = r.at(c_slot(i));
            let wc = ValueWrite {
                address: ca,
                gpu: cg,
                value: u64::from(i + 1),
                wide: false,
            };
            let lc = r.list_on(dev, QueueKind::Compute, vec![(Some(wait_g), vec![wc], &fc)]);
            let ec = r.s.submit(dev, QueueKind::Compute, vec![lc], 0).unwrap();
            last = GpuEpoch(std::array::from_fn(|q| last.0[q].max(ec.0[q])));
        }
        // A copy item ordered after everything handed: c[last] -> word 200.
        let copy = |cb: vk::CommandBuffer| {
            let region = [vk::BufferCopy2::default()
                .src_offset(c_slot(ROUNDS - 1) as u64 * 4)
                .dst_offset(200 * 4)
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
        let (rq, rv, re) =
            r.h.run_item_ex(QueueKind::Graphics, last, &mut |_, cb| copy(cb))
                .unwrap();
        assert!(
            r.h.wait_queue(rq, rv, 10 * SECOND).unwrap(),
            "the copy item ran"
        );
        assert!(r.h.wait_epoch(re, 10 * SECOND).unwrap());
        assert!(r.h.wait_epoch(last, 10 * SECOND).unwrap(), "every list ran");
        for i in 0..ROUNDS {
            assert_eq!(r.get(g_slot(i)), i + 1, "graphics write {i}");
            assert_eq!(r.get(c_slot(i)), i + 1, "compute write {i}");
        }
        assert_eq!(r.get(200), ROUNDS, "the copy item ran after the last write");
        // Teardown with the FIFO busy: 8 more writes, then at once destroy.
        for i in 0..8u32 {
            let (a, g) = r.at(300 + i as usize);
            let w = ValueWrite {
                address: a,
                gpu: g,
                value: 0x500 + u64::from(i),
                wide: false,
            };
            let q = if i % 2 == 0 {
                QueueKind::Graphics
            } else {
                QueueKind::Compute
            };
            let f: &dyn Fn(vk::CommandBuffer) = if i % 2 == 0 { &fg } else { &fc };
            let l = r.list_on(dev, q, vec![(None, vec![w], f)]);
            r.s.submit(dev, q, vec![l], 0).unwrap();
        }
        let Rig {
            s,
            h,
            arenas,
            writer,
            slab,
            vals,
            prelude: _,
        } = r;
        s.destroy(dev);
        drop(h);
        // SAFETY: `vals`' mapping; the queues are idle (destroy waited).
        let word =
            |i: usize| unsafe { std::ptr::read_volatile((vals.mapped as *const u32).add(i)) };
        for i in 0..8u32 {
            assert_eq!(
                word(300 + i as usize),
                0x500 + i,
                "write {i} queued at teardown"
            );
        }
        dev.free(&vals);
        dev.free(&big_g);
        dev.free(&big_c);
        Arc::into_inner(arenas).unwrap().destroy(dev);
        Arc::into_inner(writer).unwrap().destroy(dev);
        Arc::into_inner(slab).unwrap().destroy(dev);
        k.vvl_check().unwrap();
    }

    /// H18a: [`ring_transfer_on`] for the card test (0: the environment; 1:
    /// off; 2: on).
    pub(super) static FORCE_RING_TRANSFER: std::sync::atomic::AtomicU8 =
        std::sync::atomic::AtomicU8::new(0);

    /// H18a on the card: a release hook hands the VRAM ring's DMA (here 32
    /// MiB host -> device-local in 1,024 spans, every other 32 KiB) to the
    /// copy lane; graphics (the release's own batch) and then compute (another
    /// queue's next batch, with no hook copy of its own) read the VRAM copy
    /// and see exactly the bytes the CPU wrote before the release, round
    /// after round with new bytes. Then the switch off: the hook records the
    /// copy into the prelude between its two barriers, as before H18a, with
    /// the same result. With the validation layer (`VICTORY_VK_VVL=1`) no
    /// message.
    #[test]
    fn vk_gpu_h18a_ring_dma_on_the_copy_lane_is_seen_by_graphics_and_compute() {
        use crate::mem::release::RingCopies;
        use std::sync::atomic::AtomicBool;
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        let d = &dev.device;
        const LEN: u64 = 32 << 20;
        const SPAN: u64 = 32 << 10;
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let src = dev
            .buffer_copy_lane(LEN, vk::BufferUsageFlags::TRANSFER_SRC, host)
            .unwrap();
        let dst = dev
            .buffer_copy_lane(
                LEN,
                vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .unwrap();
        let back = || {
            dev.buffer_copy_lane(LEN, vk::BufferUsageFlags::TRANSFER_DST, host)
                .unwrap()
        };
        let (back_g, back_c) = (back(), back());
        // The glue's hook (`vk_arenas::sync_ring_vram`), armed once a round.
        let armed = Arc::new(AtomicBool::new(false));
        let (sb, db) = (src.buffer, dst.buffer);
        let regions: Vec<vk::BufferCopy> = (0..LEN / SPAN)
            .step_by(2)
            .map(|i| vk::BufferCopy {
                src_offset: i * SPAN,
                dst_offset: i * SPAN,
                size: SPAN,
            })
            .collect();
        let hook: ReleaseHook = {
            let armed = armed.clone();
            let regions = regions.clone();
            Box::new(move |d, cb, p| {
                if !armed.swap(false, Ordering::SeqCst) {
                    return;
                }
                if p.ring_transfer {
                    p.ring_copies = Some(RingCopies {
                        src: sb,
                        dst: db,
                        regions: regions.clone(),
                    });
                    return;
                }
                use vk::AccessFlags2 as A;
                use vk::PipelineStageFlags2 as S;
                barrier(
                    d,
                    cb,
                    (S::ALL_COMMANDS, A::MEMORY_WRITE),
                    (S::ALL_TRANSFER, A::TRANSFER_WRITE),
                );
                // SAFETY: recording; the test's buffers.
                unsafe { d.cmd_copy_buffer(cb, sb, db, &regions) };
                barrier(
                    d,
                    cb,
                    (S::ALL_TRANSFER, A::TRANSFER_WRITE),
                    (S::ALL_COMMANDS, A::MEMORY_READ | A::MEMORY_WRITE),
                );
                p.wrote = true;
            })
        };
        let mr =
            crate::mem::release::tests::Rig::new(k, 61, crate::mem::release::tests::RING, false);
        let mem = MemRelease::new(mr.engine.clone(), mr.staging.clone(), mr.pool.clone());
        let r = rig_with(k, Some(mem), Some(hook));
        let copy_to = |to: vk::Buffer| {
            move |cb: vk::CommandBuffer| {
                let region = [vk::BufferCopy::default().size(LEN)];
                // SAFETY: recording; the test's buffers.
                unsafe { d.cmd_copy_buffer(cb, db, to, &region) };
                dev.host_read_barrier(cb);
            }
        };
        let lane = {
            FORCE_RING_TRANSFER.store(2, Ordering::Relaxed);
            ring_on_copy_lane(dev)
        };
        if !lane {
            eprintln!("note: the copy lane is the graphics queue here; only the prelude path runs");
        }
        let words = (LEN / 4) as usize;
        for (round, on) in [(1u32, true), (2, true), (3, true), (4, false), (5, true)] {
            FORCE_RING_TRANSFER.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            let salt = round.wrapping_mul(0x9E37_79B1);
            for (i, w) in src.words()[..words].iter_mut().enumerate() {
                *w = (i as u32) ^ salt;
            }
            let dma_before = RING_TX_DIAG[0].load(Ordering::Relaxed);
            armed.store(true, Ordering::SeqCst);
            let gc = copy_to(back_g.buffer);
            let lg = r.list(dev, vec![(None, vec![], &gc)]);
            let eg = r.s.submit(dev, QueueKind::Graphics, vec![lg], 0).unwrap();
            assert!(
                !armed.load(Ordering::SeqCst),
                "the graphics release ran the hook"
            );
            let cc = copy_to(back_c.buffer);
            let lc = r.list_on(dev, QueueKind::Compute, vec![(None, vec![], &cc)]);
            let ec = r.s.submit(dev, QueueKind::Compute, vec![lc], 0).unwrap();
            assert!(r.h.wait_epoch(eg, 5 * SECOND).unwrap(), "graphics ran");
            assert!(r.h.wait_epoch(ec, 5 * SECOND).unwrap(), "compute ran");
            for (name, b) in [("graphics", &back_g), ("compute", &back_c)] {
                let got = &b.words()[..words];
                for (i, &g) in got.iter().enumerate() {
                    let span = i as u64 * 4 / SPAN;
                    if span % 2 == 0 {
                        assert_eq!(
                            g,
                            (i as u32) ^ salt,
                            "round {round} ({}): {name} word {i}",
                            if on { "copy lane" } else { "prelude" }
                        );
                    }
                }
            }
            let st = lock(&r.s.sh.st);
            if on && lane {
                assert_eq!(
                    RING_TX_DIAG[0].load(Ordering::Relaxed),
                    dma_before + 1,
                    "round {round}: one DMA on the copy lane"
                );
                assert!(st.ring_tx > 0);
                assert_eq!(st.ring_waited[0], st.ring_tx, "graphics waited on it");
                assert_eq!(st.ring_waited[1], st.ring_tx, "compute waited on it");
            } else {
                assert_eq!(RING_TX_DIAG[0].load(Ordering::Relaxed), dma_before);
            }
        }
        FORCE_RING_TRANSFER.store(0, Ordering::Relaxed);
        r.end(dev);
        for b in [&src, &dst, &back_g, &back_c] {
            dev.free(b);
        }
        mr.finish();
        k.vvl_check().unwrap();
    }

    thread_local! {
        /// What the early ring hook gives the next release on this thread
        /// (`None`: `Later`), so that other tests' releases are left alone.
        static EARLY: std::cell::RefCell<Option<RingEarly>> =
            const { std::cell::RefCell::new(None) };
    }

    thread_local! {
        /// Whether the drain that a release on this thread needs is done
        /// (`None`: yes).
        static READY: std::cell::RefCell<Option<Arc<AtomicBool>>> =
            const { std::cell::RefCell::new(None) };
    }

    fn ready_from_test() -> bool {
        READY.with_borrow(|r| r.as_ref().is_none_or(|r| r.load(Ordering::SeqCst)))
    }

    /// `VICTORY_VK_RING_OVERLAP`: a release whose drain is not done begins its
    /// memory half; the drain ends in there, and the DMA goes from between two
    /// of its steps. One whose drain outlasts it leaves the ring to the hook.
    /// The list reads the new bytes either way. No validation message.
    #[test]
    fn vk_gpu_p99_ring_dma_goes_out_during_the_memory_half() {
        use crate::mem::release::{RingCopies, tests as rt};
        use std::sync::atomic::AtomicU32;
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        let d = &dev.device;
        set_ring_early_hook(early_from_test);
        set_ring_ready_hook(ready_from_test);
        FORCE_RING_TRANSFER.store(2, Ordering::Relaxed);
        FORCE_RING_OVERLAP.store(true, Ordering::Relaxed);
        const LEN: u64 = 1 << 20;
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let from = vk::BufferUsageFlags::TRANSFER_SRC;
        let to = vk::BufferUsageFlags::TRANSFER_DST;
        let src = dev.buffer_copy_lane(LEN, from, host).unwrap();
        let dst = dev
            .buffer_copy_lane(LEN, from | to, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            .unwrap();
        let back = dev.buffer_copy_lane(LEN, to, host).unwrap();
        let (sb, db, bb) = (src.buffer, dst.buffer, back.buffer);
        let copies = move || RingCopies {
            src: sb,
            dst: db,
            regions: vec![vk::BufferCopy::default().size(LEN)],
        };
        let told = Arc::new(AtomicU32::new(0));
        let hook: ReleaseHook = {
            let told = told.clone();
            Box::new(move |_, _, p| {
                told.store(1 + u32::from(p.skip_ring_sync), Ordering::SeqCst);
                if !p.skip_ring_sync {
                    p.ring_copies = Some(copies());
                }
            })
        };
        let mr = rt::Rig::new(k, 72, rt::RING, false);
        let mem = MemRelease::new(mr.engine.clone(), mr.staging.clone(), mr.pool.clone());
        let r = rig_with(k, Some(mem), Some(hook));
        if r.s.sh.ring_tl.is_some() && ring_early_on() && ring_overlap_on() {
            let read = |cb: vk::CommandBuffer| {
                let region = [vk::BufferCopy::default().size(LEN)];
                // SAFETY: recording; the test's buffers.
                unsafe { d.cmd_copy_buffer(cb, db, bb, &region) };
                dev.host_read_barrier(cb);
            };
            let words = (LEN / 4) as usize;
            // Whether the drain ends while the memory half reads bytes.
            for (round, ends) in [(1u32, true), (2, false), (3, true)] {
                let salt = round.wrapping_mul(0x9E37_79B1);
                (0..words).for_each(|i| src.words()[i] = i as u32 ^ salt);
                let ready = Arc::new(AtomicBool::new(false));
                READY.set(Some(ready.clone()));
                EARLY.set(Some(RingEarly::Taken(Some(copies()))));
                let before = lock(&r.s.sh.st).ring_tx;
                mr.page_at(u64::from(round), round, round as u8);
                let sent = Arc::new(AtomicU64::new(u64::MAX));
                {
                    let (sh, sent) = (r.s.sh.clone(), sent.clone());
                    mr.bytes.on_next_read(move || {
                        // Not sent while the drain was under way.
                        let tl = sh.ring_tl.as_ref().unwrap();
                        let early = tl.wait(&sh.dev, before + 1, SECOND / 50).unwrap();
                        sent.store(u64::from(early), Ordering::SeqCst);
                        ready.store(ends, Ordering::SeqCst);
                    });
                }
                let mut l = r.list(dev, vec![(None, vec![], &read)]);
                l.named = vec![victory_mem::Range::new(mr.va(u64::from(round)), 64)];
                let e =
                    r.s.submit(dev, QueueKind::Graphics, vec![l], round)
                        .unwrap();
                assert_eq!(sent.load(Ordering::SeqCst), 0, "round {round}");
                let skip = told.load(Ordering::SeqCst) == 2;
                assert_eq!(skip, ends, "round {round}: the hook is told");
                assert!(r.h.wait_epoch(e, 5 * SECOND).unwrap());
                let bad = (0..words).find(|&i| back.words()[i] != i as u32 ^ salt);
                assert_eq!(bad, None, "round {round}");
                let st = lock(&r.s.sh.st);
                assert_eq!(st.ring_tx, before + 1, "one DMA");
                assert_eq!(st.ring_waited[0], st.ring_tx, "and waited for");
            }
        } else {
            eprintln!("note: no ring lane here, or a switch is off; nothing to test");
        }
        READY.set(None);
        EARLY.set(None);
        FORCE_RING_TRANSFER.store(0, Ordering::Relaxed);
        FORCE_RING_OVERLAP.store(false, Ordering::Relaxed);
        r.end(dev);
        for b in [&src, &dst, &back] {
            dev.free(b);
        }
        mr.finish();
        k.vvl_check().unwrap();
    }

    /// The submitting thread's time from a release's start to its hook (the
    /// drain, the ring's DMA, the memory half), the ring's drain done 0.45 ms
    /// after the start and 40 pages pushed to. The shorter of the two is saved. With `VICTORY_VK_RING_OVERLAP` as the environment has
    /// it. Release build, `vk_gpu_p99_bench_ring_overlap --ignored --nocapture`.
    #[test]
    #[ignore]
    fn vk_gpu_p99_bench_ring_overlap() {
        use crate::mem::release::{RingCopies, tests as rt};
        use std::time::{Duration, Instant};
        const PAGES: u64 = 40;
        static DRAIN: Mutex<Option<Instant>> = Mutex::new(None);
        fn ready() -> bool {
            lock(&DRAIN).is_none_or(|t| t <= Instant::now())
        }
        // As `vk_arenas::take_ring_early`: it waits for the drain.
        fn early(q: usize) -> RingEarly {
            while !ready() {
                std::hint::spin_loop();
            }
            early_from_test(q)
        }
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        set_ring_early_hook(early);
        set_ring_ready_hook(ready);
        FORCE_RING_TRANSFER.store(2, Ordering::Relaxed);
        let from = vk::BufferUsageFlags::TRANSFER_SRC;
        let to = vk::BufferUsageFlags::TRANSFER_DST;
        let local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        let ring = dev.buffer_copy_lane(1 << 20, from | to, local).unwrap();
        let mr = rt::Rig::new(k, 75, (16 << 20, 4), false);
        let mem = MemRelease::new(mr.engine.clone(), mr.staging.clone(), mr.pool.clone());
        let at_hook = Arc::new(Mutex::new(Instant::now()));
        let hook: ReleaseHook = {
            let at = at_hook.clone();
            Box::new(move |_, _, _| {
                // As the glue's, for a drain that outlasted the memory half.
                while !ready() {
                    std::hint::spin_loop();
                }
                *lock(&at) = Instant::now()
            })
        };
        let r = rig_with(k, Some(mem), Some(hook));
        for i in 0..PAGES {
            mr.page_at(i, i as u32, i as u8);
        }
        let mut us = Vec::new();
        for round in 1..=400u32 {
            for i in 0..PAGES {
                mr.bytes.patch(mr.phys(i as u32), 0, &round.to_le_bytes());
                let written = victory_mem::Range::new(mr.va(i), 0x8000);
                mr.engine.record(written, victory_mem::Producer::Hle);
            }
            let regions = vec![vk::BufferCopy::default().size(4096).dst_offset(4096)];
            EARLY.set(Some(RingEarly::Taken(Some(RingCopies {
                src: ring.buffer,
                dst: ring.buffer,
                regions,
            }))));
            let mut l = r.list(dev, vec![(None, vec![], &|_| {})]);
            l.named = vec![victory_mem::Range::new(mr.va(0), PAGES * victory_mem::PAGE)];
            let t = Instant::now();
            *lock(&DRAIN) = Some(t + Duration::from_micros(450));
            let e =
                r.s.submit(dev, QueueKind::Graphics, vec![l], round)
                    .unwrap();
            us.push(lock(&at_hook).duration_since(t).as_secs_f64() * 1e6);
            assert!(r.h.wait_epoch(e, 5 * SECOND).unwrap());
            // (The rig's watcher does not know the ring.)
            mr.staging.recycle(e);
        }
        us.sort_by(f64::total_cmp);
        println!(
            "bench a release and its ring drain, overlap {}: {:.0} us, p95 {:.0}, p99 {:.0}",
            ring_overlap_on(),
            us[200],
            us[380],
            us[396]
        );
        FORCE_RING_TRANSFER.store(0, Ordering::Relaxed);
        r.end(dev);
        dev.free(&ring);
        mr.finish();
    }

    /// `VICTORY_VK_STAMP_AFTER_SUBMIT`: a pump of a graphics and a compute
    /// batch, each naming a page. Both are handed out before either is stamped
    /// (not so with the switch off); the stamps are the same, and none is owed when
    /// the pump ends.
    #[test]
    fn vk_gpu_p99_a_pumps_stamps_come_after_its_batches() {
        use crate::mem::release::tests as rt;
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        if !crate::mem::sparse::sparse_narrow_wait_on() {
            return;
        }
        let dev = &k.dev;
        let none = &|_: vk::CommandBuffer| {};
        for (slot, after) in [(73, false), (74, true)] {
            FORCE_STAMPS_AFTER.store(1 + u8::from(after), Ordering::Relaxed);
            let mr = rt::Rig::new(k, slot, rt::RING, false);
            let mem = MemRelease::new(mr.engine.clone(), mr.staging.clone(), mr.pool.clone());
            let r = rig_with(k, Some(mem), None);
            let f = r.slab.take(0).unwrap();
            for i in 0..2 {
                mr.page_at(i, i as u32, i as u8);
            }
            let named = |mut l: Recorded, i: u64| {
                l.named = vec![victory_mem::Range::new(mr.va(i), 64)];
                l
            };
            // Compute's list waits for the fence that graphics signals behind
            // its own: one pump hands both out.
            r.s.wait_title_fence(QueueKind::Compute, &f, 1).unwrap();
            let c = r.list_on(dev, QueueKind::Compute, vec![(None, vec![], none)]);
            let ec =
                r.s.submit(dev, QueueKind::Compute, vec![named(c, 1)], 0)
                    .unwrap();
            assert!(r.s.held(QueueKind::Compute) > 0);
            PAID.take();
            let g = r.list(dev, vec![(None, vec![], none)]);
            let g = r.s.executable(named(g, 0), None);
            let (eg, sig) = r
                .s
                .execute_batches_then_signal(dev, QueueKind::Graphics, vec![(g, 1)], 0, &[(f, 1)])
                .unwrap();
            assert_eq!(r.s.held(QueueKind::Compute), 0, "one pump");
            let paid = PAID.take();
            let of = |q: usize| *paid.iter().find(|p| p.0 == q).expect("stamped");
            assert_eq!(of(0).2[1] >= ec.0[1], after, "slot {slot}: {paid:?}");
            assert!(lock(&r.s.sh.st).owed.is_empty());
            let stamp = |i: u64| {
                let pool = mr.pool.lock().unwrap();
                pool.stamp_at(mr.va(i) - crate::mem::sparse::POOL_BASE)
            };
            // Its batch's last value (its signal is in it).
            assert_eq!(stamp(0), [sig[0].0[0], 0], "slot {slot}");
            assert!(sig[0].0[0] > eg.0[0]);
            let [g1, c1] = stamp(1);
            assert_eq!(c1, ec.0[1], "slot {slot}");
            // (The lead's prelude filled it, on graphics.)
            assert_eq!(g1, sig[0].0[0], "slot {slot}");
            assert!(r.h.wait_epoch(ec, 5 * SECOND).unwrap());
            assert!(r.h.wait_epoch(sig[0], 5 * SECOND).unwrap());
            r.end(dev);
            mr.finish();
        }
        FORCE_STAMPS_AFTER.store(0, Ordering::Relaxed);
        k.vvl_check().unwrap();
    }

    /// `VICTORY_VK_STAMP_LAST`: a graphics list whose second segment waits for
    /// compute, which waits for its first one, `rounds` times: each pump hands
    /// out graphics, compute, graphics, and every page has its last value. Runs
    /// `each(last, us of the pump)`, the switch off and on by turns.
    fn split_lists(slot: u64, pages: u64, rounds: u32, mut each: impl FnMut(bool, f64)) {
        use crate::mem::release::stamps::FORCE_LAST;
        use crate::mem::release::tests as rt;
        use crate::mem::sparse::POOL_BASE;
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        if !crate::mem::sparse::sparse_narrow_wait_on() {
            return;
        }
        let dev = &k.dev;
        let none = &|_: vk::CommandBuffer| {};
        let mr = rt::Rig::new(k, slot, rt::RING, false);
        let mem = MemRelease::new(mr.engine.clone(), mr.staging.clone(), mr.pool.clone());
        let r = rig_with(k, Some(mem), None);
        for i in 0..=pages {
            mr.page_at(i * 90, i as u32, i as u8);
        }
        let name = |i: u64| victory_mem::Range::new(mr.va(i * 90), 64);
        let (x, y) = (r.at(4), r.at(8));
        for round in 1..=rounds {
            let last = round % 2 == 0;
            FORCE_LAST.store(1 + u8::from(last), Ordering::Relaxed);
            let write = |(address, gpu): (u64, u64)| ValueWrite {
                address,
                gpu,
                value: u64::from(round),
                wide: false,
            };
            let wait = |(address, _): (u64, u64)| {
                Some(ValueWait {
                    address,
                    comparison: 3,
                    reference: u64::from(round),
                    wide: false,
                })
            };
            let segments = vec![(wait(x), vec![write(y)], none as &dyn Fn(_))];
            let mut c = r.list_on(dev, QueueKind::Compute, segments);
            c.named = vec![name(pages)];
            let ec = r.s.submit(dev, QueueKind::Compute, vec![c], 0).unwrap();
            assert!(r.s.held(QueueKind::Compute) > 0);
            let segments = vec![
                (None, vec![write(x)], none as &dyn Fn(_)),
                (wait(y), vec![], none),
            ];
            let mut g = r.list(dev, segments);
            g.named = (0..pages).map(name).collect();
            PAID.take();
            let t = std::time::Instant::now();
            let eg = r.s.submit(dev, QueueKind::Graphics, vec![g], 0).unwrap();
            let us = t.elapsed().as_secs_f64() * 1e6;
            let paid: Vec<(usize, usize)> = PAID.take().iter().map(|p| (p.0, p.3)).collect();
            let first = usize::from(!last);
            assert_eq!(paid, [(0, first), (1, 1), (0, 1)], "one pump");
            let stamp = |i: u64| {
                let pool = mr.pool.lock().unwrap_or_else(|e| e.into_inner());
                pool.stamp_at(mr.va(i * 90) - POOL_BASE)
            };
            assert_eq!(stamp(pages)[1], ec.0[1], "compute's own");
            let all: Vec<u64> = (0..pages).map(|i| stamp(i)[0]).collect();
            assert!(all.iter().all(|&v| v == eg.0[0]), "round {round}");
            each(last, us);
            assert!(r.h.wait_epoch(ec, 5 * SECOND).unwrap());
            assert!(r.h.wait_epoch(eg, 5 * SECOND).unwrap());
        }
        FORCE_LAST.store(0, Ordering::Relaxed);
        r.end(dev);
        mr.finish();
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_a_list_split_over_a_pump_is_stamped_for_its_last_batch() {
        split_lists(80, 20, 6, |_, _| {});
    }

    /// Release build, `vk_gpu_p99_bench_stamp_last --ignored --nocapture`.
    #[test]
    #[ignore]
    fn vk_gpu_p99_bench_stamp_last() {
        for (slot, pages) in [(81, 100), (82, 500)] {
            let mut us = [Vec::new(), Vec::new()];
            split_lists(slot, pages, 600, |last, t| us[usize::from(last)].push(t));
            let [a, b] = us.map(|mut us| {
                us.sort_by(f64::total_cmp);
                (us[us.len() / 2], us[us.len() * 95 / 100])
            });
            println!(
                "bench a pump whose list of {pages} ranges is in two batches: p50 {:.0} us -> {:.0}, p95 {:.0} -> {:.0}",
                a.0, b.0, a.1, b.1
            );
        }
    }

    /// A pump of a graphics and a compute batch that name 250 pages each, all
    /// over 3 GiB: the submitting thread's time in it with the stamps behind
    /// each batch and behind both, taking turns. Release build,
    /// `vk_gpu_p99_bench_stamps_after --ignored --nocapture`.
    #[test]
    #[ignore]
    fn vk_gpu_p99_bench_stamps_after() {
        use crate::mem::release::tests as rt;
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        let none = &|_: vk::CommandBuffer| {};
        let mr = rt::Rig::new(k, 79, rt::RING, false);
        let mem = MemRelease::new(mr.engine.clone(), mr.staging.clone(), mr.pool.clone());
        let r = rig_with(k, Some(mem), None);
        let f = r.slab.take(0).unwrap();
        for i in 0..500u64 {
            mr.page_at(i * 90, i as u32, i as u8);
        }
        let named = |mut l: Recorded, from: u64| {
            let pages = (from..500).step_by(2);
            l.named = pages
                .map(|i| victory_mem::Range::new(mr.va(i * 90), 64))
                .collect();
            l
        };
        let mut us = [Vec::new(), Vec::new()];
        for round in 1..=600u64 {
            let after = round % 2 == 0;
            FORCE_STAMPS_AFTER.store(1 + u8::from(after), Ordering::Relaxed);
            r.s.wait_title_fence(QueueKind::Compute, &f, round).unwrap();
            let c = r.list_on(dev, QueueKind::Compute, vec![(None, vec![], none)]);
            let ec =
                r.s.submit(dev, QueueKind::Compute, vec![named(c, 1)], 0)
                    .unwrap();
            let g = r.list(dev, vec![(None, vec![], none)]);
            let g = r.s.executable(named(g, 0), None);
            let t = std::time::Instant::now();
            let (_, sig) =
                r.s.execute_batches_then_signal(
                    dev,
                    QueueKind::Graphics,
                    vec![(g, round)],
                    0,
                    &[(f, round)],
                )
                .unwrap();
            if round > 40 {
                us[usize::from(after)].push(t.elapsed().as_secs_f64() * 1e6);
            }
            assert!(r.h.wait_epoch(ec, 5 * SECOND).unwrap());
            assert!(r.h.wait_epoch(sig[0], 5 * SECOND).unwrap());
        }
        FORCE_STAMPS_AFTER.store(0, Ordering::Relaxed);
        for (after, mut us) in us.into_iter().enumerate() {
            us.sort_by(f64::total_cmp);
            println!(
                "bench a pump of two batches, stamps after both {}: p50 {:.0} us, p95 {:.0}",
                after == 1,
                us[us.len() / 2],
                us[us.len() * 95 / 100]
            );
        }
        r.end(dev);
        mr.finish();
    }

    fn early_from_test(_: usize) -> RingEarly {
        EARLY.with(|e| e.borrow_mut().take().unwrap_or(RingEarly::Later))
    }

    /// `VICTORY_VK_RING_EARLY`: the ring's DMA is on the card, and done,
    /// while the release's memory half still reads the title's bytes; the
    /// hook is told that the ring is synced; graphics and then compute see
    /// the new bytes. In between, a release whose sync comes too late for it
    /// (the hook's DMA, after the memory half), and one with both: the
    /// hook's copy is behind the early one. No validation message.
    #[test]
    fn vk_gpu_p99_ring_early_dma_runs_beside_the_memory_half() {
        use crate::mem::release::{RingCopies, tests as rt};
        use std::sync::atomic::AtomicU32;
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        let d = &dev.device;
        set_ring_early_hook(early_from_test);
        FORCE_RING_TRANSFER.store(2, Ordering::Relaxed);
        if !ring_on_copy_lane(dev) || !ring_early_on() {
            eprintln!("note: no copy lane here, or the switch is off; nothing to test");
            FORCE_RING_TRANSFER.store(0, Ordering::Relaxed);
            return;
        }
        const LEN: u64 = 4 << 20;
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let from = vk::BufferUsageFlags::TRANSFER_SRC;
        let to = vk::BufferUsageFlags::TRANSFER_DST;
        // The ring's bytes early, and those the hook copies over them.
        let src = dev.buffer_copy_lane(LEN, from, host).unwrap();
        let src2 = dev.buffer_copy_lane(LEN, from, host).unwrap();
        let dst = dev
            .buffer_copy_lane(LEN, from | to, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            .unwrap();
        let back = || dev.buffer_copy_lane(LEN, to, host).unwrap();
        let (back_g, back_c) = (back(), back());
        let (sb, sb2, db) = (src.buffer, src2.buffer, dst.buffer);
        let copies = move |src: vk::Buffer| RingCopies {
            src,
            dst: db,
            regions: vec![vk::BufferCopy::default().size(LEN)],
        };
        // Whether the next release's hook copies, and what it was told.
        let (hook_copies, told) = (
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicU32::new(0)),
        );
        let hook: ReleaseHook = {
            let (hook_copies, told) = (hook_copies.clone(), told.clone());
            Box::new(move |_, _, p| {
                told.store(1 + u32::from(p.skip_ring_sync), Ordering::SeqCst);
                if hook_copies.swap(false, Ordering::SeqCst) {
                    p.ring_copies = Some(copies(sb2));
                }
            })
        };
        let mr = rt::Rig::new(k, 63, rt::RING, false);
        let mem = MemRelease::new(mr.engine.clone(), mr.staging.clone(), mr.pool.clone());
        let r = rig_with(k, Some(mem), Some(hook));
        let copy_to = |to: vk::Buffer| {
            move |cb: vk::CommandBuffer| {
                let region = [vk::BufferCopy::default().size(LEN)];
                // SAFETY: recording; the test's buffers.
                unsafe { d.cmd_copy_buffer(cb, db, to, &region) };
                dev.host_read_barrier(cb);
            }
        };
        let words = (LEN / 4) as usize;
        for (round, early, late) in [
            (1u32, true, false),
            (2, true, false),
            (3, false, true),
            (4, true, true),
            (5, true, false),
        ] {
            let salt = round.wrapping_mul(0x9E37_79B1);
            for i in 0..words {
                src.words()[i] = i as u32 ^ salt;
                src2.words()[i] = i as u32 ^ !salt;
            }
            let ring_before = lock(&r.s.sh.st).ring_tx;
            EARLY.with(|e| *e.borrow_mut() = early.then(|| RingEarly::Taken(Some(copies(sb)))));
            hook_copies.store(late, Ordering::SeqCst);
            // The list names a new page, so the memory half reads its bytes:
            // there, the DMA must be on the card already, and end by itself.
            mr.page_at(u64::from(round), round, round as u8);
            let ended = Arc::new(AtomicU32::new(0));
            {
                let (sh, ended) = (r.s.sh.clone(), ended.clone());
                mr.bytes.on_next_read(move || {
                    let tl = sh.ring_tl.as_ref().unwrap_or(&sh.tl[2]);
                    let limit = if early { 5 * SECOND } else { SECOND / 50 };
                    let ran = tl.wait(&sh.dev, ring_before + 1, limit).unwrap();
                    ended.store(1 + u32::from(ran), Ordering::SeqCst);
                });
            }
            let gc = copy_to(back_g.buffer);
            let mut lg = r.list(dev, vec![(None, vec![], &gc)]);
            lg.named = vec![victory_mem::Range::new(mr.va(u64::from(round)), 64)];
            let eg =
                r.s.submit(dev, QueueKind::Graphics, vec![lg], round)
                    .unwrap();
            let ended = ended.load(Ordering::SeqCst);
            assert_ne!(ended, 0, "round {round}: the memory half read the page");
            if early || r.s.sh.ring_tl.is_some() {
                assert_eq!(ended == 2, early, "round {round}: the DMA beside it");
            }
            assert_eq!(told.load(Ordering::SeqCst) == 2, early, "round {round}");
            let cc = copy_to(back_c.buffer);
            let lc = r.list_on(dev, QueueKind::Compute, vec![(None, vec![], &cc)]);
            let ec =
                r.s.submit(dev, QueueKind::Compute, vec![lc], round)
                    .unwrap();
            assert!(r.h.wait_epoch(eg, 5 * SECOND).unwrap());
            assert!(r.h.wait_epoch(ec, 5 * SECOND).unwrap());
            // The hook's bytes where it copied: its DMA was the later one.
            let want = if late { !salt } else { salt };
            for (name, b) in [("graphics", &back_g), ("compute", &back_c)] {
                let bad = (0..words).find(|&i| b.words()[i] != i as u32 ^ want);
                assert_eq!(bad, None, "round {round}: {name}");
            }
            let st = lock(&r.s.sh.st);
            if r.s.sh.ring_tl.is_some() {
                let n = u64::from(early) + u64::from(late);
                assert_eq!(st.ring_tx, ring_before + n, "round {round}");
            }
            assert_eq!(st.ring_waited[0], st.ring_tx, "graphics waited on the last");
            assert_eq!(st.ring_waited[1], st.ring_tx, "compute waited on the last");
        }
        FORCE_RING_TRANSFER.store(0, Ordering::Relaxed);
        r.end(dev);
        for b in [&src, &src2, &dst, &back_g, &back_c] {
            dev.free(b);
        }
        mr.finish();
        k.vvl_check().unwrap();
    }

    /// `queues::bind_lane_on`: a release that backs new pages runs while the
    /// copy lane is held (a copy-back there that waits for graphics must not
    /// hold the next graphics batch through its bind), and its list reads the
    /// filled pages. A card item waits for the last bind.
    #[test]
    fn vk_gpu_a_bind_does_not_wait_for_the_copy_lane() {
        use crate::mem::release::tests as rt;
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        let d = &dev.device;
        if dev.queues.binds.is_none() {
            eprintln!("note: no bind queue here; nothing to test");
            return;
        }
        let page = victory_mem::PAGE;
        let mr = rt::Rig::new(k, 98, rt::RING, false);
        let mem = MemRelease::new(mr.engine.clone(), mr.staging.clone(), mr.pool.clone());
        let r = rig_with(k, Some(mem), None);
        let back = dev
            .buffer_copy_lane(
                page,
                vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .unwrap();
        let pool = mr.pool_buffer();
        let gate = Timeline::new(dev).unwrap();
        {
            // As a copy-back whose graphics value is far off.
            let w = [sem(gate.semaphore, 1)];
            let info = [vk::SubmitInfo2::default().wait_semaphore_infos(&w)];
            let _tq = dev.transfer_queue.lock().unwrap();
            // SAFETY: the copy lane's queue under its lock; the gate lives
            // until the queue is idle (below).
            unsafe { d.queue_submit2(dev.queues.transfer, &info, vk::Fence::null()) }.unwrap();
        }
        let mut ran = Vec::new();
        for n in 0..3u32 {
            mr.page_at(u64::from(n), n, 40 + n as u8);
            let va = mr.va(u64::from(n));
            let copy = |cb: vk::CommandBuffer| {
                let region = [vk::BufferCopy {
                    src_offset: va - crate::mem::sparse::POOL_BASE,
                    dst_offset: 0,
                    size: page,
                }];
                // SAFETY: recording; the pool and the test's buffer.
                unsafe { d.cmd_copy_buffer(cb, pool, back.buffer, &region) };
                dev.host_read_barrier(cb);
            };
            let mut l = r.list(dev, vec![(None, vec![], &copy)]);
            l.named = vec![victory_mem::Range::new(va, page)];
            let e = r.s.submit(dev, QueueKind::Graphics, vec![l], 0).unwrap();
            let ok = r.h.wait_epoch(e, 5 * SECOND).unwrap();
            // SAFETY: mapped, `page` bytes, written by the list that ended.
            let got = unsafe { std::slice::from_raw_parts(back.mapped, page as usize) }.to_vec();
            ran.push((ok, got == rt::pattern(40 + n as u8, page as usize)));
        }
        let bind_tx = lock(&r.s.sh.st).bind_tx;
        // SAFETY: the test's own timeline, at 0 until now.
        unsafe {
            d.signal_semaphore(
                &vk::SemaphoreSignalInfo::default()
                    .semaphore(gate.semaphore)
                    .value(1),
            )
        }
        .unwrap();
        assert_eq!(ran, [(true, true); 3], "with the copy lane held");
        assert_eq!(bind_tx, 3, "one bind a release, on its own timeline");
        // An item on the copy lane reads a pool page that a bind put there.
        let va = mr.va(1);
        let (_, _, e) =
            r.h.run_copy_item_ex(QueueKind::Transfer, GpuEpoch::default(), &mut |d, cb| {
                let region = [vk::BufferCopy {
                    src_offset: va - crate::mem::sparse::POOL_BASE,
                    dst_offset: 0,
                    size: page,
                }];
                // SAFETY: as above.
                unsafe { d.cmd_copy_buffer(cb, pool, back.buffer, &region) };
                barrier(
                    d,
                    cb,
                    (
                        vk::PipelineStageFlags2::ALL_TRANSFER,
                        vk::AccessFlags2::TRANSFER_WRITE,
                    ),
                    (vk::PipelineStageFlags2::HOST, vk::AccessFlags2::HOST_READ),
                );
            })
            .unwrap();
        assert!(r.h.wait_epoch(e, 5 * SECOND).unwrap());
        // SAFETY: as above.
        let got = unsafe { std::slice::from_raw_parts(back.mapped, page as usize) };
        rt::same(got, &rt::pattern(41, page as usize), "the item's copy");
        r.end(dev);
        gate.destroy(dev);
        dev.free(&back);
        mr.finish();
        k.vvl_check().unwrap();
    }

    /// Held binds, frozen stamps and the bind lane together: sections come and
    /// go and their addresses are mapped again while other lists run on both
    /// queues. Each list copies its page out and must see that page's bytes,
    /// not those of the page there before (a batch that ran ahead of its
    /// bind) nor of another. As D3D12 asks of a title,
    /// a page is unmapped only once the lists that name it are done.
    #[test]
    fn vk_gpu_remapped_pages_keep_their_bytes_while_binds_are_held() {
        use crate::mem::release::tests as rt;
        use victory_mem::{PhysPage, Range, SectionId};
        const SLOTS: usize = 24;
        const ROUNDS: u32 = 400;
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        let d = &dev.device;
        let page = victory_mem::PAGE;
        let mr = rt::Rig::new(k, 97, rt::RING, false);
        let on = crate::mem::sparse::hold::sparse_hold_on();
        lock(&mr.pool).set_hold(on);
        let mem = MemRelease::new(mr.engine.clone(), mr.staging.clone(), mr.pool.clone());
        let r = rig_with(k, Some(mem), None);
        assert!(r.s.set_staging(mr.staging.clone()));
        let _ = crate::mem::sparse::hold::take_hold_report();
        let back = dev
            .buffer_copy_lane(
                page * SLOTS as u64,
                vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .unwrap();
        let (pool, out) = (mr.pool_buffer(), back.buffer);
        // Per address: its page, that page's seed, and the last list there.
        let mut slots: Vec<Option<(PhysPage, u8, Option<GpuEpoch>)>> = vec![None; SLOTS];
        let mut x = 0x2F6E_2B1Du32;
        let mut rnd = |n: u32| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x % n
        };
        let mut next = 0u32;
        let check = |i: usize, seed: u8, round: u32| {
            // SAFETY: mapped; the list that wrote the piece has ended.
            let got = unsafe {
                std::slice::from_raw_parts(back.mapped.add(i * page as usize), page as usize)
            };
            let what = format!("round {round}: address {i}");
            rt::same(got, &rt::pattern(seed, page as usize), &what);
        };
        for round in 0..ROUNDS {
            // A few addresses change hands.
            for _ in 0..rnd(4) {
                let i = rnd(SLOTS as u32) as usize;
                if let Some((p, seed, e)) = slots[i].take() {
                    if let Some(e) = e {
                        assert!(r.h.wait_epoch(e, 5 * SECOND).unwrap(), "round {round}");
                        check(i, seed, round);
                    }
                    if rnd(3) > 0 {
                        mr.engine.unmap(mr.va(i as u64));
                    }
                    if rnd(3) > 0 {
                        mr.engine.drop_section(p.section);
                    }
                }
                if rnd(4) > 0 {
                    // One section a page, so that it can go alone.
                    let p = PhysPage {
                        section: SectionId(10_000 + next),
                        page: 0,
                    };
                    let seed = (next % 250) as u8;
                    next += 1;
                    mr.bytes.put(p, rt::pattern(seed, page as usize));
                    mr.engine.map(mr.va(i as u64), p);
                    slots[i] = Some((p, seed, None));
                } else {
                    mr.engine.unmap(mr.va(i as u64));
                }
            }
            let i = rnd(SLOTS as u32) as usize;
            let queue = if rnd(3) == 0 {
                QueueKind::Compute
            } else {
                QueueKind::Graphics
            };
            let copy = |cb: vk::CommandBuffer| {
                let region = [vk::BufferCopy {
                    src_offset: mr.va(i as u64) - crate::mem::sparse::POOL_BASE,
                    dst_offset: i as u64 * page,
                    size: page,
                }];
                // SAFETY: recording; the pool and the test's buffer.
                unsafe { d.cmd_copy_buffer(cb, pool, out, &region) };
                dev.host_read_barrier(cb);
            };
            let Some((_, seed, last)) = slots[i].as_mut() else {
                // Nothing there: a list that names nothing, over a weak name
                // of every address.
                let noop: &dyn Fn(vk::CommandBuffer) = &|_| {};
                let mut l = r.list_on(dev, queue, vec![(None, vec![], noop)]);
                l.named_weak = vec![Range::new(mr.va(0), SLOTS as u64 * page)];
                r.s.submit(dev, queue, vec![l], round).unwrap();
                continue;
            };
            // Two lists never write one piece of the buffer at once.
            if let Some(e) = last.take() {
                assert!(r.h.wait_epoch(e, 5 * SECOND).unwrap(), "round {round}");
                check(i, *seed, round);
            }
            let mut l = r.list_on(dev, queue, vec![(None, vec![], &copy)]);
            l.named = vec![Range::new(mr.va(i as u64), page)];
            *last = Some(r.s.submit(dev, queue, vec![l], round).unwrap());
        }
        for (i, s) in slots.iter().enumerate() {
            if let Some((_, seed, Some(e))) = s {
                assert!(r.h.wait_epoch(*e, 5 * SECOND).unwrap());
                check(i, *seed, ROUNDS);
            }
        }
        eprintln!("{}", crate::mem::sparse::hold::take_hold_report());
        eprintln!("land {}", crate::list::card_gap::waits::take_land_report());
        r.end(dev);
        dev.free(&back);
        lock(&mr.pool).clear_hold();
        mr.finish();
        k.vvl_check().unwrap();
    }

    /// `image_item_queue`: a streamed level's copy and the graphics batch
    /// behind it run while a copy-back is stuck on the copy lane.
    #[test]
    fn vk_gpu_an_image_item_does_not_chain_graphics_to_a_copy_back() {
        use crate::mem::residency::ItemRunner;
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        let d = &dev.device;
        let r = rig(k);
        if dev.queues.transfer_is_graphics() || r.h.image_item_queue() != QueueKind::Graphics {
            eprintln!("note: no copy lane apart, or switched off; nothing to test");
            r.end(dev);
            return;
        }
        let gate = Timeline::new(dev).unwrap();
        {
            let w = [sem(gate.semaphore, 1)];
            let info = [vk::SubmitInfo2::default().wait_semaphore_infos(&w)];
            let _tq = dev.transfer_queue.lock().unwrap();
            // SAFETY: the copy lane's queue under its lock; the gate lives
            // until the item behind it has run (below).
            unsafe { d.queue_submit2(dev.queues.transfer, &info, vk::Fence::null()) }.unwrap();
        }
        let (q, v, _) =
            r.h.run_copy_item_ex(QueueKind::Transfer, GpuEpoch::default(), &mut |_, _| {})
                .unwrap();
        let item = r.h.run_item_own_lane(&mut |_, _| {}).unwrap();
        let noop: &dyn Fn(vk::CommandBuffer) = &|_| {};
        let l = r.list(dev, vec![(None, vec![], noop)]);
        let e = r.s.submit(dev, QueueKind::Graphics, vec![l], 0).unwrap();
        // The list's own value: its epoch holds the stuck copy's too.
        let item_ran = r.h.wait_epoch(item, 5 * SECOND).unwrap();
        let list_ran =
            r.h.wait_queue(QueueKind::Graphics, e.0[0], 5 * SECOND)
                .unwrap();
        let stuck = r.s.timeline(q).completed(dev).unwrap() < v;
        // SAFETY: the test's own timeline, at 0 until now.
        unsafe {
            d.signal_semaphore(
                &vk::SemaphoreSignalInfo::default()
                    .semaphore(gate.semaphore)
                    .value(1),
            )
        }
        .unwrap();
        assert!(r.h.wait_epoch(e, 5 * SECOND).unwrap());
        assert!(r.h.wait_queue(q, v, 5 * SECOND).unwrap());
        assert!(stuck, "the copy-back was held meanwhile");
        assert!(item_ran && list_ran, "item {item_ran}, list {list_ran}");
        r.end(dev);
        gate.destroy(dev);
        k.vvl_check().unwrap();
    }

    /// With the timeline's window open, a bind's landing is on it, and the
    /// prelude behind it carries the wait's name.
    #[test]
    fn vk_gpu_the_card_timeline_shows_a_binds_landing_and_who_waited() {
        use crate::list::card_gap as cg;
        use crate::mem::release::tests as rt;
        use cg::waits::{Lane as L, Tag};
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        if dev.queues.binds.is_none() {
            return;
        }
        let mr = rt::Rig::new(k, 99, rt::RING, false);
        let mem = MemRelease::new(mr.engine.clone(), mr.staging.clone(), mr.pool.clone());
        let r = rig_with(k, Some(mem), None);
        cg::test_open(dev);
        for n in 0..2u32 {
            mr.page_at(u64::from(n), n, 50);
            let noop: &dyn Fn(vk::CommandBuffer) = &|_| {};
            let mut l = r.list(dev, vec![(None, vec![], noop)]);
            l.named = vec![victory_mem::Range::new(mr.va(u64::from(n)), 64)];
            let e = r.s.submit(dev, QueueKind::Graphics, vec![l], 0).unwrap();
            assert!(r.h.wait_epoch(e, 5 * SECOND).unwrap());
        }
        cg::close();
        // SAFETY: the binds' queue under its lock (the probes are done then).
        unsafe {
            let _bq = dev.bind_queue.lock().unwrap();
            dev.device
                .queue_wait_idle(dev.queues.binds.unwrap())
                .unwrap();
        }
        let t = cg::take().expect("a clock");
        // A probe takes the value after its bind's: binds 1 and 3.
        for v in [1, 3] {
            let land = t
                .spans
                .iter()
                .find(|s| s.kind == cg::Kind::Bind && s.signal == Some((L::Bind, v)))
                .unwrap_or_else(|| panic!("bind {v} has no span"));
            let pre = t
                .spans
                .iter()
                .find(|s| {
                    s.waits
                        .iter()
                        .any(|w| (w.lane, w.value, w.tag) == (L::Bind, v, Tag::SparseMap))
                })
                .unwrap_or_else(|| panic!("no prelude waited for bind {v}"));
            assert_eq!(pre.kind, cg::Kind::Prelude);
            assert!(land.end > 0 && pre.start > 0);
        }
        r.end(dev);
        mr.finish();
        k.vvl_check().unwrap();
    }

    /// H33 on the card: with the ring lane (`Queues::ring`), a release's
    /// ring DMA, and the graphics batch that waits for it, run while the
    /// copy lane (sparse binds, copy items) is held up: here by a submission
    /// on the copy lane's queue that waits for a host signal, as a remap bind
    /// waits for the card's readers. Before H33 the DMA followed every
    /// transfer operation (L2). Graphics and then compute see exactly the
    /// bytes the CPU wrote, round after round; a card item waits for the ring
    /// value too. With the validation layer (`VICTORY_VK_VVL=1`,
    /// `VICTORY_VK_VVL_SYNC=1`) no message.
    #[test]
    fn vk_gpu_h33_ring_dma_runs_while_the_copy_lane_is_held() {
        use crate::mem::release::RingCopies;
        use std::sync::atomic::AtomicBool;
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        let d = &dev.device;
        FORCE_RING_TRANSFER.store(2, Ordering::Relaxed);
        if dev.queues.ring.is_none() || !ring_on_copy_lane(dev) {
            eprintln!("note: no ring lane on this card (one copy queue, or none); nothing to test");
            FORCE_RING_TRANSFER.store(0, Ordering::Relaxed);
            return;
        }
        const LEN: u64 = 4 << 20;
        const SPAN: u64 = 16 << 10;
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let src = dev
            .buffer_copy_lane(LEN, vk::BufferUsageFlags::TRANSFER_SRC, host)
            .unwrap();
        let dst = dev
            .buffer_copy_lane(
                LEN,
                vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .unwrap();
        let back = || {
            dev.buffer_copy_lane(LEN, vk::BufferUsageFlags::TRANSFER_DST, host)
                .unwrap()
        };
        let (back_g, back_c, back_i) = (back(), back(), back());
        let armed = Arc::new(AtomicBool::new(false));
        let (sb, db) = (src.buffer, dst.buffer);
        let regions: Vec<vk::BufferCopy> = (0..LEN / SPAN)
            .step_by(2)
            .map(|i| vk::BufferCopy {
                src_offset: i * SPAN,
                dst_offset: i * SPAN,
                size: SPAN,
            })
            .collect();
        let hook: ReleaseHook = {
            let armed = armed.clone();
            Box::new(move |_, _, p| {
                if armed.swap(false, Ordering::SeqCst) {
                    assert!(p.ring_transfer, "the ring is on the copy lane");
                    p.ring_copies = Some(RingCopies {
                        src: sb,
                        dst: db,
                        regions: regions.clone(),
                    });
                }
            })
        };
        let mr =
            crate::mem::release::tests::Rig::new(k, 97, crate::mem::release::tests::RING, false);
        let mem = MemRelease::new(mr.engine.clone(), mr.staging.clone(), mr.pool.clone());
        let r = rig_with(k, Some(mem), Some(hook));
        assert!(
            r.s.sh.ring_tl.is_some(),
            "the submitter keeps the ring timeline"
        );
        let copy_to = |to: vk::Buffer| {
            move |cb: vk::CommandBuffer| {
                let region = [vk::BufferCopy::default().size(LEN)];
                // SAFETY: recording; the test's buffers.
                unsafe { d.cmd_copy_buffer(cb, db, to, &region) };
                dev.host_read_barrier(cb);
            }
        };
        // The copy lane held: a wait for a host signal on its queue (no
        // signal of its own, so no timeline of the submitter's moves).
        let gate = Timeline::new(dev).unwrap();
        let hold = || {
            let w = [sem(gate.semaphore, 1)];
            let info = [vk::SubmitInfo2::default().wait_semaphore_infos(&w)];
            let _tq = dev.transfer_queue.lock().unwrap();
            // SAFETY: the copy lane's queue under its lock; the gate lives
            // until the queue is idle (below).
            unsafe { d.queue_submit2(dev.queues.transfer, &info, vk::Fence::null()) }.unwrap();
        };
        // Lets the copy lane go however the test ends.
        struct Open<'a>(&'a Device, vk::Semaphore);
        impl Drop for Open<'_> {
            fn drop(&mut self) {
                let si = vk::SemaphoreSignalInfo::default()
                    .semaphore(self.1)
                    .value(1);
                // SAFETY: the test's own timeline, at 0 until now.
                let _ = unsafe { self.0.device.signal_semaphore(&si) };
            }
        }
        let words = (LEN / 4) as usize;
        let check = |round: u32, salt: u32, name: &str, b: &crate::device::Buf| {
            for (i, &g) in b.words()[..words].iter().enumerate() {
                if (i as u64 * 4 / SPAN) % 2 == 0 {
                    assert_eq!(g, (i as u32) ^ salt, "round {round}: {name} word {i}");
                }
            }
        };
        {
            let open = Open(dev, gate.semaphore);
            for round in 1u32..=3 {
                if round == 2 {
                    hold();
                }
                let salt = round.wrapping_mul(0x9E37_79B1);
                for (i, w) in src.words()[..words].iter_mut().enumerate() {
                    *w = (i as u32) ^ salt;
                }
                let lane_before = RING_TX_DIAG[4].load(Ordering::Relaxed);
                armed.store(true, Ordering::SeqCst);
                let gc = copy_to(back_g.buffer);
                let lg = r.list(dev, vec![(None, vec![], &gc)]);
                let eg = r.s.submit(dev, QueueKind::Graphics, vec![lg], 0).unwrap();
                assert!(!armed.load(Ordering::SeqCst), "the release ran the hook");
                let cc = copy_to(back_c.buffer);
                let lc = r.list_on(dev, QueueKind::Compute, vec![(None, vec![], &cc)]);
                let ec = r.s.submit(dev, QueueKind::Compute, vec![lc], 0).unwrap();
                assert!(
                    r.h.wait_epoch(eg, 5 * SECOND).unwrap(),
                    "round {round}: graphics ran (copy lane held: {})",
                    round >= 2
                );
                assert!(
                    r.h.wait_epoch(ec, 5 * SECOND).unwrap(),
                    "round {round}: compute ran"
                );
                check(round, salt, "graphics", &back_g);
                check(round, salt, "compute", &back_c);
                let st = lock(&r.s.sh.st);
                assert_eq!(
                    RING_TX_DIAG[4].load(Ordering::Relaxed),
                    lane_before + 1,
                    "round {round}: one DMA on the ring lane"
                );
                assert_eq!(st.ring_waited[0], st.ring_tx, "graphics waited on it");
                assert_eq!(st.ring_waited[1], st.ring_tx, "compute waited on it");
            }
            // A card item on graphics reads the ring after the last DMA.
            let items_before = RING_TX_DIAG[5].load(Ordering::Relaxed);
            let ic = copy_to(back_i.buffer);
            let after = r.h.submitted();
            let e =
                r.h.run_item(QueueKind::Graphics, after, &mut |_, cb| ic(cb))
                    .unwrap();
            assert!(r.h.wait_epoch(e, 5 * SECOND).unwrap(), "the item ran");
            assert_eq!(RING_TX_DIAG[5].load(Ordering::Relaxed), items_before + 1);
            check(3, 3u32.wrapping_mul(0x9E37_79B1), "item", &back_i);
            drop(open);
        }
        {
            let _tq = dev.transfer_queue.lock().unwrap();
            // SAFETY: the copy lane's queue under its lock; the gate is open.
            unsafe { d.queue_wait_idle(dev.queues.transfer) }.unwrap();
        }
        gate.destroy(dev);
        FORCE_RING_TRANSFER.store(0, Ordering::Relaxed);
        r.end(dev);
        for b in [&src, &dst, &back_g, &back_c, &back_i] {
            dev.free(b);
        }
        mr.finish();
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_merged_items_run_behind_the_merge_barrier() {
        // vk-submit-merge (12-10): lists that share one VkSubmitInfo2 are
        // ordered by the reused barrier between them. A list that copies what
        // the list before it filled, with no barrier of its own (as the title
        // leaves lists across an ExecuteCommandLists boundary), reads the
        // fill; the barrier's one command buffer (SIMULTANEOUS_USE) goes in a
        // submission several times and in several submissions; VVL (with
        // `VICTORY_VK_VVL_SYNC=1` its sync validation) finds nothing.
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        if merge_barrier() == MergeBar::Off {
            eprintln!("SKIPPED (VICTORY_VK_MERGE_BARRIER=0)");
            return;
        }
        FORCE_MERGE.store(true, Ordering::Relaxed);
        let dev = &k.dev;
        let d = &dev.device;
        let r = rig(k);
        const PART: u64 = 16 << 20;
        let src = dev
            .buffer(
                4 * PART,
                vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .unwrap();
        let sb = src.buffer;
        let none = &|_: vk::CommandBuffer| {};
        let bars0 = MERGE_DIAG[0].load(Ordering::Relaxed);
        let q0: [u64; 4] = std::array::from_fn(|k| QSUB_COUNT[0][k].load(Ordering::Relaxed));
        for round in 0..3u64 {
            let value = 0x1000_0000 + round as u32;
            let at = round * PART;
            // A large fill (slow), then copies of its last word: without
            // the barrier the copies start before the fill reaches it.
            let fill = move |cb: vk::CommandBuffer| {
                // SAFETY: recording; `src` lives to the end of the test.
                unsafe { d.cmd_fill_buffer(cb, sb, at, PART, value) };
            };
            let copy = |word: usize| {
                let vals = r.vals.buffer;
                move |cb: vk::CommandBuffer| {
                    let region = [vk::BufferCopy {
                        src_offset: at + PART - 4,
                        dst_offset: word as u64 * 4,
                        size: 4,
                    }];
                    // SAFETY: recording; both buffers outlive the test's waits.
                    unsafe { d.cmd_copy_buffer(cb, sb, vals, &region) };
                    barrier(d, cb, (S::COPY, A::TRANSFER_WRITE), (S::HOST, A::HOST_READ));
                }
            };
            let w0 = 20 + 2 * round as usize;
            let (c0, c1) = (copy(w0), copy(w0 + 1));
            let lists = vec![
                r.list(dev, vec![(None, vec![], none)]),
                r.list(dev, vec![(None, vec![], &fill)]),
                r.list(dev, vec![(None, vec![], &c0)]),
                r.list(dev, vec![(None, vec![], none)]),
                r.list(dev, vec![(None, vec![], &c1)]),
            ];
            let e = r.s.submit(dev, QueueKind::Graphics, lists, 0).unwrap();
            assert!(r.h.wait_epoch(e, 5 * SECOND).unwrap());
            assert_eq!(
                r.get(w0),
                value,
                "round {round}: the first copy saw the fill"
            );
            assert_eq!(
                r.get(w0 + 1),
                value,
                "round {round}: the second copy saw the fill"
            );
        }
        let q1: [u64; 4] = std::array::from_fn(|k| QSUB_COUNT[0][k].load(Ordering::Relaxed));
        let (infos, items) = (q1[1] - q0[1], q1[3] - q0[3]);
        assert!(infos < items, "items share infos ({infos} for {items})");
        let bars = MERGE_DIAG[0].load(Ordering::Relaxed) - bars0;
        assert!(bars >= 3, "barriers between merged items ({bars})");
        FORCE_MERGE.store(false, Ordering::Relaxed);
        dev.free(&src);
        r.end(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_merge_bar_ecl_skips_within_batch_only() {
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        if merge_barrier() != MergeBar::Ecl {
            eprintln!("SKIPPED (VICTORY_VK_MERGE_BARRIER != ecl)");
            return;
        }
        FORCE_MERGE.store(true, Ordering::Relaxed);
        let dev = &k.dev;
        let r = rig(k);
        let none = &|_: vk::CommandBuffer| {};
        let mk = || {
            r.s.executable(r.list(dev, vec![(None, vec![], none)]), None)
        };
        // Item 0 owns its own info (prelude); items 1..=4 merge into info 1.
        // Items 1 & 2 share ecl_id=10 (no merge barrier between them);
        // item 3 starts ecl_id=11 (1 merge barrier);
        // item 4 shares ecl_id=11 (no merge barrier).
        let batch = vec![(mk(), 10), (mk(), 10), (mk(), 10), (mk(), 11), (mk(), 11)];
        let bars0 = MERGE_DIAG[0].load(Ordering::Relaxed);
        let merged0 = MERGE_DIAG[1].load(Ordering::Relaxed);
        let e =
            r.s.execute_batches(dev, QueueKind::Graphics, batch, 0)
                .unwrap();
        assert!(r.h.wait_epoch(e, 5 * SECOND).unwrap());
        let bars = MERGE_DIAG[0].load(Ordering::Relaxed) - bars0;
        let merged = MERGE_DIAG[1].load(Ordering::Relaxed) - merged0;
        assert_eq!(merged, 3, "items 2, 3, 4 merged into item 1's info");
        assert_eq!(
            bars, 1,
            "only the ecl_id 10 -> 11 boundary emits a merge barrier"
        );
        FORCE_MERGE.store(false, Ordering::Relaxed);
        r.end(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_the_submit_pace_sleeps_until_half_the_cap_is_left() {
        // vk-submit-pace (12-10): with more than `k` items of a queue handed
        // and not completed, `pace_to` sleeps until at most `k / 2` are;
        // with fewer it returns at once. The waits are on handed values, so
        // the queue's work runs on and every epoch passes.
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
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
        // Slow, so most of them are still in flight when the pace looks.
        let fill = |cb: vk::CommandBuffer| {
            for _ in 0..4 {
                barrier(
                    d,
                    cb,
                    (S::ALL_COMMANDS, A::MEMORY_WRITE),
                    (S::CLEAR, A::TRANSFER_WRITE),
                );
                // SAFETY: recording; `big` is ours.
                unsafe { d.cmd_fill_buffer(cb, big.buffer, 0, vk::WHOLE_SIZE, 0x0F0F_0F0F) };
            }
        };
        let lists = (0..16)
            .map(|_| r.list(dev, vec![(None, vec![], &fill)]))
            .collect();
        let e = r.s.submit(dev, QueueKind::Graphics, lists, 0).unwrap();
        let sh = &r.s.sh;
        let sent = sh.sent_now[0].load(Ordering::Acquire);
        assert_eq!(sent, e.0[0], "every item was handed");
        let cap = 6;
        let waits0 = PACE_DIAG[0].load(Ordering::Relaxed);
        let ahead0 = sent.saturating_sub(sh.tl[0].completed(dev).unwrap());
        let slept = sh.pace_to(0, cap, 50);
        let ahead1 = sent.saturating_sub(sh.tl[0].completed(dev).unwrap());
        if slept {
            assert!(PACE_DIAG[0].load(Ordering::Relaxed) > waits0);
            assert!(
                ahead1 <= cap / 2,
                "{ahead1} items left in flight, cap {cap}"
            );
        } else {
            assert!(ahead0 <= cap, "{ahead0} items in flight and no sleep");
        }
        // Under the cap: no sleep.
        assert!(!sh.pace_to(0, sent + 1, 50));
        assert!(!sh.pace_to(0, 0, 50), "0 is off");
        assert!(r.h.wait_epoch(e, 5 * SECOND).unwrap());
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

    /// Wave 17B (`async_compute` only): a list recorded from the graphics
    /// family is never handed to the compute queue (another family): it is
    /// skipped and counted; one recorded for the compute queue runs there.
    #[test]
    fn vk_gpu_async_compute_skips_a_list_of_another_family() {
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        if !dev.queues.compute_apart() {
            eprintln!("SKIPPED (VICTORY_VK_QUEUE_MODE is not async_compute)");
            return;
        }
        let r = rig(k);
        let none = &|_: vk::CommandBuffer| {};
        let skips = crate::list::ASYNC_COUNTERS[1].load(Ordering::Relaxed);
        let (address, gpu) = r.at(12);
        let write = ValueWrite {
            address,
            gpu,
            value: 4,
            wide: false,
        };
        let wrong = r.list(dev, vec![(None, vec![write], none)]);
        let _ = r.s.submit(dev, QueueKind::Compute, vec![wrong], 0);
        assert_eq!(
            crate::list::ASYNC_COUNTERS[1].load(Ordering::Relaxed),
            skips + 1
        );
        let right = r.list_on(dev, QueueKind::Compute, vec![(None, vec![write], none)]);
        let e = r.s.submit(dev, QueueKind::Compute, vec![right], 0).unwrap();
        assert!(r.h.wait_epoch(e, 5 * SECOND).unwrap());
        assert_eq!(r.get(12), 4, "the compute-family list ran");
        r.end(dev);
        k.vvl_check().unwrap();
    }

    /// A list for the compute queue that waits `w` and then writes `value`
    /// to word `i`.
    fn waiter_list(r: &Rig, dev: &Device, w: ValueWait, i: usize, value: u64) -> Recorded {
        let (address, gpu) = r.at(i);
        let none = &|_: vk::CommandBuffer| {};
        r.list_on(
            dev,
            QueueKind::Compute,
            vec![(
                Some(w),
                vec![ValueWrite {
                    address,
                    gpu,
                    value,
                    wide: false,
                }],
                none,
            )],
        )
    }

    #[test]
    fn vk_gpu_a_completed_write_does_not_satisfy_a_wait_after_the_cpu_reset_it() {
        // Core review L6a (Neon top 5): graphics writes x = 1 and completes;
        // the CPU resets x to 0; a compute wait for x == 1 must hold. The
        // old submitter matched the completed write and ran it at once.
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        let r = rig(k);
        let (x, x_gpu) = r.at(4);
        let none = &|_: vk::CommandBuffer| {};
        let l = r.list(
            dev,
            vec![(
                None,
                vec![ValueWrite {
                    address: x,
                    gpu: x_gpu,
                    value: 1,
                    wide: false,
                }],
                none,
            )],
        );
        let e = r.s.submit(dev, QueueKind::Graphics, vec![l], 0).unwrap();
        assert!(r.h.wait_epoch(e, 5 * SECOND).unwrap());
        assert_eq!(r.get(4), 1);
        wait_until("the watcher saw it complete", || {
            r.s.retire().done().0[0] >= e.0[0]
        });
        r.set(4, 0);
        let w = ValueWait {
            address: x,
            comparison: 3,
            reference: 1,
            wide: false,
        };
        let l = waiter_list(&r, dev, w, 8, 7);
        r.s.submit(dev, QueueKind::Compute, vec![l], 0).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(200));
        assert_eq!(r.get(8), 0, "held: memory says 0 and the write is done");
        assert_eq!(r.s.held(QueueKind::Compute), 1);
        r.set(4, 1);
        wait_until("released once memory holds 1", || r.get(8) == 7);
        r.end(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_a_value_wait_on_a_fence_address_holds_until_the_signal() {
        // Core review L6c: `GetGPUVirtualAddress` hands out the slot's host
        // address; a list's value wait on it must read the slot, not title
        // memory (which can't read it: the old submitter counted that as met).
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        let r = rig(k);
        let slot = r.slab.take(0).unwrap();
        let w = ValueWait {
            address: slot.cpu as u64,
            comparison: 7,
            reference: 5,
            wide: true,
        };
        let l = waiter_list(&r, dev, w, 8, 7);
        r.s.submit(dev, QueueKind::Compute, vec![l], 0).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(200));
        assert_eq!(r.get(8), 0, "held until the fence reaches 5");
        let e =
            r.s.signal_title_fence(dev, QueueKind::Graphics, &slot, 5)
                .unwrap();
        wait_until("released by the signal", || r.get(8) == 7);
        r.slab.give_back(slot, e, r.s.retire());
        r.end(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_a_held_value_wait_is_fetched_off_the_lock_and_released() {
        // Core review L6d (Neon top 5): a class B word the card wrote is
        // stale in CPU memory until a copy-back. The watcher reads blocked
        // heads through the fetch path (here a fake that, like a copy-back,
        // brings the card's 9 into memory), and the next look releases it.
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        let r = rig(k);
        let (x, _) = r.at(4);
        let fetches = Arc::new(AtomicU32::new(0));
        let (f, mapped) = (fetches.clone(), r.vals.mapped as usize);
        assert!(r.s.set_wait_read(Box::new(move |at, out| {
            f.fetch_add(1, Ordering::Relaxed);
            let i = (at as usize - mapped) / 4;
            // SAFETY: word `i` of `vals`' mapping (the test's own address).
            unsafe { std::ptr::write_volatile((mapped as *mut u32).add(i), 9) };
            out.copy_from_slice(&9u32.to_le_bytes()[..out.len()]);
            true
        })));
        let w = ValueWait {
            address: x,
            comparison: 3,
            reference: 9,
            wide: false,
        };
        let l = waiter_list(&r, dev, w, 8, 7);
        r.s.submit(dev, QueueKind::Compute, vec![l], 0).unwrap();
        wait_until("fetched and released", || r.get(8) == 7);
        assert!(fetches.load(Ordering::Relaxed) >= 1);
        r.end(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_upload_tickets_are_held_until_their_lists_epoch_then_recycled() {
        // Core review L18 / M1 (Neon top 1): `Recorded::staged` was dropped
        // at retire and the ring never recycled. Now the tickets commit at
        // the list's last segment and the watcher recycles the ring.
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        let r = rig(k);
        let ring = Arc::new(crate::mem::staging::StagingRing::new(dev, 64 << 10, 2).unwrap());
        assert!(r.s.set_staging(ring.clone()));
        let (gate, _) = r.at(2);
        let none = &|_: vk::CommandBuffer| {};
        let w = ValueWait {
            address: gate,
            comparison: 3,
            reference: 1,
            wide: false,
        };
        let mut l = r.list(dev, vec![(None, vec![], none), (Some(w), vec![], none)]);
        let piece = ring
            .take(crate::mem::staging::Direction::Up, 4096, 256)
            .unwrap();
        l.staged.push(piece.ticket);
        let e = r.s.submit(dev, QueueKind::Graphics, vec![l], 0).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(100));
        assert_eq!(
            ring.counts()[0].0,
            4096,
            "held while its second segment is held"
        );
        r.set(2, 1);
        assert!(r.h.wait_epoch(e, 5 * SECOND).unwrap());
        wait_until("recycled at the list's epoch", || ring.counts()[0].0 == 0);
        r.end(dev);
        Arc::into_inner(ring).unwrap().destroy(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    fn fold_sig_only_infos_preserves_order_and_skips_dups_or_binary() {
        use ash::vk::Handle;
        let sem_a = vk::Semaphore::from_raw(1);
        let sem_b = vk::Semaphore::from_raw(2);
        let sem_c = vk::Semaphore::from_raw(3);
        let cb = vk::CommandBuffer::from_raw(10);

        let mut infos = vec![
            // Info 0: work CB signalling sem_a=1
            QsubInfo {
                waits: vec![],
                cbs: vec![vk::CommandBufferSubmitInfo::default().command_buffer(cb)],
                signals: vec![sem(sem_a, 1)],
            },
            // Info 1: sig_only for distinct timeline sem_b=5 -> folds into Info 0
            QsubInfo {
                waits: vec![],
                cbs: vec![],
                signals: vec![sem(sem_b, 5)],
            },
            // Info 2: sig_only for duplicate sem_a=2 -> does NOT fold (keeps order)
            QsubInfo {
                waits: vec![],
                cbs: vec![],
                signals: vec![sem(sem_a, 2)],
            },
            // Info 3: binary signal (value 0) -> does NOT fold
            QsubInfo {
                waits: vec![],
                cbs: vec![],
                signals: vec![sem(sem_c, 0)],
            },
            // Info 4: sig_only with a wait -> does NOT fold
            QsubInfo {
                waits: vec![sem(sem_a, 2)],
                cbs: vec![],
                signals: vec![sem(sem_c, 7)],
            },
        ];
        let mut spare = Vec::new();
        let folded = fold_sig_only_infos(&mut infos, &mut spare);
        assert_eq!(folded, 1);
        assert_eq!(spare.len(), 1);
        assert_eq!(infos.len(), 4);
        assert_eq!(infos[0].signals.len(), 2);
        assert_eq!(infos[0].signals[0].semaphore, sem_a);
        assert_eq!(infos[0].signals[1].semaphore, sem_b);
        assert_eq!(infos[1].signals[0].semaphore, sem_a);
        assert_eq!(infos[1].signals[0].value, 2);
        assert_eq!(infos[2].signals[0].value, 0);
        assert_eq!(infos[3].waits.len(), 1);
    }
}

#[cfg(test)]
mod wave_i_a_tests {
    use super::should_coalesce_watch;
    use std::time::Duration;

    #[test]
    fn submit_watch_coalesces_only_without_waiters_or_held() {
        let d = Duration::from_micros(300);
        assert!(should_coalesce_watch(true, false, d));
        assert!(!should_coalesce_watch(false, false, d));
        assert!(!should_coalesce_watch(true, true, d));
        assert!(!should_coalesce_watch(true, false, Duration::ZERO));
    }

    #[test]
    fn cross_list_rt_state_overlaps_non_rt_and_joins_consumer() {
        let mut st = super::CrossListRtState::default();
        assert_eq!(st.take_join_if_needed(true), None);
        st.note_overlapped_list();
        assert_eq!(st.overlapped_lists, 0);

        // RT build list launches v_done = 2.
        st.on_offload(2);
        assert_eq!(st.pending, Some(2));
        assert_eq!(st.offloaded, 1);

        // Three non-RT lists overlap with zero wait.
        for _ in 0..3 {
            assert_eq!(st.take_join_if_needed(false), None);
            st.note_overlapped_list();
        }
        assert_eq!(st.overlapped_lists, 3);
        assert_eq!(st.pending, Some(2));

        // First ray-query consumer joins on v_done = 2 and clears pending.
        assert_eq!(st.take_join_if_needed(true), Some(2));
        assert_eq!(st.pending, None);
        assert_eq!(st.joins, 1);

        // Subsequent consumer sees no pending join.
        assert_eq!(st.take_join_if_needed(true), None);
        assert_eq!(st.joins, 1);

        // Back-to-back RT lists (BLAS -> TLAS) keep only the latest monotonic v_done.
        st.on_offload(4);
        st.on_offload(6);
        st.note_overlapped_list();
        assert_eq!(st.take_join_if_needed(true), Some(6));
        assert_eq!(st.offloaded, 3);
        assert_eq!(st.overlapped_lists, 4);
        assert_eq!(st.joins, 2);
    }
}
