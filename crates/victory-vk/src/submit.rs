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
//! - **Copy-backs** (S9): [`CopyBack`] is the engine's `CopyBackExec`: one
//!   card item on the graphics queue, ordered after every submission that
//!   holds pushes for those pages: `push_first` runs, then the fetch pages
//!   into the down ring; wait for `after` and the copy; write the bytes into
//!   title memory (one alias); `finish_cpu_acquire`. Called on the faulting
//!   title thread, which blocks until it lands.
//! - **Retirement** (R8): every Vulkan object dies through [`Retire`] after
//!   the epoch of its last use.

use std::sync::Arc;

use ash::vk;
pub use victory_mem::GpuEpoch;

use crate::device::Device;
use crate::error::Result;
use crate::list::{CmdArenaPool, Recorded, ValueWait, ValueWriter};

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
    // (vk-lead)
}

impl Timeline {
    pub fn new(dev: &Device) -> Result<Timeline> {
        todo!("vk-lead (hard seam)")
    }

    pub fn completed(&self, dev: &Device) -> Result<u64> {
        todo!("vk-lead (hard seam)")
    }

    /// Blocks until `value` (with a timeout; device loss is noticed here).
    pub fn wait(&self, dev: &Device, value: u64, timeout_ns: u64) -> Result<bool> {
        todo!("vk-lead (hard seam)")
    }
}

/// Deferred destruction, run once every queue passes an epoch.
pub struct Retire {
    // (vk-lead: per-epoch lists, run by the watcher thread)
}

impl Retire {
    /// Runs `f` (on the watcher thread) once `after` has passed on every queue.
    pub fn after(&self, after: GpuEpoch, f: Box<dyn FnOnce() + Send>) {
        todo!("vk-lead (hard seam)")
    }

    /// The epoch every queue has reached.
    pub fn done(&self) -> GpuEpoch {
        todo!("vk-lead (hard seam)")
    }
}

/// One title fence's value: where the CPU reads it and where the card
/// writes it (re-review 2 C-new-3.1: one handle ties them).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FenceSlot {
    pub id: u32,
    pub cpu: *const std::sync::atomic::AtomicU64,
    pub gpu: vk::DeviceAddress,
}

// SAFETY: `cpu` points into the slab, which lives as long as the backend;
// the value is only touched atomically.
unsafe impl Send for FenceSlot {}
// SAFETY: as above.
unsafe impl Sync for FenceSlot {}

/// GPU-visible title-fence values: 8-byte slots in host memory the card can
/// write (a host import of our own pages), handed out by the frontend's
/// fence create and returned after the fence's last signal has passed.
pub struct FenceSlab {
    // (vk-lead)
}

impl FenceSlab {
    pub fn new(dev: &Device, slots: u32) -> Result<FenceSlab> {
        todo!("vk-lead (hard seam)")
    }

    /// A slot holding `initial` (`CreateFence(initial_value)`).
    pub fn take(&self, initial: u64) -> Result<FenceSlot> {
        todo!("vk-lead (hard seam)")
    }

    /// The fence is released; the slot is reused once `after` has passed.
    pub fn give_back(&self, slot: FenceSlot, after: GpuEpoch, retire: &Retire) {
        todo!("vk-lead (hard seam)")
    }
}

/// What the submitter works with (the backend's shared pieces).
pub struct SubmitDeps {
    pub engine: Arc<victory_mem::Engine>,
    pub staging: Arc<crate::mem::staging::StagingRing>,
    pub sparse: Arc<std::sync::Mutex<crate::mem::sparse::SparsePool>>,
    pub prelude: Arc<crate::sync::Prelude>,
    pub arenas: Arc<CmdArenaPool>,
    pub writer: Arc<ValueWriter>,
    pub slab: Arc<FenceSlab>,
}

pub struct Submitter {
    // (vk-lead)
}

impl Submitter {
    pub fn new(
        dev: &Device,
        queues: crate::device::queues::Queues,
        deps: SubmitDeps,
    ) -> Result<Submitter> {
        todo!("vk-lead (hard seam)")
    }

    /// Submits title lists on `queue` in title order (with holdback for
    /// unmet waits; FIFO behind anything already held on `queue`). Returns
    /// the epoch reserved for the last segment (see the module notes).
    pub fn submit(
        &self,
        dev: &Device,
        queue: QueueKind,
        lists: Vec<Recorded>,
        frame: u32,
    ) -> Result<GpuEpoch> {
        todo!("vk-lead (hard seam)")
    }

    /// The title's `Signal(fence, value)` on `queue`: after the work before
    /// it on that queue (held work included), the card stores `value`
    /// (64-bit, atomic) at `slot.gpu`, then the timeline signals. Returns the
    /// reserved epoch of that point (for `SetEventOnCompletion` and
    /// `SIGNAL_TIMES`).
    pub fn signal_title_fence(
        &self,
        dev: &Device,
        queue: QueueKind,
        slot: &FenceSlot,
        value: u64,
    ) -> Result<GpuEpoch> {
        todo!("vk-lead (hard seam)")
    }

    /// The title's CPU-side `Signal`: stores `value` and wakes waiters.
    pub fn cpu_signal(&self, slot: &FenceSlot, value: u64) {
        todo!("vk-lead (hard seam)")
    }

    /// The title's queue-level `Wait(fence, value)`: held back like a value
    /// wait (`>=` on the slot's 64-bit value).
    pub fn wait_title_fence(&self, queue: QueueKind, slot: &FenceSlot, value: u64) -> Result<()> {
        todo!("vk-lead (hard seam)")
    }

    /// A memory-value wait the title put at queue level (not in a list).
    pub fn wait_value(&self, queue: QueueKind, w: ValueWait) -> Result<()> {
        todo!("vk-lead (hard seam)")
    }

    /// Wakes `event` (a Win32 handle as an integer) once `slot` holds
    /// `value` or more (the watcher thread). Works before or after the
    /// `Signal` that will reach it.
    pub fn on_completion(&self, slot: &FenceSlot, value: u64, event: usize) {
        todo!("vk-lead (hard seam)")
    }

    pub fn retire(&self) -> &Retire {
        todo!("vk-lead (hard seam)")
    }

    pub fn timeline(&self, queue: QueueKind) -> &Timeline {
        todo!("vk-lead (hard seam)")
    }

    /// The engine's copy-back executor (registered once with
    /// `engine.set_copy_back`).
    pub fn copy_back(&self) -> CopyBack {
        todo!("vk-lead (hard seam)")
    }

    /// Stops the watcher and waits for every queue (device teardown).
    pub fn destroy(self, dev: &Device) {
        todo!("vk-lead (hard seam)")
    }
}

/// S9: the engine's `CopyBackExec` (see the module notes).
pub struct CopyBack {
    // (vk-lead: a handle to the submitter's queue state)
}

impl victory_mem::guard::CopyBackExec for CopyBack {
    fn copy_back(&self, plan: &victory_mem::own::CopyBackPlan) -> bool {
        todo!("vk-lead (hard seam)")
    }
}
