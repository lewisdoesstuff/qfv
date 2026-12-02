//! vk_submit: timelines, submission order, title fences, value waits, the
//! clamp prelude, retirement. **Hard seam: vk-lead.** (Queue families:
//! [`crate::device::queues`], WP-04.)
//!
//! - **Queues** are graphics (the title's direct lists), compute (its compute
//!   queue) and transfer (sparse binds), all from **one family**, so no
//!   ownership transfers or concurrent sharing (review C5b). One timeline each;
//!   a [`GpuEpoch`] is the three values.
//! - **Holdback** (review C1a). A segment whose [`ValueWait`] is not yet met
//!   goes to a Vulkan queue only when the write it waits for is already
//!   submitted with a known timeline value (then it becomes a timeline wait
//!   on that queue: no host round trip, Q7), or when the watcher sees the
//!   value in memory. A waiting segment never sits in a Vulkan queue in front
//!   of the work that would satisfy it.
//! - **Per submission:** the write-log drain, newly named pages (backing +
//!   fill) and sparse binds are ordered before the first segment; one
//!   batched clamp pass runs the hoisted clamps; CPU pushes go before the
//!   card's claims on mixed pages (run 942).
//! - **Title fences** (review C2): values live in a GPU-visible slab
//!   ([`FenceSlab`]), written by the card with one aligned 64-bit store, made
//!   visible to the host, and signalled on the timeline in the same submit.
//!   The watcher wakes `SetEventOnCompletion` events from the timeline.
//! - **Retirement** (R8): every Vulkan object dies through [`Retire`] after
//!   the epoch of its last use.

use ash::vk;
pub use victory_mem::GpuEpoch;

use crate::device::Device;
use crate::error::Result;
use crate::list::{Recorded, ValueWait};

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

    /// A slot: its CPU address (the frontend's fence reads and `GetCompletedValue`
    /// read here) and its device address (the card writes here).
    pub fn take(&self) -> Result<(*const std::sync::atomic::AtomicU64, vk::DeviceAddress)> {
        todo!("vk-lead (hard seam)")
    }

    pub fn give_back(&self, cpu: *const std::sync::atomic::AtomicU64, after: GpuEpoch) {
        todo!("vk-lead (hard seam)")
    }
}

pub struct Submitter {
    // (vk-lead)
}

impl Submitter {
    pub fn new(dev: &Device, queues: crate::device::queues::Queues) -> Result<Submitter> {
        todo!("vk-lead (hard seam)")
    }

    /// Submits title lists on `queue` in title order (with holdback for
    /// unmet waits). Returns the epoch after the last segment.
    pub fn submit(&self, dev: &Device, queue: QueueKind, lists: Vec<Recorded>) -> Result<GpuEpoch> {
        todo!("vk-lead (hard seam)")
    }

    /// The title's `Signal(fence, value)` on `queue`: the card stores `value`
    /// (64-bit, atomic) at the fence's slot `slot_gpu`, then the timeline
    /// signals. Returns the epoch of that point (for `SetEventOnCompletion`
    /// and `SIGNAL_TIMES`).
    pub fn signal_title_fence(
        &self,
        dev: &Device,
        queue: QueueKind,
        slot_gpu: vk::DeviceAddress,
        value: u64,
    ) -> Result<GpuEpoch> {
        todo!("vk-lead (hard seam)")
    }

    /// The title's queue-level `Wait(fence, value)`: held back like a value wait.
    pub fn wait_title_fence(&self, queue: QueueKind, w: ValueWait) -> Result<()> {
        todo!("vk-lead (hard seam)")
    }

    /// Wakes `event` (a Win32 handle as an integer) once the fence slot holds
    /// `value` (the watcher thread).
    pub fn on_completion(
        &self,
        fence_cpu: *const std::sync::atomic::AtomicU64,
        value: u64,
        event: usize,
    ) {
        todo!("vk-lead (hard seam)")
    }

    pub fn retire(&self) -> &Retire {
        todo!("vk-lead (hard seam)")
    }

    pub fn timeline(&self, queue: QueueKind) -> &Timeline {
        todo!("vk-lead (hard seam)")
    }
}
