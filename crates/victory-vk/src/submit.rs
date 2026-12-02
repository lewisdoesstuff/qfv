//! vk_submit: queues, timelines, submission. **Hard seam: vk-lead**
//! (ordering against sparse binds, memory-value waits, title fences,
//! device loss). The swarm may build [`Queues::find`] (WP-04) only.
//!
//! - Queues: graphics (the title's direct and its compute lists, in title
//!   order), an async compute queue if the title uses one, and a transfer
//!   queue that also takes sparse binds.
//! - One timeline semaphore per queue; title fences and `SIGNAL_TIMES`
//!   are values on it.
//! - A console memory-value wait between segments ([`crate::list::ValueWait`])
//!   waits on a host watcher's timeline value (the watcher evaluates the
//!   title address), never on a CPU spin in the submitting thread.
//! - Once per submission: the write log drain + sparse flush are waited
//!   on, and one batched compute clamp runs over the submission's
//!   indirect arguments.

use ash::vk;

use crate::device::Device;
use crate::error::Result;
use crate::list::Recorded;

/// Which queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QueueKind {
    Graphics,
    Compute,
    Transfer,
}

/// The device's queues (families and handles).
#[derive(Clone, Copy, Debug)]
pub struct Queues {
    pub graphics: (u32, vk::Queue),
    pub compute: Option<(u32, vk::Queue)>,
    /// Transfer + sparse binding.
    pub transfer: Option<(u32, vk::Queue)>,
}

impl Queues {
    /// The queue families to ask for at device creation (graphics+compute
    /// first; a compute-only family; a transfer family with sparse
    /// binding), as `(family, count)`.
    pub fn find(instance: &ash::Instance, pdev: vk::PhysicalDevice) -> Result<Vec<(u32, u32)>> {
        todo!("WP-04")
    }
}

/// A timeline semaphore and its last signalled value.
pub struct Timeline {
    pub semaphore: vk::Semaphore,
    // (vk-lead)
}

impl Timeline {
    pub fn new(dev: &Device) -> Result<Timeline> {
        todo!("vk-lead (hard seam)")
    }

    /// The next value to signal.
    pub fn next(&self) -> u64 {
        todo!("vk-lead (hard seam)")
    }

    /// The card's current value.
    pub fn completed(&self, dev: &Device) -> Result<u64> {
        todo!("vk-lead (hard seam)")
    }

    /// Blocks until `value` (with a timeout; device loss is noticed here).
    pub fn wait(&self, dev: &Device, value: u64, timeout_ns: u64) -> Result<bool> {
        todo!("vk-lead (hard seam)")
    }
}

/// What a submission waits for besides queue order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wait {
    /// Another queue's timeline value (a title fence wait across queues).
    Queue(QueueKind, u64),
    /// The sparse binds up to this value.
    Sparse(u64),
}

pub struct Submitter {
    // (vk-lead)
}

impl Submitter {
    pub fn new(dev: &Device, queues: Queues) -> Result<Submitter> {
        todo!("vk-lead (hard seam)")
    }

    /// Submits title lists on `queue` in order. Returns the timeline value
    /// signalled when the last segment is done.
    pub fn submit(
        &self,
        dev: &Device,
        queue: QueueKind,
        lists: Vec<Recorded>,
        waits: &[Wait],
    ) -> Result<u64> {
        todo!("vk-lead (hard seam)")
    }

    /// The title's fence signal on `queue`: the card itself writes `value`
    /// to the title address `fence_at` (the console's fence memory, a class
    /// A or C home) as the queue's last command before this point, as the
    /// console does; no host thread sits on the title's wait chain. Our own
    /// bookkeeping (retirement, [`Submitter::retire_after`]) uses the
    /// timeline value signalled at the same point.
    pub fn signal_title_fence(&self, queue: QueueKind, fence_at: u64, value: u64) -> Result<()> {
        todo!("vk-lead (hard seam)")
    }

    /// Runs `f` once `queue`'s timeline reaches `value`: the only way a
    /// Vulkan object (buffer, image, view, pipeline, command buffer, sparse
    /// backing) is destroyed while the card may still use it. No refcount
    /// or "nobody else holds it" heuristics.
    pub fn retire_after(&self, queue: QueueKind, value: u64, f: Box<dyn FnOnce() + Send>) {
        todo!("vk-lead (hard seam)")
    }

    pub fn timeline(&self, queue: QueueKind) -> &Timeline {
        todo!("vk-lead (hard seam)")
    }
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "WP-04: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_queue_families_found() {
        // WP-04: Queues::find on the card gives a graphics family first, and a
        // transfer family with SPARSE_BINDING (5070 Ti and 3070 Ti both have one).
        todo!("WP-04")
    }
}
