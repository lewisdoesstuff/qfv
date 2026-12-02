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

/// What the submitter works with (the backend's shared pieces). The memory
/// half of a release (engine, staging, sparse) is vk-mem's
/// [`crate::mem::release::MemRelease`].
pub struct SubmitDeps {
    pub mem: crate::mem::release::MemRelease,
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

    /// A handle on the submitter's queues for work outside the title's
    /// order (copy-back, S9: `mem::copyback::CopyBack::new`).
    pub fn handle(&self) -> SubmitHandle {
        todo!("vk-lead (hard seam)")
    }

    /// Stops the watcher and waits for every queue (device teardown).
    pub fn destroy(self, dev: &Device) {
        todo!("vk-lead (hard seam)")
    }
}

/// The submitter's queues, shared (cheap to clone): what copy-back needs.
#[derive(Clone)]
pub struct SubmitHandle {
    // (vk-lead: an Arc of the submitter's queue state)
}

impl SubmitHandle {
    /// One card item outside the title's order: `record` fills a command
    /// buffer, submitted on `queue` once every queue has reached `after`
    /// (a timeline wait, no host wait). Returns the epoch it signals. Safe
    /// from a title thread; it never waits for held title work.
    pub fn run_item(
        &self,
        dev: &Device,
        queue: QueueKind,
        after: GpuEpoch,
        record: &mut dyn FnMut(vk::CommandBuffer),
    ) -> Result<GpuEpoch> {
        todo!("vk-lead (hard seam)")
    }

    /// Blocks until every queue reaches `e` (`Ok(false)` on timeout).
    pub fn wait_epoch(&self, dev: &Device, e: GpuEpoch, timeout_ns: u64) -> Result<bool> {
        todo!("vk-lead (hard seam)")
    }

    /// The epoch every queue has submitted up to (reserved values included):
    /// what copy-back orders after when the engine names no epoch.
    pub fn submitted(&self) -> GpuEpoch {
        todo!("vk-lead (hard seam)")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
}
