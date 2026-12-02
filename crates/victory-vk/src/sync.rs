//! Synchronisation, memory ordering and device loss. **Hard seam: vk-lead
//! only; no swarm package touches this file.**
//!
//! - **Barriers.** The title's D3D12.X barriers (states, UAV, aliasing)
//!   become `vkCmdPipelineBarrier2` memory/execution dependencies. Buffers
//!   are stateless (BDA). **Images rest in `GENERAL`** (a sampled image, a
//!   storage image and an attachment all use it; the swapchain image is
//!   the one exception), so there is no layout to track or restore and a
//!   barrier the title left out cannot leave an image in a wrong layout.
//!   (Open: the card cost of `GENERAL` attachments on the 5070 Ti; see
//!   vk/DESIGN.md.) [`Tracker`] keeps only what a dependency needs: which
//!   stages last wrote, per list.
//! - **Memory ordering.** CPU writes to class A (host import) and class C
//!   (BAR) homes become visible to the card at submission (host-write →
//!   all-commands memory dependency once per submission); the write log
//!   drain ([`victory_mem::WriteLog::drain`]) and the sparse binds
//!   ([`crate::mem::SparsePool::flush`]) are ordered before the first
//!   segment that reads them.
//! - **Device loss.** [`lost`] records the first lost call and what was in
//!   flight, and every later call returns [`crate::error::Error::DeviceLost`].

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use ash::vk;

/// One title barrier, decoded by the frontend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConsoleBarrier {
    /// A state change of a whole resource or one subresource.
    Transition {
        image: Option<vk::Image>,
        buffer: Option<vk::Buffer>,
        subresource: u32,
        before: u32,
        after: u32,
    },
    /// UAV: writes before are seen by reads and writes after.
    Uav {
        image: Option<vk::Image>,
        buffer: Option<vk::Buffer>,
    },
    /// Aliasing: `after` takes over memory `before` had.
    Aliasing {
        before: Option<vk::Image>,
        after: Option<vk::Image>,
    },
}

/// Per-list barrier and layout tracking.
#[derive(Debug, Default)]
pub struct Tracker {
    // (vk-lead)
}

impl Tracker {
    pub fn new() -> Tracker {
        Tracker::default()
    }

    /// Records the title's barriers on `cb`.
    pub fn barrier(&mut self, dev: &ash::Device, cb: vk::CommandBuffer, b: &[ConsoleBarrier]) {
        todo!("vk-lead (hard seam)")
    }

    /// Makes `image` usable as `layout` for the next command (implicit
    /// transitions the title did not write: first use, targets).
    pub fn use_image(
        &mut self,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        image: vk::Image,
        layout: vk::ImageLayout,
    ) {
        todo!("vk-lead (hard seam)")
    }
}

static LOST: AtomicBool = AtomicBool::new(false);
static FIRST_LOST: OnceLock<&'static str> = OnceLock::new();

/// The device is lost (first call wins; see the module notes).
pub fn lost(call: &'static str) {
    if FIRST_LOST.set(call).is_ok() {
        eprintln!("victory-vk: device lost at {call}");
    }
    LOST.store(true, Ordering::Release);
}

/// Whether the device was lost.
pub fn is_lost() -> bool {
    LOST.load(Ordering::Acquire)
}

/// The call that first saw the loss.
pub fn lost_at() -> Option<&'static str> {
    FIRST_LOST.get().copied()
}
