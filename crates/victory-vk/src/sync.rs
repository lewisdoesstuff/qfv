//! Synchronisation, memory ordering and device loss. **Hard seam: vk-lead
//! only; no swarm package touches this file.**
//!
//! - **Barriers.** The title's D3D12.X barriers (states, UAV, aliasing, and
//!   enhanced barrier groups) become `vkCmdPipelineBarrier2` dependencies
//!   with stage and access masks narrowed from the D3D12 states, never a
//!   blanket `ALL_COMMANDS` (review C5d; host barriers were ~3 ms of card
//!   time on D3D12, L27). Buffers are stateless (BDA). A barrier on a home
//!   buffer is a global memory dependency (homes share arenas, L26).
//! - **Images rest in `GENERAL`** (probe Q3: no cost against the optimal
//!   layouts at 4K, compression intact), the swapchain image excepted. An
//!   image goes `UNDEFINED → GENERAL` once, in [`Prelude`], submitted before
//!   any list can name it (review C5c); lists never see `UNDEFINED`.
//! - **Memory ordering.** Class A and C writes become visible with one
//!   host-write → all-commands dependency per submission. The drain, the
//!   fills of newly named pages and the sparse binds come before the first
//!   segment. CPU pushes on mixed pages come before the card's writes.
//! - **Device loss.** [`lost`] collects what the driver can say once
//!   (`VK_EXT_device_fault`, NV checkpoints, our in-flight summary) before
//!   any thread returns `DeviceLost` (run 377 lost its report to a race).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use ash::vk;

/// One title barrier, decoded by the frontend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConsoleBarrier {
    /// A state change of a whole resource or one subresource (D3D12 states).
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
    /// An enhanced-barrier group or a global barrier: sync and access
    /// before/after as D3D12 flags.
    Global {
        sync_before: u32,
        sync_after: u32,
        access_before: u32,
        access_after: u32,
    },
}

/// Per-list dependency tracking (which stages last wrote, for narrow masks).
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
}

/// Images made since the last submission: their one `UNDEFINED → GENERAL`
/// transition and zero fill, recorded before the submission's lists.
#[derive(Debug, Default)]
pub struct Prelude {
    // (vk-lead)
}

impl Prelude {
    pub fn add_image(&self, image: vk::Image, aspect: vk::ImageAspectFlags, zero: bool) {
        todo!("vk-lead (hard seam)")
    }

    pub fn add_buffer_zero(&self, buffer: vk::Buffer, offset: u64, len: u64) {
        todo!("vk-lead (hard seam)")
    }

    /// Records everything added so far into `cb`.
    pub fn record(&self, dev: &ash::Device, cb: vk::CommandBuffer) {
        todo!("vk-lead (hard seam)")
    }
}

static LOST: AtomicBool = AtomicBool::new(false);
static FIRST_LOST: OnceLock<&'static str> = OnceLock::new();
static REPORT: std::sync::Once = std::sync::Once::new();

/// What [`lost`] can ask the driver (set by `Device::new`).
pub struct FaultSource {
    pub device: ash::Device,
    pub fault: Option<ash::ext::device_fault::Device>,
}

static FAULT_SOURCE: OnceLock<FaultSource> = OnceLock::new();

/// Registers the device for fault reports.
pub fn set_fault_source(s: FaultSource) {
    let _ = FAULT_SOURCE.set(s);
}

/// The device is lost: the first caller writes the fault report (other
/// callers wait for it), then every call returns `DeviceLost`.
pub fn lost(call: &'static str) {
    let _ = FIRST_LOST.set(call);
    REPORT.call_once(|| {
        eprintln!("victory-vk: device lost at {call}");
        if FAULT_SOURCE.get().is_some() {
            report_fault();
        }
    });
    LOST.store(true, Ordering::Release);
}

fn report_fault() {
    todo!("vk-lead: vkGetDeviceFaultInfoEXT, NV checkpoints, in-flight submissions")
}

pub fn is_lost() -> bool {
    LOST.load(Ordering::Acquire)
}

pub fn lost_at() -> Option<&'static str> {
    FIRST_LOST.get().copied()
}
