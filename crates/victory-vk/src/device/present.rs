//! vk_device::present: the swapchain on the title's window (Win32 surface
//! from [`crate::platform`]; Linux has none, so presenting is
//! Windows-only and its tests are Windows-only).
//!
//! The title's flip (victory-gpu's `queue::present`) becomes: acquire,
//! copy/blit the title's back buffer into the swapchain image (format and
//! scale as the D3D12 path does), present. Frame pacing stays the title's
//! (2 frames in flight).
//!
//! **Pacing is not here** (re-review 2 E2f): the two frames in flight (R13,
//! L24: wait for frame N−2's epoch before returning) and the bench's
//! `presented()` hook live in `Backend::present` (vk-lead), which knows the
//! timelines and calls into victory-gpu. This module is the swapchain only:
//! acquire, present, resize.
//!
//! Package: WP-17 (vk-lead's `device.rs` has `VK_KHR_swapchain` and the
//! surface extensions since 12-02; Windows-only tests; flip_tests on Vulkan
//! come with integration).

use ash::vk;

use crate::device::Device;
use crate::error::Result;
use crate::platform::Window;

pub struct Swapchain {
    /// One per swapchain image: signalled when rendering into it is done.
    pub render_done: Vec<vk::Semaphore>,
    /// One per frame in flight: signalled when the image is acquired.
    pub acquired: Vec<vk::Semaphore>,
    pub surface: vk::SurfaceKHR,
    pub swapchain: vk::SwapchainKHR,
    pub images: Vec<vk::Image>,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
}

impl Swapchain {
    pub fn new(
        dev: &Device,
        window: Window,
        extent: vk::Extent2D,
        vsync: bool,
    ) -> Result<Swapchain> {
        todo!("WP-17")
    }

    /// The next image (index) and the semaphore that signals when it's ready.
    pub fn acquire(&mut self, dev: &Device) -> Result<(u32, vk::Semaphore)> {
        todo!("WP-17")
    }

    /// Presents image `index` once `ready` signals.
    pub fn present(
        &mut self,
        dev: &Device,
        queue: vk::Queue,
        index: u32,
        ready: vk::Semaphore,
    ) -> Result<()> {
        todo!("WP-17")
    }

    /// Re-makes the swapchain at a new size.
    pub fn resize(&mut self, dev: &Device, extent: vk::Extent2D) -> Result<()> {
        todo!("WP-17")
    }

    pub fn destroy(self, dev: &Device) {
        todo!("WP-17")
    }
}
