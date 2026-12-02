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
    /// The surface (made here from `window`) and its swapchain. Images are
    /// usable as `TRANSFER_DST` (the flip blits into them) and
    /// `COLOR_ATTACHMENT`; `FIFO` with `vsync`, else `IMMEDIATE` or
    /// `MAILBOX` when the surface has them. `Unsupported` where presenting
    /// isn't (Linux, or a family that can't present to the surface).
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

    /// Presents image `index` once `ready` signals. `SUBOPTIMAL` is `Ok`;
    /// `OUT_OF_DATE` is `Ok` too, after re-making the swapchain at the
    /// surface's current size.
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::Kit;

    #[test]
    #[ignore = "WP-17: not built yet (vk_gpu; Windows presents, t3 checks the refusal)"]
    fn vk_gpu_ten_frames_to_a_hidden_window_with_a_resize() {
        // Acquire, clear, present 10 frames (a resize after the 5th) to a hidden
        // window; no VVL error. Linux: `Unsupported`.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let size = vk::Extent2D {
            width: 640,
            height: 480,
        };
        #[cfg(not(windows))]
        {
            let w = Window {
                hwnd: 1,
                hinstance: 1,
            };
            assert!(matches!(
                Swapchain::new(dev, w, size, false),
                Err(crate::error::Error::Unsupported(_))
            ));
        }
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
            use windows_sys::Win32::UI::WindowsAndMessaging::{
                CreateWindowExW, DestroyWindow, WS_OVERLAPPEDWINDOW,
            };
            let d = &dev.device;
            let class: Vec<u16> = "STATIC\0".encode_utf16().collect();
            // SAFETY: plain Win32 calls; the window is ours and destroyed below.
            let (hwnd, inst) = unsafe {
                let inst = GetModuleHandleW(std::ptr::null());
                let hwnd = CreateWindowExW(
                    0,
                    class.as_ptr(),
                    class.as_ptr(),
                    WS_OVERLAPPEDWINDOW,
                    0,
                    0,
                    800,
                    600,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    inst,
                    std::ptr::null(),
                );
                (hwnd, inst)
            };
            assert!(!hwnd.is_null());
            let w = Window {
                hwnd: hwnd as isize,
                hinstance: inst as isize,
            };
            let mut sc = Swapchain::new(dev, w, size, false).unwrap();
            assert!(sc.images.len() >= 2);
            assert_eq!(sc.render_done.len(), sc.images.len());
            assert!(!sc.acquired.is_empty());

            // SAFETY: a pool, a buffer and a fence of ours, destroyed below.
            let (pool, cb, fence) = unsafe {
                let pool = d
                    .create_command_pool(
                        &vk::CommandPoolCreateInfo::default()
                            .queue_family_index(dev.family)
                            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                        None,
                    )
                    .unwrap();
                let cb = d
                    .allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default()
                            .command_pool(pool)
                            .command_buffer_count(1),
                    )
                    .unwrap()[0];
                let fence = d
                    .create_fence(&vk::FenceCreateInfo::default(), None)
                    .unwrap();
                (pool, cb, fence)
            };
            let range = vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .level_count(1)
                .layer_count(1);
            for frame in 0..10u32 {
                if frame == 5 {
                    sc.resize(
                        dev,
                        vk::Extent2D {
                            width: 320,
                            height: 240,
                        },
                    )
                    .unwrap();
                    assert_eq!(sc.render_done.len(), sc.images.len());
                }
                let (index, acquired) = sc.acquire(dev).unwrap();
                let image = sc.images[index as usize];
                let barrier = |old, new, src_stage, src, dst_stage, dst| {
                    [vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(src_stage)
                        .src_access_mask(src)
                        .dst_stage_mask(dst_stage)
                        .dst_access_mask(dst)
                        .old_layout(old)
                        .new_layout(new)
                        .image(image)
                        .subresource_range(range)]
                };
                let to_clear = barrier(
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::GENERAL,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::CLEAR,
                    vk::AccessFlags2::TRANSFER_WRITE,
                );
                let to_present = barrier(
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::PRESENT_SRC_KHR,
                    vk::PipelineStageFlags2::CLEAR,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                    vk::AccessFlags2::NONE,
                );
                let colour = vk::ClearColorValue {
                    float32: [frame as f32 / 10.0, 0.25, 0.5, 1.0],
                };
                let render_done = sc.render_done[index as usize];
                // SAFETY: recording and submitting our buffer; the fence wait
                // below keeps every object alive until the card is done.
                unsafe {
                    d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default())
                        .unwrap();
                    d.cmd_pipeline_barrier2(
                        cb,
                        &vk::DependencyInfo::default().image_memory_barriers(&to_clear),
                    );
                    d.cmd_clear_color_image(cb, image, vk::ImageLayout::GENERAL, &colour, &[range]);
                    d.cmd_pipeline_barrier2(
                        cb,
                        &vk::DependencyInfo::default().image_memory_barriers(&to_present),
                    );
                    d.end_command_buffer(cb).unwrap();
                    let wait = [vk::SemaphoreSubmitInfo::default()
                        .semaphore(acquired)
                        .stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)];
                    let signal = [vk::SemaphoreSubmitInfo::default()
                        .semaphore(render_done)
                        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
                    let cbs = [vk::CommandBufferSubmitInfo::default().command_buffer(cb)];
                    let submit = [vk::SubmitInfo2::default()
                        .wait_semaphore_infos(&wait)
                        .command_buffer_infos(&cbs)
                        .signal_semaphore_infos(&signal)];
                    d.queue_submit2(dev.queue, &submit, fence).unwrap();
                }
                sc.present(dev, dev.queue, index, render_done).unwrap();
                // SAFETY: our fence.
                unsafe {
                    d.wait_for_fences(&[fence], true, u64::MAX).unwrap();
                    d.reset_fences(&[fence]).unwrap();
                }
            }
            // SAFETY: the queue is idle after this; then everything is ours to free.
            unsafe {
                d.queue_wait_idle(dev.queue).unwrap();
                d.destroy_fence(fence, None);
                d.destroy_command_pool(pool, None);
            }
            sc.destroy(dev);
            // SAFETY: our window, its surface gone.
            unsafe { DestroyWindow(hwnd) };
        }
        k.vvl_check().unwrap();
    }
}
