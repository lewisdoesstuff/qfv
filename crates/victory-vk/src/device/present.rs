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

use ash::khr::{surface, swapchain};
use ash::vk;

use crate::device::Device;
use crate::error::{Error, Result};
use crate::platform::{self, Window};

/// Frames in flight (R13): one `acquired` semaphore each.
const FRAMES: usize = 2;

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
    /// Frame counter: which `acquired` semaphore the next acquire takes.
    next: usize,
    /// Whether vsync was asked for (kept so a re-made swapchain matches).
    vsync: bool,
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
        // The surface is made first; on any later failure it goes again.
        let surface = platform::create_surface(&dev.entry, &dev.instance, window)?;
        match Swapchain::setup(dev, surface, extent, vsync) {
            Ok(sc) => Ok(sc),
            Err(e) => {
                // SAFETY: the surface was made above, and nothing else holds it.
                unsafe {
                    surface::Instance::new(&dev.entry, &dev.instance).destroy_surface(surface, None)
                };
                Err(e)
            }
        }
    }

    /// The next image (index) and the semaphore that signals when it's ready.
    pub fn acquire(&mut self, dev: &Device) -> Result<(u32, vk::Semaphore)> {
        let sem = self.acquired[self.next % self.acquired.len()];
        self.next = self.next.wrapping_add(1);
        let loader = swapchain::Device::new(&dev.instance, &dev.device);
        // SAFETY: the swapchain and the semaphore are ours and live; the
        // timeout is infinite, so the index returned is ready to draw into.
        let got =
            unsafe { loader.acquire_next_image(self.swapchain, u64::MAX, sem, vk::Fence::null()) };
        match got {
            Ok((index, _suboptimal)) => Ok((index, sem)),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.recover(dev)?;
                // SAFETY: as above, on the re-made swapchain. The failed call
                // did not signal `sem`, so it is free to use again.
                let (index, _) = unsafe {
                    loader.acquire_next_image(self.swapchain, u64::MAX, sem, vk::Fence::null())
                }
                .map_err(|r| Error::vk("vkAcquireNextImageKHR", r))?;
                Ok((index, sem))
            }
            Err(r) => Err(Error::vk("vkAcquireNextImageKHR", r)),
        }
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
        let loader = swapchain::Device::new(&dev.instance, &dev.device);
        let waits = [ready];
        let swaps = [self.swapchain];
        let indices = [index];
        let info = vk::PresentInfoKHR::default()
            .wait_semaphores(&waits)
            .swapchains(&swaps)
            .image_indices(&indices);
        // SAFETY: the queue, swapchain, semaphore and index are live, and
        // `info` and its arrays outlive the call.
        match unsafe { loader.queue_present(queue, &info) } {
            Ok(_suboptimal) => Ok(()),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => self.recover(dev),
            Err(r) => Err(Error::vk("vkQueuePresentKHR", r)),
        }
    }

    /// Re-makes the swapchain at a new size.
    pub fn resize(&mut self, dev: &Device, extent: vk::Extent2D) -> Result<()> {
        // SAFETY: a plain wait on our queue; afterwards nothing of ours is in
        // flight on it, so the old images and semaphores can be replaced.
        unsafe { dev.device.queue_wait_idle(dev.queue) }
            .map_err(|r| Error::vk("vkQueueWaitIdle", r))?;
        self.remake(dev, extent, false)
    }

    pub fn destroy(self, dev: &Device) {
        // SAFETY: a plain wait; afterwards nothing of ours is in flight, so
        // each object below is freed once, the swapchain before its surface.
        let _ = unsafe { dev.device.queue_wait_idle(dev.queue) };
        free_sems(dev, &self.render_done);
        free_sems(dev, &self.acquired);
        // SAFETY: as above; these handles are ours and freed only here.
        unsafe {
            swapchain::Device::new(&dev.instance, &dev.device)
                .destroy_swapchain(self.swapchain, None);
            surface::Instance::new(&dev.entry, &dev.instance).destroy_surface(self.surface, None);
        }
    }
}

impl Swapchain {
    /// The first swapchain on a surface just made: checks the family can
    /// present to it, then makes the swapchain and its semaphores.
    fn setup(
        dev: &Device,
        surface: vk::SurfaceKHR,
        extent: vk::Extent2D,
        vsync: bool,
    ) -> Result<Swapchain> {
        let loader = surface::Instance::new(&dev.entry, &dev.instance);
        // SAFETY: the physical device and the surface are live; a plain query.
        let can =
            unsafe { loader.get_physical_device_surface_support(dev.pdev, dev.family, surface) }
                .map_err(|r| Error::vk("vkGetPhysicalDeviceSurfaceSupportKHR", r))?;
        if !can {
            return Err(Error::Unsupported(
                "the queue family can't present to the window",
            ));
        }
        let made = make(dev, surface, extent, vsync, vk::SwapchainKHR::null())?;
        let render_done = sems(dev, made.images.len())?;
        let acquired = sems(dev, FRAMES)?;
        Ok(Swapchain {
            render_done,
            acquired,
            surface,
            swapchain: made.swapchain,
            images: made.images,
            format: made.format,
            extent: made.extent,
            next: 0,
            vsync,
        })
    }

    /// Re-makes the swapchain at `want` (clamped to the surface's limits),
    /// passing the old one in and freeing it after. The semaphores are re-made
    /// when `force_sems` is set or the image count changed. The caller must
    /// have idled the queue (or the device) first.
    fn remake(&mut self, dev: &Device, want: vk::Extent2D, force_sems: bool) -> Result<()> {
        let old = self.swapchain;
        let made = make(dev, self.surface, want, self.vsync, old)?;
        // SAFETY: the new swapchain replaces `old`, and the caller idled
        // everything that could use it, so `old` is freed once, here.
        unsafe { swapchain::Device::new(&dev.instance, &dev.device).destroy_swapchain(old, None) };
        if force_sems || made.images.len() != self.render_done.len() {
            let new = sems(dev, made.images.len())?;
            free_sems(dev, &self.render_done);
            self.render_done = new;
        }
        self.swapchain = made.swapchain;
        self.images = made.images;
        self.format = made.format;
        self.extent = made.extent;
        Ok(())
    }

    /// After out-of-date: idles the device, then re-makes the swapchain at
    /// the surface's current size (or the last size, if it has none).
    fn recover(&mut self, dev: &Device) -> Result<()> {
        // SAFETY: a plain wait; afterwards no submission is pending on the card.
        unsafe { dev.device.device_wait_idle() }.map_err(|r| Error::vk("vkDeviceWaitIdle", r))?;
        let loader = surface::Instance::new(&dev.entry, &dev.instance);
        // SAFETY: the physical device and the surface are live; a plain query.
        let caps =
            unsafe { loader.get_physical_device_surface_capabilities(dev.pdev, self.surface) }
                .map_err(|r| Error::vk("vkGetPhysicalDeviceSurfaceCapabilitiesKHR", r))?;
        let want = if caps.current_extent.width != u32::MAX {
            caps.current_extent
        } else {
            self.extent
        };
        self.remake(dev, want, true)
    }
}

/// One swapchain and what it was made with.
struct Made {
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    format: vk::Format,
    extent: vk::Extent2D,
}

/// Makes a swapchain on `surface` at `want` (clamped to the surface's
/// limits), replacing `old` (null for none).
fn make(
    dev: &Device,
    surface: vk::SurfaceKHR,
    want: vk::Extent2D,
    vsync: bool,
    old: vk::SwapchainKHR,
) -> Result<Made> {
    let surfaces = surface::Instance::new(&dev.entry, &dev.instance);
    let loader = swapchain::Device::new(&dev.instance, &dev.device);
    // SAFETY (all three queries): the physical device and the surface are
    // live; plain queries that write only their return values.
    let caps = unsafe { surfaces.get_physical_device_surface_capabilities(dev.pdev, surface) }
        .map_err(|r| Error::vk("vkGetPhysicalDeviceSurfaceCapabilitiesKHR", r))?;
    let formats = unsafe { surfaces.get_physical_device_surface_formats(dev.pdev, surface) }
        .map_err(|r| Error::vk("vkGetPhysicalDeviceSurfaceFormatsKHR", r))?;
    let modes = unsafe { surfaces.get_physical_device_surface_present_modes(dev.pdev, surface) }
        .map_err(|r| Error::vk("vkGetPhysicalDeviceSurfacePresentModesKHR", r))?;
    let format = pick_format(&formats)?;
    let mode = pick_mode(&modes, vsync);
    let usage = vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::COLOR_ATTACHMENT;
    if !caps.supported_usage_flags.contains(usage) {
        return Err(Error::Unsupported(
            "swapchain image usage (copy and colour)",
        ));
    }
    let alpha = [
        vk::CompositeAlphaFlagsKHR::OPAQUE,
        vk::CompositeAlphaFlagsKHR::INHERIT,
        vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
        vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
    ]
    .into_iter()
    .find(|a| caps.supported_composite_alpha.contains(*a))
    .ok_or(Error::Unsupported("swapchain composite alpha"))?;
    let mut count = caps.min_image_count.max(2);
    if caps.max_image_count != 0 {
        count = count.min(caps.max_image_count);
    }
    let extent = vk::Extent2D {
        width: want
            .width
            .clamp(caps.min_image_extent.width, caps.max_image_extent.width),
        height: want
            .height
            .clamp(caps.min_image_extent.height, caps.max_image_extent.height),
    };
    let info = vk::SwapchainCreateInfoKHR::default()
        .surface(surface)
        .min_image_count(count)
        .image_format(format.format)
        .image_color_space(format.color_space)
        .image_extent(extent)
        .image_array_layers(1)
        .image_usage(usage)
        .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
        .pre_transform(caps.current_transform)
        .composite_alpha(alpha)
        .present_mode(mode)
        .clipped(true)
        .old_swapchain(old);
    // SAFETY: the surface and `old` are ours (or null); `info` lives across
    // the call.
    let swapchain = unsafe { loader.create_swapchain(&info, None) }
        .map_err(|r| Error::vk("vkCreateSwapchainKHR", r))?;
    // SAFETY: `swapchain` was just made and is live.
    let images = unsafe { loader.get_swapchain_images(swapchain) }
        .map_err(|r| Error::vk("vkGetSwapchainImagesKHR", r))?;
    Ok(Made {
        swapchain,
        images,
        format: format.format,
        extent,
    })
}

/// B8G8R8A8 UNORM first, then SRGB, both in the sRGB colour space.
fn pick_format(formats: &[vk::SurfaceFormatKHR]) -> Result<vk::SurfaceFormatKHR> {
    [vk::Format::B8G8R8A8_UNORM, vk::Format::B8G8R8A8_SRGB]
        .into_iter()
        .find_map(|want| {
            formats
                .iter()
                .find(|f| f.format == want && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR)
                .copied()
        })
        .ok_or(Error::Unsupported("no B8G8R8A8 swapchain format"))
}

/// FIFO with vsync; else MAILBOX or IMMEDIATE when the surface has them.
fn pick_mode(modes: &[vk::PresentModeKHR], vsync: bool) -> vk::PresentModeKHR {
    if vsync {
        return vk::PresentModeKHR::FIFO;
    }
    [vk::PresentModeKHR::MAILBOX, vk::PresentModeKHR::IMMEDIATE]
        .into_iter()
        .find(|m| modes.contains(m))
        .unwrap_or(vk::PresentModeKHR::FIFO)
}

fn sems(dev: &Device, n: usize) -> Result<Vec<vk::Semaphore>> {
    let info = vk::SemaphoreCreateInfo::default();
    (0..n)
        .map(|_| {
            // SAFETY: a new semaphore, owned by the caller.
            unsafe { dev.device.create_semaphore(&info, None) }
                .map_err(|r| Error::vk("vkCreateSemaphore", r))
        })
        .collect()
}

fn free_sems(dev: &Device, sems: &[vk::Semaphore]) {
    for &s in sems {
        // SAFETY: the caller idled the queue, so no submission still waits on
        // or signals `s`; each semaphore is freed once.
        unsafe { dev.device.destroy_semaphore(s, None) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::Kit;

    #[test]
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
