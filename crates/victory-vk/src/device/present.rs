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

/// One flip as the submitter runs it (`Submitter::present`): blit `src`
/// (the title's back buffer, `GENERAL`) into swapchain image `index`
/// (`dst`) once `acquired` signals, signal `done`, then present `index`
/// waiting on `done`.
#[derive(Clone, Copy, Debug)]
pub struct PresentOp {
    pub src: vk::Image,
    pub src_extent: vk::Extent2D,
    pub dst: vk::Image,
    pub dst_extent: vk::Extent2D,
    /// `LINEAR` when the sizes differ and the source format filters
    /// linearly; else `NEAREST`.
    pub filter: vk::Filter,
    pub swapchain: vk::SwapchainKHR,
    pub index: u32,
    pub acquired: vk::Semaphore,
    pub done: vk::Semaphore,
    /// A box copied onto the swapchain image after the blit (the stats
    /// overlay), if any.
    pub overlay: Option<OverlayCopy>,
    /// The magenta watch's dispatch over `src`, recorded before the blit
    /// (`VICTORY_VK_MAGENTA_WATCH=1`), if any.
    pub watch: Option<crate::magenta::WatchDispatch>,
    /// The graphics timeline value the flip's blit signals: set by the
    /// submitter when it releases the flip (0 before), for the present
    /// gate (`VICTORY_VK_PRESENT_GATE`).
    pub value: u64,
}

/// A box of B8G8R8A8 texels copied onto the swapchain image after the
/// blit: from `buffer` at `offset`, `pitch` bytes a row, into the image's
/// rectangle at (`x`, `y`) of `width` by `height`. The buffer must be
/// host-visible and hold the box until the flip has run (its holder is kept
/// by `Backend::present`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OverlayCopy {
    pub buffer: vk::Buffer,
    pub offset: u64,
    /// Bytes a row of the box takes in the buffer: a multiple of 4.
    pub pitch: u32,
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// What [`Swapchain::acquire_within`] got.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Acquired {
    /// The image index and the semaphore that signals when it is ready.
    Image(u32, vk::Semaphore),
    /// The swapchain no longer matches the surface: re-make it
    /// ([`Swapchain::remake_idle`]) and acquire again.
    OutOfDate,
    /// No image within the timeout (nothing was signalled).
    Timeout,
}

/// The stage the flip's acquire wait blocks, and its barriers start from:
/// the blit only, so later title work on the queue never waits for the
/// presentation engine. (12-02: a WRITE_AFTER_PRESENT from sync validation
/// with `write_barriers = 0` was the layer not processing the flips' blits
/// once a sparse bind had run in the process, at any stage; the flip test
/// alone is clean.)
pub const FLIP_STAGE: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::BLIT;

/// Records the flip's blit of `op` into `cb`: the source's earlier writes
/// (any stage) made visible to the blit, the swapchain image to
/// `TRANSFER_DST`, the blit (format conversion and scaling by the card),
/// the image to `PRESENT_SRC`, and the source's later writers held behind
/// the blit's reads. With an overlay (`op.overlay`), its box is copied onto
/// the image after the blit, behind the host's writes to its buffer.
pub fn record_flip(d: &ash::Device, cb: vk::CommandBuffer, op: &PresentOp) {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    let range = vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .level_count(1)
        .layer_count(1);
    let before = [vk::MemoryBarrier2::default()
        .src_stage_mask(S::ALL_COMMANDS)
        .src_access_mask(A::MEMORY_WRITE)
        .dst_stage_mask(FLIP_STAGE)
        .dst_access_mask(A::TRANSFER_READ)];
    let to_dst = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(FLIP_STAGE)
        .src_access_mask(A::NONE)
        .dst_stage_mask(FLIP_STAGE)
        .dst_access_mask(A::TRANSFER_WRITE)
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
        .image(op.dst)
        .subresource_range(range)];
    // The last writer is the overlay's copy when there is one (its stage is
    // COPY, which BLIT does not cover).
    let last_write = if op.overlay.is_some() {
        S::COPY
    } else {
        FLIP_STAGE
    };
    let to_present = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(last_write)
        .src_access_mask(A::TRANSFER_WRITE)
        .dst_stage_mask(S::NONE)
        .dst_access_mask(A::NONE)
        .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
        .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
        .image(op.dst)
        .subresource_range(range)];
    // With the magenta watch, the source's later writers also wait for its
    // compute read.
    let reads = if op.watch.is_some() {
        FLIP_STAGE | S::COMPUTE_SHADER
    } else {
        FLIP_STAGE
    };
    let after = [vk::MemoryBarrier2::default()
        .src_stage_mask(reads)
        .src_access_mask(A::NONE)
        .dst_stage_mask(S::ALL_COMMANDS)
        .dst_access_mask(A::NONE)];
    let corner = |e: vk::Extent2D| {
        [
            vk::Offset3D::default(),
            vk::Offset3D {
                x: e.width as i32,
                y: e.height as i32,
                z: 1,
            },
        ]
    };
    let layers = vk::ImageSubresourceLayers::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .layer_count(1);
    let region = [vk::ImageBlit2::default()
        .src_subresource(layers)
        .src_offsets(corner(op.src_extent))
        .dst_subresource(layers)
        .dst_offsets(corner(op.dst_extent))];
    let blit = vk::BlitImageInfo2::default()
        .src_image(op.src)
        .src_image_layout(vk::ImageLayout::GENERAL)
        .dst_image(op.dst)
        .dst_image_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
        .regions(&region)
        .filter(op.filter);
    // The overlay (if any): the blit's writes to the image made visible to
    // the copy, and the host's writes to the box's buffer made visible to
    // the copy's reads.
    let overlay = op.overlay.map(|ov| {
        let to_copy = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(FLIP_STAGE)
            .src_access_mask(A::TRANSFER_WRITE)
            .dst_stage_mask(S::COPY)
            .dst_access_mask(A::TRANSFER_WRITE)
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .image(op.dst)
            .subresource_range(range)];
        let box_in = [vk::BufferMemoryBarrier2::default()
            .src_stage_mask(S::HOST)
            .src_access_mask(A::HOST_WRITE)
            .dst_stage_mask(S::COPY)
            .dst_access_mask(A::TRANSFER_READ)
            .buffer(ov.buffer)
            .offset(0)
            .size(vk::WHOLE_SIZE)];
        let region = [vk::BufferImageCopy2::default()
            .buffer_offset(ov.offset)
            // Texels a row (4 bytes each); 0 would mean tight, which the
            // box's pitch is not.
            .buffer_row_length(ov.pitch / 4)
            .buffer_image_height(0)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            )
            .image_offset(vk::Offset3D {
                x: ov.x as i32,
                y: ov.y as i32,
                z: 0,
            })
            .image_extent(vk::Extent3D {
                width: ov.width,
                height: ov.height,
                depth: 1,
            })];
        (ov.buffer, to_copy, box_in, region)
    });
    // The magenta watch reads the source (in `GENERAL`) before the blit.
    if let Some(w) = op.watch.as_ref() {
        crate::magenta::record(d, cb, w);
    }
    // SAFETY: `cb` is recording; the images are live until the flip's value
    // passes (the caller keeps the source; the swapchain outlives its
    // presents, `Backend::present`), the overlay's buffer is kept by the
    // same holder, and the arrays outlive the calls.
    unsafe {
        d.cmd_pipeline_barrier2(
            cb,
            &vk::DependencyInfo::default()
                .memory_barriers(&before)
                .image_memory_barriers(&to_dst),
        );
        d.cmd_blit_image2(cb, &blit);
        if let Some((buffer, to_copy, box_in, region)) = overlay.as_ref() {
            d.cmd_pipeline_barrier2(
                cb,
                &vk::DependencyInfo::default()
                    .buffer_memory_barriers(box_in)
                    .image_memory_barriers(to_copy),
            );
            let info = vk::CopyBufferToImageInfo2::default()
                .src_buffer(*buffer)
                .dst_image(op.dst)
                .dst_image_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .regions(region);
            d.cmd_copy_buffer_to_image2(cb, &info);
        }
        d.cmd_pipeline_barrier2(
            cb,
            &vk::DependencyInfo::default()
                .memory_barriers(&after)
                .image_memory_barriers(&to_present),
        );
    }
}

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

    /// [`Swapchain::acquire`] for the submitter's flips: waits at most
    /// `timeout_ns`, and never re-makes the swapchain itself (that idles
    /// queues the submitter owns): out of date is the caller's to handle.
    /// The `acquired` semaphores turn over only on success, so the one
    /// handed out was last waited by the flip two acquires ago.
    pub fn acquire_within(&mut self, dev: &Device, timeout_ns: u64) -> Result<Acquired> {
        let sem = self.acquired[self.next % self.acquired.len()];
        let loader = swapchain::Device::new(&dev.instance, &dev.device);
        // SAFETY: the swapchain and the semaphore are ours and live; the
        // semaphore has no pending signal or wait (the caller paced to its
        // last flip's value).
        let got = unsafe {
            loader.acquire_next_image(self.swapchain, timeout_ns, sem, vk::Fence::null())
        };
        match got {
            Ok((index, _suboptimal)) => {
                self.next = self.next.wrapping_add(1);
                Ok(Acquired::Image(index, sem))
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Ok(Acquired::OutOfDate),
            Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) => Ok(Acquired::Timeout),
            Err(r) => Err(Error::vk("vkAcquireNextImageKHR", r)),
        }
    }

    /// Re-makes the swapchain at the surface's current size (`want` when the
    /// surface leaves it to the swapchain, else the last size). The caller
    /// has idled the device under the submitter's lock
    /// (`Submitter::with_idle`) and nothing still names the old images.
    pub fn remake_idle(&mut self, dev: &Device, want: Option<vk::Extent2D>) -> Result<()> {
        let loader = surface::Instance::new(&dev.entry, &dev.instance);
        // SAFETY: the physical device and the surface are live; a plain query.
        let caps =
            unsafe { loader.get_physical_device_surface_capabilities(dev.pdev, self.surface) }
                .map_err(|r| Error::vk("vkGetPhysicalDeviceSurfaceCapabilitiesKHR", r))?;
        let want = if caps.current_extent.width != u32::MAX {
            caps.current_extent
        } else {
            want.unwrap_or(self.extent)
        };
        self.remake(dev, want, true)
    }

    /// [`Swapchain::destroy`] when the caller has idled the device under the
    /// submitter's lock (no queue wait of its own).
    pub fn destroy_idle(self, dev: &Device) {
        free_sems(dev, &self.render_done);
        free_sems(dev, &self.acquired);
        // SAFETY: idle (the caller); these handles are ours and freed only
        // here, the swapchain before its surface.
        unsafe {
            swapchain::Device::new(&dev.instance, &dev.device)
                .destroy_swapchain(self.swapchain, None);
            surface::Instance::new(&dev.entry, &dev.instance).destroy_surface(self.surface, None);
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
    // One more than the minimum (at least 3, the production profile of runs
    // 2072..2089; tunable via `VICTORY_VK_SWAPCHAIN_IMAGES`): extra swapchain headroom reduces
    // `vkQueuePresentKHR` stalls on Windows NVIDIA WDDM.
    let want_images = std::env::var("VICTORY_VK_SWAPCHAIN_IMAGES")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|&n| n >= 2)
        .unwrap_or(3);
    let mut count = (caps.min_image_count + 1).max(want_images);
    if caps.max_image_count != 0 {
        count = count.min(caps.max_image_count);
    }
    let extent = pick_extent(&caps, want);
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
    // r1w (main, run 1148's flicker): what the swapchain is.
    eprintln!(
        "victory-vk: swapchain made: {} images (asked {count}; the surface's min {} max {}), {:?} {:?}, {:?}, extent {}x{} (asked {}x{}), vsync {vsync}",
        images.len(),
        caps.min_image_count,
        caps.max_image_count,
        format.format,
        format.color_space,
        mode,
        extent.width,
        extent.height,
        want.width,
        want.height,
    );
    Ok(Made {
        swapchain,
        images,
        format: format.format,
        extent,
    })
}

/// The swapchain's size: the surface's current extent when it has one (on
/// Windows always: the window's client size, so a 3840x2160 title on a
/// 1080p borderless window gets 1920x1080 and the flip's blit scales), else
/// `want` clamped to the surface's limits. The window's size is what
/// `VICTORY_FIT_MONITOR` and Alt+Enter set (victory-gpu `window_mode`).
fn pick_extent(caps: &vk::SurfaceCapabilitiesKHR, want: vk::Extent2D) -> vk::Extent2D {
    if caps.current_extent.width != u32::MAX {
        return caps.current_extent;
    }
    vk::Extent2D {
        width: want
            .width
            .clamp(caps.min_image_extent.width, caps.max_image_extent.width),
        height: want
            .height
            .clamp(caps.min_image_extent.height, caps.max_image_extent.height),
    }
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

/// FIFO with vsync; else IMMEDIATE (matching D3D12 `Present(0, 0)`) or MAILBOX
/// when the surface has them. `VICTORY_VK_PRESENT_MODE=immediate|mailbox|fifo`
/// overrides the choice when `!vsync`.
fn pick_mode(modes: &[vk::PresentModeKHR], vsync: bool) -> vk::PresentModeKHR {
    if vsync {
        return vk::PresentModeKHR::FIFO;
    }
    if let Ok(pref) = std::env::var("VICTORY_VK_PRESENT_MODE") {
        let want = match pref.trim().to_ascii_lowercase().as_str() {
            "mailbox" => Some(vk::PresentModeKHR::MAILBOX),
            "fifo" => Some(vk::PresentModeKHR::FIFO),
            "immediate" => Some(vk::PresentModeKHR::IMMEDIATE),
            _ => None,
        };
        if let Some(m) = want
            && modes.contains(&m)
        {
            return m;
        }
    }
    [vk::PresentModeKHR::IMMEDIATE, vk::PresentModeKHR::MAILBOX]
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
    fn the_extent_follows_the_window() {
        let e = |width, height| vk::Extent2D { width, height };
        let caps = vk::SurfaceCapabilitiesKHR {
            current_extent: e(1920, 1080),
            min_image_extent: e(1920, 1080),
            max_image_extent: e(1920, 1080),
            ..Default::default()
        };
        assert_eq!(pick_extent(&caps, e(3840, 2160)), e(1920, 1080));
        // A surface that leaves the size to the swapchain: clamped.
        let free = vk::SurfaceCapabilitiesKHR {
            current_extent: e(u32::MAX, u32::MAX),
            min_image_extent: e(1, 1),
            max_image_extent: e(2560, 1440),
            ..Default::default()
        };
        assert_eq!(pick_extent(&free, e(3840, 2160)), e(2560, 1440));
        assert_eq!(pick_extent(&free, e(1280, 720)), e(1280, 720));
    }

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
