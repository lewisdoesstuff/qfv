//! The card's texture-header cache flush at every descriptor-buffer bind
//! (vk-fix-slot-audit, 12-10; NVIDIA).
//!
//! An image descriptor on NVIDIA is an index into the driver's texture-header
//! pool. A view's destruction frees its index, and the driver hands it to a
//! later view (a next-fit cursor: 10-45 s later at the house). The card's
//! header cache must be invalidated before work reads the index's new header.
//! The driver arranges that while recording: a "headers changed" state is
//! taken by whichever command buffer validates its state next. The title's
//! lists are recorded before our sync makes the views they read, so the
//! invalidation can land in some other command buffer, executed much later.
//! A reused index then keeps its old header on the card for seconds. Once
//! the old view's arena block has gone back to the driver, that header reads
//! unmapped memory and the device is lost.
//!
//! Evidence (house-pan with `VICTORY_VK_ARENA_KEEP_EMPTY=0`,
//! `TEX_RETIRE_FRAMES=60`, `TEX_RETIRE_DROPS=128`, `DEDICATED_MIN_MB=4`):
//! - runs 1846-1865: 9 of 9 lost (exit 86, 94-231 s), each reading a freed
//!   4 MiB block through a header whose index a live slot's new view reused;
//! - 1867/1868, views never destroyed (no index reuse): clean;
//! - not fixed by any of these: view/submit serialization (1871), a 60 s
//!   view quarantine (1872), a classic descriptor-set update before submits
//!   (1875), a header change made before every submit (1878), or parking
//!   views whose index named a freed block (1880, where the reuse came 3-5 s
//!   before the block went and the fault 5-6 s after);
//! - 1881, a header change made just before every descriptor-buffer bind:
//!   clean.
//!
//! So [`bind_guard`] makes and destroys a view of a permanent 1x1 image
//! (which changes the header pool), under one lock held across the caller's
//! `vkCmdBindDescriptorBuffersEXT`. Every command buffer then meets a header
//! change at its own bind and invalidates the card's cache when it runs.
//!
//! On by default on NVIDIA. `VICTORY_VK_TIC_FLUSH=0` turns it off, `=1`
//! turns it on for any vendor.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, RwLock};

use ash::vk;

use crate::device::Device;
use crate::error::{Error, Result};

/// One device's flusher: its permanent 1x1 image.
struct Flusher {
    dev: ash::Device,
    image: vk::Image,
    memory: vk::DeviceMemory,
}

/// Flushers by their heap's resource address (tests run several devices).
fn flushers() -> &'static RwLock<HashMap<vk::DeviceAddress, Arc<Flusher>>> {
    static F: OnceLock<RwLock<HashMap<vk::DeviceAddress, Arc<Flusher>>>> = OnceLock::new();
    F.get_or_init(|| RwLock::new(HashMap::new()))
}

/// Held across a dummy view and the bind after it, so no other recording's
/// bind takes the header change in between.
static BIND_LOCK: Mutex<()> = Mutex::new(());
static FLUSHES: AtomicU64 = AtomicU64::new(0);

const NVIDIA: u32 = 0x10de;

/// Whether `dev` wants the flush.
fn wanted(dev: &Device) -> bool {
    match std::env::var("VICTORY_VK_TIC_FLUSH").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => dev.props.vendor_id == NVIDIA,
    }
}

/// Makes the flusher of the heap at `heap` (its resource address), when
/// wanted. Called by [`super::Heap::new`].
pub fn register(dev: &Device, heap: vk::DeviceAddress) {
    if dev.dbuf.is_none() || !wanted(dev) {
        return;
    }
    match make(dev) {
        Ok(f) => {
            flushers()
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .insert(heap, Arc::new(f));
        }
        Err(e) => tracing::warn!(error = %e, "vk: texture-header flush not made"),
    }
}

/// Destroys the flusher of the heap at `heap` (no work in flight uses it).
/// Called by [`super::Heap::destroy`].
pub fn unregister(heap: vk::DeviceAddress) {
    let f = flushers()
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&heap);
    if let Some(f) = f.and_then(|f| Arc::into_inner(f)) {
        // SAFETY: the heap's end: nothing uses the image (its views are
        // destroyed at once), and the memory is ours.
        unsafe {
            f.dev.destroy_image(f.image, None);
            f.dev.free_memory(f.memory, None);
        }
    }
}

fn make(dev: &Device) -> Result<Flusher> {
    let d = &dev.device;
    let ci = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(vk::Format::R8G8B8A8_UNORM)
        .extent(vk::Extent3D {
            width: 1,
            height: 1,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(vk::ImageUsageFlags::SAMPLED)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    // SAFETY: valid create info; destroyed by `unregister`.
    let image = unsafe { d.create_image(&ci, None) }
        .map_err(|e| Error::vk("vkCreateImage (header flush)", e))?;
    // SAFETY: our image.
    let req = unsafe { d.get_image_memory_requirements(image) };
    let Some(ty) = dev.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
    else {
        // SAFETY: made above, never used.
        unsafe { d.destroy_image(image, None) };
        return Err(Error::Unsupported(
            "no device-local type for the header flush image",
        ));
    };
    let ai = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(ty);
    // SAFETY: valid allocate info; freed by `unregister`.
    let memory = match unsafe { d.allocate_memory(&ai, None) } {
        Ok(m) => m,
        Err(e) => {
            // SAFETY: made above, never used.
            unsafe { d.destroy_image(image, None) };
            return Err(Error::vk("vkAllocateMemory (header flush)", e));
        }
    };
    // SAFETY: a fresh image and memory of its requirements.
    if let Err(e) = unsafe { d.bind_image_memory(image, memory, 0) } {
        // SAFETY: made above, never used.
        unsafe {
            d.destroy_image(image, None);
            d.free_memory(memory, None);
        }
        return Err(Error::vk("vkBindImageMemory (header flush)", e));
    }
    Ok(Flusher {
        dev: d.clone(),
        image,
        memory,
    })
}

/// Before a `vkCmdBindDescriptorBuffersEXT` of the heap at `heap`: makes and
/// destroys a view of the flusher's image (a header-pool change) and returns
/// the lock to hold across the bind. `None` when the heap has no flusher.
pub fn bind_guard(heap: vk::DeviceAddress) -> Option<MutexGuard<'static, ()>> {
    let f = flushers()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(&heap)
        .cloned()?;
    let g = BIND_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let ci = vk::ImageViewCreateInfo::default()
        .image(f.image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(vk::Format::R8G8B8A8_UNORM)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .level_count(1)
                .layer_count(1),
        );
    // SAFETY: valid create info of the flusher's image (alive while the
    // heap is); the view is never used and destroyed at once.
    if let Ok(view) = unsafe { f.dev.create_image_view(&ci, None) } {
        // SAFETY: made just above, never used.
        unsafe { f.dev.destroy_image_view(view, None) };
    }
    let n = FLUSHES.fetch_add(1, Ordering::Relaxed) + 1;
    if n == 1 || (n.is_power_of_two() && n >= 1 << 20) {
        tracing::info!(
            n,
            "vk: texture-header flushes at descriptor-buffer binds (VICTORY_VK_TIC_FLUSH)"
        );
    }
    Some(g)
}
