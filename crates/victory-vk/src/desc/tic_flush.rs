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

use crate::shader::pipeline::WithRobustness;

use crate::device::Device;
use crate::error::{Error, Result};

/// One device's flusher: its permanent 1x1 image, and (vk-w24a) the no-op
/// compute pipelines of the batch preludes' flush, by layout.
struct Flusher {
    dev: ash::Device,
    image: vk::Image,
    memory: vk::DeviceMemory,
    noop: Mutex<Vec<(vk::PipelineLayout, vk::Pipeline)>>,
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
    if let Some(f) = f.and_then(Arc::into_inner) {
        // SAFETY: the heap's end: nothing uses the image (its views are
        // destroyed at once), and the memory is ours.
        unsafe {
            for (_, p) in f.noop.lock().unwrap_or_else(|e| e.into_inner()).drain(..) {
                f.dev.destroy_pipeline(p, None);
            }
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
    let mut prio = vk::MemoryPriorityAllocateInfoEXT::default();
    let ai = crate::vram::with_priority(
        dev,
        vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(ty),
        &mut prio,
        crate::vram::Site::Scratch,
    );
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
        noop: Mutex::new(Vec::new()),
    })
}

/// `VICTORY_VK_W24A_FIX=1` (default off since Build 2: 4K Series X
/// `prologue` b1-r4/r5 lost the device with 3,111-3,179 of these flushes
/// recorded; `desc::tic_hold` is the fix): each batch's
/// prelude command buffer on the graphics or compute queue, recorded at
/// submit time and run first on that queue, ends with a descriptor-buffer
/// bind under [`bind_guard`] *and a 1x1x1 dispatch of a no-op program*
/// (`Submitter::set_header_carrier`, [`record_carrier`]), when a view was
/// made since that queue's last one.
///
/// Why (vk-w23a/w24a, 4K Series X `prologue`, exit 86 in 24-113 s, ~1 run
/// in 2): a title list's command buffer takes its header flush at its first
/// bind, while it is recorded (Wave 12B: one bind a command buffer). The
/// sync that writes the views it reads runs later, at the title's execute
/// (`queue::execute`: lists are recorded before their descriptors are
/// synced), and a closed list is executed again, frame after frame, from
/// the same command buffer. A view the sync made after the list's bind can
/// have inherited the texture-header index of a view destroyed long before;
/// the list's own flush is older than that header, so on the card the list
/// can read the index's previous header, an image whose 4 MiB arena block
/// was freed by then. Wave 23A's prelude bind alone (f4e83a6f7) did not
/// help (fix-r3 lost the device at 81 s): the driver validates state lazily
/// and likely emits the header-cache invalidation only at a draw or a
/// dispatch, and that prelude had none. The dispatch here makes the
/// prelude's bind validated (the invalidation recorded), under the same
/// lock as the header change, so no other recording takes it in between.
pub fn carrier_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_W24A_FIX").is_ok_and(|v| v.trim() == "1"))
}

/// Prelude flushes recorded (bind + no-op dispatch; [`carrier_on`]).
pub static CARRIER_FLUSHES: AtomicU64 = AtomicU64::new(0);

/// Preludes that needed none (no view made since their queue's last).
pub static CARRIER_SKIPPED: AtomicU64 = AtomicU64::new(0);

/// Preludes that bound without a dispatch (no pipeline: not NVIDIA, or it
/// failed to build).
pub static CARRIER_NO_PIPE: AtomicU64 = AtomicU64::new(0);

/// Notes a prelude that needed no flush.
pub fn note_carrier_skipped() {
    CARRIER_SKIPPED.fetch_add(1, Ordering::Relaxed);
}

/// Notes one prelude flush (the first, then every power of two from 2^16).
fn note_carrier() {
    let n = CARRIER_FLUSHES.fetch_add(1, Ordering::Relaxed) + 1;
    if n == 1 || (n.is_power_of_two() && n >= 1 << 16) {
        tracing::info!(
            n,
            skipped = CARRIER_SKIPPED.load(Ordering::Relaxed),
            "vk w24a: texture-header flushes (bind + no-op dispatch) in batch preludes (VICTORY_VK_W24A_FIX)"
        );
    }
}

/// The no-op compute program (`void main() {}`, local size 1x1x1), as
/// hand-assembled SPIR-V 1.0: no resource, no memory access.
#[rustfmt::skip]
pub const NOOP_SPIRV: [u32; 35] = [
    0x0723_0203, 0x0001_0000, 0, 5, 0, // header: version 1.0, bound 5
    0x0002_0011, 1, // OpCapability Shader
    0x0003_000E, 0, 1, // OpMemoryModel Logical GLSL450
    0x0005_000F, 5, 3, 0x6E69_616D, 0, // OpEntryPoint GLCompute %3 "main"
    0x0006_0010, 3, 17, 1, 1, 1, // OpExecutionMode %3 LocalSize 1 1 1
    0x0002_0013, 1, // %1 = OpTypeVoid
    0x0003_0021, 2, 1, // %2 = OpTypeFunction %1
    0x0005_0036, 1, 3, 0, 2, // %3 = OpFunction %1 None %2
    0x0002_00F8, 4, // %4 = OpLabel
    0x0001_00FD, // OpReturn
    0x0001_0038, // OpFunctionEnd
];

/// The no-op pipeline over `layout` for the heap at `heap` (made once, kept
/// by its flusher until [`unregister`]). `None` when the heap has no
/// flusher (no header flush wanted) or the build fails.
pub fn carrier_pipeline(
    dev: &Device,
    heap: vk::DeviceAddress,
    layout: vk::PipelineLayout,
) -> Option<vk::Pipeline> {
    let f = flushers()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(&heap)
        .cloned()?;
    let mut noop = f.noop.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, p)) = noop.iter().find(|(l, _)| *l == layout) {
        return Some(p);
    }
    let d = &dev.device;
    let sm = vk::ShaderModuleCreateInfo::default().code(&NOOP_SPIRV);
    // SAFETY: valid SPIR-V words; destroyed below.
    let module = match unsafe { d.create_shader_module(&sm, None) } {
        Ok(m) => m,
        Err(e) => {
            tracing::warn!(?e, "vk w24a: no module for the prelude's no-op dispatch");
            return None;
        }
    };
    let mut rob = crate::shader::pipeline::robustness(false);
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main")
        .with_robustness(&mut rob);
    let ci = vk::ComputePipelineCreateInfo::default()
        .flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT)
        .stage(stage)
        .layout(layout);
    // SAFETY: valid create info; the pipeline is destroyed by `unregister`.
    let made = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None) };
    // SAFETY: the module is no longer needed once the pipeline is made.
    unsafe { d.destroy_shader_module(module, None) };
    match made {
        Ok(p) => {
            noop.push((layout, p[0]));
            Some(p[0])
        }
        Err((_, e)) => {
            tracing::warn!(?e, "vk w24a: no pipeline for the prelude's no-op dispatch");
            None
        }
    }
}

/// [`carrier_on`]'s flush, recorded into `cb` (a prelude on a graphics- or
/// compute-capable queue): under one hold of the bind lock, a header-pool
/// change, the heaps' bind with `layout`, and with `noop` a 1x1x1 dispatch
/// of it. Leaves the compute pipeline bind point bound to `noop` (nothing
/// after it in the prelude dispatches).
pub fn record_carrier(
    dbuf: &ash::ext::descriptor_buffer::Device,
    d: &ash::Device,
    cb: vk::CommandBuffer,
    addrs: &super::HeapAddrs,
    layout: vk::PipelineLayout,
    noop: Option<vk::Pipeline>,
) {
    let bindings = [
        vk::DescriptorBufferBindingInfoEXT::default()
            .address(addrs.resource)
            .usage(vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT),
        vk::DescriptorBufferBindingInfoEXT::default()
            .address(addrs.samplers)
            .usage(vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT),
    ];
    let _g = bind_guard(addrs.resource);
    // SAFETY: `cb` is recording on a compute-capable queue; the heaps and
    // `noop` (made over `layout`, DESCRIPTOR_BUFFER) outlive the work (the
    // backend's); the program reads nothing.
    unsafe {
        dbuf.cmd_bind_descriptor_buffers(cb, &bindings);
        dbuf.cmd_set_descriptor_buffer_offsets(
            cb,
            vk::PipelineBindPoint::COMPUTE,
            layout,
            0,
            &[0, 1],
            &[0, 0],
        );
        if let Some(p) = noop {
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p);
            d.cmd_dispatch(cb, 1, 1, 1);
        }
    }
    if noop.is_none() {
        CARRIER_NO_PIPE.fetch_add(1, Ordering::Relaxed);
    }
    note_carrier();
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

#[cfg(test)]
mod tests {
    use super::*;

    /// vk-w24a: the hand-assembled no-op program passes spirv-val (VVL).
    #[test]
    fn vk_gpu_w24a_noop_program_validates() {
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        k.validate_spirv_module(&NOOP_SPIRV).unwrap();
        k.vvl_check().unwrap();
    }
}
