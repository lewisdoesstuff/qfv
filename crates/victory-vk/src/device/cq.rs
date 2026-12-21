//! Wave 17B (`VICTORY_VK_QUEUE_MODE=async_compute`): commands recorded on a
//! command buffer of the **compute-only family** stay valid there.
//!
//! The title's compute lists, the submitter's preludes on the compute
//! timeline and whatever the frontend records into them (its RT builds go
//! through `Recorder::external`) name pipeline stages and accesses mapped
//! from D3D12 states with the graphics queue in mind (`sync.rs`:
//! `FRAGMENT_SHADER`, `COLOR_ATTACHMENT_OUTPUT`, `ALL_GRAPHICS`, ...).
//! Those are invalid on a queue without `GRAPHICS`
//! (`VUID-vkCmdPipelineBarrier2-srcStageMask-03849` and friends). Rather than
//! teach every recorder which family its command buffer is of, the device's
//! `vkCmdPipelineBarrier2` and `vkCmdWriteTimestamp2` are wrapped, in this
//! mode only ([`install`]): on a command buffer of the compute family
//! ([`is_compute`]) they drop the graphics-only stages and accesses
//! ([`stages`], [`access`]) before calling the driver. On every other command
//! buffer they pass straight through.
//!
//! Dropping is exact, not a loss of ordering: no command a compute queue runs
//! executes in a graphics stage, so a scope made of graphics stages orders
//! nothing there (and another queue's work is ordered by the timeline
//! semaphores, `ALL_COMMANDS` on both sides). `ALL_GRAPHICS` becomes
//! `DRAW_INDIRECT`, the one stage of it a compute queue has (indirect
//! dispatch arguments). A scope left empty becomes `NONE` with no access.
//!
//! Which command buffers: the wrapped `vkCreateCommandPool` notes pools of
//! the compute family, `vkAllocateCommandBuffers` notes the buffers made from
//! them, `vkFreeCommandBuffers` and `vkDestroyCommandPool` forget them. The
//! set is a fixed open-addressed table read without a lock (a barrier pays
//! one hash and a load or two).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use ash::vk;

use vk::AccessFlags2 as A;
use vk::PipelineStageFlags2 as S;

/// Stages a queue without `GRAPHICS` never runs (`ALL_GRAPHICS` is handled
/// on its own). `BLIT` and `RESOLVE` belong to graphics-only commands.
pub const GFX_STAGES: S = S::from_raw(
    S::VERTEX_INPUT.as_raw()
        | S::VERTEX_SHADER.as_raw()
        | S::TESSELLATION_CONTROL_SHADER.as_raw()
        | S::TESSELLATION_EVALUATION_SHADER.as_raw()
        | S::GEOMETRY_SHADER.as_raw()
        | S::FRAGMENT_SHADER.as_raw()
        | S::EARLY_FRAGMENT_TESTS.as_raw()
        | S::LATE_FRAGMENT_TESTS.as_raw()
        | S::COLOR_ATTACHMENT_OUTPUT.as_raw()
        | S::ALL_GRAPHICS.as_raw()
        | S::INDEX_INPUT.as_raw()
        | S::VERTEX_ATTRIBUTE_INPUT.as_raw()
        | S::PRE_RASTERIZATION_SHADERS.as_raw()
        | S::TASK_SHADER_EXT.as_raw()
        | S::MESH_SHADER_EXT.as_raw()
        | S::TRANSFORM_FEEDBACK_EXT.as_raw()
        | S::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR.as_raw()
        | S::FRAGMENT_DENSITY_PROCESS_EXT.as_raw()
        | S::BLIT.as_raw()
        | S::RESOLVE.as_raw(),
);

/// Accesses only graphics stages make.
pub const GFX_ACCESS: A = A::from_raw(
    A::INDEX_READ.as_raw()
        | A::VERTEX_ATTRIBUTE_READ.as_raw()
        | A::INPUT_ATTACHMENT_READ.as_raw()
        | A::COLOR_ATTACHMENT_READ.as_raw()
        | A::COLOR_ATTACHMENT_WRITE.as_raw()
        | A::DEPTH_STENCIL_ATTACHMENT_READ.as_raw()
        | A::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw()
        | A::TRANSFORM_FEEDBACK_WRITE_EXT.as_raw()
        | A::TRANSFORM_FEEDBACK_COUNTER_READ_EXT.as_raw()
        | A::TRANSFORM_FEEDBACK_COUNTER_WRITE_EXT.as_raw()
        | A::COLOR_ATTACHMENT_READ_NONCOHERENT_EXT.as_raw()
        | A::FRAGMENT_SHADING_RATE_ATTACHMENT_READ_KHR.as_raw()
        | A::FRAGMENT_DENSITY_MAP_READ_EXT.as_raw(),
);

/// `stages` as a compute queue may name them (module notes).
pub fn stages(s: S) -> S {
    let mut out = s & !GFX_STAGES;
    if s.contains(S::ALL_GRAPHICS) {
        out |= S::DRAW_INDIRECT;
    }
    out
}

/// The accesses some stage of `s` (already [`stages`]-clean) may make,
/// generously (an access kept that no stage makes is a validation message;
/// one dropped that a stage makes would be a lost dependency).
fn allowed(s: S) -> A {
    if s.contains(S::ALL_COMMANDS) {
        return !GFX_ACCESS;
    }
    let mut a = A::MEMORY_READ | A::MEMORY_WRITE;
    let shader = S::COMPUTE_SHADER | S::RAY_TRACING_SHADER_KHR;
    if s.intersects(shader) {
        a |= A::SHADER_READ
            | A::SHADER_WRITE
            | A::SHADER_SAMPLED_READ
            | A::SHADER_STORAGE_READ
            | A::SHADER_STORAGE_WRITE
            | A::UNIFORM_READ
            | A::DESCRIPTOR_BUFFER_READ_EXT
            | A::ACCELERATION_STRUCTURE_READ_KHR
            | A::SHADER_BINDING_TABLE_READ_KHR;
    }
    if s.intersects(S::DRAW_INDIRECT) {
        a |= A::INDIRECT_COMMAND_READ | A::TRANSFORM_FEEDBACK_COUNTER_READ_EXT;
    }
    if s.intersects(S::CONDITIONAL_RENDERING_EXT) {
        a |= A::CONDITIONAL_RENDERING_READ_EXT;
    }
    if s.intersects(S::COMMAND_PREPROCESS_NV) {
        a |= A::COMMAND_PREPROCESS_READ_NV | A::COMMAND_PREPROCESS_WRITE_NV;
    }
    if s.intersects(S::ALL_TRANSFER | S::COPY | S::CLEAR | S::ACCELERATION_STRUCTURE_COPY_KHR) {
        a |= A::TRANSFER_READ | A::TRANSFER_WRITE;
    }
    if s.intersects(S::ACCELERATION_STRUCTURE_BUILD_KHR | S::ACCELERATION_STRUCTURE_COPY_KHR) {
        a |= A::ACCELERATION_STRUCTURE_READ_KHR
            | A::ACCELERATION_STRUCTURE_WRITE_KHR
            | A::SHADER_READ
            | A::TRANSFER_READ
            | A::TRANSFER_WRITE;
    }
    if s.intersects(S::HOST) {
        a |= A::HOST_READ | A::HOST_WRITE;
    }
    a & !GFX_ACCESS
}

/// One scope (stages, accesses) as a compute queue may name it: graphics
/// stages and accesses out; accesses no stage left makes out; a scope left
/// with no stage is `NONE` with no access.
pub fn scope(s: S, a: A) -> (S, A) {
    if !s.intersects(GFX_STAGES) && !a.intersects(GFX_ACCESS) {
        return (s, a);
    }
    let s2 = stages(s);
    if s2.is_empty() {
        return (S::NONE, A::NONE);
    }
    (s2, a & allowed(s2))
}

/// `[barriers seen on compute buffers, of them changed, timestamps changed]`.
pub static COUNTERS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

// ---- the set of compute-family command buffers ----

const CAP: usize = 1 << 16;
const EMPTY: u64 = 0;
const TOMB: u64 = u64::MAX;
static TABLE: [AtomicU64; CAP] = [const { AtomicU64::new(EMPTY) }; CAP];
/// Inserts and removals (rare: allocations and frees); reads take no lock.
static EDIT: Mutex<()> = Mutex::new(());
/// Compute-family pools and the buffers made from each.
static POOLS: Mutex<Option<HashMap<u64, Vec<u64>>>> = Mutex::new(None);
/// The compute family (`u32::MAX` until [`install`]).
static FAMILY: AtomicU32 = AtomicU32::new(u32::MAX);

fn home(h: u64) -> usize {
    ((h >> 3).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - 16)) as usize
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Whether `cb` was made from a pool of the compute-only family (always
/// false outside `async_compute`).
#[inline]
pub fn is_compute(cb: vk::CommandBuffer) -> bool {
    let h = vk::Handle::as_raw(cb);
    if h == EMPTY || h == TOMB || FAMILY.load(Ordering::Relaxed) == u32::MAX {
        return false;
    }
    let mut i = home(h);
    for _ in 0..CAP {
        match TABLE[i].load(Ordering::Acquire) {
            v if v == h => return true,
            EMPTY => return false,
            _ => i = (i + 1) & (CAP - 1),
        }
    }
    false
}

fn insert(h: u64) {
    let _g = lock(&EDIT);
    let mut i = home(h);
    let mut free = None;
    for _ in 0..CAP {
        match TABLE[i].load(Ordering::Relaxed) {
            v if v == h => return,
            EMPTY => {
                free.get_or_insert(i);
                break;
            }
            TOMB => {
                free.get_or_insert(i);
            }
            _ => {}
        }
        i = (i + 1) & (CAP - 1);
    }
    match free {
        Some(at) => TABLE[at].store(h, Ordering::Release),
        None => {
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID.swap(true, Ordering::Relaxed) {
                eprintln!(
                    "victory-vk: async_compute command buffer table full (barriers not cleaned)"
                );
            }
        }
    }
}

fn remove(h: u64) {
    let _g = lock(&EDIT);
    let mut i = home(h);
    for _ in 0..CAP {
        match TABLE[i].load(Ordering::Relaxed) {
            v if v == h => {
                TABLE[i].store(TOMB, Ordering::Release);
                return;
            }
            EMPTY => return,
            _ => i = (i + 1) & (CAP - 1),
        }
    }
}

// ---- the wrapped entry points ----

struct Real {
    create_pool: vk::PFN_vkCreateCommandPool,
    destroy_pool: vk::PFN_vkDestroyCommandPool,
    alloc: vk::PFN_vkAllocateCommandBuffers,
    free: vk::PFN_vkFreeCommandBuffers,
    barrier2: vk::PFN_vkCmdPipelineBarrier2,
    timestamp2: vk::PFN_vkCmdWriteTimestamp2,
}

static REAL: OnceLock<Real> = OnceLock::new();

fn real() -> &'static Real {
    REAL.get().expect("cq::install ran")
}

unsafe extern "system" fn create_pool(
    device: vk::Device,
    info: *const vk::CommandPoolCreateInfo<'_>,
    alloc: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::CommandPool,
) -> vk::Result {
    // SAFETY: the caller's arguments, passed on unchanged.
    let r = unsafe { (real().create_pool)(device, info, alloc, out) };
    // SAFETY: valid pointers per the Vulkan contract (the call succeeded).
    if r == vk::Result::SUCCESS
        && unsafe { (*info).queue_family_index } == FAMILY.load(Ordering::Relaxed)
    {
        let pool = vk::Handle::as_raw(unsafe { *out });
        lock(&POOLS)
            .get_or_insert_with(HashMap::new)
            .insert(pool, Vec::new());
    }
    r
}

unsafe extern "system" fn destroy_pool(
    device: vk::Device,
    pool: vk::CommandPool,
    alloc: *const vk::AllocationCallbacks<'_>,
) {
    let gone = lock(&POOLS)
        .as_mut()
        .and_then(|m| m.remove(&vk::Handle::as_raw(pool)));
    for cb in gone.into_iter().flatten() {
        remove(cb);
    }
    // SAFETY: the caller's arguments.
    unsafe { (real().destroy_pool)(device, pool, alloc) }
}

unsafe extern "system" fn alloc(
    device: vk::Device,
    info: *const vk::CommandBufferAllocateInfo<'_>,
    out: *mut vk::CommandBuffer,
) -> vk::Result {
    // SAFETY: the caller's arguments.
    let r = unsafe { (real().alloc)(device, info, out) };
    if r == vk::Result::SUCCESS {
        // SAFETY: a valid info and `command_buffer_count` outputs written.
        let (pool, n) = unsafe { ((*info).command_pool, (*info).command_buffer_count) };
        let mut pools = lock(&POOLS);
        if let Some(list) = pools
            .as_mut()
            .and_then(|m| m.get_mut(&vk::Handle::as_raw(pool)))
        {
            // SAFETY: `n` buffers were written at `out`.
            let made = unsafe { std::slice::from_raw_parts(out, n as usize) };
            for &cb in made {
                let h = vk::Handle::as_raw(cb);
                list.push(h);
                insert(h);
            }
        }
    }
    r
}

unsafe extern "system" fn free(
    device: vk::Device,
    pool: vk::CommandPool,
    n: u32,
    cbs: *const vk::CommandBuffer,
) {
    if n > 0 && !cbs.is_null() {
        // SAFETY: `n` buffers at `cbs` (the Vulkan contract).
        let gone = unsafe { std::slice::from_raw_parts(cbs, n as usize) };
        let mut pools = lock(&POOLS);
        if let Some(list) = pools
            .as_mut()
            .and_then(|m| m.get_mut(&vk::Handle::as_raw(pool)))
        {
            for &cb in gone {
                let h = vk::Handle::as_raw(cb);
                list.retain(|&x| x != h);
                remove(h);
            }
        }
    }
    // SAFETY: the caller's arguments.
    unsafe { (real().free)(device, pool, n, cbs) }
}

unsafe extern "system" fn barrier2(cb: vk::CommandBuffer, dep: *const vk::DependencyInfo<'_>) {
    if !is_compute(cb) || dep.is_null() {
        // SAFETY: the caller's arguments.
        return unsafe { (real().barrier2)(cb, dep) };
    }
    COUNTERS[0].fetch_add(1, Ordering::Relaxed);
    // SAFETY: a valid `VkDependencyInfo` (the caller's contract): its arrays
    // hold their counts.
    let d = unsafe { &*dep };
    /// The `n` elements at `p` (none for a null `p`).
    ///
    /// SAFETY: `p` points at `n` valid elements that outlive `'a`.
    unsafe fn slice<'a, T>(p: *const T, n: u32) -> &'a [T] {
        if n == 0 || p.is_null() {
            &[]
        } else {
            // SAFETY: the caller's contract.
            unsafe { std::slice::from_raw_parts(p, n as usize) }
        }
    }
    // SAFETY: the arrays of a valid `VkDependencyInfo` (as above).
    let (mem, buf, img) = unsafe {
        (
            slice(d.p_memory_barriers, d.memory_barrier_count),
            slice(d.p_buffer_memory_barriers, d.buffer_memory_barrier_count),
            slice(d.p_image_memory_barriers, d.image_memory_barrier_count),
        )
    };
    let dirty = |ss: S, sa: A, ds: S, da: A| {
        (ss | ds).intersects(GFX_STAGES) || (sa | da).intersects(GFX_ACCESS)
    };
    let any = mem.iter().any(|b| {
        dirty(
            b.src_stage_mask,
            b.src_access_mask,
            b.dst_stage_mask,
            b.dst_access_mask,
        )
    }) || buf.iter().any(|b| {
        dirty(
            b.src_stage_mask,
            b.src_access_mask,
            b.dst_stage_mask,
            b.dst_access_mask,
        )
    }) || img.iter().any(|b| {
        dirty(
            b.src_stage_mask,
            b.src_access_mask,
            b.dst_stage_mask,
            b.dst_access_mask,
        )
    });
    if !any {
        // SAFETY: the caller's arguments.
        return unsafe { (real().barrier2)(cb, dep) };
    }
    COUNTERS[1].fetch_add(1, Ordering::Relaxed);
    macro_rules! clean {
        ($v:expr) => {
            $v.iter()
                .map(|b| {
                    let mut b = *b;
                    (b.src_stage_mask, b.src_access_mask) =
                        scope(b.src_stage_mask, b.src_access_mask);
                    (b.dst_stage_mask, b.dst_access_mask) =
                        scope(b.dst_stage_mask, b.dst_access_mask);
                    b
                })
                .collect::<Vec<_>>()
        };
    }
    let mem2 = clean!(mem);
    let buf2 = clean!(buf);
    let img2 = clean!(img);
    let mut d2 = *d;
    d2.p_memory_barriers = mem2.as_ptr();
    d2.p_buffer_memory_barriers = buf2.as_ptr();
    d2.p_image_memory_barriers = img2.as_ptr();
    // SAFETY: `d2` is the caller's dependency with cleaned copies of its
    // arrays (same counts), alive for the call.
    unsafe { (real().barrier2)(cb, &d2) }
}

unsafe extern "system" fn timestamp2(
    cb: vk::CommandBuffer,
    stage: S,
    pool: vk::QueryPool,
    query: u32,
) {
    let stage = if is_compute(cb) && stage.intersects(GFX_STAGES) {
        COUNTERS[2].fetch_add(1, Ordering::Relaxed);
        S::ALL_COMMANDS
    } else {
        stage
    };
    // SAFETY: the caller's arguments (a single supported stage).
    unsafe { (real().timestamp2)(cb, stage, pool, query) }
}

/// `device` with the wrapped entry points, for command buffers of
/// `family` (the compute-only family). Called once, before any pool is made
/// and before the device is cloned.
pub fn install(device: ash::Device, family: u32) -> ash::Device {
    let f0 = device.fp_v1_0().clone();
    let f3 = device.fp_v1_3().clone();
    if let Some(r) = REAL.get() {
        // A second device in the process (tests). The wrappers call the
        // first device's entry points; that is right for this one only
        // when the driver handed out the same ones (it dispatches by
        // handle) and the compute family is the same.
        let same = r.create_pool as usize == f0.create_command_pool as usize
            && r.destroy_pool as usize == f0.destroy_command_pool as usize
            && r.alloc as usize == f0.allocate_command_buffers as usize
            && r.free as usize == f0.free_command_buffers as usize
            && r.barrier2 as usize == f3.cmd_pipeline_barrier2 as usize
            && r.timestamp2 as usize == f3.cmd_write_timestamp2 as usize
            && FAMILY.load(Ordering::Relaxed) == family;
        if !same {
            eprintln!(
                "victory-vk: async_compute guard already installed for other entry points (this device is not guarded)"
            );
            return device;
        }
    }
    let _ = REAL.set(Real {
        create_pool: f0.create_command_pool,
        destroy_pool: f0.destroy_command_pool,
        alloc: f0.allocate_command_buffers,
        free: f0.free_command_buffers,
        barrier2: f3.cmd_pipeline_barrier2,
        timestamp2: f3.cmd_write_timestamp2,
    });
    FAMILY.store(family, Ordering::Relaxed);
    let mut f0 = f0;
    let mut f3 = f3;
    f0.create_command_pool = create_pool;
    f0.destroy_command_pool = destroy_pool;
    f0.allocate_command_buffers = alloc;
    f0.free_command_buffers = free;
    f3.cmd_pipeline_barrier2 = barrier2;
    f3.cmd_write_timestamp2 = timestamp2;
    ash::Device::from_parts_1_3(
        device.handle(),
        f0,
        device.fp_v1_1().clone(),
        device.fp_v1_2().clone(),
        f3,
    )
}

/// `cq=<barriers on compute buffers>/<cleaned>/<timestamps cleaned>` for the
/// 10 s line (empty outside `async_compute`).
pub fn report() -> String {
    if FAMILY.load(Ordering::Relaxed) == u32::MAX {
        return String::new();
    }
    format!(
        "cq={}/{}/{}",
        COUNTERS[0].load(Ordering::Relaxed),
        COUNTERS[1].load(Ordering::Relaxed),
        COUNTERS[2].load(Ordering::Relaxed)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_cpu_cq_scopes_drop_graphics_only() {
        // Untouched when clean.
        assert_eq!(
            scope(S::COMPUTE_SHADER, A::SHADER_WRITE),
            (S::COMPUTE_SHADER, A::SHADER_WRITE)
        );
        assert_eq!(
            scope(S::ALL_COMMANDS, A::MEMORY_WRITE),
            (S::ALL_COMMANDS, A::MEMORY_WRITE)
        );
        // Mixed: the compute part stays.
        assert_eq!(
            scope(
                S::FRAGMENT_SHADER | S::COMPUTE_SHADER,
                A::SHADER_SAMPLED_READ | A::COLOR_ATTACHMENT_READ
            ),
            (S::COMPUTE_SHADER, A::SHADER_SAMPLED_READ)
        );
        // Graphics only: nothing.
        assert_eq!(
            scope(S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_WRITE),
            (S::NONE, A::NONE)
        );
        // A shader access with only a transfer stage left goes.
        assert_eq!(
            scope(
                S::FRAGMENT_SHADER | S::COPY,
                A::SHADER_READ | A::TRANSFER_READ
            ),
            (S::COPY, A::TRANSFER_READ)
        );
        // ALL_GRAPHICS: its indirect stage stays.
        assert_eq!(
            scope(S::ALL_GRAPHICS, A::INDIRECT_COMMAND_READ | A::SHADER_READ),
            (S::DRAW_INDIRECT, A::INDIRECT_COMMAND_READ)
        );
        // ALL_COMMANDS with a graphics access: the access goes.
        assert_eq!(
            scope(
                S::ALL_COMMANDS,
                A::MEMORY_READ | A::DEPTH_STENCIL_ATTACHMENT_READ
            ),
            (S::ALL_COMMANDS, A::MEMORY_READ)
        );
        // DRAW_INDIRECT is a compute queue's stage too.
        assert_eq!(
            scope(
                S::DRAW_INDIRECT | S::VERTEX_SHADER,
                A::INDIRECT_COMMAND_READ
            ),
            (S::DRAW_INDIRECT, A::INDIRECT_COMMAND_READ)
        );
    }

    /// Wave 17B, on the card under `VICTORY_VK_QUEUE_MODE=async_compute`
    /// (skipped otherwise), with the validation layer: graphics -> compute
    /// family -> graphics through a timeline semaphore over `CONCURRENT`
    /// buffers and images (`Device::buffer`, `Device::share_image`), the
    /// compute-family command buffer carrying barriers and a timestamp that
    /// name graphics stages and accesses (this module cleans them), colour
    /// and depth image reads, a fill; every value read back.
    #[test]
    fn vk_gpu_async_compute_hands_shared_resources_between_families() {
        use vk::BufferUsageFlags as BU;
        use vk::ImageUsageFlags as IU;
        use vk::MemoryPropertyFlags as M;
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        let q = dev.queues;
        if !q.compute_apart() {
            eprintln!("SKIPPED (VICTORY_VK_QUEUE_MODE is not async_compute)");
            return;
        }
        let d = &dev.device;
        if !std::ptr::eq(
            d.fp_v1_3().cmd_pipeline_barrier2 as *const (),
            barrier2 as *const (),
        ) {
            // The guard wraps the process's first device (the game has one);
            // an earlier test made another. Run this test alone.
            eprintln!("SKIPPED (this device is not the guarded one: run the test alone)");
            return;
        }
        let host = dev
            .buffer(4096, BU::TRANSFER_DST, M::HOST_VISIBLE | M::HOST_COHERENT)
            .unwrap();
        let card = dev
            .buffer(
                4096,
                BU::TRANSFER_SRC | BU::TRANSFER_DST | BU::STORAGE_BUFFER,
                M::DEVICE_LOCAL,
            )
            .unwrap();
        let mut owned = Vec::new();
        let mut image = |format: vk::Format, usage: IU| -> vk::Image {
            let mut fams = [0u32; 3];
            let ci = dev.share_image(
                vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width: 4,
                        height: 4,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(usage)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                &mut fams,
            );
            assert_eq!(ci.sharing_mode, vk::SharingMode::CONCURRENT);
            // SAFETY: valid create info; memory bound below; freed at the end.
            unsafe {
                let img = d.create_image(&ci, None).unwrap();
                let req = d.get_image_memory_requirements(img);
                let ty = dev
                    .memory_type(req.memory_type_bits, M::DEVICE_LOCAL)
                    .unwrap();
                let mem = d
                    .allocate_memory(
                        &vk::MemoryAllocateInfo::default()
                            .allocation_size(req.size)
                            .memory_type_index(ty),
                        None,
                    )
                    .unwrap();
                d.bind_image_memory(img, mem, 0).unwrap();
                owned.push((img, mem));
                img
            }
        };
        let color = image(
            vk::Format::R32_UINT,
            IU::STORAGE | IU::TRANSFER_SRC | IU::TRANSFER_DST | IU::COLOR_ATTACHMENT,
        );
        let depth = image(
            vk::Format::D32_SFLOAT,
            IU::DEPTH_STENCIL_ATTACHMENT | IU::TRANSFER_SRC | IU::TRANSFER_DST,
        );
        let range = |aspect| {
            vk::ImageSubresourceRange::default()
                .aspect_mask(aspect)
                .level_count(1)
                .layer_count(1)
        };
        // SAFETY: our pools, buffers, images and semaphore, used here only
        // (the test threads are one: gpu-test.sh); everything is waited for
        // before it is destroyed.
        unsafe {
            let pool = |family| {
                d.create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(family),
                    None,
                )
                .unwrap()
            };
            let (gpool, cpool) = (pool(q.family), pool(q.compute_family));
            let cb = |p| {
                d.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(p)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .unwrap()[0]
            };
            let (g1, c1, g2) = (cb(gpool), cb(cpool), cb(gpool));
            assert!(is_compute(c1), "a compute-family pool's buffer is known");
            assert!(!is_compute(g1) && !is_compute(g2));
            let before = COUNTERS.each_ref().map(|c| c.load(Ordering::Relaxed));
            let mut tci = vk::SemaphoreTypeCreateInfo::default()
                .semaphore_type(vk::SemaphoreType::TIMELINE)
                .initial_value(0);
            let sem = d
                .create_semaphore(
                    &vk::SemaphoreCreateInfo::default().push_next(&mut tci),
                    None,
                )
                .unwrap();
            let qp = d
                .create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(1),
                    None,
                )
                .unwrap();
            let begin = |c| {
                d.begin_command_buffer(c, &vk::CommandBufferBeginInfo::default())
                    .unwrap()
            };
            let mem_bar = |c, ss, sa, ds, da| {
                let mb = [vk::MemoryBarrier2::default()
                    .src_stage_mask(ss)
                    .src_access_mask(sa)
                    .dst_stage_mask(ds)
                    .dst_access_mask(da)];
                d.cmd_pipeline_barrier2(c, &vk::DependencyInfo::default().memory_barriers(&mb));
            };
            // Graphics: the images to GENERAL and filled, the buffer filled.
            begin(g1);
            let to_general = [color, depth].map(|img| {
                let aspect = if img == depth {
                    vk::ImageAspectFlags::DEPTH
                } else {
                    vk::ImageAspectFlags::COLOR
                };
                vk::ImageMemoryBarrier2::default()
                    .dst_stage_mask(S::CLEAR)
                    .dst_access_mask(A::TRANSFER_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .image(img)
                    .subresource_range(range(aspect))
            });
            d.cmd_pipeline_barrier2(
                g1,
                &vk::DependencyInfo::default().image_memory_barriers(&to_general),
            );
            d.cmd_clear_color_image(
                g1,
                color,
                vk::ImageLayout::GENERAL,
                &vk::ClearColorValue {
                    uint32: [5, 0, 0, 0],
                },
                &[range(vk::ImageAspectFlags::COLOR)],
            );
            d.cmd_clear_depth_stencil_image(
                g1,
                depth,
                vk::ImageLayout::GENERAL,
                &vk::ClearDepthStencilValue {
                    depth: 0.25,
                    stencil: 0,
                },
                &[range(vk::ImageAspectFlags::DEPTH)],
            );
            d.cmd_fill_buffer(g1, card.buffer, 0, 4096, 7);
            mem_bar(
                g1,
                S::CLEAR | S::COPY,
                A::TRANSFER_WRITE,
                S::ALL_COMMANDS,
                A::MEMORY_READ,
            );
            d.end_command_buffer(g1).unwrap();
            // Compute family: graphics stages and accesses everywhere (the
            // guard cleans them), a timestamp at a graphics stage, reads of
            // both images, a fill.
            begin(c1);
            d.cmd_reset_query_pool(c1, qp, 0, 1);
            mem_bar(
                c1,
                S::FRAGMENT_SHADER | S::COLOR_ATTACHMENT_OUTPUT | S::CLEAR | S::LATE_FRAGMENT_TESTS,
                A::COLOR_ATTACHMENT_WRITE | A::DEPTH_STENCIL_ATTACHMENT_WRITE | A::TRANSFER_WRITE,
                S::ALL_GRAPHICS | S::COPY | S::VERTEX_SHADER,
                A::INDEX_READ | A::SHADER_READ | A::TRANSFER_READ | A::INDIRECT_COMMAND_READ,
            );
            let img_bar = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS)
                .src_access_mask(A::DEPTH_STENCIL_ATTACHMENT_WRITE)
                .dst_stage_mask(S::FRAGMENT_SHADER | S::COPY)
                .dst_access_mask(A::SHADER_SAMPLED_READ | A::TRANSFER_READ)
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .image(depth)
                .subresource_range(range(vk::ImageAspectFlags::DEPTH))];
            let buf_bar = [vk::BufferMemoryBarrier2::default()
                .src_stage_mask(S::VERTEX_INPUT)
                .src_access_mask(A::VERTEX_ATTRIBUTE_READ)
                .dst_stage_mask(S::COPY | S::FRAGMENT_SHADER)
                .dst_access_mask(A::TRANSFER_WRITE | A::SHADER_WRITE)
                .buffer(card.buffer)
                .size(vk::WHOLE_SIZE)];
            d.cmd_pipeline_barrier2(
                c1,
                &vk::DependencyInfo::default()
                    .image_memory_barriers(&img_bar)
                    .buffer_memory_barriers(&buf_bar),
            );
            d.cmd_write_timestamp2(c1, S::FRAGMENT_SHADER, qp, 0);
            let region = |aspect, at: u64| {
                [vk::BufferImageCopy::default()
                    .buffer_offset(at)
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(aspect)
                            .layer_count(1),
                    )
                    .image_extent(vk::Extent3D {
                        width: 1,
                        height: 1,
                        depth: 1,
                    })]
            };
            d.cmd_copy_image_to_buffer(
                c1,
                color,
                vk::ImageLayout::GENERAL,
                card.buffer,
                &region(vk::ImageAspectFlags::COLOR, 1024),
            );
            // (A depth copy is graphics-only: VUID-vkCmdCopyImageToBuffer-
            // commandBuffer-10216. The depth image is read back on g2.)
            d.cmd_fill_buffer(c1, card.buffer, 3072, 4, 9);
            mem_bar(
                c1,
                S::COPY | S::CLEAR,
                A::TRANSFER_WRITE,
                S::COLOR_ATTACHMENT_OUTPUT | S::ALL_COMMANDS,
                A::COLOR_ATTACHMENT_READ | A::MEMORY_READ,
            );
            d.end_command_buffer(c1).unwrap();
            // Graphics again: everything to the host.
            begin(g2);
            d.cmd_copy_image_to_buffer(
                g2,
                depth,
                vk::ImageLayout::GENERAL,
                card.buffer,
                &region(vk::ImageAspectFlags::DEPTH, 2048),
            );
            mem_bar(g2, S::COPY, A::TRANSFER_WRITE, S::COPY, A::TRANSFER_READ);
            d.cmd_copy_buffer(
                g2,
                card.buffer,
                host.buffer,
                &[vk::BufferCopy::default().size(4096)],
            );
            dev.host_read_barrier(g2);
            d.end_command_buffer(g2).unwrap();
            let submit = |queue, c, wait: u64, signal: u64| {
                let waits = [vk::SemaphoreSubmitInfo::default()
                    .semaphore(sem)
                    .value(wait)
                    .stage_mask(S::ALL_COMMANDS)];
                let signals = [vk::SemaphoreSubmitInfo::default()
                    .semaphore(sem)
                    .value(signal)
                    .stage_mask(S::ALL_COMMANDS)];
                let cbs = [vk::CommandBufferSubmitInfo::default().command_buffer(c)];
                let info = [vk::SubmitInfo2::default()
                    .wait_semaphore_infos(if wait == 0 { &[] } else { &waits })
                    .command_buffer_infos(&cbs)
                    .signal_semaphore_infos(&signals)];
                d.queue_submit2(queue, &info, vk::Fence::null()).unwrap();
            };
            submit(q.graphics, g1, 0, 1);
            {
                let _cq = dev.compute_queue.lock().unwrap();
                submit(q.compute, c1, 1, 2);
            }
            submit(q.graphics, g2, 2, 3);
            let sems = [sem];
            let vals = [3u64];
            d.wait_semaphores(
                &vk::SemaphoreWaitInfo::default()
                    .semaphores(&sems)
                    .values(&vals),
                5_000_000_000,
            )
            .unwrap();
            let words = std::slice::from_raw_parts(host.mapped.cast::<u32>(), 1024);
            assert_eq!(words[0], 7, "graphics' fill seen after the compute queue");
            assert_eq!(words[256], 5, "the colour image read on the compute queue");
            assert_eq!(
                f32::from_bits(words[512]),
                0.25,
                "the depth image read there"
            );
            assert_eq!(words[768], 9, "the compute queue's fill seen by graphics");
            let after = COUNTERS.each_ref().map(|c| c.load(Ordering::Relaxed));
            assert!(after[1] >= before[1] + 3, "the guard cleaned the barriers");
            assert!(after[2] > before[2], "and the timestamp's stage");
            d.destroy_query_pool(qp, None);
            d.destroy_semaphore(sem, None);
            d.destroy_command_pool(gpool, None);
            d.destroy_command_pool(cpool, None);
            assert!(!is_compute(c1), "a destroyed pool's buffers are forgotten");
            for (img, mem) in owned {
                d.destroy_image(img, None);
                d.free_memory(mem, None);
            }
        }
        dev.free(&host);
        dev.free(&card);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_cpu_cq_table_inserts_and_forgets() {
        insert(0x1234_5670);
        insert(0x1234_5670 + (1 << 19)); // likely the same home
        remove(0x1234_5670);
        let mut i = home(0x1234_5670 + (1 << 19));
        let mut found = false;
        for _ in 0..CAP {
            let v = TABLE[i].load(Ordering::Relaxed);
            if v == 0x1234_5670 + (1 << 19) {
                found = true;
                break;
            }
            if v == EMPTY {
                break;
            }
            i = (i + 1) & (CAP - 1);
        }
        assert!(found, "a removal keeps later entries of the chain");
        remove(0x1234_5670 + (1 << 19));
    }
}
