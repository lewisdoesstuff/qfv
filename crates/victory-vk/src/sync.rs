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

/// The title's `D3D12_RESOURCE_STATES` bits (D3D12.X; the values are
/// desktop d3d12.h's: GDK `GXDK/gameKit/Include/Scarlett/d3d12_xs.h`,
/// `D3D12_RESOURCE_STATES`). Pinned by `vk_cpu_states_are_the_headers`.
pub mod state {
    pub const COMMON: u32 = 0;
    pub const VERTEX_AND_CONSTANT_BUFFER: u32 = 0x1;
    pub const INDEX_BUFFER: u32 = 0x2;
    pub const RENDER_TARGET: u32 = 0x4;
    pub const UNORDERED_ACCESS: u32 = 0x8;
    pub const DEPTH_WRITE: u32 = 0x10;
    pub const DEPTH_READ: u32 = 0x20;
    pub const NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;
    pub const PIXEL_SHADER_RESOURCE: u32 = 0x80;
    pub const STREAM_OUT: u32 = 0x100;
    pub const INDIRECT_ARGUMENT: u32 = 0x200;
    pub const COPY_DEST: u32 = 0x400;
    pub const COPY_SOURCE: u32 = 0x800;
    pub const RESOLVE_DEST: u32 = 0x1000;
    pub const RESOLVE_SOURCE: u32 = 0x2000;
    pub const PRESENT: u32 = 0x10_0000;
    pub const RAYTRACING_ACCELERATION_STRUCTURE: u32 = 0x40_0000;
    pub const SHADING_RATE_SOURCE: u32 = 0x100_0000;
}

/// Every shader stage a barrier can name without a feature check (mesh and
/// task are inside `PRE_RASTERIZATION_SHADERS`).
const SHADERS: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::from_raw(
    vk::PipelineStageFlags2::PRE_RASTERIZATION_SHADERS.as_raw()
        | vk::PipelineStageFlags2::FRAGMENT_SHADER.as_raw()
        | vk::PipelineStageFlags2::COMPUTE_SHADER.as_raw(),
);

/// The stages and accesses of a D3D12 state: the reads and writes it
/// allows. `COMMON` (and anything unknown) is every stage, every access.
pub fn state_scope(s: u32) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    if s == state::COMMON || s == state::PRESENT {
        return (S::ALL_COMMANDS, A::MEMORY_READ | A::MEMORY_WRITE);
    }
    let mut st = S::NONE;
    let mut ac = A::NONE;
    let mut rest = s;
    let mut on = |bit: u32, stages: S, access: A| {
        if s & bit != 0 {
            st |= stages;
            ac |= access;
            rest &= !bit;
        }
    };
    on(
        state::VERTEX_AND_CONSTANT_BUFFER,
        S::VERTEX_ATTRIBUTE_INPUT | SHADERS,
        A::VERTEX_ATTRIBUTE_READ | A::UNIFORM_READ | A::SHADER_READ,
    );
    on(state::INDEX_BUFFER, S::INDEX_INPUT, A::INDEX_READ);
    on(
        state::RENDER_TARGET,
        S::COLOR_ATTACHMENT_OUTPUT,
        A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE,
    );
    on(
        state::UNORDERED_ACCESS,
        SHADERS | S::CLEAR,
        A::SHADER_READ | A::SHADER_WRITE | A::TRANSFER_WRITE,
    );
    on(
        state::DEPTH_WRITE,
        S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS | S::CLEAR,
        A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE | A::TRANSFER_WRITE,
    );
    on(
        state::DEPTH_READ,
        S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
        A::DEPTH_STENCIL_ATTACHMENT_READ,
    );
    on(
        state::NON_PIXEL_SHADER_RESOURCE,
        S::PRE_RASTERIZATION_SHADERS | S::COMPUTE_SHADER,
        A::SHADER_READ,
    );
    on(
        state::PIXEL_SHADER_RESOURCE,
        S::FRAGMENT_SHADER,
        A::SHADER_READ,
    );
    on(
        state::INDIRECT_ARGUMENT,
        S::DRAW_INDIRECT | S::COMPUTE_SHADER,
        A::INDIRECT_COMMAND_READ | A::SHADER_READ,
    );
    on(state::COPY_DEST, S::COPY | S::CLEAR, A::TRANSFER_WRITE);
    on(state::COPY_SOURCE, S::COPY, A::TRANSFER_READ);
    // Resolves are copies or compute (formats the card can't resolve).
    on(
        state::RESOLVE_DEST,
        S::RESOLVE | S::COPY | S::COMPUTE_SHADER,
        A::TRANSFER_WRITE | A::SHADER_WRITE,
    );
    on(
        state::RESOLVE_SOURCE,
        S::RESOLVE | S::COPY | S::COMPUTE_SHADER,
        A::TRANSFER_READ | A::SHADER_READ,
    );
    on(
        state::RAYTRACING_ACCELERATION_STRUCTURE,
        S::ACCELERATION_STRUCTURE_BUILD_KHR | SHADERS,
        A::ACCELERATION_STRUCTURE_READ_KHR | A::ACCELERATION_STRUCTURE_WRITE_KHR,
    );
    on(
        state::SHADING_RATE_SOURCE,
        S::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR,
        A::FRAGMENT_SHADING_RATE_ATTACHMENT_READ_KHR,
    );
    if rest != 0 {
        // STREAM_OUT, video and unknown bits: not narrowed.
        return (S::ALL_COMMANDS, A::MEMORY_READ | A::MEMORY_WRITE);
    }
    (st, ac)
}

/// The write accesses in `a` (only writes need making available).
fn writes(a: vk::AccessFlags2) -> vk::AccessFlags2 {
    use vk::AccessFlags2 as A;
    a & (A::SHADER_WRITE
        | A::COLOR_ATTACHMENT_WRITE
        | A::DEPTH_STENCIL_ATTACHMENT_WRITE
        | A::TRANSFER_WRITE
        | A::MEMORY_WRITE
        | A::ACCELERATION_STRUCTURE_WRITE_KHR)
}

/// Per-list dependency tracking (which stages last wrote, for narrow masks).
///
/// Task 3 (12-02): every barrier of one call becomes one global
/// `VkMemoryBarrier2`, its source the union of the `before` states' writes
/// and its destination the union of the `after` states. Images rest in
/// `GENERAL`, so there are no layout changes; buffers are stateless. Narrowed
/// from the D3D12 states ([`state_scope`]); a UAV barrier is shader writes
/// to shader reads and writes; aliasing and enhanced (`Global`) barriers are
/// full barriers for now (vk-lead: the enhanced-barrier mapping).
#[derive(Debug, Default)]
pub struct Tracker {
    /// Barriers recorded (for the list's counters).
    pub recorded: u32,
}

impl Tracker {
    pub fn new() -> Tracker {
        Tracker::default()
    }

    /// The dependency `b` needs: (source stages, source writes,
    /// destination stages, destination accesses). `None` when it needs none
    /// (a read-to-read transition).
    pub fn dependency(
        b: &[ConsoleBarrier],
    ) -> Option<(
        vk::PipelineStageFlags2,
        vk::AccessFlags2,
        vk::PipelineStageFlags2,
        vk::AccessFlags2,
    )> {
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        let (mut ss, mut sa, mut ds, mut da) = (S::NONE, A::NONE, S::NONE, A::NONE);
        for x in b {
            let (s0, a0, s1, a1) = match *x {
                ConsoleBarrier::Transition { before, after, .. } => {
                    let (s0, a0) = state_scope(before);
                    let (s1, a1) = state_scope(after);
                    (s0, writes(a0), s1, a1)
                }
                ConsoleBarrier::Uav { .. } => (
                    SHADERS | S::CLEAR,
                    A::SHADER_WRITE | A::TRANSFER_WRITE,
                    SHADERS | S::CLEAR,
                    A::SHADER_READ | A::SHADER_WRITE | A::TRANSFER_WRITE,
                ),
                ConsoleBarrier::Aliasing { .. } | ConsoleBarrier::Global { .. } => (
                    S::ALL_COMMANDS,
                    A::MEMORY_WRITE,
                    S::ALL_COMMANDS,
                    A::MEMORY_READ | A::MEMORY_WRITE,
                ),
            };
            // A read-only source needs only an execution dependency.
            ss |= s0;
            sa |= a0;
            ds |= s1;
            da |= a1;
        }
        if sa.is_empty() {
            // Reads before: nothing to make available. Reads after a read
            // need no barrier at all (D3D12 read-to-read is a no-op).
            return None;
        }
        Some((ss, sa, ds, da))
    }

    /// Records the title's barriers on `cb`.
    pub fn barrier(&mut self, dev: &ash::Device, cb: vk::CommandBuffer, b: &[ConsoleBarrier]) {
        let Some((ss, sa, ds, da)) = Tracker::dependency(b) else {
            return;
        };
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(ss)
            .src_access_mask(sa)
            .dst_stage_mask(ds)
            .dst_access_mask(da)];
        // SAFETY: `cb` is recording (the caller's contract); the barrier names
        // stages every device has (mesh/task through PRE_RASTERIZATION_SHADERS).
        unsafe {
            dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb))
        };
        self.recorded += 1;
    }
}

#[derive(Debug)]
enum PreludeItem {
    Image {
        image: vk::Image,
        aspect: vk::ImageAspectFlags,
        zero: bool,
    },
    BufferZero {
        buffer: vk::Buffer,
        offset: u64,
        len: u64,
    },
}

/// Images made since the last submission: their one `UNDEFINED → GENERAL`
/// transition and zero fill, recorded before the submission's lists.
///
/// Task 3 (12-02): a mutex-guarded list, drained by [`Prelude::record`]. A
/// zeroed image must have a clearable format (not block-compressed: those
/// are filled by their upload). Buffer zero ranges are 4-byte aligned.
#[derive(Debug, Default)]
pub struct Prelude {
    items: std::sync::Mutex<Vec<PreludeItem>>,
}

impl Prelude {
    pub fn add_image(&self, image: vk::Image, aspect: vk::ImageAspectFlags, zero: bool) {
        self.items
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(PreludeItem::Image {
                image,
                aspect,
                zero,
            });
    }

    pub fn add_buffer_zero(&self, buffer: vk::Buffer, offset: u64, len: u64) {
        debug_assert!(offset % 4 == 0 && len % 4 == 0, "fill ranges are dwords");
        self.items
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(PreludeItem::BufferZero {
                buffer,
                offset,
                len,
            });
    }

    /// Images and fills waiting for the next submission.
    pub fn pending(&self) -> usize {
        self.items.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// Records everything added so far into `cb` (and forgets it): the
    /// transitions, the zero fills, then one dependency making them visible
    /// to every later command.
    pub fn record(&self, dev: &ash::Device, cb: vk::CommandBuffer) {
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        let items = std::mem::take(&mut *self.items.lock().unwrap_or_else(|e| e.into_inner()));
        if items.is_empty() {
            return;
        }
        let range = |aspect| {
            vk::ImageSubresourceRange::default()
                .aspect_mask(aspect)
                .level_count(vk::REMAINING_MIP_LEVELS)
                .layer_count(vk::REMAINING_ARRAY_LAYERS)
        };
        let to_general: Vec<_> = items
            .iter()
            .filter_map(|i| match *i {
                PreludeItem::Image { image, aspect, .. } => Some(
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(S::NONE)
                        .src_access_mask(A::NONE)
                        .dst_stage_mask(S::CLEAR | S::ALL_COMMANDS)
                        .dst_access_mask(A::TRANSFER_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .image(image)
                        .subresource_range(range(aspect)),
                ),
                PreludeItem::BufferZero { .. } => None,
            })
            .collect();
        // SAFETY: `cb` is recording (the caller's contract); every image and
        // buffer here was just made and is alive until this submission ends
        // (the creator retires through `Retire`, after this epoch).
        unsafe {
            if !to_general.is_empty() {
                dev.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_general),
                );
            }
            for i in &items {
                match *i {
                    PreludeItem::Image {
                        image,
                        aspect,
                        zero: true,
                    } => {
                        if aspect
                            .intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
                        {
                            dev.cmd_clear_depth_stencil_image(
                                cb,
                                image,
                                vk::ImageLayout::GENERAL,
                                &vk::ClearDepthStencilValue::default(),
                                &[range(aspect)],
                            );
                        } else {
                            dev.cmd_clear_color_image(
                                cb,
                                image,
                                vk::ImageLayout::GENERAL,
                                &vk::ClearColorValue::default(),
                                &[range(aspect)],
                            );
                        }
                    }
                    PreludeItem::Image { .. } => {}
                    PreludeItem::BufferZero {
                        buffer,
                        offset,
                        len,
                    } => dev.cmd_fill_buffer(cb, buffer, offset, len, 0),
                }
            }
            let mb = [vk::MemoryBarrier2::default()
                .src_stage_mask(S::CLEAR | S::ALL_TRANSFER)
                .src_access_mask(A::TRANSFER_WRITE)
                .dst_stage_mask(S::ALL_COMMANDS)
                .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)];
            dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb));
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;

    #[test]
    fn vk_cpu_states_are_the_headers() {
        // GDK GXDK/gameKit/Include/Scarlett/d3d12_xs.h, D3D12_RESOURCE_STATES.
        let want = [
            (state::COMMON, 0),
            (state::VERTEX_AND_CONSTANT_BUFFER, 0x1),
            (state::INDEX_BUFFER, 0x2),
            (state::RENDER_TARGET, 0x4),
            (state::UNORDERED_ACCESS, 0x8),
            (state::DEPTH_WRITE, 0x10),
            (state::DEPTH_READ, 0x20),
            (state::NON_PIXEL_SHADER_RESOURCE, 0x40),
            (state::PIXEL_SHADER_RESOURCE, 0x80),
            (state::STREAM_OUT, 0x100),
            (state::INDIRECT_ARGUMENT, 0x200),
            (state::COPY_DEST, 0x400),
            (state::COPY_SOURCE, 0x800),
            (state::RESOLVE_DEST, 0x1000),
            (state::RESOLVE_SOURCE, 0x2000),
            (state::PRESENT, 0x10_0000),
            (state::RAYTRACING_ACCELERATION_STRUCTURE, 0x40_0000),
            (state::SHADING_RATE_SOURCE, 0x100_0000),
        ];
        for (got, w) in want {
            assert_eq!(got, w);
        }
    }

    fn t(before: u32, after: u32) -> ConsoleBarrier {
        ConsoleBarrier::Transition {
            image: None,
            buffer: None,
            subresource: 0,
            before,
            after,
        }
    }

    #[test]
    fn vk_cpu_barriers_are_narrowed_from_the_states() {
        // RT -> PS resource: colour writes to fragment reads, nothing else.
        let (ss, sa, ds, da) =
            Tracker::dependency(&[t(state::RENDER_TARGET, state::PIXEL_SHADER_RESOURCE)]).unwrap();
        assert_eq!(
            (ss, sa),
            (S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_WRITE)
        );
        assert_eq!((ds, da), (S::FRAGMENT_SHADER, A::SHADER_READ));
        // Copy dest -> vertex/constant + index (GENERIC_READ-like): never ALL_COMMANDS.
        let (ss, sa, ds, _) = Tracker::dependency(&[t(
            state::COPY_DEST,
            state::VERTEX_AND_CONSTANT_BUFFER | state::INDEX_BUFFER,
        )])
        .unwrap();
        assert_eq!(sa, A::TRANSFER_WRITE);
        assert!(!ss.contains(S::ALL_COMMANDS) && !ds.contains(S::ALL_COMMANDS));
        assert!(ds.contains(S::INDEX_INPUT | S::VERTEX_ATTRIBUTE_INPUT));
        // Read -> read needs no barrier (D3D12 allows it as a no-op).
        assert_eq!(
            Tracker::dependency(&[t(state::PIXEL_SHADER_RESOURCE, state::COPY_SOURCE)]),
            None
        );
        // Several barriers in one call merge into one dependency.
        let (_, sa, ds, _) = Tracker::dependency(&[
            t(state::UNORDERED_ACCESS, state::INDIRECT_ARGUMENT),
            t(state::DEPTH_WRITE, state::DEPTH_READ),
        ])
        .unwrap();
        assert!(sa.contains(A::SHADER_WRITE | A::DEPTH_STENCIL_ATTACHMENT_WRITE));
        assert!(ds.contains(S::DRAW_INDIRECT | S::EARLY_FRAGMENT_TESTS));
        // UAV barrier: shader writes to shader reads and writes.
        let (ss, sa, ds, da) = Tracker::dependency(&[ConsoleBarrier::Uav {
            image: None,
            buffer: None,
        }])
        .unwrap();
        assert!(ss.contains(S::COMPUTE_SHADER) && sa.contains(A::SHADER_WRITE));
        assert!(ds.contains(S::FRAGMENT_SHADER) && da.contains(A::SHADER_READ | A::SHADER_WRITE));
        // COMMON and unknown bits are the full barrier.
        let (ss, ..) = Tracker::dependency(&[t(state::COMMON, state::COPY_SOURCE)]).unwrap();
        assert_eq!(ss, S::ALL_COMMANDS);
        let (ss, ..) = Tracker::dependency(&[t(state::STREAM_OUT, state::COPY_SOURCE)]).unwrap();
        assert_eq!(ss, S::ALL_COMMANDS);
    }

    #[test]
    fn vk_gpu_prelude_zeroes_and_tracker_barriers_are_vvl_clean() {
        // Images made this submission: UNDEFINED -> GENERAL and zero, then the
        // title's barriers; the zeroes read back. Nothing for VVL to say.
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        let d = &dev.device;
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let make = |format, usage| {
            let ci = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D {
                    width: 4,
                    height: 4,
                    depth: 1,
                })
                .mip_levels(2)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .usage(
                    usage | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC,
                );
            // SAFETY: valid create info; freed below.
            unsafe {
                let image = d.create_image(&ci, None).unwrap();
                let req = d.get_image_memory_requirements(image);
                let ty = dev
                    .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                    .unwrap();
                let memory = d
                    .allocate_memory(
                        &vk::MemoryAllocateInfo::default()
                            .allocation_size(req.size)
                            .memory_type_index(ty),
                        None,
                    )
                    .unwrap();
                d.bind_image_memory(image, memory, 0).unwrap();
                (image, memory)
            }
        };
        let colour = make(
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
        );
        let depth = make(
            vk::Format::D32_SFLOAT,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        );
        let buf = dev
            .buffer(
                256,
                vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC,
                host,
            )
            .unwrap();
        buf.words().fill(0xFFFF_FFFF);
        let back = dev
            .buffer(64, vk::BufferUsageFlags::TRANSFER_DST, host)
            .unwrap();
        back.words().fill(0xFFFF_FFFF);

        let prelude = Prelude::default();
        prelude.add_image(colour.0, vk::ImageAspectFlags::COLOR, true);
        prelude.add_image(depth.0, vk::ImageAspectFlags::DEPTH, true);
        prelude.add_buffer_zero(buf.buffer, 64, 128);
        assert_eq!(prelude.pending(), 3);
        let mut tracker = Tracker::new();
        dev.once(|cb| {
            prelude.record(d, cb);
            tracker.barrier(
                d,
                cb,
                &[
                    t(state::RENDER_TARGET, state::PIXEL_SHADER_RESOURCE),
                    t(state::COPY_DEST, state::COPY_SOURCE),
                ],
            );
            tracker.barrier(
                d,
                cb,
                &[t(state::PIXEL_SHADER_RESOURCE, state::COPY_SOURCE)],
            );
            let r = [vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D {
                    width: 4,
                    height: 4,
                    depth: 1,
                })];
            // SAFETY: recording; everything lives until `once` waits.
            unsafe {
                d.cmd_copy_image_to_buffer(cb, colour.0, vk::ImageLayout::GENERAL, back.buffer, &r)
            };
            dev.host_read_barrier(cb);
        })
        .unwrap();
        assert_eq!(prelude.pending(), 0, "record drains the prelude");
        assert_eq!(tracker.recorded, 1, "read -> read records nothing");
        assert_eq!(back.words()[..16], [0; 16], "the colour image reads zero");
        let w = buf.words();
        assert!(w[..16].iter().all(|&x| x == 0xFFFF_FFFF), "before the fill");
        assert!(w[16..48].iter().all(|&x| x == 0), "the zeroed range");
        assert!(w[48..].iter().all(|&x| x == 0xFFFF_FFFF), "after the fill");
        // A second record with nothing added records nothing.
        dev.once(|cb| prelude.record(d, cb)).unwrap();
        // SAFETY: idle; ours.
        unsafe {
            for (image, memory) in [colour, depth] {
                d.destroy_image(image, None);
                d.free_memory(memory, None);
            }
        }
        dev.free(&buf);
        dev.free(&back);
        k.vvl_check().unwrap();
    }
}
