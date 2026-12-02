//! vk_list: direct recording. A title list records straight into
//! `VkCommandBuffer`s on the thread that calls the title's list methods.
//!
//! - **Command memory** comes from a [`CmdArena`] (a `VkCommandPool` plus
//!   its buffers) checked out for the recording, carried by [`Recorded`]
//!   through submission, and handed back by the retire queue. The next owner
//!   resets the pool on its own thread: no pool is ever touched by two
//!   threads (review C4a); the arena count is bounded by lists in flight (L21).
//! - **Segments.** A console memory-value wait ends a segment and starts
//!   the next ([`Recorder::wait_value`]). A new command buffer starts with no
//!   state, so the recorder **shadows every bound state** (pipeline, heaps,
//!   push block, dynamic state, vertex/index buffers, targets) and re-emits
//!   it at the start of each segment (review C4b). An open render pass
//!   resumes with `LOAD`.
//! - **Barriers** go through [`crate::sync::Tracker`] (vk-lead).
//! - The frontend translates title addresses (`addr`), descriptors (`desc`)
//!   and programs (`shader::pipeline`) before calling; this module only records.
//! - **What the list touches** (S4, re-review 2 C-new-2.5): the recorder
//!   sees Vulkan buffers and device addresses, never title ranges, and
//!   nothing of heap UAVs. So the frontend, which knows the title ranges,
//!   tells it: [`Recorder::note_named`] for every title range a call names
//!   (root, vertex, index, copy, indirect, and the declared ranges of heap
//!   views it binds) and [`Recorder::note_gpu_write`] for every range the
//!   list may write (UAVs as declared, copy and render destinations).
//!   Every written range must also be named (S3: an unbacked page written
//!   by the card would be the shared zero page); `finish` adds them.
//! - **Value writes** (`write32`/`write64`) are one aligned store by a tiny
//!   compute dispatch of the [`ValueWriter`] helper (vk-lead), so a 64-bit
//!   value is never seen torn; the recorder saves and restores the compute
//!   pipeline and push block around it and suspends/resumes an open render
//!   pass (`LOAD`).
//!
//! Packages: WP-09 (Sonnet: recorder, arenas, segments); WP-10 ([`indirect`]:
//! vk-lead contract and clamp shader, Haiku the five signatures); queries
//! call into [`crate::query`] (WP-18).

pub mod indirect;
mod programs;

use ash::vk;

use crate::error::Result;
use crate::mem::staging::Ticket;
use crate::shader::dxil::Stage;
use crate::shader::pipeline::Pipeline;
use crate::sync::{ConsoleBarrier, Tracker};

pub use indirect::{ClampEntry, Indirect};

/// Graphics or compute root (the title has both per list).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bind {
    Graphics,
    Compute,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorTarget {
    pub view: vk::ImageView,
    pub image: vk::Image,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
    /// Array layers the view covers (`SV_RenderTargetArrayIndex`; 1 usually).
    pub layers: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DepthTarget {
    pub view: vk::ImageView,
    pub image: vk::Image,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
    pub layers: u32,
    pub read_only: bool,
}

/// A console memory-value wait (`wait_value` / `wait_value64`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValueWait {
    pub address: u64,
    pub comparison: u32,
    pub reference: u64,
    /// 64-bit compare (`wait_value64`); else the low 32 bits (L25).
    pub wide: bool,
}

/// A console memory-value write (`write32` / `write64`): the producer side
/// of [`ValueWait`]. Submission matches known writes to waits (by title
/// `address`) and turns the wait into a timeline wait on the writer's queue
/// (review C1d).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValueWrite {
    /// Title address (what waits name).
    pub address: u64,
    /// Where the card stores it (the frontend's `addr` resolve).
    pub gpu: vk::DeviceAddress,
    pub value: u64,
    pub wide: bool,
}

/// The helper compute pipeline for value writes (and the title-fence
/// stores of `submit`): one invocation, one aligned 32/64-bit store
/// through a device address, made once per device. Owner: vk-lead.
pub struct ValueWriter {
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
}

/// Bytes of [`ValueWriter`]'s push block: address (u64), value (u64),
/// wide (u32), padded to 8.
const VALUE_PUSH: u32 = 24;

impl ValueWriter {
    /// The pipeline (`programs::VALUE_WRITE`) and its layout: no sets, one
    /// compute push range of [`VALUE_PUSH`] bytes. Made with
    /// `DESCRIPTOR_BUFFER_EXT`, so it binds while the heaps are bound.
    pub fn new(dev: &crate::device::Device) -> Result<ValueWriter> {
        use crate::error::Error;
        let d = &dev.device;
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(VALUE_PUSH)];
        // SAFETY: valid create info; destroyed by `destroy`.
        let layout = unsafe {
            d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push),
                None,
            )
        }
        .map_err(|r| Error::vk("vkCreatePipelineLayout (value writer)", r))?;
        // SAFETY: SPIR-V checked by spirv-val (programs.rs).
        let module = unsafe {
            d.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(programs::VALUE_WRITE),
                None,
            )
        };
        let module = match module {
            Ok(m) => m,
            Err(r) => {
                // SAFETY: ours, unused.
                unsafe { d.destroy_pipeline_layout(layout, None) };
                return Err(Error::vk("vkCreateShaderModule (value writer)", r));
            }
        };
        let ci = [vk::ComputePipelineCreateInfo::default()
            .flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT)
            .stage(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(c"main"),
            )
            .layout(layout)];
        // SAFETY: valid create info; the module is destroyed after.
        let made = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &ci, None) };
        // SAFETY: the pipeline (if made) holds what it needs.
        unsafe { d.destroy_shader_module(module, None) };
        match made {
            Ok(p) => Ok(ValueWriter {
                pipeline: p[0],
                layout,
            }),
            Err((_, r)) => {
                // SAFETY: ours, unused.
                unsafe { d.destroy_pipeline_layout(layout, None) };
                Err(Error::vk("vkCreateComputePipelines (value writer)", r))
            }
        }
    }

    /// Records the store on `cb` (compute bind point; the caller restores
    /// its own state, and orders the store against other commands with its
    /// barriers). `gpu` is 8-aligned when `wide`, else 4-aligned.
    pub fn record(
        &self,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        gpu: vk::DeviceAddress,
        value: u64,
        wide: bool,
    ) {
        debug_assert!(gpu % if wide { 8 } else { 4 } == 0, "unaligned value write");
        let mut push = [0u8; VALUE_PUSH as usize];
        push[..8].copy_from_slice(&gpu.to_le_bytes());
        push[8..16].copy_from_slice(&value.to_le_bytes());
        push[16..20].copy_from_slice(&u32::from(wide).to_le_bytes());
        // SAFETY: `cb` is recording outside a render pass (the caller's
        // contract); the pipeline and layout are ours and alive.
        unsafe {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            dev.cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
            dev.cmd_dispatch(cb, 1, 1, 1);
        }
    }

    pub fn destroy(self, dev: &crate::device::Device) {
        // SAFETY: ours; no recording that uses it is pending (the caller waited).
        unsafe {
            dev.device.destroy_pipeline(self.pipeline, None);
            dev.device.destroy_pipeline_layout(self.layout, None);
        }
    }
}

/// A finished segment.
#[derive(Debug)]
pub struct Segment {
    pub cb: vk::CommandBuffer,
    /// The wait before this segment (none for the first).
    pub wait: Option<ValueWait>,
    /// Value writes recorded in this segment, in order.
    pub writes: Vec<ValueWrite>,
}

/// Command memory for one recording (see the module notes).
pub struct CmdArena {
    pub pool: vk::CommandPool,
    // (implementation: WP-09: buffers handed out, free list)
}

/// The arenas of one device (owned by the backend; re-review 2 C-new-5):
/// free arenas wait here, unreset; the retire queue returns used ones.
pub struct CmdArenaPool {
    // (implementation: WP-09)
}

impl CmdArenaPool {
    pub fn new(dev: &crate::device::Device) -> CmdArenaPool {
        todo!("WP-09")
    }

    /// Takes a free arena (resetting its pool on this thread) or makes one.
    pub fn checkout(&self, dev: &crate::device::Device) -> Result<CmdArena> {
        todo!("WP-09")
    }

    /// An arena whose list has finished on the card (from the retire queue).
    pub fn give_back(&self, a: CmdArena) {
        todo!("WP-09")
    }

    /// (arenas made, arenas free).
    pub fn counts(&self) -> (usize, usize) {
        todo!("WP-09")
    }

    /// Destroys every arena (after a device wait; all must be back).
    pub fn destroy(self, dev: &crate::device::Device) {
        todo!("WP-09")
    }
}

/// A recorded list.
pub struct Recorded {
    pub segments: Vec<Segment>,
    /// Indirect arguments that need clamping, with where each may be clamped.
    pub clamps: Vec<ClampEntry>,
    /// Ranges the list's commands write (UAV, copy, render destinations), for
    /// `victory_mem::OwnershipTable::note_gpu_write` at submit.
    pub gpu_writes: Vec<victory_mem::Range>,
    /// Title ranges the list names (root, vertex, index, copy, indirect
    /// addresses, bound heap views), for `Engine::begin_submission`
    /// (naming-by-bound). Holds every `gpu_writes` range too.
    pub named: Vec<victory_mem::Range>,
    /// Staging-ring space the list uses, committed with the epoch at release.
    pub staged: Vec<Ticket>,
    /// The command memory, returned by the retire queue after the list ran.
    pub arena: CmdArena,
}

/// One title list being recorded.
///
/// **The push block** (spec, 12-02): user data and root views are kept per
/// (`Bind`, `Stage`) as the title sets them, in any order against
/// `set_pipeline` (D3D12 root arguments outlive a PSO change). At each
/// draw/dispatch whose block changed, the recorder lays them out by the
/// bound pipeline's [`crate::shader::pipeline::StagePush`] and pushes the
/// **whole** block (`Pipeline::push_bytes`, `ShaderStageFlags::ALL`), zeros
/// everywhere else (so every static base word is 0).
///
/// **Heaps** are bound with `heaps` after every pipeline-layout change and
/// at the start of every segment.
///
/// **Render passes** begin lazily at the first draw after `set_targets`
/// (`CLEAR` never: `LOAD`, store `STORE`), and end at anything that can't
/// be inside one (copies, dispatches, value writes, barriers, clears of
/// other images, the segment's end). They are begun again with `LOAD`.
pub struct Recorder {
    pub tracker: Tracker,
    // (implementation: WP-09: arena, current cb, shadowed state)
}

impl Recorder {
    pub fn begin(
        dev: &crate::device::Device,
        arenas: &std::sync::Arc<CmdArenaPool>,
        writer: &std::sync::Arc<ValueWriter>,
        heaps: crate::desc::HeapAddrs,
    ) -> Result<Recorder> {
        todo!("WP-09")
    }

    /// The frontend: the list names title range `r` (see the module notes).
    pub fn note_named(&mut self, r: victory_mem::Range) {
        todo!("WP-09")
    }

    /// The frontend: the list may write title range `r` (also named).
    pub fn note_gpu_write(&mut self, r: victory_mem::Range) {
        todo!("WP-09")
    }

    /// Keeps staging space alive until this list's epoch passes.
    pub fn hold(&mut self, t: Ticket) {
        todo!("WP-09")
    }

    /// The command buffer being recorded (for helpers that record directly:
    /// `tex`, `query`); the recorder's shadowed state is unchanged by them
    /// only if they restore what they bind.
    pub fn cb(&self) -> vk::CommandBuffer {
        todo!("WP-09")
    }

    pub fn set_pipeline(&mut self, p: &Pipeline) {
        todo!("WP-09")
    }

    /// User-data words of `stage` from `first` (each stage has its own part
    /// of the push block; review D2).
    pub fn set_user_data(&mut self, bind: Bind, stage: Stage, first: u32, words: &[u32]) {
        todo!("WP-09")
    }

    /// Root view `index` of `stage` (in `RootLayout::root_views` order) = `address`.
    pub fn set_root_view(
        &mut self,
        bind: Bind,
        stage: Stage,
        index: u32,
        address: vk::DeviceAddress,
    ) {
        todo!("WP-09")
    }

    pub fn set_targets(&mut self, colors: &[ColorTarget], depth: Option<DepthTarget>) {
        todo!("WP-09")
    }

    pub fn set_viewports(&mut self, v: &[vk::Viewport]) {
        todo!("WP-09")
    }

    pub fn set_scissors(&mut self, r: &[vk::Rect2D]) {
        todo!("WP-09")
    }

    pub fn set_topology(&mut self, t: vk::PrimitiveTopology) {
        todo!("WP-09")
    }

    pub fn set_blend_factor(&mut self, f: [f32; 4]) {
        todo!("WP-09")
    }

    pub fn set_stencil_ref(&mut self, r: u32) {
        todo!("WP-09")
    }

    pub fn set_depth_bounds(&mut self, min: f32, max: f32) {
        todo!("WP-09")
    }

    pub fn set_index_buffer(
        &mut self,
        buffer: vk::Buffer,
        offset: u64,
        len: u64,
        ty: vk::IndexType,
    ) {
        todo!("WP-09")
    }

    /// Vertex buffers from `first`: (buffer, offset, len, stride).
    pub fn set_vertex_buffers(&mut self, first: u32, views: &[(vk::Buffer, u64, u64, u64)]) {
        todo!("WP-09")
    }

    pub fn draw(&mut self, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32) {
        todo!("WP-09")
    }

    pub fn draw_indexed(
        &mut self,
        indices: u32,
        instances: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    ) {
        todo!("WP-09")
    }

    pub fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        todo!("WP-09")
    }

    pub fn dispatch_mesh(&mut self, x: u32, y: u32, z: u32) {
        todo!("WP-09")
    }

    /// One title ExecuteIndirect (1:1 `vkCmd*Indirect[Count]`; see [`indirect`]).
    pub fn indirect(
        &mut self,
        kind: Indirect,
        args: (vk::Buffer, u64),
        stride: u32,
        count: u32,
        count_at: Option<(vk::Buffer, u64)>,
    ) {
        todo!("WP-10")
    }

    pub fn copy_buffer(&mut self, dst: (vk::Buffer, u64), src: (vk::Buffer, u64), len: u64) {
        todo!("WP-09")
    }

    pub fn copy_image(&mut self, dst: vk::Image, src: vk::Image, regions: &[vk::ImageCopy2<'_>]) {
        todo!("WP-09")
    }

    pub fn copy_buffer_to_image(
        &mut self,
        dst: vk::Image,
        src: vk::Buffer,
        regions: &[vk::BufferImageCopy2<'_>],
    ) {
        todo!("WP-09")
    }

    pub fn copy_image_to_buffer(
        &mut self,
        dst: vk::Buffer,
        src: vk::Image,
        regions: &[vk::BufferImageCopy2<'_>],
    ) {
        todo!("WP-09")
    }

    /// MSAA resolve (`ResolveSubresource`).
    pub fn resolve(&mut self, dst: vk::Image, src: vk::Image, regions: &[vk::ImageResolve2<'_>]) {
        todo!("WP-09")
    }

    pub fn clear_color(&mut self, target: &ColorTarget, rgba: [f32; 4], rects: &[vk::Rect2D]) {
        todo!("WP-09")
    }

    pub fn clear_depth(
        &mut self,
        target: &DepthTarget,
        depth: Option<f32>,
        stencil: Option<u8>,
        rects: &[vk::Rect2D],
    ) {
        todo!("WP-09")
    }

    pub fn barrier(&mut self, b: &[ConsoleBarrier]) {
        todo!("WP-09: self.tracker.barrier(..)")
    }

    /// `write32` / `write64`: the card writes `w.value` at `w.gpu` after the
    /// work before it (one aligned store by the [`ValueWriter`], visible to
    /// the host); recorded in the segment's `writes`, and its title range
    /// `[address, address + 4 or 8)` goes into `gpu_writes` and `named`.
    /// An open render pass is ended and later begun again with `LOAD`.
    pub fn write_value(&mut self, w: ValueWrite) {
        todo!("WP-09")
    }

    /// The card's timestamp (64-bit) into `dst` (the frontend resolved the
    /// title address): a timestamp query then a copy of its result.
    pub fn write_timestamp(&mut self, dst: (vk::Buffer, u64)) {
        todo!("WP-09")
    }

    /// Ends the segment; the next waits for `w` and re-emits the state.
    pub fn wait_value(&mut self, w: ValueWait) {
        todo!("WP-09")
    }

    /// Begins query `index` (occlusion: `precise` sets `PRECISE`; a binary
    /// occlusion query never does). Vulkan ends a query in the render-pass
    /// instance that began it; a pass break while a query is open is a
    /// vk-lead follow-up, not WP-09 (`debug_assert!` it doesn't happen).
    pub fn query_begin(&mut self, heap: &crate::query::QueryHeap, index: u32, precise: bool) {
        todo!("WP-09")
    }

    pub fn query_end(&mut self, heap: &crate::query::QueryHeap, index: u32) {
        todo!("WP-09")
    }

    pub fn finish(self) -> Result<Recorded> {
        todo!("WP-09")
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::desc::{Heap, SamplerHeap};
    use crate::device::{Buf, Device};
    use crate::shader::cache::Cache;
    use crate::shader::dxil::{RootLayout, Spirv};
    use crate::shader::pipeline::{Blend, CompilePool, DepthStencil, GraphicsKey, Layouts, Raster};
    use crate::shader::test_shaders::{TRI_FRAG, TRI_VERT};
    use crate::testkit::Kit;

    fn host() -> vk::MemoryPropertyFlags {
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
    }

    #[test]
    fn vk_gpu_value_writer_stores_whole_values() {
        // vk-lead's helper: one aligned store, 64- or 32-bit, nothing around it.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let w = ValueWriter::new(dev).unwrap();
        let buf = dev
            .buffer(32, vk::BufferUsageFlags::STORAGE_BUFFER, host())
            .unwrap();
        buf.words().fill(0xFFFF_FFFF);
        dev.once(|cb| {
            w.record(
                &dev.device,
                cb,
                buf.address + 8,
                0x0123_4567_89AB_CDEF,
                true,
            );
            w.record(
                &dev.device,
                cb,
                buf.address + 20,
                0xFFFF_FFFF_AABB_CCDD,
                false,
            );
            dev.host_read_barrier(cb);
        })
        .unwrap();
        let x = buf.words().to_vec();
        assert_eq!(&x[..2], &[0xFFFF_FFFF; 2]);
        assert_eq!((x[2], x[3]), (0x89AB_CDEF, 0x0123_4567), "the 64-bit store");
        assert_eq!(x[4], 0xFFFF_FFFF);
        assert_eq!(x[5], 0xAABB_CCDD, "the 32-bit store takes the low half");
        assert_eq!(&x[6..], &[0xFFFF_FFFF; 2], "nothing past it");
        w.destroy(dev);
        dev.free(&buf);
        k.vvl_check().unwrap();
    }

    /// A recorder's world: heaps, a pool with the triangle pipeline, arenas,
    /// the value writer, and the RGBA8 + R32_UINT targets (8x4).
    struct World {
        heap: Heap,
        samplers: SamplerHeap,
        layouts: Arc<Layouts>,
        pool: CompilePool,
        arenas: Arc<CmdArenaPool>,
        writer: Arc<ValueWriter>,
        tri: Pipeline,
        colors: [ColorTarget; 2],
        mem: [vk::DeviceMemory; 2],
        back: Buf,
        dir: std::path::PathBuf,
    }

    const W: u32 = 8;
    const H: u32 = 4;
    const FORMATS: [vk::Format; 2] = [vk::Format::R8G8B8A8_UNORM, vk::Format::R32_UINT];

    fn key() -> GraphicsKey {
        let blend = |write_mask| Blend {
            enable: false,
            color: (
                vk::BlendFactor::ONE,
                vk::BlendFactor::ZERO,
                vk::BlendOp::ADD,
            ),
            alpha: (
                vk::BlendFactor::ONE,
                vk::BlendFactor::ZERO,
                vk::BlendOp::ADD,
            ),
            write_mask,
            logic_op: None,
        };
        GraphicsKey {
            stages: vec![(Stage::Vertex, [1; 32]), (Stage::Pixel, [2; 32])],
            color_formats: FORMATS.to_vec(),
            depth_format: vk::Format::UNDEFINED,
            stencil_format: vk::Format::UNDEFINED,
            samples: vk::SampleCountFlags::TYPE_1,
            sample_mask: !0,
            blend: vec![
                blend(vk::ColorComponentFlags::RGBA),
                blend(vk::ColorComponentFlags::R),
            ],
            alpha_to_coverage: false,
            raster: Raster {
                cull: vk::CullModeFlags::NONE,
                front_ccw: false,
                fill_wireframe: false,
                depth_bias: None,
                depth_clip: true,
                conservative: false,
            },
            depth_stencil: DepthStencil {
                depth_test: false,
                depth_write: false,
                depth_compare: vk::CompareOp::ALWAYS,
                depth_bounds_test: false,
                stencil: None,
                stencil_read_mask: 0xFF,
                stencil_write_mask: 0xFF,
            },
            vertex_input: Vec::new(),
            topology_class: vk::PrimitiveTopology::TRIANGLE_LIST,
            strip_cut: false,
            rect_list: false,
        }
    }

    fn world(dev: &Device, tag: &str) -> World {
        let d = &dev.device;
        let dir = std::env::temp_dir().join(format!("vk-list-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let heap = Heap::new(dev, 1024).unwrap();
        let samplers = SamplerHeap::new(dev, 16, &dir).unwrap();
        let layouts = Arc::new(Layouts::new(dev, heap.set_layout, samplers.set_layout));
        let cache = Arc::new(Cache::open(&dir).unwrap());
        let pool = CompilePool::new(dev, layouts.clone(), cache, 1).unwrap();
        let spirv = |w: &[u32]| {
            Arc::new(Spirv {
                words: w.to_vec(),
                wave_size: 0,
            })
        };
        let root = |user, base| RootLayout {
            user_data_words: user,
            push_base: base,
            ..Default::default()
        };
        let tri = pool
            .wait(pool.graphics(
                &key(),
                vec![
                    (Stage::Vertex, spirv(TRI_VERT), root(2, 0)),
                    (Stage::Pixel, spirv(TRI_FRAG), root(4, 16)),
                ],
            ))
            .unwrap();
        let mut mem = [vk::DeviceMemory::null(); 2];
        let colors = std::array::from_fn(|i| {
            let format = FORMATS[i];
            let ci = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D {
                    width: W,
                    height: H,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .usage(
                    vk::ImageUsageFlags::COLOR_ATTACHMENT
                        | vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::TRANSFER_DST,
                );
            // SAFETY: valid create infos; freed in `end`.
            unsafe {
                let image = d.create_image(&ci, None).unwrap();
                let req = d.get_image_memory_requirements(image);
                let ty = dev
                    .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                    .unwrap();
                mem[i] = d
                    .allocate_memory(
                        &vk::MemoryAllocateInfo::default()
                            .allocation_size(req.size)
                            .memory_type_index(ty),
                        None,
                    )
                    .unwrap();
                d.bind_image_memory(image, mem[i], 0).unwrap();
                let view = d
                    .create_image_view(
                        &vk::ImageViewCreateInfo::default()
                            .image(image)
                            .view_type(vk::ImageViewType::TYPE_2D)
                            .format(format)
                            .subresource_range(
                                vk::ImageSubresourceRange::default()
                                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                                    .level_count(1)
                                    .layer_count(1),
                            ),
                        None,
                    )
                    .unwrap();
                ColorTarget {
                    view,
                    image,
                    format,
                    extent: vk::Extent2D {
                        width: W,
                        height: H,
                    },
                    layers: 1,
                }
            }
        });
        // The images start in GENERAL, as every image does (the creation prelude).
        let prelude = crate::sync::Prelude::default();
        for c in &colors {
            prelude.add_image(c.image, vk::ImageAspectFlags::COLOR, true);
        }
        dev.once(|cb| prelude.record(d, cb)).unwrap();
        let back = dev
            .buffer(
                2 * u64::from(W * H) * 4 + 64,
                vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::STORAGE_BUFFER,
                host(),
            )
            .unwrap();
        World {
            arenas: Arc::new(CmdArenaPool::new(dev)),
            writer: Arc::new(ValueWriter::new(dev).unwrap()),
            heap,
            samplers,
            layouts,
            pool,
            tri,
            colors,
            mem,
            back,
            dir,
        }
    }

    impl World {
        fn recorder(&self, dev: &Device) -> Recorder {
            Recorder::begin(
                dev,
                &self.arenas,
                &self.writer,
                self.heap.addrs(&self.samplers),
            )
            .unwrap()
        }

        /// Submits the segments in order (their waits are already met: nothing
        /// in these tests waits on an unwritten value), waits, takes the arena back.
        fn run(&self, dev: &Device, r: Recorded) {
            let d = &dev.device;
            let cbs: Vec<_> = r
                .segments
                .iter()
                .map(|s| vk::CommandBufferSubmitInfo::default().command_buffer(s.cb))
                .collect();
            // SAFETY: recorded, ended command buffers of ours; waited below.
            unsafe {
                let fence = d
                    .create_fence(&vk::FenceCreateInfo::default(), None)
                    .unwrap();
                d.queue_submit2(
                    dev.queue,
                    &[vk::SubmitInfo2::default().command_buffer_infos(&cbs)],
                    fence,
                )
                .unwrap();
                d.wait_for_fences(&[fence], true, u64::MAX).unwrap();
                d.destroy_fence(fence, None);
            }
            self.arenas.give_back(r.arena);
            // The host reads what the lists wrote (a barrier's first scope
            // takes in every earlier submission on the queue).
            dev.once(|cb| dev.host_read_barrier(cb)).unwrap();
        }

        /// Both targets' pixels, row by row (copied by a recorder of its own).
        fn pixels(&self, dev: &Device) -> [Vec<u32>; 2] {
            let mut r = self.recorder(dev);
            // Earlier lists' colour writes before these copies (a full barrier).
            r.barrier(&[crate::sync::ConsoleBarrier::Global {
                sync_before: 0,
                sync_after: 0,
                access_before: 0,
                access_after: 0,
            }]);
            for (i, c) in self.colors.iter().enumerate() {
                r.copy_image_to_buffer(
                    self.back.buffer,
                    c.image,
                    &[vk::BufferImageCopy2::default()
                        .buffer_offset(i as u64 * u64::from(W * H) * 4)
                        .image_subresource(
                            vk::ImageSubresourceLayers::default()
                                .aspect_mask(vk::ImageAspectFlags::COLOR)
                                .layer_count(1),
                        )
                        .image_extent(vk::Extent3D {
                            width: W,
                            height: H,
                            depth: 1,
                        })],
                );
            }
            self.run(dev, r.finish().unwrap());
            let n = (W * H) as usize;
            let w = self.back.words();
            [w[..n].to_vec(), w[n..2 * n].to_vec()]
        }

        fn end(self, dev: &Device) {
            assert_eq!(
                self.arenas.counts().0,
                self.arenas.counts().1,
                "every arena back"
            );
            Arc::into_inner(self.arenas).unwrap().destroy(dev);
            Arc::into_inner(self.writer).unwrap().destroy(dev);
            self.pool.destroy(dev);
            Arc::into_inner(self.layouts).unwrap().destroy(dev);
            // SAFETY: idle; ours.
            unsafe {
                for (c, m) in self.colors.iter().zip(self.mem) {
                    dev.device.destroy_image_view(c.view, None);
                    dev.device.destroy_image(c.image, None);
                    dev.device.free_memory(m, None);
                }
            }
            dev.free(&self.back);
            self.heap.destroy(dev);
            self.samplers.destroy(dev);
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    const RGBA: u32 = u32::from_le_bytes([10, 200, 30, 255]);

    /// The triangle's state: user data first (any order against the
    /// pipeline), then pipeline, targets and every dynamic state.
    fn setup(r: &mut Recorder, w: &World, scissor_x: i32) {
        r.set_user_data(Bind::Graphics, Stage::Pixel, 0, &[10, 200, 30, 0xDEAD_BEEF]);
        r.set_user_data(Bind::Graphics, Stage::Vertex, 0, &[0.5f32.to_bits(), 0]);
        r.set_pipeline(&w.tri);
        r.set_targets(&w.colors, None);
        r.set_viewports(&[vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: W as f32,
            height: H as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }]);
        r.set_scissors(&[half(scissor_x)]);
        r.set_topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        r.set_blend_factor([0.0; 4]);
        r.set_stencil_ref(0);
        r.set_depth_bounds(0.0, 1.0);
    }

    fn half(x: i32) -> vk::Rect2D {
        vk::Rect2D {
            offset: vk::Offset2D { x, y: 0 },
            extent: vk::Extent2D {
                width: W / 2,
                height: H,
            },
        }
    }

    /// Pixel (x, y) of a target dump is the shader's colour.
    fn drawn(p: &[Vec<u32>; 2], x: u32, y: u32) -> bool {
        let i = (y * W + x) as usize;
        p[0][i] == RGBA && p[1][i] == 0xDEAD_BEEF
    }

    #[test]
    #[ignore = "WP-09: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_clear_and_draw_offscreen() {
        // clear_color the left half red, draw the right half; an occlusion query
        // counts the drawn pixels; arenas come back and are reused.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let w = world(dev, "draw");
        let q = crate::query::QueryHeap::new(dev, crate::query::QueryKind::Occlusion, 1).unwrap();
        let mut r = w.recorder(dev);
        q.record_reset(dev, r.cb(), 0, 1);
        r.clear_color(&w.colors[0], [1.0, 0.0, 0.0, 1.0], &[half(0)]);
        setup(&mut r, &w, (W / 2) as i32);
        r.query_begin(&q, 0, true);
        r.draw(3, 1, 0, 0);
        r.query_end(&q, 0);
        let mut rec = r.finish().unwrap();
        assert_eq!(rec.segments.len(), 1);
        assert!(rec.segments[0].wait.is_none());
        // The query result after the list.
        let r2 = w.recorder(dev);
        q.record_resolve(
            dev,
            r2.cb(),
            0,
            1,
            (w.back.buffer, 2 * u64::from(W * H) * 4),
        );
        let rec2 = r2.finish().unwrap();
        rec.segments.extend(rec2.segments);
        w.run(dev, rec);
        w.arenas.give_back(rec2.arena);
        let samples = {
            let n = (2 * W * H) as usize;
            let x = w.back.words();
            u64::from(x[n]) | (u64::from(x[n + 1]) << 32)
        };
        assert_eq!(
            samples,
            u64::from(W / 2 * H),
            "the right half's pixels, 1 sample each"
        );
        let p = w.pixels(dev);
        let red = u32::from_le_bytes([255, 0, 0, 255]);
        for y in 0..H {
            for x in 0..W {
                let i = (y * W + x) as usize;
                if x < W / 2 {
                    assert_eq!(p[0][i], red, "cleared ({x},{y})");
                } else {
                    assert!(drawn(&p, x, y), "drawn ({x},{y})");
                }
            }
        }
        // Arenas: made on demand, reused once given back (reset by the next owner).
        let (made, free) = w.arenas.counts();
        assert_eq!(made, free);
        let again = w.recorder(dev).finish().unwrap();
        assert_eq!(w.arenas.counts().0, made, "a free arena was reused");
        w.arenas.give_back(again.arena);
        q.destroy(dev);
        w.end(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    #[ignore = "WP-09: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_state_survives_a_wait_value_split() {
        // Pipeline, push block, viewport and targets set before a wait_value;
        // a draw after it renders the same as one before, and the pass resumes
        // with LOAD (the left half drawn before the split stays).
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let w = world(dev, "split");
        let mut r = w.recorder(dev);
        setup(&mut r, &w, 0);
        r.draw(3, 1, 0, 0);
        let wait = ValueWait {
            address: 0x1_0000,
            comparison: 3,
            reference: 1,
            wide: false,
        };
        r.wait_value(wait);
        r.set_scissors(&[half((W / 2) as i32)]);
        r.draw(3, 1, 0, 0);
        let rec = r.finish().unwrap();
        assert_eq!(rec.segments.len(), 2);
        assert_eq!(rec.segments[0].wait, None);
        assert_eq!(rec.segments[1].wait, Some(wait));
        w.run(dev, rec);
        let p = w.pixels(dev);
        for y in 0..H {
            for x in 0..W {
                assert!(drawn(&p, x, y), "({x},{y})");
            }
        }
        w.end(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    #[ignore = "WP-09: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_write64_is_never_seen_torn() {
        // Value writes inside an open pass: whole stores (one aligned 64-bit
        // store each, the ValueWriter's), in order, listed in the segment; the
        // pass resumes with LOAD; named and gpu_writes reach `Recorded`.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let w = world(dev, "write");
        let at = 2 * u64::from(W * H) * 4;
        w.back.words()[(at / 4) as usize..].fill(0xFFFF_FFFF);
        let base = w.back.address + at;
        let mut r = w.recorder(dev);
        r.note_named(victory_mem::Range::new(0x5000, 0x100));
        r.note_gpu_write(victory_mem::Range::new(0x9000, 0x40));
        setup(&mut r, &w, 0);
        r.draw(3, 1, 0, 0);
        let writes = [
            ValueWrite {
                address: 0x9000,
                gpu: base + 8,
                value: 0x1111_1111_2222_2222,
                wide: true,
            },
            ValueWrite {
                address: 0x9010,
                gpu: base + 20,
                value: 0xFFFF_FFFF_3333_3333,
                wide: false,
            },
            ValueWrite {
                address: 0x9000,
                gpu: base + 8,
                value: 0x4444_4444_5555_5555,
                wide: true,
            },
        ];
        for x in writes {
            r.write_value(x);
        }
        r.set_scissors(&[half((W / 2) as i32)]);
        r.draw(3, 1, 0, 0);
        let rec = r.finish().unwrap();
        assert_eq!(rec.segments.len(), 1);
        assert_eq!(rec.segments[0].writes, writes.to_vec());
        assert!(rec.named.contains(&victory_mem::Range::new(0x5000, 0x100)));
        assert!(
            rec.named.contains(&victory_mem::Range::new(0x9000, 0x40)),
            "a written range is named too (S3)"
        );
        assert!(
            rec.gpu_writes
                .contains(&victory_mem::Range::new(0x9000, 0x40))
        );
        // The recorder adds each value write's own range (written and named).
        assert!(rec.gpu_writes.contains(&victory_mem::Range::new(0x9010, 4)));
        assert!(rec.named.contains(&victory_mem::Range::new(0x9010, 4)));
        w.run(dev, rec);
        let x = w.back.words()[(at / 4) as usize..(at / 4) as usize + 8].to_vec();
        assert_eq!(
            (x[2], x[3]),
            (0x5555_5555, 0x4444_4444),
            "the last 64-bit write"
        );
        assert_eq!(x[5], 0x3333_3333, "the 32-bit write's low half");
        assert_eq!(
            (x[4], x[6]),
            (0xFFFF_FFFF, 0xFFFF_FFFF),
            "nothing around them"
        );
        let p = w.pixels(dev);
        for y in 0..H {
            for x in 0..W {
                assert!(drawn(&p, x, y), "({x},{y}): both halves, around the writes");
            }
        }
        w.end(dev);
        k.vvl_check().unwrap();
    }
}
