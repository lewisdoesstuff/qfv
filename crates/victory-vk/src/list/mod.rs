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

impl ValueWriter {
    pub fn new(dev: &crate::device::Device) -> Result<ValueWriter> {
        todo!("vk-lead")
    }

    /// Records the store on `cb` (compute bind point; the caller restores
    /// its own state).
    pub fn record(
        &self,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        gpu: vk::DeviceAddress,
        value: u64,
        wide: bool,
    ) {
        todo!("vk-lead")
    }

    pub fn destroy(self, dev: &crate::device::Device) {
        todo!("vk-lead")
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
pub struct Recorder {
    pub tracker: Tracker,
    // (implementation: WP-09: arena, current cb, shadowed state)
}

impl Recorder {
    pub fn begin(
        dev: &crate::device::Device,
        arenas: &std::sync::Arc<CmdArenaPool>,
        writer: &std::sync::Arc<ValueWriter>,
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
    /// the host); recorded in the segment's `writes`.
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

    pub fn query_begin(&mut self, heap: &crate::query::QueryHeap, index: u32, precise: bool) {
        todo!("WP-18")
    }

    pub fn query_end(&mut self, heap: &crate::query::QueryHeap, index: u32) {
        todo!("WP-18")
    }

    pub fn finish(self) -> Result<Recorded> {
        todo!("WP-09")
    }
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "WP-09: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_clear_and_draw_offscreen() {
        todo!("WP-09")
    }

    #[test]
    #[ignore = "WP-09: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_state_survives_a_wait_value_split() {
        // Pipeline, push block, viewport and targets set before a wait_value;
        // a draw after it renders the same as one before.
        todo!("WP-09")
    }

    #[test]
    #[ignore = "WP-09: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_write64_is_never_seen_torn() {
        todo!("WP-09")
    }
}
