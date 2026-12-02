//! vk_list: direct recording. Each title command list records straight into
//! `VkCommandBuffer`s from a per-thread `VkCommandPool` on the thread that
//! calls the title's list methods (no deferred op buffer, no replay).
//!
//! The frontend (victory-gpu's D3D12.X list vtable) translates arguments
//! that name title objects before calling here: title GPU addresses through
//! [`crate::addr::AddrTable`], descriptors through [`crate::desc`], programs
//! through [`crate::shader::pipeline`]. This module only records.
//!
//! A list is a sequence of **segments**: a console memory-value wait
//! (`wait_value`) ends one segment and starts the next, so
//! [`crate::submit`] can put the wait between them.
//!
//! Barriers and image layouts go through [`crate::sync::Tracker`] (hard
//! seam, vk-lead); this module calls it and never emits a barrier itself.
//!
//! Package: WP-09 (needs WP-02, WP-05, WP-08; sync calls are stubs until
//! vk-lead lands `sync`). Indirect: WP-10.

use ash::vk;

use crate::error::Result;
use crate::shader::pipeline::Pipeline;
use crate::sync::{ConsoleBarrier, Tracker};

/// Graphics or compute root (the title has both per list).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bind {
    Graphics,
    Compute,
}

/// A color target (dynamic rendering).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorTarget {
    pub view: vk::ImageView,
    pub image: vk::Image,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
}

/// The depth/stencil target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DepthTarget {
    pub view: vk::ImageView,
    pub image: vk::Image,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
    pub read_only: bool,
}

/// One of the console's indirect signatures (ExecuteIndirect's five,
/// `0x69` single dispatch among them).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Indirect {
    Draw,
    DrawIndexed,
    Dispatch,
    /// The console's single-dispatch signature `0x69`.
    DispatchSingle,
    DispatchMesh,
}

/// A finished segment: one command buffer, ready to submit after the
/// previous segment and its wait.
#[derive(Debug)]
pub struct Segment {
    pub cb: vk::CommandBuffer,
    /// The memory-value wait that must hold before this segment runs
    /// (none for the first segment).
    pub wait: Option<ValueWait>,
}

/// A console memory-value wait (`wait_value(address, comparison, reference)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValueWait {
    pub address: u64,
    pub comparison: u32,
    pub reference: u64,
}

/// A recorded list.
#[derive(Debug, Default)]
pub struct Recorded {
    pub segments: Vec<Segment>,
    /// Indirect arguments that need the batched compute clamp before use
    /// ([`crate::submit`] runs one clamp per submission).
    pub clamps: Vec<(vk::DeviceAddress, u32, Indirect)>,
}

/// One title list being recorded.
pub struct Recorder {
    pub tracker: Tracker,
    // (implementation: WP-09: pool, current cb, bound pipeline/targets/state)
}

impl Recorder {
    /// Starts recording on this thread's pool.
    pub fn begin(dev: &crate::device::Device) -> Result<Recorder> {
        todo!("WP-09")
    }

    pub fn set_pipeline(&mut self, p: &Pipeline) {
        todo!("WP-09")
    }

    /// User-data words from `first` (push block after the root views).
    pub fn set_user_data(&mut self, bind: Bind, first: u32, words: &[u32]) {
        todo!("WP-09")
    }

    /// Root view `index` (in [`crate::shader::dxil::RootLayout::root_views`] order) = `address`.
    pub fn set_root_view(&mut self, bind: Bind, index: u32, address: vk::DeviceAddress) {
        todo!("WP-09")
    }

    /// Ends any render pass, starts dynamic rendering on these targets at the next draw.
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

    /// Index buffer by device address (`VK_KHR_maintenance5` `vkCmdBindIndexBuffer2`).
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

    /// One indirect command (1:1 `vkCmd*Indirect[Count]`); args at `args`
    /// (buffer, offset), `count` max commands, optional count buffer.
    pub fn indirect(
        &mut self,
        kind: Indirect,
        args: (vk::Buffer, u64),
        count: u32,
        count_at: Option<(vk::Buffer, u64)>,
    ) {
        todo!("WP-10")
    }

    /// Buffer → buffer copy (title addresses already resolved).
    pub fn copy_buffer(&mut self, dst: (vk::Buffer, u64), src: (vk::Buffer, u64), len: u64) {
        todo!("WP-09")
    }

    /// Image copies (regions in Vulkan terms; the frontend converts D3D12 locations).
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

    /// The title's barriers: handed to the tracker (vk-lead's `sync`).
    pub fn barrier(&mut self, b: &[ConsoleBarrier]) {
        todo!("WP-09: self.tracker.barrier(cb, b)")
    }

    /// Ends the current segment; the next waits for `w`.
    pub fn wait_value(&mut self, w: ValueWait) {
        todo!("WP-09")
    }

    pub fn query_begin(&mut self, pool: vk::QueryPool, index: u32, precise: bool) {
        todo!("WP-18")
    }

    pub fn query_end(&mut self, pool: vk::QueryPool, index: u32) {
        todo!("WP-18")
    }

    pub fn timestamp(&mut self, pool: vk::QueryPool, index: u32) {
        todo!("WP-18")
    }

    /// Ends recording.
    pub fn finish(self) -> Result<Recorded> {
        todo!("WP-09")
    }
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "WP-09: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_clear_and_draw_offscreen() {
        // WP-09: record clear_color + a triangle draw on an offscreen target,
        // submit, read back: the cleared and drawn pixels are right; VVL clean
        // (VICTORY_VK_VVL=1).
        todo!("WP-09")
    }

    #[test]
    #[ignore = "WP-09: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_wait_value_splits_segments() {
        // WP-09: a list with one wait_value records two segments, the second
        // carrying the wait.
        todo!("WP-09")
    }

    #[test]
    #[ignore = "WP-10: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_indirect_dispatch_single_0x69_and_clamp() {
        // WP-10: DispatchSingle args with a group count past the limit are
        // clamped by the batched compute clamp; the dispatch writes the
        // expected number of groups.
        todo!("WP-10")
    }
}
