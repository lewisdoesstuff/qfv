//! Pipelines: compute pipelines, graphics through graphics pipeline
//! libraries (GPL: vertex input / pre-raster / fragment / output, linked
//! fast at draw time, optimised in the background) or shader objects, and
//! the compile pool that makes them off the title's threads.
//!
//! Layout is the same for every program (the binding model of
//! [`super::dxil`]): set 0 the heap, set 1 the sampler heap, set 2 static
//! samplers, push block = root views (u64 each) then user data. So there is
//! one `VkPipelineLayout` per push-block size, not per program.
//!
//! Dynamic state (`VK_EXT_extended_dynamic_state1/2/3`): everything the
//! title sets per draw except what is baked in the libraries (see
//! [`GraphicsKey`]).
//!
//! M0 condition 2 (as written in vk/M0-2026-12-02.md): "Pipeline switches
//! are memory-bound under load." (µs/draw switching every draw: 0.39 /
//! 0.63 / 0.72 / 2.95 against D3D12's 1.08 / 1.87 / 2.78 / 3.49; 6 threads
//! 0.85.) Keep pipeline objects small and hot; sort or batch switches where
//! the title allows.
//!
//! Package: WP-08 (needs WP-07).

use ash::vk;

use super::dxil::{RootLayout, Spirv, Stage};
use crate::device::Device;
use crate::error::Result;

/// The fixed-function state baked into a graphics pipeline (everything
/// else is dynamic).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct GraphicsKey {
    /// Program hashes (the cache's keys) per stage present (merged ES+GS
    /// pairs are one entry of their merged program).
    pub stages: Vec<(Stage, [u8; 32])>,
    /// The formats of the targets **as bound** (a pipeline that declares
    /// another format is keyed by what it draws into: run 289).
    pub color_formats: Vec<vk::Format>,
    pub depth_format: vk::Format,
    pub stencil_format: vk::Format,
    pub samples: vk::SampleCountFlags,
    pub sample_mask: u32,
    /// Per colour target; blending is forced off on integer formats (run
    /// 283: a MAX blend into an R8_UINT target).
    pub blend: Vec<Blend>,
    pub alpha_to_coverage: bool,
    pub raster: Raster,
    pub depth_stencil: DepthStencil,
    /// Vertex input, if the program has a vertex stage that reads attributes.
    pub vertex_input: Vec<(u32, vk::Format, u32, u32)>,
    pub topology_class: vk::PrimitiveTopology,
    pub strip_cut: bool,
    /// Console `RECTANGLES` (type 19): drawn through victory-shader's
    /// `rect_list_gs`.
    pub rect_list: bool,
}

/// Baked into the output library; everything not here is dynamic state
/// (viewports, scissors, blend constants, stencil reference, depth bounds,
/// topology within its class).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Blend {
    pub enable: bool,
    pub color: (vk::BlendFactor, vk::BlendFactor, vk::BlendOp),
    pub alpha: (vk::BlendFactor, vk::BlendFactor, vk::BlendOp),
    pub write_mask: vk::ColorComponentFlags,
    pub logic_op: Option<vk::LogicOp>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Raster {
    pub cull: vk::CullModeFlags,
    pub front_ccw: bool,
    pub fill_wireframe: bool,
    /// Depth bias: constant, clamp, slope (f32 bits).
    pub depth_bias: Option<(u32, u32, u32)>,
    pub depth_clip: bool,
    pub conservative: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DepthStencil {
    pub depth_test: bool,
    pub depth_write: bool,
    pub depth_compare: vk::CompareOp,
    pub depth_bounds_test: bool,
    pub stencil: Option<(StencilFace, StencilFace)>,
}

/// One face's stencil state (compare masks and reference are dynamic).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StencilFace {
    pub fail: vk::StencilOp,
    pub pass: vk::StencilOp,
    pub depth_fail: vk::StencilOp,
    pub compare: vk::CompareOp,
}

/// A program ready to bind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pipeline {
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    pub bind_point: vk::PipelineBindPoint,
    /// False while only the fast-linked GPL is ready (the optimised one is
    /// still compiling).
    pub optimised: bool,
}

/// A request in the pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Ticket(pub u64);

/// Pipeline layouts, one per push-block size.
pub struct Layouts {
    // (implementation: WP-08)
}

impl Layouts {
    /// Layouts over set 0 (the heap) and set 1 (the sampler heap, static
    /// samplers included). Owner: vk-lead (with the multi-stage remap).
    pub fn new(
        dev: &Device,
        heap: vk::DescriptorSetLayout,
        samplers: vk::DescriptorSetLayout,
    ) -> Layouts {
        todo!("vk-lead")
    }

    pub fn for_root(&self, dev: &Device, root: &RootLayout) -> Result<vk::PipelineLayout> {
        todo!("WP-08")
    }
}

/// The compile pool: worker threads turning SPIR-V into pipelines.
pub struct CompilePool {
    // (implementation: WP-08)
}

impl CompilePool {
    /// `threads` workers (the plan: cores the title leaves idle).
    pub fn new(threads: usize) -> CompilePool {
        todo!("WP-08")
    }

    /// A compute pipeline for `spirv` (honouring its required wave size).
    pub fn compute(
        &self,
        dev: &Device,
        layouts: &Layouts,
        spirv: &Spirv,
        root: &RootLayout,
    ) -> Ticket {
        todo!("WP-08")
    }

    /// A graphics pipeline: fast-linked from libraries now (ready on
    /// return if every library is cached), optimised later.
    pub fn graphics(
        &self,
        dev: &Device,
        layouts: &Layouts,
        key: &GraphicsKey,
        programs: &[(Stage, &Spirv)],
        root: &RootLayout,
    ) -> Ticket {
        todo!("WP-08")
    }

    /// The pipeline, if made (the best one so far).
    pub fn get(&self, t: Ticket) -> Option<Result<Pipeline>> {
        todo!("WP-08")
    }

    /// Blocks until `t` is made (for warm / tests; never on a title thread).
    pub fn wait(&self, t: Ticket) -> Result<Pipeline> {
        todo!("WP-08")
    }
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "WP-08: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_compute_through_the_pool_matches_the_testkit() {
        // WP-08: one of the valu suite's programs made through CompilePool and
        // dispatched gives the testkit's bits.
        todo!("WP-08")
    }

    #[test]
    #[ignore = "WP-08: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_graphics_libraries_link_and_draw() {
        // WP-08: a vertex + pixel pair (corpus or our own) linked from GPL
        // libraries draws a triangle into an offscreen target; the optimised
        // pipeline replaces it and draws the same pixels.
        todo!("WP-08")
    }
}
