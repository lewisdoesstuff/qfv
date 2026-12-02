//! Pipelines: compute pipelines, graphics through graphics pipeline
//! libraries (GPL: vertex input / pre-raster / fragment / output, linked
//! fast at draw time, optimised in the background) or shader objects, and
//! the compile pool that makes them off the title's threads.
//!
//! Layout is the same for every program (the binding model of
//! [`super::dxil`]): set 0 the heap, set 1 the sampler heap (static
//! samplers are entries of it). The push block holds, for each stage, that
//! stage's root views (u64 each) then its user data, at the stage's
//! `RootLayout::push_base` (review D2: VS/MS, GS and PS each have their
//! own). So there is one `VkPipelineLayout` per push-block size (all
//! stages see the whole block), not per program; a [`Pipeline`] carries
//! each stage's offsets for the recorder.
//!
//! Threads: the pool's workers own clones of what they need (`ash::Device`,
//! the cache, `Arc`s of the SPIR-V and layouts); nothing is borrowed across
//! threads (re-review 2 D2/E2a).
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

use std::sync::Arc;

use ash::vk;

use super::cache::Cache;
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
    /// Vertex input, if the program has a vertex stage that reads attributes
    /// (strides are dynamic: `vkCmdBindVertexBuffers2`).
    pub vertex_input: Vec<VertexAttr>,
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

/// One vertex attribute (a D3D12 input element).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VertexAttr {
    pub location: u32,
    pub binding: u32,
    pub format: vk::Format,
    pub offset: u32,
    /// `D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA` (victory-gpu
    /// `pipeline/host.rs:688`).
    pub per_instance: bool,
    /// Instance step rate (`VK_EXT_vertex_attribute_divisor` when > 1).
    pub divisor: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DepthStencil {
    pub depth_test: bool,
    pub depth_write: bool,
    pub depth_compare: vk::CompareOp,
    pub depth_bounds_test: bool,
    pub stencil: Option<(StencilFace, StencilFace)>,
    /// D3D12 PSO `StencilReadMask` / `StencilWriteMask` (baked, as D3D12).
    pub stencil_read_mask: u8,
    pub stencil_write_mask: u8,
}

/// One face's stencil state (the reference is dynamic).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StencilFace {
    pub fail: vk::StencilOp,
    pub pass: vk::StencilOp,
    pub depth_fail: vk::StencilOp,
    pub compare: vk::CompareOp,
}

/// Where one stage's part of the push block is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StagePush {
    /// Byte offset of the stage's root views (then its user data).
    pub base: u16,
    pub root_views: u8,
    pub user_words: u8,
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
    /// Per stage, indexed by `Stage as usize` (absent stages: default).
    pub push: [StagePush; 6],
    /// Bytes of the whole push block (the layout's size). The recorder
    /// pushes all of it each time: root view addresses and user data where
    /// [`StagePush`] says, **zeros everywhere else**. A stage's static base
    /// word (`RootLayout::static_base_at`, dxil.rs) is one of those zeros.
    pub push_bytes: u32,
}

/// A request in the pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Ticket(pub u64);

/// Pipeline layouts, one per push-block size.
#[allow(dead_code)] // vk-lead: the fields are read by WP-08 (for_push_bytes, destroy); drop this then.
pub struct Layouts {
    /// The device the layouts are made on (vk-lead).
    device: ash::Device,
    /// Sets 0 and 1: `Heap::set_layout` and `SamplerHeap::set_layout`
    /// (owned by the heaps; not destroyed here).
    sets: [vk::DescriptorSetLayout; 2],
    /// The layouts made so far, by push-block size (WP-08: `for_push_bytes`
    /// fills it, `destroy` empties it).
    by_size: std::sync::Mutex<std::collections::HashMap<u32, vk::PipelineLayout>>,
}

impl Layouts {
    /// Layouts over set 0 (the heap) and set 1 (the sampler heap, static
    /// samplers included): pass `heap.set_layout` and
    /// `samplers.set_layout`. No layout is made until asked for. Owner:
    /// vk-lead (with the multi-stage remap, dxil.rs).
    pub fn new(
        dev: &Device,
        heap: vk::DescriptorSetLayout,
        samplers: vk::DescriptorSetLayout,
    ) -> Layouts {
        Layouts {
            device: dev.device.clone(),
            sets: [heap, samplers],
            by_size: std::sync::Mutex::new(std::collections::HashMap::new()),
        }
    }

    /// The layout whose push block is `bytes` long (rounded up to 16; at
    /// most 256), one range visible to every stage. Made once per size.
    pub fn for_push_bytes(&self, dev: &ash::Device, bytes: u32) -> Result<vk::PipelineLayout> {
        todo!("WP-08")
    }

    /// The push block a set of stages needs: each stage's [`StagePush`]
    /// from its `RootLayout` (`base` = `push_base`, root views, user data)
    /// and the total, which is the end of the last part. A stage's part is
    /// `RootLayout::push_bytes` long, including its static base word.
    /// `Other` if two stages' parts overlap or the total passes 256.
    pub fn plan(programs: &[(Stage, &RootLayout)]) -> Result<([StagePush; 6], u32)> {
        todo!("WP-08")
    }

    pub fn destroy(self, dev: &Device) {
        todo!("WP-08")
    }
}

/// The compile pool: worker threads turning SPIR-V into pipelines.
pub struct CompilePool {
    // (implementation: WP-08)
}

impl CompilePool {
    /// `threads` workers (the plan: cores the title leaves idle, low
    /// priority). Each keeps clones of the device (`ash::Device` and the
    /// GPL/shader-object loaders it needs), the cache and the layouts.
    pub fn new(
        dev: &Device,
        layouts: Arc<Layouts>,
        cache: Arc<Cache>,
        threads: usize,
    ) -> Result<CompilePool> {
        todo!("WP-08")
    }

    /// A compute pipeline for `spirv` (honouring its required wave size;
    /// `Unsupported` through `get` if the card can't run it).
    pub fn compute(&self, spirv: Arc<Spirv>, root: RootLayout) -> Ticket {
        todo!("WP-08")
    }

    /// A graphics pipeline from one program per stage, each with its own
    /// root layout: fast-linked from libraries now (ready on return if
    /// every library is cached), optimised later.
    pub fn graphics(
        &self,
        key: &GraphicsKey,
        programs: Vec<(Stage, Arc<Spirv>, RootLayout)>,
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

    /// Saves the driver's pipeline cache blob through the cache, stops the
    /// workers and destroys every pipeline (after a device wait).
    pub fn destroy(self, dev: &Device) {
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
