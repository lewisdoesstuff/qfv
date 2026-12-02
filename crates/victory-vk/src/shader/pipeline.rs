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

/// The dynamic state of every graphics pipeline: what the title sets per
/// draw (viewports, scissors, topology within its class, blend factor,
/// stencil reference, depth bounds). The recorder sets each before a draw.
/// A key with vertex input adds `VERTEX_INPUT_BINDING_STRIDE` (strides come
/// with `vkCmdBindVertexBuffers2`); nothing else is dynamic.
pub const DYNAMIC_STATES: [vk::DynamicState; 6] = [
    vk::DynamicState::VIEWPORT_WITH_COUNT,
    vk::DynamicState::SCISSOR_WITH_COUNT,
    vk::DynamicState::PRIMITIVE_TOPOLOGY,
    vk::DynamicState::BLEND_CONSTANTS,
    vk::DynamicState::STENCIL_REFERENCE,
    vk::DynamicState::DEPTH_BOUNDS,
];

/// The fixed-function state baked into a graphics pipeline (everything
/// else is dynamic: [`DYNAMIC_STATES`]).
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
    /// most 256, else `Other`), one range with `ShaderStageFlags::ALL`, so
    /// pushes use `ALL` too. Made once per rounded size: a second ask
    /// returns the same layout.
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
    use super::*;
    use crate::desc::{Heap, SamplerHeap};
    use crate::shader::dxil::RootViewKind;
    use crate::shader::test_shaders::{POOL_ADD, TRI_FRAG, TRI_VERT};
    use crate::testkit::Kit;

    fn root(user: u32, views: Vec<(u32, RootViewKind)>, base: u32) -> RootLayout {
        RootLayout {
            user_data_words: user,
            root_views: views,
            push_base: base,
            static_samplers: Vec::new(),
        }
    }

    fn spirv(words: &[u32], wave_size: u32) -> Arc<Spirv> {
        Arc::new(Spirv {
            words: words.to_vec(),
            wave_size,
        })
    }

    /// The pool's world: heaps (for their set layouts), layouts, a cache dir.
    struct World {
        heap: Heap,
        samplers: SamplerHeap,
        layouts: Arc<Layouts>,
        cache: Arc<Cache>,
        dir: std::path::PathBuf,
    }

    fn world(dev: &Device, tag: &str) -> World {
        let dir = std::env::temp_dir().join(format!("vk-pipe-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let heap = Heap::new(dev, 1024).unwrap();
        let samplers = SamplerHeap::new(dev, 16, &dir).unwrap();
        let layouts = Arc::new(Layouts::new(dev, heap.set_layout, samplers.set_layout));
        let cache = Arc::new(Cache::open(&dir).unwrap());
        World {
            heap,
            samplers,
            layouts,
            cache,
            dir,
        }
    }

    impl World {
        fn end(self, dev: &Device) {
            Arc::into_inner(self.layouts)
                .expect("the pool gave its layouts back")
                .destroy(dev);
            self.heap.destroy(dev);
            self.samplers.destroy(dev);
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    #[test]
    #[ignore = "WP-08: not built yet (vk_cpu)"]
    fn vk_cpu_plan_places_each_stage_at_its_base_and_refuses_overlaps() {
        // VS: 2 user words at 0. PS: 4 user words at 16. Stage index = `Stage as usize`.
        let vs = root(2, vec![], 0);
        let ps = root(4, vec![], 16);
        let (push, total) = Layouts::plan(&[(Stage::Vertex, &vs), (Stage::Pixel, &ps)]).unwrap();
        assert_eq!(
            push[Stage::Vertex as usize],
            StagePush {
                base: 0,
                root_views: 0,
                user_words: 2
            }
        );
        assert_eq!(
            push[Stage::Pixel as usize],
            StagePush {
                base: 16,
                root_views: 0,
                user_words: 4
            }
        );
        assert_eq!(push[Stage::Compute as usize], StagePush::default());
        assert_eq!(total, 32, "the end of the last part");
        // A root view is 8 bytes; a static base word counts in its stage's part.
        let mut gs = root(1, vec![(0, RootViewKind::Srv)], 32);
        gs.static_samplers = vec![(0, 15)];
        let (push, total) = Layouts::plan(&[
            (Stage::Vertex, &vs),
            (Stage::Pixel, &ps),
            (Stage::Geometry, &gs),
        ])
        .unwrap();
        assert_eq!(
            push[Stage::Geometry as usize],
            StagePush {
                base: 32,
                root_views: 1,
                user_words: 1
            }
        );
        assert_eq!(total, 32 + 8 + 4 + 4);
        // Overlapping parts are refused.
        let ps_low = root(4, vec![], 0);
        assert!(Layouts::plan(&[(Stage::Vertex, &vs), (Stage::Pixel, &ps_low)]).is_err());
        let ps_touch = root(4, vec![], 8);
        assert!(
            Layouts::plan(&[(Stage::Vertex, &vs), (Stage::Pixel, &ps_touch)]).is_ok(),
            "touching is not overlapping"
        );
        // Past 256 bytes (Vulkan's guaranteed push size) is refused.
        let big = root(60, vec![], 24);
        assert!(Layouts::plan(&[(Stage::Pixel, &big)]).is_err());
        // Compute alone at 0.
        let cs = root(2, vec![(0, RootViewKind::Uav)], 0);
        let (push, total) = Layouts::plan(&[(Stage::Compute, &cs)]).unwrap();
        assert_eq!(push[Stage::Compute as usize].root_views, 1);
        assert_eq!(total, 16);
    }

    #[test]
    #[ignore = "WP-08: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_compute_through_the_pool_runs_with_its_push_block() {
        // The pool's compute pipeline runs a program in dxil-spirv's push layout
        // (a root UAV address, two user words); wave 64 is refused on a card
        // whose subgroups are smaller, and made where they reach it.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let d = &dev.device;
        let w = world(dev, "cs");
        // Layouts: rounded to 16, one per size, at most 256.
        let l20 = w.layouts.for_push_bytes(d, 20).unwrap();
        assert_eq!(w.layouts.for_push_bytes(d, 32).unwrap(), l20);
        assert!(w.layouts.for_push_bytes(d, 257).is_err());

        let pool = CompilePool::new(dev, w.layouts.clone(), w.cache.clone(), 2).unwrap();
        let r = root(2, vec![(0, RootViewKind::Uav)], 0);
        let t = pool.compute(spirv(POOL_ADD, 0), r.clone());
        let p = pool.wait(t).unwrap();
        assert_eq!(p.bind_point, vk::PipelineBindPoint::COMPUTE);
        assert_eq!(p.push_bytes, 16);
        assert_eq!(
            p.push[Stage::Compute as usize],
            StagePush {
                base: 0,
                root_views: 1,
                user_words: 2
            }
        );
        assert_eq!(pool.get(t).unwrap().unwrap(), p, "get gives what wait gave");
        assert_eq!(p.layout, w.layouts.for_push_bytes(d, 16).unwrap());

        let out = dev
            .buffer(
                65 * 4,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .unwrap();
        out.words().fill(0);
        let mut push = Vec::new();
        push.extend_from_slice(&out.address.to_le_bytes());
        push.extend_from_slice(&3u32.to_le_bytes());
        push.extend_from_slice(&7u32.to_le_bytes());
        dev.once(|cb| {
            // SAFETY: recording; everything lives until `once` waits.
            unsafe {
                d.cmd_bind_pipeline(cb, p.bind_point, p.pipeline);
                d.cmd_push_constants(cb, p.layout, vk::ShaderStageFlags::ALL, 0, &push);
                d.cmd_dispatch(cb, 1, 1, 1);
            }
            dev.host_read_barrier(cb);
        })
        .unwrap();
        let got = out.words().to_vec();
        for (i, &v) in got.iter().take(64).enumerate() {
            assert_eq!(v, i as u32 * 3 + 7, "word {i}");
        }
        // Wave 64: refused below 64 lanes, made at 64.
        let mut sub = vk::PhysicalDeviceVulkan13Properties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sub);
        // SAFETY: a plain query; `sub` outlives it.
        unsafe {
            dev.instance
                .get_physical_device_properties2(dev.pdev, &mut p2)
        };
        let (lo, hi) = (sub.min_subgroup_size, sub.max_subgroup_size);
        assert!(
            (lo..=hi).contains(&got[64]),
            "subgroup {} in {lo}..={hi}",
            got[64]
        );
        let t64 = pool.compute(spirv(POOL_ADD, 64), r);
        match pool.wait(t64) {
            Err(crate::error::Error::Unsupported(_)) => {
                assert!(hi < 64, "refused on a 64-lane card")
            }
            Ok(_) => assert!(hi >= 64, "made on a card without 64 lanes"),
            Err(e) => panic!("wave 64: {e}"),
        }
        pool.destroy(dev);
        dev.free(&out);
        assert!(
            Cache::open(&w.dir).unwrap().pipeline_blob().is_some(),
            "destroy saves the pipeline cache blob through the cache"
        );
        w.end(dev);
        k.vvl_check().unwrap();
    }

    /// The target pair of the graphics test: RGBA8 UNORM and R32 UINT, 4x4.
    struct Targets {
        images: [(vk::Image, vk::DeviceMemory, vk::ImageView); 2],
        back: crate::device::Buf,
    }

    const FORMATS: [vk::Format; 2] = [vk::Format::R8G8B8A8_UNORM, vk::Format::R32_UINT];

    fn targets(dev: &Device) -> Targets {
        let d = &dev.device;
        let images = FORMATS.map(|format| {
            let ci = vk::ImageCreateInfo::default()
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
                .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC);
            // SAFETY: valid create infos; freed in `drop_targets`.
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
                let view = d
                    .create_image_view(
                        &vk::ImageViewCreateInfo::default()
                            .image(image)
                            .view_type(vk::ImageViewType::TYPE_2D)
                            .format(format)
                            .subresource_range(colour_range()),
                        None,
                    )
                    .unwrap();
                (image, memory, view)
            }
        });
        let back = dev
            .buffer(
                2 * 16 * 4,
                vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .unwrap();
        Targets { images, back }
    }

    fn colour_range() -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1)
    }

    fn drop_targets(dev: &Device, t: Targets) {
        // SAFETY: idle (every draw waited); ours.
        unsafe {
            for (image, memory, view) in t.images {
                dev.device.destroy_image_view(view, None);
                dev.device.destroy_image(image, None);
                dev.device.free_memory(memory, None);
            }
        }
        dev.free(&t.back);
    }

    /// Draws the triangle with `p` into both targets (cleared to 0 first) and
    /// returns their 16 pixels each, as u32s.
    fn draw(dev: &Device, p: &Pipeline, t: &Targets) -> [[u32; 16]; 2] {
        let d = &dev.device;
        // The push block: VS user words at its base, PS user words at its base.
        let mut push = vec![0u8; p.push_bytes as usize];
        let put = |push: &mut Vec<u8>, at: usize, w: u32| {
            push[at..at + 4].copy_from_slice(&w.to_le_bytes());
        };
        let vs = p.push[Stage::Vertex as usize];
        let ps = p.push[Stage::Pixel as usize];
        let vs_user = vs.base as usize + vs.root_views as usize * 8;
        let ps_user = ps.base as usize + ps.root_views as usize * 8;
        put(&mut push, vs_user, 0.5f32.to_bits());
        for (i, w) in [10, 200, 30, 0xDEAD_BEEF].into_iter().enumerate() {
            put(&mut push, ps_user + i * 4, w);
        }
        dev.once(|cb| {
            let to_general: Vec<_> = t
                .images
                .iter()
                .map(|&(image, ..)| {
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                        .src_access_mask(vk::AccessFlags2::MEMORY_READ)
                        .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                        .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .image(image)
                        .subresource_range(colour_range())
                })
                .collect();
            let attachments: Vec<_> = t
                .images
                .iter()
                .map(|&(_, _, view)| {
                    vk::RenderingAttachmentInfo::default()
                        .image_view(view)
                        .image_layout(vk::ImageLayout::GENERAL)
                        .load_op(vk::AttachmentLoadOp::CLEAR)
                        .store_op(vk::AttachmentStoreOp::STORE)
                        .clear_value(vk::ClearValue::default())
                })
                .collect();
            let area = vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent: vk::Extent2D {
                    width: 4,
                    height: 4,
                },
            };
            let viewport = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: 4.0,
                height: 4.0,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            let to_copy = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
            // SAFETY: recording; every object lives until `once` waits.
            unsafe {
                d.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_general),
                );
                d.cmd_begin_rendering(
                    cb,
                    &vk::RenderingInfo::default()
                        .render_area(area)
                        .layer_count(1)
                        .color_attachments(&attachments),
                );
                d.cmd_bind_pipeline(cb, p.bind_point, p.pipeline);
                // Every dynamic state (DYNAMIC_STATES; no vertex input here).
                d.cmd_set_viewport_with_count(cb, &[viewport]);
                d.cmd_set_scissor_with_count(cb, &[area]);
                d.cmd_set_primitive_topology(cb, vk::PrimitiveTopology::TRIANGLE_LIST);
                d.cmd_set_blend_constants(cb, &[0.0; 4]);
                d.cmd_set_stencil_reference(cb, vk::StencilFaceFlags::FRONT_AND_BACK, 0);
                d.cmd_set_depth_bounds(cb, 0.0, 1.0);
                d.cmd_push_constants(cb, p.layout, vk::ShaderStageFlags::ALL, 0, &push);
                d.cmd_draw(cb, 3, 1, 0, 0);
                d.cmd_end_rendering(cb);
                d.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().memory_barriers(&to_copy),
                );
                for (i, &(image, ..)) in t.images.iter().enumerate() {
                    let r = [vk::BufferImageCopy::default()
                        .buffer_offset(i as u64 * 64)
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
                    d.cmd_copy_image_to_buffer(
                        cb,
                        image,
                        vk::ImageLayout::GENERAL,
                        t.back.buffer,
                        &r,
                    );
                }
            }
            dev.host_read_barrier(cb);
        })
        .unwrap();
        let w = t.back.words();
        let mut out = [[0u32; 16]; 2];
        out[0].copy_from_slice(&w[..16]);
        out[1].copy_from_slice(&w[16..32]);
        out
    }

    fn key(blend_on_integer: bool) -> GraphicsKey {
        let blend0 = Blend {
            enable: true,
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
            write_mask: vk::ColorComponentFlags::RGBA,
            logic_op: None,
        };
        // Run 283: a MAX blend into an integer target. The pool forces it off
        // (else VVL reports blending on a format without BLEND).
        let blend1 = Blend {
            enable: blend_on_integer,
            color: (vk::BlendFactor::ONE, vk::BlendFactor::ONE, vk::BlendOp::MAX),
            alpha: (vk::BlendFactor::ONE, vk::BlendFactor::ONE, vk::BlendOp::MAX),
            write_mask: vk::ColorComponentFlags::R,
            logic_op: None,
        };
        GraphicsKey {
            stages: vec![(Stage::Vertex, [1; 32]), (Stage::Pixel, [2; 32])],
            color_formats: FORMATS.to_vec(),
            depth_format: vk::Format::UNDEFINED,
            stencil_format: vk::Format::UNDEFINED,
            samples: vk::SampleCountFlags::TYPE_1,
            sample_mask: !0,
            blend: vec![blend0, blend1],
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

    #[test]
    #[ignore = "WP-08: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_graphics_libraries_link_and_draw() {
        // A vertex + pixel pair, each with its own push part (VS at 0, PS at 16),
        // linked from GPL libraries, draws a full-target triangle into an RGBA8
        // and an R32_UINT target (blend asked for on the integer one: forced off).
        // The optimised pipeline replaces the fast-linked one and draws the same
        // pixels. One key, one pipeline: asking again gives the same one.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let w = world(dev, "gfx");
        let pool = CompilePool::new(dev, w.layouts.clone(), w.cache.clone(), 2).unwrap();
        let programs = || {
            vec![
                (Stage::Vertex, spirv(TRI_VERT, 0), root(2, vec![], 0)),
                (Stage::Pixel, spirv(TRI_FRAG, 0), root(4, vec![], 16)),
            ]
        };
        let t = pool.graphics(&key(true), programs());
        let fast = pool.wait(t).unwrap();
        assert_eq!(fast.bind_point, vk::PipelineBindPoint::GRAPHICS);
        assert_eq!(fast.push_bytes, 32);
        assert_eq!(fast.push[Stage::Pixel as usize].base, 16);
        let tg = targets(dev);
        let want_rgba = u32::from_le_bytes([10, 200, 30, 255]);
        let got = draw(dev, &fast, &tg);
        k.vvl_check().unwrap();
        assert_eq!(got[0], [want_rgba; 16], "RGBA8 target");
        assert_eq!(
            got[1], [0xDEAD_BEEF; 16],
            "R32_UINT target, blend forced off"
        );

        // The optimised pipeline arrives (2-4 background threads) and draws the same.
        let start = std::time::Instant::now();
        let best = loop {
            let p = pool.get(t).unwrap().unwrap();
            if p.optimised {
                break p;
            }
            assert!(
                start.elapsed().as_secs() < 60,
                "no optimised pipeline in 60 s"
            );
            std::thread::sleep(std::time::Duration::from_millis(20));
        };
        assert_eq!(
            draw(dev, &best, &tg),
            got,
            "the optimised pipeline draws the same"
        );
        // The same key again: the same pipeline (keyed by the whole GraphicsKey).
        let again = pool.wait(pool.graphics(&key(true), programs())).unwrap();
        assert_eq!(again.pipeline, best.pipeline);
        // Another key (blend off on the integer target): another pipeline, same pixels.
        let other = pool.wait(pool.graphics(&key(false), programs())).unwrap();
        assert_ne!(other.pipeline, best.pipeline);
        assert_eq!(draw(dev, &other, &tg), got);
        k.vvl_check().unwrap();

        pool.destroy(dev);
        drop_targets(dev, tg);
        assert!(Cache::open(&w.dir).unwrap().pipeline_blob().is_some());
        w.end(dev);
        k.vvl_check().unwrap();
    }
}
