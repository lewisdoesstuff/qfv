//! What draws and long programs cost the card (the long GPU steps, 12-22),
//! with programs of our own that do next to nothing:
//!
//! - [`meshlets`]: one mesh draw of many meshlets that all write the same
//!   output, through programs that declare more or less of it. The card sets a
//!   meshlet's output memory aside before the program runs, so by what it
//!   declares, less what the pixel program does not read (by component).
//! - [`streams`]: the same number of meshlets in draws of a few each, by the
//!   length of the mesh program and whether each draw has its own.
//! - [`mesh_pages`]: mesh programs that wait for their reads, from memory on
//!   64 KiB pages and on big ones.
//! - [`ahead`]: what a task program before the mesh program changes: the groups
//!   of a draw then go to all shader cores, and it can make the reads that all
//!   threads of a meshlet share.
//! - [`draws`]: many draws of one meshlet, with the programs changed between
//!   them or not.
//! - [`code`]: the same number of instructions run as a short loop many times
//!   over or as a long one a few times: what the instruction caches hold.
//! - [`cold`]: many programs run once each, found in the instruction caches,
//!   in the L2 or only in memory.
//! - [`split`]: a title-sized mesh draw against the same with its dependent
//!   reads, or all of its vertices, made by a compute program first; small
//!   groups packed into large ones; whether dispatches and draws overlap.
//!
//! Timed as [`crate::scaling`] times its passes: medians of rounds in which
//! the subjects take turns.

pub mod split;

use ash::vk;

use crate::ctx::{Buf, Ctx, bytes_of};
use crate::scaling::{BufferPush, Meter, REGION, ROUNDS, Reads, TILE, sparse_region, table};
use crate::spv::draws as programs;

const SIZE: vk::Extent2D = vk::Extent2D {
    width: 1920,
    height: 1080,
};
const FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;
/// The buffer the mesh programs read (`Push::mask` narrows it).
const DATA: u64 = 64 << 20;

/// `shaders/draw.hlsl.txt`'s.
#[repr(C)]
#[derive(Clone, Copy)]
struct Push {
    place: u32,
    pixel: u32,
    verts: u32,
    prims: u32,
    addr: u64,
    mask: u32,
    reads: u32,
    colour: [f32; 4],
    /// The meshlets of the draw and of a task group, for a task program.
    count: u32,
    per: u32,
}

/// What the `mad` to be grown adds, in each of the programs.
const MARK: f32 = 1.2345;
/// `Push::place`: on a pixel, and a meshlet's threads read as one.
const PIXEL: u32 = 1;
const TOGETHER: u32 = 2;
/// The task program makes the reads a meshlet shares.
const AHEAD: u32 = 4;
/// A draw has a task group a meshlet; one in `Push::per` hands on all of theirs.
const SPARSE: u32 = 8;

/// `shaders/code.comp.txt`'s.
#[repr(C)]
#[derive(Clone, Copy)]
struct CodePush {
    out: u64,
    iters: u32,
    spin: u32,
    y: f32,
    pad: u32,
}

/// `spv` with its `Fma` that adds [`MARK`] made a run of `n`: each takes the
/// last one's result and a constant of its own (picked by `seed`), so none
/// folds away.
fn grow(spv: &[u32], n: u32, seed: u32) -> Vec<u32> {
    const OP_EXT_INST: u32 = 12;
    const OP_TYPE_FLOAT: u32 = 22;
    const OP_CONSTANT: u32 = 43;
    const FMA: u32 = 50;
    let mut mark = None;
    let mut out = spv[..5].to_vec();
    let mut next = spv[3];
    let mut constants = None;
    let mut done = false;
    let mut i = 5;
    while i < spv.len() {
        let op = &spv[i..i + (spv[i] >> 16) as usize];
        i += op.len();
        match op[0] & 0xffff {
            OP_TYPE_FLOAT if op[2] == 32 && constants.is_none() => {
                out.extend_from_slice(op);
                constants = Some(next);
                for k in 0..n {
                    let v = 1.0
                        + (seed.wrapping_mul(65_537).wrapping_add(k) & 0x7f_ffff) as f32
                            / 8_388_608.0;
                    out.extend([4 << 16 | OP_CONSTANT, op[1], next, v.to_bits()]);
                    next += 1;
                }
            }
            OP_CONSTANT if op[3] == MARK.to_bits() => {
                mark = Some(op[2]);
                out.extend_from_slice(op);
            }
            OP_EXT_INST if op[4] == FMA && Some(op[7]) == mark => {
                let first = constants.expect("types come before code");
                let mut x = op[5];
                for k in 0..n {
                    let to = if k + 1 == n {
                        op[2]
                    } else {
                        next += 1;
                        next - 1
                    };
                    out.extend([
                        8 << 16 | OP_EXT_INST,
                        op[1],
                        to,
                        op[3],
                        FMA,
                        x,
                        op[6],
                        first + k,
                    ]);
                    x = to;
                }
                done = true;
            }
            _ => out.extend_from_slice(op),
        }
    }
    assert!(done, "the program has no marked Fma to grow");
    out[3] = next;
    out
}

fn module(c: &Ctx, spv: &[u32]) -> Result<vk::ShaderModule, String> {
    let bytes: Vec<u8> = spv.iter().flat_map(|w| w.to_le_bytes()).collect();
    c.shader_module(&bytes)
}

/// The first stage: its program and whether it is a mesh program.
#[derive(Clone, Copy)]
enum First<'a> {
    Mesh(&'a [u32]),
    /// A task program before it.
    TaskMesh(&'a [u32], &'a [u32]),
    Vertex(&'a [u32]),
}

struct Rig {
    meter: Meter,
    mesh: ash::ext::mesh_shader::Device,
    layout: vk::PipelineLayout,
    image: vk::Image,
    view: vk::ImageView,
    memory: vk::DeviceMemory,
    data: Buf,
}

impl Rig {
    fn new(c: &Ctx) -> Result<Rig, String> {
        Rig::sized(c, size_of::<Push>())
    }

    /// With push constants of `push` bytes.
    fn sized(c: &Ctx, push: usize) -> Result<Rig, String> {
        let d = &c.device;
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::ALL)
            .size(push as u32)];
        // SAFETY: valid create info.
        let layout = unsafe {
            d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push),
                None,
            )
        }
        .map_err(|e| e.to_string())?;
        let ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(FORMAT)
            .extent(SIZE.into())
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST);
        // SAFETY: valid create info; fresh memory of the image's own size.
        let (image, memory) = unsafe {
            let image = d.create_image(&ci, None).map_err(|e| e.to_string())?;
            let req = d.get_image_memory_requirements(image);
            let ty = c
                .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                .ok_or("no card memory type")?;
            let ai = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(ty);
            let memory = d.allocate_memory(&ai, None).map_err(|e| e.to_string())?;
            d.bind_image_memory(image, memory, 0)
                .map_err(|e| e.to_string())?;
            (image, memory)
        };
        let vi = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(FORMAT)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                level_count: 1,
                layer_count: 1,
                ..Default::default()
            });
        // SAFETY: valid create info; memory is bound.
        let view = unsafe { d.create_image_view(&vi, None) }.map_err(|e| e.to_string())?;
        let data = c.buffer(
            DATA,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        c.once(|cb| {
            crate::family::transition(
                c,
                image,
                cb,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::GENERAL,
            );
            // SAFETY: recording; ours.
            unsafe { d.cmd_fill_buffer(cb, data.buffer, 0, vk::WHOLE_SIZE, 0) };
            c.barrier(cb);
        })?;
        Ok(Rig {
            meter: Meter::new(c)?,
            mesh: ash::ext::mesh_shader::Device::new(&c.instance, &c.device),
            layout,
            image,
            view,
            memory,
            data,
        })
    }

    /// A pipeline of `first` and `frag`, their `VARIANT`s set.
    fn pipeline(
        &self,
        c: &Ctx,
        first: First<'_>,
        frag: &[u32],
        variants: (u32, u32),
        blend: bool,
    ) -> Result<vk::Pipeline, String> {
        let d = &c.device;
        let (stage, code, name) = match first {
            First::Mesh(m) | First::TaskMesh(_, m) => (vk::ShaderStageFlags::MESH_EXT, m, c"mesh"),
            First::Vertex(v) => (vk::ShaderStageFlags::VERTEX, v, c"vert"),
        };
        let mut modules = vec![module(c, code)?, module(c, frag)?];
        let entry = [vk::SpecializationMapEntry::default().size(4)];
        let data = [variants.0.to_le_bytes(), variants.1.to_le_bytes()];
        let spec = [0, 1].map(|i: usize| {
            vk::SpecializationInfo::default()
                .map_entries(&entry)
                .data(&data[i])
        });
        let mut stages = vec![
            vk::PipelineShaderStageCreateInfo::default()
                .stage(stage)
                .module(modules[0])
                .name(name)
                .specialization_info(&spec[0]),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(modules[1])
                .name(c"frag")
                .specialization_info(&spec[1]),
        ];
        if let First::TaskMesh(t, _) = first {
            modules.push(module(c, t)?);
            stages.push(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::TASK_EXT)
                    .module(modules[2])
                    .name(c"task")
                    .specialization_info(&spec[0]),
            );
        }
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rs = vk::PipelineRasterizationStateCreateInfo::default()
            .cull_mode(vk::CullModeFlags::NONE)
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let att = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(blend)
            .src_color_blend_factor(vk::BlendFactor::ONE)
            .dst_color_blend_factor(vk::BlendFactor::ONE)
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let cbs = vk::PipelineColorBlendStateCreateInfo::default().attachments(&att);
        let dyns = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyns);
        let formats = [FORMAT];
        let mut rend =
            vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
        let ci = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .color_blend_state(&cbs)
            .dynamic_state(&dy)
            .layout(self.layout)
            .push_next(&mut rend)];
        // SAFETY: valid create info; the modules go after the pipeline is made.
        let p = unsafe {
            let p = d.create_graphics_pipelines(vk::PipelineCache::null(), &ci, None);
            for m in modules {
                d.destroy_shader_module(m, None);
            }
            p
        }
        .map_err(|(_, e)| format!("draw pipeline: {e}"))?;
        Ok(p[0])
    }

    /// Card ms of a pass over the image in which `f` draws.
    fn pass(
        &self,
        c: &Ctx,
        name: String,
        f: impl FnOnce(vk::CommandBuffer),
    ) -> Result<f64, String> {
        self.meter.name(name);
        self.meter.ms(c, |cb| self.render(c, cb, f))
    }

    /// Records a pass over the image in which `f` draws.
    fn render(&self, c: &Ctx, cb: vk::CommandBuffer, f: impl FnOnce(vk::CommandBuffer)) {
        let d = &c.device;
        let att = [vk::RenderingAttachmentInfo::default()
            .image_view(self.view)
            .image_layout(vk::ImageLayout::GENERAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE)];
        let area = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: SIZE,
        };
        let ri = vk::RenderingInfo::default()
            .render_area(area)
            .layer_count(1)
            .color_attachments(&att);
        let port = vk::Viewport {
            width: SIZE.width as f32,
            height: SIZE.height as f32,
            max_depth: 1.0,
            ..Default::default()
        };
        // SAFETY: recording; the image is in GENERAL.
        unsafe {
            d.cmd_begin_rendering(cb, &ri);
            d.cmd_set_viewport(cb, 0, &[port]);
            d.cmd_set_scissor(cb, 0, &[area]);
        }
        f(cb);
        // SAFETY: as above.
        unsafe { d.cmd_end_rendering(cb) };
    }

    fn push(&self, c: &Ctx, cb: vk::CommandBuffer, p: &Push) {
        // SAFETY: recording; the layout has the range.
        unsafe {
            c.device
                .cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::ALL, 0, bytes_of(p))
        };
    }

    fn destroy(self, c: &Ctx, pipelines: impl IntoIterator<Item = vk::Pipeline>) {
        let d = &c.device;
        // SAFETY: idle; ours.
        unsafe {
            for p in pipelines {
                d.destroy_pipeline(p, None);
            }
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_image_view(self.view, None);
            d.destroy_image(self.image, None);
            d.free_memory(self.memory, None);
        }
        c.free(&self.data);
        self.meter.destroy(c);
    }
}

/// One draw of [`MESHLETS`] meshlets of 64 vertices and 64 triangles, by what
/// the program declares, us a thousand meshlets.
pub fn meshlets(c: &Ctx) -> Result<(), String> {
    const MESHLETS: u32 = 16_384;
    let r = Rig::new(c)?;
    let subjects = [
        ("128 x 12 slots", programs::MESH128A12, programs::FRAG12),
        ("64 x 12 slots", programs::MESH64A12, programs::FRAG12),
        ("128 x 3 slots", programs::MESH128A3, programs::FRAG3),
        ("64 x 3 slots", programs::MESH64A3, programs::FRAG3),
        (
            "128 x 12 slots, 1 read by the pixel",
            programs::MESH128A12,
            programs::FRAG1,
        ),
        (
            "128 x 12 slots, 3 read",
            programs::MESH128A12,
            programs::FRAG3,
        ),
        (
            "128 x 12 slots, 7 read",
            programs::MESH128A12,
            programs::FRAG7,
        ),
        (
            "128 x 12 slots, 1 component of each",
            programs::MESH128A12,
            programs::FRAG12U1,
        ),
        (
            "128 x 12 slots, 2 components of each",
            programs::MESH128A12,
            programs::FRAG12U2,
        ),
        (
            "128 x 3 slots, 1 read by the pixel",
            programs::MESH128A3,
            programs::FRAG1,
        ),
    ];
    let pipes = subjects
        .iter()
        .map(|s| r.pipeline(c, First::Mesh(s.1), s.2, (0, 0), false))
        .collect::<Result<Vec<_>, _>>()?;
    // (where, dependent reads, rows read)
    let columns = [
        ("clipped", 0, 0, 1),
        ("clipped, 6 near", 0, 6, 4096),
        ("clipped, 6 far", 0, 6, (DATA / 16) as u32),
        ("a pixel", PIXEL, 0, 1),
        ("a pixel, 6 near", PIXEL, 6, 4096),
        ("a pixel, 6 far", PIXEL, 6, (DATA / 16) as u32),
        ("a pixel, 24 far", PIXEL, 24, (DATA / 16) as u32),
    ];
    let mut rows: Vec<(String, Vec<Vec<f64>>)> = subjects
        .iter()
        .map(|s| (s.0.to_string(), vec![Vec::new(); columns.len()]))
        .collect();
    for round in 0..=ROUNDS {
        for (row, (&pipe, s)) in rows.iter_mut().zip(pipes.iter().zip(&subjects)) {
            for (k, &(name, place, reads, span)) in columns.iter().enumerate() {
                let push = Push {
                    place,
                    pixel: 0,
                    verts: 64,
                    prims: 64,
                    addr: r.data.address,
                    mask: span - 1,
                    reads,
                    colour: [0.0; 4],
                    count: 0,
                    per: 0,
                };
                let t = r.pass(c, format!("{} | {name}", s.0), |cb| {
                    r.push(c, cb, &push);
                    // SAFETY: recording; live pipeline.
                    unsafe {
                        c.device
                            .cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                        r.mesh.cmd_draw_mesh_tasks(cb, MESHLETS, 1, 1);
                    }
                })?;
                if round > 0 {
                    row.1[k].push(t * 1e6 / f64::from(MESHLETS));
                }
            }
        }
    }
    let names: Vec<&str> = columns.iter().map(|c| c.0).collect();
    table("scaling.meshlets (ns a meshlet)", &names, &rows);
    r.destroy(c, pipes);
    Ok(())
}

/// Streams of draws as a title's: 16 Ki meshlets of 64 vertices and 64
/// triangles, some to a draw, by the length of the mesh program and whether
/// each draw has its own of 128. ns a meshlet.
pub fn streams(c: &Ctx) -> Result<(), String> {
    const MESHLETS: u32 = 16_384;
    const A_DRAW: [u32; 4] = [1, 4, 16, 64];
    /// The card's instructions are 16 bytes.
    const KIB: u32 = 64;
    let r = Rig::new(c)?;
    let shapes: [(&str, &[u32], &[u32]); 2] = [
        ("128 x 8 slots", programs::MESH128A7, programs::FRAG7),
        ("64 x 8 slots", programs::MESH64A7, programs::FRAG7),
    ];
    let mut sets = Vec::new();
    for (shape, mesh, frag) in shapes {
        for kib in [0, 8, 24] {
            let pipes = (0..128)
                .map(|v| {
                    if kib == 0 {
                        r.pipeline(c, First::Mesh(mesh), frag, (v, 0), false)
                    } else {
                        let long = grow(mesh, kib * KIB, v);
                        r.pipeline(c, First::Mesh(&long), frag, (0, 0), false)
                    }
                })
                .collect::<Result<Vec<_>, _>>()?;
            for n in [1, 128] {
                sets.push((
                    format!("{shape}, {kib} KiB, {n} programs"),
                    pipes[..n].to_vec(),
                ));
            }
        }
    }
    let columns: Vec<(String, u32, u32)> = [0, 6]
        .into_iter()
        .flat_map(|reads| A_DRAW.map(|m| (format!("{m} a draw, {reads} reads"), m, reads)))
        .collect();
    let mut rows: Vec<(String, Vec<Vec<f64>>)> = sets
        .iter()
        .map(|s| (s.0.clone(), vec![Vec::new(); columns.len()]))
        .collect();
    for round in 0..=9 {
        for (row, (name, pipes)) in rows.iter_mut().zip(&sets) {
            for (k, (column, a_draw, reads)) in columns.iter().enumerate() {
                let t = r.pass(c, format!("{name} | {column}"), |cb| {
                    for i in 0..MESHLETS / a_draw {
                        let push = Push {
                            place: PIXEL | TOGETHER,
                            pixel: i * a_draw,
                            verts: 64,
                            prims: 64,
                            addr: r.data.address,
                            mask: (DATA / 16) as u32 - 1,
                            reads: *reads,
                            colour: [0.0; 4],
                            count: 0,
                            per: 0,
                        };
                        // SAFETY: recording; live pipelines.
                        unsafe {
                            if i == 0 || pipes.len() > 1 {
                                c.device.cmd_bind_pipeline(
                                    cb,
                                    vk::PipelineBindPoint::GRAPHICS,
                                    pipes[i as usize % pipes.len()],
                                );
                            }
                            r.push(c, cb, &push);
                            r.mesh.cmd_draw_mesh_tasks(cb, *a_draw, 1, 1);
                        }
                    }
                })?;
                if round > 0 {
                    row.1[k].push(t * 1e6 / f64::from(MESHLETS));
                }
            }
        }
    }
    let names: Vec<&str> = columns.iter().map(|c| c.0.as_str()).collect();
    table("scaling.streams (ns a meshlet)", &names, &rows);
    let mut all: Vec<vk::Pipeline> = sets.into_iter().flat_map(|s| s.1).collect();
    all.sort_unstable();
    all.dedup();
    r.destroy(c, all);
    Ok(())
}

/// What the title's 64 KiB pages cost a mesh program that waits for its
/// reads: one draw of 16 Ki meshlets, six reads one after the other, each
/// meshlet's threads on neighbouring rows or on rows of their own. ns a
/// meshlet.
pub fn mesh_pages(c: &Ctx) -> Result<(), String> {
    const MESHLETS: u32 = 16_384;
    const SPAN_MB: [u64; 4] = [16, 64, 256, 1024];
    let d = &c.device;
    let r = Rig::new(c)?;
    let regions = [
        sparse_region(c, "sparse, one bind", REGION, REGION, false)?,
        sparse_region(c, "sparse, 64 KiB scattered (ours)", 4 << 20, TILE, true)?,
    ];
    c.once(|cb| {
        for g in &regions {
            // SAFETY: recording; the whole buffer is bound.
            unsafe { d.cmd_fill_buffer(cb, g.buffer, 0, vk::WHOLE_SIZE, 0) };
        }
        c.barrier(cb);
    })?;
    let shapes: [(&str, &[u32], &[u32]); 2] = [
        ("128 x 8 slots", programs::MESH128A7, programs::FRAG7),
        ("64 x 3 slots", programs::MESH64A3, programs::FRAG3),
    ];
    let pipes = shapes
        .iter()
        .map(|s| r.pipeline(c, First::Mesh(s.1), s.2, (0, 0), false))
        .collect::<Result<Vec<_>, _>>()?;
    let columns: Vec<(String, u32, u64)> = [("together", TOGETHER), ("apart", 0)]
        .into_iter()
        .flat_map(|(n, place)| SPAN_MB.map(|mb| (format!("{n}, {mb} MiB"), place, mb)))
        .collect();
    let mut rows = Vec::new();
    for (shape, &pipe) in shapes.iter().zip(&pipes) {
        for g in &regions {
            rows.push((
                format!("{}, {}", shape.0, g.name),
                vec![Vec::new(); columns.len()],
                pipe,
                g.address,
            ));
        }
    }
    for round in 0..=ROUNDS as u32 {
        for (name, ms, pipe, address) in &mut rows {
            for (k, (column, place, mb)) in columns.iter().enumerate() {
                let push = Push {
                    place: PIXEL | place,
                    // (other rows each round)
                    pixel: round * MESHLETS,
                    verts: 64,
                    prims: 64,
                    addr: *address,
                    mask: ((mb << 20) / 16) as u32 - 1,
                    reads: 6,
                    colour: [0.0; 4],
                    count: 0,
                    per: 0,
                };
                let t = r.pass(c, format!("{name} | {column}"), |cb| {
                    r.push(c, cb, &push);
                    // SAFETY: recording; live pipeline.
                    unsafe {
                        d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, *pipe);
                        r.mesh.cmd_draw_mesh_tasks(cb, MESHLETS, 1, 1);
                    }
                })?;
                if round > 0 {
                    ms[k].push(t * 1e6 / f64::from(MESHLETS));
                }
            }
        }
    }
    let names: Vec<&str> = columns.iter().map(|c| c.0.as_str()).collect();
    let rows: Vec<(String, Vec<Vec<f64>>)> = rows.into_iter().map(|r| (r.0, r.1)).collect();
    table("scaling.mesh_pages (ns a meshlet)", &names, &rows);
    // SAFETY: idle; ours.
    unsafe {
        for g in regions {
            d.destroy_buffer(g.buffer, None);
            for m in g.memory {
                d.free_memory(m, None);
            }
        }
    }
    r.destroy(c, pipes);
    Ok(())
}

/// What a task program before the mesh program changes. 16 Ki meshlets of 64
/// vertices and 64 triangles, some to a draw, each with reads that depend on
/// one another: some that all its threads share, then some of each thread's
/// own. The task program hands on a number of meshlets a group, and makes the
/// shared reads (ahead of the memory that is set aside for a meshlet's output)
/// or leaves them to the mesh program. ns a meshlet.
///
/// It makes draws of some ten to a hundred meshlets up to twice as fast and
/// draws of one or two up to three times as slow. The title's draws are mostly
/// the small ones (six in ten have four meshlets at most), and a task stage in
/// front of all its mesh programs cost 1.5 ms a frame, so the backend has none.
pub fn ahead(c: &Ctx) -> Result<(), String> {
    const MESHLETS: u32 = 16_384;
    const A_DRAW: [u32; 4] = [1, 8, 32, 128];
    /// Draws of clipped triangles: each with push constants of its own, as
    /// above, or all of one indirect call.
    const CLIPPED: [(u32, bool); 5] = [
        (32, false),
        (32, true),
        (128, false),
        (128, true),
        (MESHLETS, false),
    ];
    /// (name, shared and own reads, rows they are in)
    const READS: [(&str, u32, u32, u64); 3] = [
        ("no reads", 0, 0, 1),
        ("2+3 in 8 MiB", 2, 3, (8 << 20) / 16),
        ("2+3 in 64 MiB", 2, 3, DATA / 16),
    ];
    /// (name, meshlets a task group, `Push::place`)
    const TASKS: [(&str, u32, u32); 7] = [
        ("no task", 0, 0),
        ("task of 1", 1, 0),
        ("task of 8", 8, 0),
        ("task of 32", 32, 0),
        ("task of 32, a group each", 32, SPARSE),
        ("task of 1, reads ahead", 1, AHEAD),
        ("task of 32, reads ahead", 32, AHEAD),
    ];
    let r = Rig::new(c)?;
    let shapes: [(&str, &[u32], &[u32], &[u32]); 3] = [
        (
            "128 x 13",
            programs::SHARED128A12,
            programs::AHEAD128A12,
            programs::FRAG12,
        ),
        (
            "128 x 8",
            programs::SHARED128A7,
            programs::AHEAD128A7,
            programs::FRAG7,
        ),
        (
            "64 x 8",
            programs::SHARED64A7,
            programs::AHEAD64A7,
            programs::FRAG7,
        ),
    ];
    let mut subjects = Vec::new();
    let mut pipes = Vec::new();
    for (shape, alone, after, frag) in shapes {
        let a = r.pipeline(c, First::Mesh(alone), frag, (0, 0), false)?;
        let b = r.pipeline(
            c,
            First::TaskMesh(programs::TASK, after),
            frag,
            (0, 0),
            false,
        )?;
        pipes.extend([a, b]);
        for (task, per, place) in TASKS {
            subjects.push((
                format!("{shape}, {task}"),
                if per == 0 { a } else { b },
                per,
                place,
            ));
        }
    }
    let mut columns: Vec<(String, (u32, u32, u64), u32, u32, bool)> = READS
        .into_iter()
        .flat_map(|(n, a, b, rows)| {
            A_DRAW.map(|m| (format!("{n}, {m}"), (a, b, rows), m, PIXEL, false))
        })
        .collect();
    columns.extend(CLIPPED.map(|(m, one)| {
        let (n, a, b, rows) = READS[1];
        let call = if one { ", one call" } else { "" };
        (format!("{n}, {m}, clipped{call}"), (a, b, rows), m, 0, one)
    }));
    // The arguments of the draws of one call, by meshlets a draw.
    let args = c.buffer(
        2 * u64::from(MESHLETS / 32) * 12,
        vk::BufferUsageFlags::INDIRECT_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let half = u64::from(MESHLETS / 32) * 12;
    c.once(|cb| {
        for (k, m) in [32u32, 128].into_iter().enumerate() {
            let words: Vec<u8> = (0..MESHLETS / m)
                .flat_map(|_| [m, 1, 1])
                .flat_map(u32::to_le_bytes)
                .collect();
            // SAFETY: recording; inside the buffer, under 64 KiB.
            unsafe {
                c.device
                    .cmd_update_buffer(cb, args.buffer, k as u64 * half, &words)
            };
        }
        c.barrier(cb);
    })?;
    let mut rows: Vec<(String, Vec<Vec<f64>>)> = subjects
        .iter()
        .map(|s| (s.0.clone(), vec![Vec::new(); columns.len()]))
        .collect();
    for round in 0..=ROUNDS as u32 {
        for (row, (name, pipe, per, place)) in rows.iter_mut().zip(&subjects) {
            for (k, (column, (shared, own, span), a_draw, pixel, one_call)) in
                columns.iter().enumerate()
            {
                // (a call's arguments are the meshlets, a task group each)
                if *one_call && *per > 1 && place & SPARSE == 0 {
                    continue;
                }
                let t = r.pass(c, format!("{name} | {column}"), |cb| {
                    // SAFETY: recording; live pipeline.
                    unsafe {
                        c.device
                            .cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, *pipe);
                    }
                    let calls = if *one_call { 1 } else { MESHLETS / a_draw };
                    for i in 0..calls {
                        let push = Push {
                            place: pixel | place,
                            // (other rows each round)
                            pixel: round * MESHLETS + i * a_draw,
                            verts: 64,
                            prims: 64,
                            addr: r.data.address,
                            mask: *span as u32 - 1,
                            reads: shared | own << 16,
                            colour: [0.0; 4],
                            count: *a_draw,
                            per: *per,
                        };
                        r.push(c, cb, &push);
                        let groups = match per {
                            0 => *a_draw,
                            _ if place & SPARSE != 0 => *a_draw,
                            n => a_draw.div_ceil(*n),
                        };
                        // SAFETY: recording; the records are in the buffer.
                        unsafe {
                            if *one_call {
                                let at = if *a_draw == 32 { 0 } else { half };
                                r.mesh.cmd_draw_mesh_tasks_indirect(
                                    cb,
                                    args.buffer,
                                    at,
                                    MESHLETS / a_draw,
                                    12,
                                );
                            } else {
                                r.mesh.cmd_draw_mesh_tasks(cb, groups, 1, 1);
                            }
                        }
                    }
                })?;
                if round > 0 {
                    row.1[k].push(t * 1e6 / f64::from(MESHLETS));
                }
            }
        }
    }
    let names: Vec<&str> = columns.iter().map(|c| c.0.as_str()).collect();
    table("scaling.ahead (ns a meshlet)", &names, &rows);
    c.free(&args);
    r.destroy(c, pipes);
    Ok(())
}

/// [`DRAWS`] draws, one meshlet (or triangle) each, us a draw: with one
/// pipeline, and with the pipeline changed before each draw.
pub fn draws(c: &Ctx) -> Result<(), String> {
    const DRAWS: usize = 2048;
    const PROGRAMS: u32 = 128;
    const LONG: u32 = 64;
    let r = Rig::new(c)?;
    let small = First::Mesh(programs::MESH3);
    let wide = First::Mesh(programs::MESH128A12);
    let vertex = First::Vertex(programs::VERT1);
    let many = |first: First<'_>, frag: &[u32], n: u32, a: bool, b: bool| {
        (1..=n)
            .map(|v| {
                let of = |on: bool| if on { v } else { 0 };
                r.pipeline(c, first, frag, (of(a), of(b)), false)
            })
            .collect::<Result<Vec<_>, _>>()
    };
    let mesh_one = many(small, programs::FRAG1, 1, false, false)?;
    let vert_one = many(vertex, programs::FRAG1, 1, false, false)?;
    let wide_one = many(wide, programs::FRAG12, 1, false, false)?;
    let blend = r.pipeline(c, small, programs::FRAG1, (0, 0), true)?;
    // A pixel program of about 32 KiB of the card's code (16 bytes each).
    let long = (0..LONG)
        .map(|v| r.pipeline(c, small, &grow(programs::FRAG1, 2048, v), (0, 0), false))
        .collect::<Result<Vec<_>, _>>()?;
    struct Set {
        name: &'static str,
        pipes: Vec<vk::Pipeline>,
        /// Vertices and triangles a draw.
        size: (u32, u32),
    }
    let tiny = (3, 1);
    let set = |name, pipes, size| Set { name, pipes, size };
    let sets = [
        set("mesh: one pipeline", mesh_one.clone(), tiny),
        set("mesh: blend on and off", vec![mesh_one[0], blend], tiny),
        set(
            "mesh: pixel programs",
            many(small, programs::FRAG1, PROGRAMS, false, true)?,
            tiny,
        ),
        set(
            "mesh: mesh programs",
            many(small, programs::FRAG1, PROGRAMS, true, false)?,
            tiny,
        ),
        set(
            "mesh: both",
            many(small, programs::FRAG1, PROGRAMS, true, true)?,
            tiny,
        ),
        set(
            "mesh: one pipeline, 32 KiB pixel program",
            vec![long[0]],
            tiny,
        ),
        set("mesh: 64 of them", long, tiny),
        set("mesh, 128 x 12 slots: one pipeline", wide_one, (64, 64)),
        set(
            "mesh, 128 x 12 slots: both",
            many(wide, programs::FRAG12, PROGRAMS, true, true)?,
            (64, 64),
        ),
        set("vertex: one pipeline", vert_one.clone(), tiny),
        set(
            "vertex: pixel programs",
            many(vertex, programs::FRAG1, PROGRAMS, false, true)?,
            tiny,
        ),
        set(
            "vertex: both",
            many(vertex, programs::FRAG1, PROGRAMS, true, true)?,
            tiny,
        ),
        set(
            "mesh and vertex by turns",
            vec![mesh_one[0], vert_one[0]],
            tiny,
        ),
    ];
    let is_vertex = |s: &Set, i: usize| {
        s.name.starts_with("vertex") || (s.name.starts_with("mesh and") && i % 2 == 1)
    };
    // (where, whether the pipeline is bound again before each draw)
    let columns = [("clipped", 0), ("a pixel", 1)];
    let mut rows: Vec<(String, Vec<Vec<f64>>)> = sets
        .iter()
        .map(|s| (s.name.to_string(), vec![Vec::new(); columns.len()]))
        .collect();
    for round in 0..=ROUNDS {
        for (row, s) in rows.iter_mut().zip(&sets) {
            for (k, &(name, place)) in columns.iter().enumerate() {
                let t = r.pass(c, format!("{} | {name}", s.name), |cb| {
                    for i in 0..DRAWS {
                        let push = Push {
                            place,
                            pixel: i as u32,
                            verts: s.size.0,
                            prims: s.size.1,
                            addr: r.data.address,
                            mask: 0,
                            reads: 0,
                            colour: [0.5, 0.25, 0.0, 0.0],
                            count: 0,
                            per: 0,
                        };
                        // SAFETY: recording; live pipelines.
                        unsafe {
                            if i == 0 || s.pipes.len() > 1 {
                                c.device.cmd_bind_pipeline(
                                    cb,
                                    vk::PipelineBindPoint::GRAPHICS,
                                    s.pipes[i % s.pipes.len()],
                                );
                            }
                            r.push(c, cb, &push);
                            if is_vertex(s, i) {
                                c.device.cmd_draw(cb, 3, 1, 0, 0);
                            } else {
                                r.mesh.cmd_draw_mesh_tasks(cb, 1, 1, 1);
                            }
                        }
                    }
                })?;
                if round > 0 {
                    row.1[k].push(t * 1e3 / DRAWS as f64);
                }
            }
        }
    }
    let names: Vec<&str> = columns.iter().map(|c| c.0).collect();
    table("scaling.draws (us a draw)", &names, &rows);
    // The two single pipelines are in more than one set.
    let mut all: Vec<vk::Pipeline> = sets.into_iter().flat_map(|s| s.pipes).collect();
    all.sort_unstable();
    all.dedup();
    r.destroy(c, all);
    Ok(())
}

/// The same instructions as loops of 2 KiB to 1 MiB of the card's code: the
/// share of the best rate each reaches.
pub fn code(c: &Ctx) -> Result<(), String> {
    /// Instructions a subgroup runs with every slot of the card taken.
    const RUN: u32 = 1 << 16;
    const KIB: [u32; 15] = [
        2, 8, 16, 24, 32, 48, 64, 96, 128, 160, 192, 256, 384, 512, 1024,
    ];
    let d = &c.device;
    let push = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .size(size_of::<CodePush>() as u32)];
    // SAFETY: valid create info.
    let layout = unsafe {
        d.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push),
            None,
        )
    }
    .map_err(|e| e.to_string())?;
    let out = c.buffer(
        4096,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let meter = Meter::new(c)?;
    let pipes = KIB
        .iter()
        .map(|kib| {
            let spv = grow(programs::CODE, kib * 64, *kib);
            let m = module(c, &spv)?;
            let ci = [vk::ComputePipelineCreateInfo::default()
                .stage(
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::COMPUTE)
                        .module(m)
                        .name(c"main"),
                )
                .layout(layout)];
            // SAFETY: valid create info; the module goes after the pipeline is made.
            let p = unsafe {
                let p = d.create_compute_pipelines(vk::PipelineCache::null(), &ci, None);
                d.destroy_shader_module(m, None);
                p
            }
            .map_err(|(_, e)| format!("code pipeline: {e}"))?;
            Ok(p[0])
        })
        .collect::<Result<Vec<_>, String>>()?;
    // Subgroups an SM (of 70), and whether they start apart: those of one
    // draw or dispatch rarely stay in step.
    let columns = [
        ("96 in step", 96u32, false),
        ("96 apart", 96, true),
        ("16 in step", 16, false),
        ("16 apart", 16, true),
    ];
    let mut rows: Vec<(String, Vec<Vec<f64>>)> = KIB
        .iter()
        .map(|k| (format!("{k} KiB"), vec![Vec::new(); columns.len()]))
        .collect();
    let time = |pipe, groups: u32, iters: u32, spin: u32| {
        meter.ms(c, |cb| {
            let push = CodePush {
                out: out.address,
                iters,
                spin,
                y: 0.5,
                pad: 0,
            };
            // SAFETY: recording; live pipeline and buffer.
            unsafe {
                d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
                d.cmd_push_constants(
                    cb,
                    layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytes_of(&push),
                );
                d.cmd_dispatch(cb, groups, 1, 1);
            }
        })
    };
    for round in 0..=6 {
        for ((row, &kib), &pipe) in rows.iter_mut().zip(&KIB).zip(&pipes) {
            for (k, &(_, warps, apart)) in columns.iter().enumerate() {
                let groups = 70 * warps;
                // The same work in total whatever the number of subgroups.
                let run = RUN * 96 / warps;
                let n = kib * 64;
                let iters = (run / n).max(1);
                let spin = if apart { n } else { 0 };
                let mut t = time(pipe, groups, iters, spin)?;
                if apart {
                    // Less what coming apart takes by itself.
                    t -= time(pipe, groups, 0, spin)? / 2.0;
                }
                if round > 0 {
                    let ran = f64::from(groups) * f64::from(iters) * f64::from(n);
                    // Billions of subgroup instructions a second.
                    row.1[k].push(ran / (t * 1e6));
                }
            }
        }
    }
    let names: Vec<&str> = columns.iter().map(|c| c.0).collect();
    table("scaling.code (G subgroup instructions/s)", &names, &rows);
    // SAFETY: idle; ours.
    unsafe {
        for p in pipes {
            d.destroy_pipeline(p, None);
        }
        d.destroy_pipeline_layout(layout, None);
    }
    c.free(&out);
    meter.destroy(c);
    Ok(())
}

/// Many programs, each run once: a program the card has not run for a while
/// is not in its instruction caches, and a warp fetches it as it goes. The
/// time of a call that finds its program there, in the L2 only, or nowhere.
pub fn cold(c: &Ctx) -> Result<(), String> {
    const PROGRAMS: usize = 96;
    const KIB: [u32; 5] = [4, 16, 32, 64, 128];
    let d = &c.device;
    let push = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .size(size_of::<CodePush>() as u32)];
    // SAFETY: valid create info.
    let layout = unsafe {
        d.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push),
            None,
        )
    }
    .map_err(|e| e.to_string())?;
    let out = c.buffer(
        4096,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let evict = c.buffer(
        512 << 20,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let reads = Reads::new(c)?;
    let meter = Meter::new(c)?;
    let make = |kib: u32, i: usize| -> Result<vk::Pipeline, String> {
        let spv = grow(programs::CODE, kib * 64, kib * 1000 + i as u32);
        // SAFETY: valid code (`c` stays on its own thread).
        let m = unsafe {
            d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spv), None)
        }
        .map_err(|e| format!("cold module: {e}"))?;
        let ci = [vk::ComputePipelineCreateInfo::default()
            .stage(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(m)
                    .name(c"main"),
            )
            .layout(layout)];
        // SAFETY: valid create info; the module goes after the pipeline is made.
        let p = unsafe {
            let p = d.create_compute_pipelines(vk::PipelineCache::null(), &ci, None);
            d.destroy_shader_module(m, None);
            p
        }
        .map_err(|(_, e)| format!("cold pipeline: {e}"))?;
        Ok(p[0])
    };
    let mut sets: Vec<Vec<vk::Pipeline>> = Vec::new();
    for kib in KIB {
        let next = std::sync::atomic::AtomicUsize::new(0);
        let made = std::sync::Mutex::new(vec![vk::Pipeline::null(); PROGRAMS]);
        std::thread::scope(|s| {
            let work: Vec<_> = (0..8)
                .map(|_| {
                    s.spawn(|| -> Result<(), String> {
                        loop {
                            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if i >= PROGRAMS {
                                return Ok(());
                            }
                            let p = make(kib, i)?;
                            made.lock().map_err(|e| e.to_string())?[i] = p;
                        }
                    })
                })
                .collect();
            work.into_iter()
                .try_for_each(|w| w.join().map_err(|_| "a compile panicked".to_string())?)
        })?;
        sets.push(made.into_inner().map_err(|e| e.to_string())?);
    }
    #[derive(Clone, Copy, PartialEq)]
    enum At {
        /// Each call the same program.
        Same,
        /// Its own, all of them just run.
        L2,
        /// Its own, the L2 full of something else.
        Memory,
    }
    // Calls, groups a call, and where the programs are.
    let columns = [
        ("96x1 same", PROGRAMS, 1u32, At::Same),
        ("96x1 in L2", PROGRAMS, 1, At::L2),
        ("96x1 in VRAM", PROGRAMS, 1, At::Memory),
        ("96x64 same", PROGRAMS, 64, At::Same),
        ("96x64 in L2", PROGRAMS, 64, At::L2),
        ("96x64 in VRAM", PROGRAMS, 64, At::Memory),
        ("1x1 warm", 1, 1, At::Same),
        ("1x1 in L2", 1, 1, At::L2),
        ("1x1 in VRAM", 1, 1, At::Memory),
        ("1x4096 in L2", 1, 4096, At::L2),
        ("1x4096 in VRAM", 1, 4096, At::Memory),
    ];
    let run =
        |cb: vk::CommandBuffer, set: &[vk::Pipeline], calls: usize, groups: u32, same: bool| {
            let push = CodePush {
                out: out.address,
                iters: 1,
                spin: 0,
                y: 0.5,
                pad: 0,
            };
            // SAFETY: recording; live pipelines and buffer.
            unsafe {
                d.cmd_push_constants(
                    cb,
                    layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytes_of(&push),
                );
                for i in 0..calls {
                    let p = set[if same { 0 } else { i }];
                    d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p);
                    d.cmd_dispatch(cb, groups, 1, 1);
                }
            }
        };
    let rounds = 9;
    let mut rows = Vec::new();
    for (kib, set) in KIB.iter().zip(&sets) {
        let mut cols = vec![Vec::new(); columns.len()];
        for round in 0..=rounds {
            for (col, &(_, calls, groups, at)) in cols.iter_mut().zip(&columns) {
                // Every program run (into the L2), the first one last where
                // it is to be found in the instruction caches.
                c.once(|cb| {
                    run(cb, set, PROGRAMS, 1, false);
                    c.barrier(cb);
                    if at == At::Same {
                        run(cb, set, 1, 4096, true);
                    } else {
                        // Not the one a single call runs.
                        run(cb, &set[PROGRAMS / 2..], PROGRAMS / 2, 1, false);
                    }
                })?;
                if at == At::Memory {
                    c.once(|cb| {
                        let push = BufferPush {
                            addr: evict.address,
                            to: 0,
                            mask: (512 << 16) - 1,
                            iters: 16,
                            mode: 1,
                            seed: round as u32,
                            shift: 0,
                            pad: 0,
                        };
                        reads.record(c, cb, &push, 32 << 10);
                    })?;
                }
                let t = meter.ms(c, |cb| run(cb, set, calls, groups, at == At::Same))?;
                if round > 0 {
                    col.push(t * 1e3);
                }
            }
        }
        rows.push((format!("{kib} KiB"), cols));
    }
    let names: Vec<&str> = columns.iter().map(|c| c.0).collect();
    table("scaling.cold (us in all)", &names, &rows);
    // SAFETY: idle; ours.
    unsafe {
        for p in sets.into_iter().flatten() {
            d.destroy_pipeline(p, None);
        }
        d.destroy_pipeline_layout(layout, None);
    }
    c.free(&out);
    c.free(&evict);
    reads.destroy(c);
    meter.destroy(c);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Counts the instructions `f` accepts.
    fn count(spv: &[u32], f: impl Fn(&[u32]) -> bool) -> usize {
        let (mut i, mut n) = (5, 0);
        while i < spv.len() {
            let len = (spv[i] >> 16) as usize;
            n += usize::from(f(&spv[i..i + len]));
            i += len;
        }
        n
    }

    #[test]
    fn grow_makes_one_fma_a_chain_with_constants_of_its_own() {
        let is_fma = |op: &[u32]| op[0] & 0xffff == 12 && op[4] == 50;
        for spv in [programs::CODE, programs::FRAG1, programs::MESH64A3] {
            // (a mesh program has others, which stay)
            let others = count(spv, is_fma) - 1;
            let grown = grow(spv, 100, 3);
            assert_eq!(count(&grown, is_fma), others + 100);
            // Each takes the result of the one before it.
            let mut last = None;
            let mut constants = std::collections::HashSet::new();
            let mut i = 5;
            while i < grown.len() {
                let op = &grown[i..i + (grown[i] >> 16) as usize];
                i += op.len();
                if is_fma(op) && op[7] >= spv[3] {
                    if let Some(l) = last {
                        assert_eq!(op[5], l);
                    }
                    last = Some(op[2]);
                    assert!(op[2] < grown[3] && constants.insert(op[7]));
                }
            }
            assert_ne!(grow(spv, 100, 4), grown);
        }
    }
}
