//! What the way we make our resources costs the card (the long GPU steps,
//! 12-22): the same passes over images and buffers made the plain way and with
//! each property the backend gives them, one added after the other.
//!
//! - [`images`]: 4K colour and depth targets. The plain way is a dedicated,
//!   `EXCLUSIVE` image with only the usage it needs, in the optimal layouts.
//!   Ours rest in `GENERAL`, carry `STORAGE` and `MUTABLE_FORMAT` where the
//!   title may ask for them, are `CONCURRENT` over graphics and compute, and
//!   either sit in a shared block (`tex::make_image`) or on 64 KiB sparse
//!   tiles (`tex::make_image_aliased`).
//! - [`buffers`]: random 16-byte reads over growing ranges of one buffer, on
//!   its own memory and on sparse pages (the title's memory is a sparse
//!   buffer of 64 KiB pages): what the card's address translation costs.
//! - [`declared`]: the same reads by how the shader declares the buffer (read
//!   only, may be written, `coherent`, `volatile`): whether one of them goes
//!   past L1. And dword by dword, as a translated raw read goes.
//! - [`placement`], [`page_luck`], [`buffer_luck`]: which places in card
//!   memory get big pages, and how often.
//! - [`calls`]: what a dispatch costs the card's front end.
//! - [`stamps`]: what the backend's card-time marks wait for, and what
//!   barriers cost alone.
//!
//! Every pass is timed alone between two `ALL_COMMANDS` timestamps; the
//! subjects take turns for [`ROUNDS`] rounds, so a clock change hits all of
//! them, and the medians are reported in ms, a line a subject.

use std::cell::Cell;

use ash::vk;

use crate::ctx::{Buf, Ctx, bytes_of};
use crate::{report, spv};

pub(crate) const ROUNDS: usize = 15;
/// The images' size (one 4K target; the clears and fills are then well over
/// the timestamps' own cost).
const SIZE: vk::Extent2D = vk::Extent2D {
    width: 3840,
    height: 2160,
};
/// The backend's sparse tile and page (`image_arena::ALIAS_TILE`,
/// `victory_mem::PAGE`).
pub(crate) const TILE: u64 = 64 << 10;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
}

/// `n` places in a scattered order: the same one each run.
fn shuffled(n: u64) -> Vec<u64> {
    let mut v: Vec<u64> = (0..n).collect();
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    for i in (1..v.len()).rev() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        v.swap(i, (s % (i as u64 + 1)) as usize);
    }
    v
}

/// Times one span of commands on the card.
pub(crate) struct Meter {
    pool: vk::QueryPool,
    period_ns: f64,
    /// The next span's name (`VK_PROBE_TICKS=1` prints its raw ticks).
    label: Cell<Option<String>>,
}

impl Meter {
    pub(crate) fn new(c: &Ctx) -> Result<Meter, String> {
        let ci = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(2);
        // SAFETY: valid create info.
        let pool =
            unsafe { c.device.create_query_pool(&ci, None) }.map_err(|e| format!("pool: {e}"))?;
        Ok(Meter {
            pool,
            period_ns: f64::from(c.props.limits.timestamp_period),
            label: Cell::new(None),
        })
    }

    /// Names the next span ([`Self::label`]).
    pub(crate) fn name(&self, label: String) {
        self.label.set(Some(label));
    }

    /// Card ms of what `f` records, its writes made available included.
    pub(crate) fn ms(&self, c: &Ctx, f: impl FnOnce(vk::CommandBuffer)) -> Result<f64, String> {
        let d = &c.device;
        let all = vk::PipelineStageFlags2::ALL_COMMANDS;
        c.once(|cb| {
            // SAFETY: recording; our pool, whose last results were read.
            unsafe {
                d.cmd_reset_query_pool(cb, self.pool, 0, 2);
                c.barrier(cb);
                d.cmd_write_timestamp2(cb, all, self.pool, 0);
            }
            f(cb);
            c.barrier(cb);
            // SAFETY: recording; the query was reset above.
            unsafe { d.cmd_write_timestamp2(cb, all, self.pool, 1) };
        })?;
        let mut t = [0u64; 2];
        // SAFETY: both queries were written by the finished submission.
        unsafe {
            d.get_query_pool_results(
                self.pool,
                0,
                &mut t,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        }
        .map_err(|e| format!("timestamps: {e}"))?;
        // For a trace of the card's counters beside the run.
        if let Some(label) = self.label.take()
            && std::env::var_os("VK_PROBE_TICKS").is_some()
        {
            println!("TICK {} {} {label}", t[0], t[1]);
        }
        Ok(t[1].saturating_sub(t[0]) as f64 * self.period_ns / 1e6)
    }

    pub(crate) fn destroy(self, c: &Ctx) {
        // SAFETY: idle; ours.
        unsafe { c.device.destroy_query_pool(self.pool, None) };
    }
}

/// `bytes` of card memory (`bits`: the resource's memory types).
fn card_memory(
    c: &Ctx,
    bytes: u64,
    bits: u32,
    address: bool,
    dedicated: vk::Image,
) -> Result<vk::DeviceMemory, String> {
    let ty = c
        .memory_type(bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
        .ok_or("no card memory type")?;
    let mut flags =
        vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let mut own = vk::MemoryDedicatedAllocateInfo::default().image(dedicated);
    let mut ai = vk::MemoryAllocateInfo::default()
        .allocation_size(bytes)
        .memory_type_index(ty);
    if address {
        ai = ai.push_next(&mut flags);
    }
    if dedicated != vk::Image::null() {
        ai = ai.push_next(&mut own);
    }
    // SAFETY: valid allocate info.
    unsafe { c.device.allocate_memory(&ai, None) }.map_err(|e| format!("card memory: {e}"))
}

/// Submits `info` on the main queue and waits for it.
fn bind_sparse(c: &Ctx, info: vk::BindSparseInfo<'_>) -> Result<(), String> {
    let d = &c.device;
    // SAFETY: our queue, resources and memory; the fence is waited for and
    // destroyed here.
    unsafe {
        let fence = d
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .map_err(|e| e.to_string())?;
        let r = d
            .queue_bind_sparse(c.queue, &[info], fence)
            .and_then(|()| d.wait_for_fences(&[fence], true, 10_000_000_000));
        d.destroy_fence(fence, None);
        r.map_err(|e| format!("sparse bind: {e}"))
    }
}

// ---- images ---------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum Backing {
    /// Its own (dedicated) allocation.
    Own,
    /// A place in a larger block (`ImageArena`).
    Block,
    /// 64 KiB sparse tiles (`AliasPool`), one after the other or scattered
    /// (a pool in use hands out the free ones, whatever their order).
    Tiles { scattered: bool },
}

/// How an image is made.
#[derive(Clone, Copy)]
struct Setup {
    name: &'static str,
    general: bool,
    storage: bool,
    mutable: bool,
    concurrent: bool,
    backing: Backing,
}

const PLAIN: Setup = Setup {
    name: "plain",
    general: false,
    storage: false,
    mutable: false,
    concurrent: false,
    backing: Backing::Own,
};
const GENERAL: Setup = Setup {
    name: "+general",
    general: true,
    ..PLAIN
};
const STORAGE: Setup = Setup {
    name: "+storage",
    storage: true,
    ..GENERAL
};
const MUTABLE: Setup = Setup {
    name: "+mutable",
    mutable: true,
    ..STORAGE
};
const CONCURRENT: Setup = Setup {
    name: "+concurrent",
    concurrent: true,
    ..MUTABLE
};
const SETUPS: [Setup; 9] = [
    PLAIN,
    GENERAL,
    STORAGE,
    MUTABLE,
    CONCURRENT,
    Setup {
        name: "+block (ours, arena)",
        backing: Backing::Block,
        ..CONCURRENT
    },
    Setup {
        name: "+tiles in order",
        backing: Backing::Tiles { scattered: false },
        ..CONCURRENT
    },
    Setup {
        name: "+tiles scattered (ours, pool)",
        backing: Backing::Tiles { scattered: true },
        ..CONCURRENT
    },
    Setup {
        name: "plain but tiles scattered",
        backing: Backing::Tiles { scattered: true },
        ..PLAIN
    },
];

/// A format and what `fmt::view_family` lists for it (empty: never mutable).
struct Case {
    name: &'static str,
    format: vk::Format,
    family: &'static [vk::Format],
}

const CASES: [Case; 5] = [
    Case {
        name: "rgba8",
        format: vk::Format::R8G8B8A8_UNORM,
        family: &[
            vk::Format::R8G8B8A8_UNORM,
            vk::Format::R8G8B8A8_SRGB,
            vk::Format::R8G8B8A8_UINT,
            vk::Format::R8G8B8A8_SNORM,
            vk::Format::R8G8B8A8_SINT,
        ],
    },
    Case {
        name: "rgba16f",
        format: vk::Format::R16G16B16A16_SFLOAT,
        family: &[
            vk::Format::R16G16B16A16_SFLOAT,
            vk::Format::R16G16B16A16_UNORM,
            vk::Format::R16G16B16A16_UINT,
            vk::Format::R16G16B16A16_SNORM,
            vk::Format::R16G16B16A16_SINT,
        ],
    },
    Case {
        name: "r11g11b10f",
        format: vk::Format::B10G11R11_UFLOAT_PACK32,
        family: &[],
    },
    Case {
        name: "r32f",
        format: vk::Format::R32_SFLOAT,
        family: &[
            vk::Format::R32_SFLOAT,
            vk::Format::R32_UINT,
            vk::Format::R32_SINT,
            vk::Format::E5B9G9R9_UFLOAT_PACK32,
        ],
    },
    Case {
        name: "d32f",
        format: vk::Format::D32_SFLOAT,
        family: &[],
    },
];

fn is_depth(format: vk::Format) -> bool {
    format == vk::Format::D32_SFLOAT
}

struct Img {
    image: vk::Image,
    view: vk::ImageView,
    memory: vk::DeviceMemory,
    set: vk::DescriptorSet,
    setup: Setup,
    depth: bool,
    layout: Cell<vk::ImageLayout>,
}

impl Img {
    fn new(
        c: &Ctx,
        rig: &Rig,
        case: &Case,
        setup: Setup,
        set: vk::DescriptorSet,
    ) -> Result<Img, String> {
        use vk::ImageCreateFlags as F;
        use vk::ImageUsageFlags as U;
        let d = &c.device;
        let depth = is_depth(case.format);
        let mut usage = U::SAMPLED | U::TRANSFER_SRC | U::TRANSFER_DST;
        usage |= if depth {
            U::DEPTH_STENCIL_ATTACHMENT
        } else {
            U::COLOR_ATTACHMENT
        };
        let storage = setup.storage && !depth;
        if storage {
            usage |= U::STORAGE;
        }
        let tiles = matches!(setup.backing, Backing::Tiles { .. });
        let mut flags = F::empty();
        if tiles {
            flags |= F::SPARSE_BINDING;
        }
        if tiles && setup.general {
            flags |= F::ALIAS;
        }
        let mutable = setup.mutable && !case.family.is_empty();
        if mutable {
            flags |= F::MUTABLE_FORMAT | F::EXTENDED_USAGE;
        }
        let mut list = vk::ImageFormatListCreateInfo::default().view_formats(case.family);
        let families = [c.family, rig.compute_family.unwrap_or(c.family)];
        let mut ci = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(vk::ImageType::TYPE_2D)
            .format(case.format)
            .extent(vk::Extent3D {
                width: SIZE.width,
                height: SIZE.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage);
        if setup.concurrent && families[0] != families[1] {
            ci = ci
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(&families);
        }
        if mutable {
            ci = ci.push_next(&mut list);
        }
        // SAFETY: valid create info.
        let image = unsafe { d.create_image(&ci, None) }.map_err(|e| format!("image: {e}"))?;
        // SAFETY: our image.
        let req = unsafe { d.get_image_memory_requirements(image) };
        // A block holds more than the image, which starts inside it.
        let lead = 4u64 << 20;
        let own = match setup.backing {
            Backing::Own => image,
            _ => vk::Image::null(),
        };
        let bytes = req.size.next_multiple_of(TILE) + if tiles { 0 } else { 2 * lead };
        let bytes = if own == image { req.size } else { bytes };
        let memory = card_memory(c, bytes, req.memory_type_bits, false, own)?;
        match setup.backing {
            // SAFETY: a fresh image; memory made for it.
            Backing::Own => unsafe { d.bind_image_memory(image, memory, 0) }
                .map_err(|e| format!("bind: {e}"))?,
            // SAFETY: as above; `lead` is a multiple of any image alignment.
            Backing::Block => {
                unsafe { d.bind_image_memory(image, memory, lead.next_multiple_of(req.alignment)) }
                    .map_err(|e| format!("bind: {e}"))?
            }
            Backing::Tiles { scattered } => {
                if req.alignment > TILE || req.size % TILE != 0 {
                    return Err(format!("tiles of {} bytes", req.alignment));
                }
                let n = req.size / TILE;
                let order = if scattered {
                    shuffled(n)
                } else {
                    (0..n).collect()
                };
                let binds: Vec<vk::SparseMemoryBind> = order
                    .iter()
                    .enumerate()
                    .map(|(i, &at)| {
                        vk::SparseMemoryBind::default()
                            .resource_offset(i as u64 * TILE)
                            .size(TILE)
                            .memory(memory)
                            .memory_offset(at * TILE)
                    })
                    .collect();
                let opaque = [vk::SparseImageOpaqueMemoryBindInfo::default()
                    .image(image)
                    .binds(&binds)];
                bind_sparse(c, vk::BindSparseInfo::default().image_opaque_binds(&opaque))?;
            }
        }
        let view = make_view(c, image, case.format)?;
        let read = if setup.general {
            vk::ImageLayout::GENERAL
        } else {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        };
        rig.write_set(c, set, view, read, if storage { view } else { rig.dummy.1 });
        Ok(Img {
            image,
            view,
            memory,
            set,
            setup,
            depth,
            layout: Cell::new(vk::ImageLayout::UNDEFINED),
        })
    }

    /// To `layout`, or to `GENERAL` for an image that rests there; only the
    /// first time for those.
    fn to(&self, c: &Ctx, cb: vk::CommandBuffer, layout: vk::ImageLayout) {
        let layout = if self.setup.general {
            vk::ImageLayout::GENERAL
        } else {
            layout
        };
        let was = self.layout.replace(layout);
        if was == layout {
            return;
        }
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        let b = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(S::ALL_COMMANDS)
            .src_access_mask(A::MEMORY_WRITE)
            .dst_stage_mask(S::ALL_COMMANDS)
            .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)
            .old_layout(was)
            .new_layout(layout)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(self.image)
            .subresource_range(range(self.depth))];
        // SAFETY: recording outside a pass.
        unsafe {
            c.device
                .cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&b))
        };
    }

    fn destroy(self, c: &Ctx) {
        // SAFETY: idle; ours.
        unsafe {
            c.device.destroy_image_view(self.view, None);
            c.device.destroy_image(self.image, None);
            c.device.free_memory(self.memory, None);
        }
    }
}

fn range(depth: bool) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: if depth {
            vk::ImageAspectFlags::DEPTH
        } else {
            vk::ImageAspectFlags::COLOR
        },
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    }
}

fn make_view(c: &Ctx, image: vk::Image, format: vk::Format) -> Result<vk::ImageView, String> {
    let ci = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(range(is_depth(format)));
    // SAFETY: valid create info; memory is bound.
    unsafe { c.device.create_image_view(&ci, None) }.map_err(|e| format!("view: {e}"))
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DrawPush {
    z: f32,
    noise: u32,
    seed: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ImagePush {
    mode: u32,
    seed: u32,
    w: u32,
    h: u32,
}

/// One timed pass.
#[derive(Clone, Copy)]
enum Op {
    /// A pass that only clears (`loadOp`).
    Clear,
    /// `n` full-screen draws, one colour or a hash of the pixel, over each
    /// other or blended.
    Draw { n: u32, noise: bool, blend: bool },
    /// `n` full-screen depth-only draws at `z`.
    Depth { n: u32, z: f32, test: vk::CompareOp },
    /// `image.comp` over the image in `mode`.
    Compute(u32),
}

const FETCH: Op = Op::Compute(0);
const COLOR_OPS: [(&str, Op); 12] = [
    ("clear", Op::Clear),
    (
        "flat x8",
        Op::Draw {
            n: 8,
            noise: false,
            blend: false,
        },
    ),
    ("fetch", FETCH),
    (
        "blend x8",
        Op::Draw {
            n: 8,
            noise: false,
            blend: true,
        },
    ),
    (
        "noise x8",
        Op::Draw {
            n: 8,
            noise: true,
            blend: false,
        },
    ),
    ("fetch noise", FETCH),
    ("taps/thread", Op::Compute(1)),
    ("taps/group", Op::Compute(4)),
    ("store flat", Op::Compute(2)),
    ("fetch stored", FETCH),
    ("store noise", Op::Compute(3)),
    ("fetch st.noise", FETCH),
];
const DEPTH_OPS: [(&str, Op); 7] = [
    ("clear", Op::Clear),
    (
        "fill x8",
        Op::Depth {
            n: 8,
            z: 0.5,
            test: vk::CompareOp::ALWAYS,
        },
    ),
    (
        "hidden x64",
        Op::Depth {
            n: 64,
            z: 0.75,
            test: vk::CompareOp::LESS,
        },
    ),
    (
        "equal x8",
        Op::Depth {
            n: 8,
            z: 0.5,
            test: vk::CompareOp::EQUAL,
        },
    ),
    ("fetch", FETCH),
    ("taps/thread", Op::Compute(1)),
    ("taps/group", Op::Compute(4)),
];

/// The pipelines and what every subject shares.
struct Rig {
    meter: Meter,
    /// A family with compute and no graphics (`Queues::compute_family`).
    compute_family: Option<u32>,
    draw_layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    compute_layout: vk::PipelineLayout,
    pool: vk::DescriptorPool,
    sampler: vk::Sampler,
    compute: vk::Pipeline,
    modules: [vk::ShaderModule; 2],
    sink: Buf,
    /// A 1x1 storage image for the sets of images without `STORAGE`.
    dummy: (vk::Image, vk::ImageView, vk::DeviceMemory),
}

impl Rig {
    fn new(c: &Ctx) -> Result<Rig, String> {
        let d = &c.device;
        // SAFETY: plain query.
        let families = unsafe {
            c.instance
                .get_physical_device_queue_family_properties(c.pdev)
        };
        let compute_family = families
            .iter()
            .position(|f| {
                f.queue_flags.contains(vk::QueueFlags::COMPUTE)
                    && !f.queue_flags.contains(vk::QueueFlags::GRAPHICS)
            })
            .map(|i| i as u32);
        let stages = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
        let push = [vk::PushConstantRange::default()
            .stage_flags(stages)
            .size(size_of::<DrawPush>() as u32)];
        // SAFETY: valid create info.
        let draw_layout = unsafe {
            d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push),
                None,
            )
        }
        .map_err(|e| e.to_string())?;
        let binding = |i: u32, ty| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(i)
                .descriptor_type(ty)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        };
        let bindings = [
            binding(0, vk::DescriptorType::SAMPLED_IMAGE),
            binding(1, vk::DescriptorType::SAMPLER),
            binding(2, vk::DescriptorType::STORAGE_IMAGE),
            binding(3, vk::DescriptorType::STORAGE_BUFFER),
        ];
        // SAFETY: valid create info.
        let set_layout = unsafe {
            d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }
        .map_err(|e| e.to_string())?;
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(size_of::<ImagePush>() as u32)];
        let sets = [set_layout];
        // SAFETY: valid create info.
        let compute_layout = unsafe {
            d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&sets)
                    .push_constant_ranges(&push),
                None,
            )
        }
        .map_err(|e| e.to_string())?;
        let n = SETUPS.len() as u32;
        let sizes = bindings.map(|b| vk::DescriptorPoolSize {
            ty: b.descriptor_type,
            descriptor_count: n,
        });
        // SAFETY: valid create info.
        let pool = unsafe {
            d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(n)
                    .pool_sizes(&sizes),
                None,
            )
        }
        .map_err(|e| e.to_string())?;
        // SAFETY: valid create info.
        let sampler = unsafe {
            d.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR),
                None,
            )
        }
        .map_err(|e| e.to_string())?;
        let compute = compute_pipeline(c, spv::image_comp(), compute_layout)?;
        let sink = c.buffer(
            4096,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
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
            .usage(vk::ImageUsageFlags::STORAGE);
        // SAFETY: valid create info.
        let image = unsafe { d.create_image(&ci, None) }.map_err(|e| e.to_string())?;
        // SAFETY: our image.
        let req = unsafe { d.get_image_memory_requirements(image) };
        let memory = card_memory(c, req.size, req.memory_type_bits, false, vk::Image::null())?;
        // SAFETY: fresh image and memory.
        unsafe { d.bind_image_memory(image, memory, 0) }.map_err(|e| e.to_string())?;
        let view = make_view(c, image, vk::Format::R8G8B8A8_UNORM)?;
        c.once(|cb| {
            crate::family::transition(
                c,
                image,
                cb,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::GENERAL,
            )
        })?;
        Ok(Rig {
            meter: Meter::new(c)?,
            compute_family,
            draw_layout,
            set_layout,
            compute_layout,
            pool,
            sampler,
            compute,
            modules: [
                c.shader_module(spv::full_vert())?,
                c.shader_module(spv::full_frag())?,
            ],
            sink,
            dummy: (image, view, memory),
        })
    }

    fn sets(&self, c: &Ctx, n: usize) -> Result<Vec<vk::DescriptorSet>, String> {
        let layouts = vec![self.set_layout; n];
        // SAFETY: our pool, idle; every set of the last case is unused now.
        unsafe {
            c.device
                .reset_descriptor_pool(self.pool, vk::DescriptorPoolResetFlags::empty())
                .map_err(|e| e.to_string())?;
            c.device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(self.pool)
                        .set_layouts(&layouts),
                )
                .map_err(|e| e.to_string())
        }
    }

    fn write_set(
        &self,
        c: &Ctx,
        set: vk::DescriptorSet,
        view: vk::ImageView,
        layout: vk::ImageLayout,
        storage: vk::ImageView,
    ) {
        let tex = [vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(layout)];
        let smp = [vk::DescriptorImageInfo::default().sampler(self.sampler)];
        let img = [vk::DescriptorImageInfo::default()
            .image_view(storage)
            .image_layout(vk::ImageLayout::GENERAL)];
        let buf = [vk::DescriptorBufferInfo::default()
            .buffer(self.sink.buffer)
            .range(vk::WHOLE_SIZE)];
        let w = |i: u32, ty| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(i)
                .descriptor_type(ty)
        };
        let writes = [
            w(0, vk::DescriptorType::SAMPLED_IMAGE).image_info(&tex),
            w(1, vk::DescriptorType::SAMPLER).image_info(&smp),
            w(2, vk::DescriptorType::STORAGE_IMAGE).image_info(&img),
            w(3, vk::DescriptorType::STORAGE_BUFFER).buffer_info(&buf),
        ];
        // SAFETY: our set, not in use.
        unsafe { c.device.update_descriptor_sets(&writes, &[]) };
    }

    /// The full-screen pipeline for `format` (colour, blended or not; depth:
    /// no pixel stage, the compare op set per pass).
    fn draw_pipeline(
        &self,
        c: &Ctx,
        format: vk::Format,
        blend: bool,
    ) -> Result<vk::Pipeline, String> {
        let depth = is_depth(format);
        let stage = |s, m| {
            vk::PipelineShaderStageCreateInfo::default()
                .stage(s)
                .module(m)
                .name(c"main")
        };
        let stages = [
            stage(vk::ShaderStageFlags::VERTEX, self.modules[0]),
            stage(vk::ShaderStageFlags::FRAGMENT, self.modules[1]),
        ];
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rs = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let ds = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(depth)
            .depth_write_enable(depth);
        let att = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(blend)
            .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let cbs = vk::PipelineColorBlendStateCreateInfo::default().attachments(if depth {
            &[]
        } else {
            &att
        });
        let dyns = [
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::DEPTH_COMPARE_OP,
        ];
        let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyns);
        let formats = [format];
        let mut rend = if depth {
            vk::PipelineRenderingCreateInfo::default().depth_attachment_format(format)
        } else {
            vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats)
        };
        let ci = [vk::GraphicsPipelineCreateInfo::default()
            .stages(if depth { &stages[..1] } else { &stages })
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .depth_stencil_state(&ds)
            .color_blend_state(&cbs)
            .dynamic_state(&dy)
            .layout(self.draw_layout)
            .push_next(&mut rend)];
        // SAFETY: valid create info.
        let p = unsafe {
            c.device
                .create_graphics_pipelines(vk::PipelineCache::null(), &ci, None)
        }
        .map_err(|(_, e)| format!("draw pipeline: {e}"))?;
        Ok(p[0])
    }

    /// `image.comp` with `push` over 1920x1080 threads of `set`'s image.
    fn taps(&self, c: &Ctx, cb: vk::CommandBuffer, set: vk::DescriptorSet, push: &ImagePush) {
        let d = &c.device;
        // SAFETY: recording; the set and pipeline are ours and match.
        unsafe {
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.compute);
            d.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                self.compute_layout,
                0,
                &[set],
                &[],
            );
            d.cmd_push_constants(
                cb,
                self.compute_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytes_of(push),
            );
            d.cmd_dispatch(cb, 240, 135, 1);
        }
    }

    /// Records `op` over `img`; `pipes`: plain, blended.
    fn record(
        &self,
        c: &Ctx,
        cb: vk::CommandBuffer,
        img: &Img,
        op: Op,
        pipes: &[vk::Pipeline; 2],
        round: u32,
    ) {
        let d = &c.device;
        if let Op::Compute(mode) = op {
            img.to(c, cb, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
            let push = ImagePush {
                mode,
                seed: round,
                w: SIZE.width,
                h: SIZE.height,
            };
            // SAFETY: recording; the set and pipeline are ours and match.
            unsafe {
                d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.compute);
                d.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    self.compute_layout,
                    0,
                    &[img.set],
                    &[],
                );
                d.cmd_push_constants(
                    cb,
                    self.compute_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytes_of(&push),
                );
                d.cmd_dispatch(cb, SIZE.width.div_ceil(8), SIZE.height.div_ceil(8), 1);
            }
            return;
        }
        let layout = if img.depth {
            vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL
        } else {
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
        };
        img.to(c, cb, layout);
        let clear = matches!(op, Op::Clear);
        let att = [vk::RenderingAttachmentInfo::default()
            .image_view(img.view)
            .image_layout(img.layout.get())
            .load_op(if clear {
                vk::AttachmentLoadOp::CLEAR
            } else {
                vk::AttachmentLoadOp::LOAD
            })
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(if img.depth {
                vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: 1.0,
                        stencil: 0,
                    },
                }
            } else {
                vk::ClearValue {
                    color: vk::ClearColorValue { float32: [0.0; 4] },
                }
            })];
        let mut ri = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent: SIZE,
            })
            .layer_count(1);
        ri = if img.depth {
            ri.depth_attachment(&att[0])
        } else {
            ri.color_attachments(&att)
        };
        let (n, z, noise, blend, test) = match op {
            Op::Draw { n, noise, blend } => (n, 0.5, noise, blend, vk::CompareOp::ALWAYS),
            Op::Depth { n, z, test } => (n, z, false, false, test),
            Op::Clear | Op::Compute(_) => (0, 0.0, false, false, vk::CompareOp::ALWAYS),
        };
        let push = DrawPush {
            z,
            noise: u32::from(noise),
            seed: round,
            pad: 0,
        };
        // SAFETY: recording; the attachment is in `img.layout`; dynamic state
        // is set before the draws.
        unsafe {
            d.cmd_begin_rendering(cb, &ri);
            if n > 0 {
                d.cmd_bind_pipeline(
                    cb,
                    vk::PipelineBindPoint::GRAPHICS,
                    pipes[usize::from(blend)],
                );
                d.cmd_set_viewport(
                    cb,
                    0,
                    &[vk::Viewport {
                        x: 0.0,
                        y: 0.0,
                        width: SIZE.width as f32,
                        height: SIZE.height as f32,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    }],
                );
                d.cmd_set_scissor(
                    cb,
                    0,
                    &[vk::Rect2D {
                        offset: vk::Offset2D::default(),
                        extent: SIZE,
                    }],
                );
                d.cmd_set_depth_compare_op(cb, test);
                d.cmd_push_constants(
                    cb,
                    self.draw_layout,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    bytes_of(&push),
                );
                for _ in 0..n {
                    d.cmd_draw(cb, 3, 1, 0, 0);
                }
            }
            d.cmd_end_rendering(cb);
        }
    }

    fn destroy(self, c: &Ctx) {
        let d = &c.device;
        // SAFETY: idle; ours.
        unsafe {
            d.destroy_pipeline(self.compute, None);
            d.destroy_pipeline_layout(self.draw_layout, None);
            d.destroy_pipeline_layout(self.compute_layout, None);
            d.destroy_descriptor_pool(self.pool, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
            d.destroy_sampler(self.sampler, None);
            for m in self.modules {
                d.destroy_shader_module(m, None);
            }
            d.destroy_image_view(self.dummy.1, None);
            d.destroy_image(self.dummy.0, None);
            d.free_memory(self.dummy.2, None);
        }
        c.free(&self.sink);
        self.meter.destroy(c);
    }
}

fn compute_pipeline(
    c: &Ctx,
    spv: &[u8],
    layout: vk::PipelineLayout,
) -> Result<vk::Pipeline, String> {
    compute_variant(c, spv, layout, 0)
}

/// [`compute_pipeline`] with specialization constant 0 = `variant`.
fn compute_variant(
    c: &Ctx,
    spv: &[u8],
    layout: vk::PipelineLayout,
    variant: u32,
) -> Result<vk::Pipeline, String> {
    let d = &c.device;
    let module = c.shader_module(spv)?;
    let entry = [vk::SpecializationMapEntry::default().size(4)];
    let data = variant.to_le_bytes();
    let spec = vk::SpecializationInfo::default()
        .map_entries(&entry)
        .data(&data);
    let ci = [vk::ComputePipelineCreateInfo::default()
        .stage(
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main")
                .specialization_info(&spec),
        )
        .layout(layout)];
    // SAFETY: valid create info; the module goes after the pipeline is made.
    let p = unsafe {
        let p = d.create_compute_pipelines(vk::PipelineCache::null(), &ci, None);
        d.destroy_shader_module(module, None);
        p
    }
    .map_err(|(_, e)| format!("compute pipeline: {e}"))?;
    Ok(p[0])
}

/// One line per subject: its median of each column.
pub(crate) fn table(what: &str, columns: &[&str], rows: &[(String, Vec<Vec<f64>>)]) {
    let head: Vec<String> = columns.iter().map(|n| format!(" {n:>16}")).collect();
    report(what, format!("{:44}{}", "", head.join("")));
    for (name, ms) in rows {
        let line: Vec<String> = ms
            .iter()
            .map(|v| {
                if v.is_empty() {
                    format!(" {:>16}", "-")
                } else {
                    format!(" {:16.4}", median(v.clone()))
                }
            })
            .collect();
        report(what, format!("{name:44}{}", line.join("")));
    }
}

/// The passes over 4K targets, made each of the [`SETUPS`]' ways.
pub fn images(c: &Ctx) -> Result<(), String> {
    let rig = Rig::new(c)?;
    report(
        "scaling.image.compute_family",
        rig.compute_family
            .map_or("none (no CONCURRENT)".into(), |f| f.to_string()),
    );
    let mut result = Ok(());
    for case in &CASES {
        result = result.and(image_case(c, &rig, case));
    }
    rig.destroy(c);
    result
}

fn image_case(c: &Ctx, rig: &Rig, case: &Case) -> Result<(), String> {
    let depth = is_depth(case.format);
    let ops: &[(&str, Op)] = if depth { &DEPTH_OPS } else { &COLOR_OPS };
    let sets = rig.sets(c, SETUPS.len())?;
    let imgs = SETUPS
        .iter()
        .zip(sets)
        .map(|(&s, set)| Img::new(c, rig, case, s, set).map_err(|e| format!("{}: {e}", s.name)))
        .collect::<Result<Vec<_>, _>>()?;
    let pipes = [
        rig.draw_pipeline(c, case.format, false)?,
        rig.draw_pipeline(c, case.format, !depth)?,
    ];
    let mut ms = vec![vec![Vec::new(); ops.len()]; imgs.len()];
    for round in 0..=ROUNDS {
        for (img, ms) in imgs.iter().zip(&mut ms) {
            for (k, &(name, op)) in ops.iter().enumerate() {
                let stores = matches!(op, Op::Compute(2 | 3));
                let of_store = name.starts_with("fetch st");
                if (stores || of_store) && !img.setup.storage {
                    continue;
                }
                rig.meter
                    .name(format!("{} | {} | {name}", case.name, img.setup.name));
                let t = rig.meter.ms(c, |cb| {
                    rig.record(c, cb, img, op, &pipes, round as u32);
                })?;
                // The first round warms the clocks up.
                if round > 0 {
                    ms[k].push(t);
                }
            }
        }
    }
    let columns: Vec<&str> = ops.iter().map(|o| o.0).collect();
    let rows: Vec<(String, Vec<Vec<f64>>)> = imgs
        .iter()
        .zip(ms)
        .map(|(i, ms)| (i.setup.name.to_string(), ms))
        .collect();
    table(&format!("scaling.image.{}", case.name), &columns, &rows);
    // SAFETY: idle (every submission was waited for); ours.
    unsafe {
        for p in pipes {
            c.device.destroy_pipeline(p, None);
        }
    }
    for i in imgs {
        i.destroy(c);
    }
    Ok(())
}

// ---- where an image's memory is -------------------------------------------

/// Where an image goes in card memory ([`placement`]).
#[derive(Clone, Copy)]
enum Place {
    /// Its own allocation, with or without `VkMemoryDedicatedAllocateInfo`,
    /// its size rounded up to `round`.
    Own { dedicated: bool, round: u64 },
    /// At `offset` in an allocation of `block` bytes.
    In { block: u64, offset: u64 },
    /// Sparse, bound `piece` bytes at a time (0: one bind), the memory
    /// starting at `offset` in its block.
    Sparse { piece: u64, offset: u64 },
}

const MIB: u64 = 1 << 20;
const PLACES: [(&str, Place); 13] = [
    (
        "own, dedicated info",
        Place::Own {
            dedicated: true,
            round: 1,
        },
    ),
    (
        "own (ours)",
        Place::Own {
            dedicated: false,
            round: 1,
        },
    ),
    (
        "own, rounded to 2 MiB",
        Place::Own {
            dedicated: false,
            round: 2 * MIB,
        },
    ),
    (
        "own, dedicated info, 2 MiB",
        Place::Own {
            dedicated: true,
            round: 1,
        },
    ),
    (
        "block, at 0",
        Place::In {
            block: 64 * MIB,
            offset: 0,
        },
    ),
    (
        "block, at 2 MiB",
        Place::In {
            block: 64 * MIB,
            offset: 2 * MIB,
        },
    ),
    (
        "block, at 64 KiB",
        Place::In {
            block: 64 * MIB,
            offset: TILE,
        },
    ),
    (
        "block of 256 MiB, at 2 MiB",
        Place::In {
            block: 256 * MIB,
            offset: 2 * MIB,
        },
    ),
    (
        "sparse, one bind",
        Place::Sparse {
            piece: 0,
            offset: 0,
        },
    ),
    (
        "sparse, one bind, 64 KiB off",
        Place::Sparse {
            piece: 0,
            offset: TILE,
        },
    ),
    (
        "sparse, 2 MiB binds",
        Place::Sparse {
            piece: 2 * MIB,
            offset: 0,
        },
    ),
    (
        "sparse, 256 KiB binds",
        Place::Sparse {
            piece: 256 << 10,
            offset: 0,
        },
    ),
    (
        "sparse, 64 KiB binds",
        Place::Sparse {
            piece: TILE,
            offset: 0,
        },
    ),
];

/// A sampled image of `extent` and `format` at `place`, in `GENERAL`.
fn placed(
    c: &Ctx,
    place: Place,
    format: vk::Format,
    extent: vk::Extent2D,
) -> Result<(vk::Image, vk::ImageView, vk::DeviceMemory), String> {
    let d = &c.device;
    let sparse = matches!(place, Place::Sparse { .. });
    let ci = vk::ImageCreateInfo::default()
        .flags(if sparse {
            vk::ImageCreateFlags::SPARSE_BINDING
        } else {
            vk::ImageCreateFlags::empty()
        })
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(extent.into())
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST);
    // SAFETY: valid create info.
    let image = unsafe { d.create_image(&ci, None) }.map_err(|e| format!("image: {e}"))?;
    // SAFETY: our image.
    let req = unsafe { d.get_image_memory_requirements(image) };
    let (bytes, own, offset) = match place {
        Place::Own { dedicated, round } => (
            req.size.next_multiple_of(round),
            if dedicated { image } else { vk::Image::null() },
            0,
        ),
        Place::In { block, offset } => (
            block.max(offset + req.size),
            vk::Image::null(),
            offset.next_multiple_of(req.alignment),
        ),
        Place::Sparse { offset, .. } => (
            (offset + req.size).next_multiple_of(2 * MIB),
            vk::Image::null(),
            offset,
        ),
    };
    let memory = card_memory(c, bytes, req.memory_type_bits, false, own)?;
    if let Place::Sparse { piece, .. } = place {
        let piece = if piece == 0 { req.size } else { piece };
        let binds: Vec<vk::SparseMemoryBind> = (0..req.size.div_ceil(piece))
            .map(|i| {
                vk::SparseMemoryBind::default()
                    .resource_offset(i * piece)
                    .size(piece.min(req.size - i * piece))
                    .memory(memory)
                    .memory_offset(offset + i * piece)
            })
            .collect();
        let opaque = [vk::SparseImageOpaqueMemoryBindInfo::default()
            .image(image)
            .binds(&binds)];
        bind_sparse(c, vk::BindSparseInfo::default().image_opaque_binds(&opaque))?;
    } else {
        // SAFETY: a fresh image; the place holds it, aligned.
        unsafe { d.bind_image_memory(image, memory, offset) }.map_err(|e| format!("bind: {e}"))?;
    }
    let view = make_view(c, image, format)?;
    c.once(|cb| {
        crate::family::transition(
            c,
            image,
            cb,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::GENERAL,
        );
    })?;
    Ok((image, view, memory))
}

/// Random taps over one 33 MB image (it fits the card's cache, so what a
/// far tap costs beyond it is the address translation) in each place.
pub fn placement(c: &Ctx) -> Result<(), String> {
    let d = &c.device;
    let rig = Rig::new(c)?;
    let extents = [
        ("8 MB", 2048, 1024),
        ("16 MB", 2048, 2048),
        ("33 MB", 3840, 2160),
        ("67 MB", 4096, 4096),
    ];
    let mut rows: Vec<(String, Vec<Vec<f64>>)> = PLACES
        .iter()
        .map(|p| (p.0.to_string(), vec![Vec::new(); extents.len()]))
        .collect();
    for (k, &(_, width, height)) in extents.iter().enumerate() {
        let extent = vk::Extent2D { width, height };
        let format = vk::Format::R8G8B8A8_UNORM;
        let imgs = PLACES
            .iter()
            .map(|&(n, p)| placed(c, p, format, extent).map_err(|e| format!("{n}: {e}")))
            .collect::<Result<Vec<_>, _>>()?;
        // The pool holds `SETUPS.len()` sets: the images take turns in one.
        let set = rig.sets(c, 1)?[0];
        for round in 0..=ROUNDS {
            for (i, img) in imgs.iter().enumerate() {
                rig.write_set(c, set, img.1, vk::ImageLayout::GENERAL, rig.dummy.1);
                let push = ImagePush {
                    mode: 1,
                    seed: round as u32,
                    w: width,
                    h: height,
                };
                rig.meter
                    .name(format!("{} | {}", PLACES[i].0, extents[k].0));
                let t = rig.meter.ms(c, |cb| {
                    rig.taps(c, cb, set, &push);
                })?;
                if round > 0 {
                    rows[i].1[k].push(t);
                }
            }
        }
        for (image, view, memory) in imgs {
            // SAFETY: idle; ours.
            unsafe {
                d.destroy_image_view(view, None);
                d.destroy_image(image, None);
                d.free_memory(memory, None);
            }
        }
    }
    let columns: Vec<&str> = extents.iter().map(|e| e.0).collect();
    table("scaling.placement", &columns, &rows);
    rig.destroy(c);
    Ok(())
}

/// Card memory left in pieces by other allocations, as a game leaves it:
/// 1,200 allocations of 64 KiB to 8 MiB, every second one freed.
struct Pieces {
    bits: u32,
    kept: std::cell::RefCell<Vec<vk::DeviceMemory>>,
}

impl Pieces {
    fn new(c: &Ctx, bits: u32) -> Result<Pieces, String> {
        let mut kept = Vec::new();
        for (i, k) in shuffled(1200).into_iter().enumerate() {
            let m = card_memory(c, TILE << (k % 8), bits, false, vk::Image::null())?;
            if i % 2 == 0 {
                kept.push(m);
            } else {
                // SAFETY: ours, never used.
                unsafe { c.device.free_memory(m, None) };
            }
        }
        Ok(Pieces {
            bits,
            kept: kept.into(),
        })
    }

    /// One to seven tiles more, so that the allocation after the `i`-th does
    /// not start where a big page does because the `i`-th ended there.
    fn off_phase(&self, c: &Ctx, i: usize) -> Result<(), String> {
        let bytes = TILE * (1 + i as u64 % 7);
        let m = card_memory(c, bytes, self.bits, false, vk::Image::null())?;
        self.kept.borrow_mut().push(m);
        Ok(())
    }

    fn destroy(self, c: &Ctx) {
        for m in self.kept.into_inner() {
            // SAFETY: ours, never used.
            unsafe { c.device.free_memory(m, None) };
        }
    }
}

/// How often an image gets big pages: `N` images of a size, all alive, each
/// made one way, in card memory left in pieces. A place counts as fast when
/// its random taps are within 15 % of the best seen for the size.
pub fn page_luck(c: &Ctx) -> Result<(), String> {
    const N: usize = 8;
    let ways: [(&str, Place); 7] = [
        (
            "own, dedicated info",
            Place::Own {
                dedicated: true,
                round: 1,
            },
        ),
        (
            "own (ours)",
            Place::Own {
                dedicated: false,
                round: 1,
            },
        ),
        (
            "own, rounded to 2 MiB",
            Place::Own {
                dedicated: false,
                round: 2 * MIB,
            },
        ),
        (
            "block of 32 MiB, at 0",
            Place::In {
                block: 32 * MIB,
                offset: 0,
            },
        ),
        (
            "block of 64 MiB, at 0",
            Place::In {
                block: 64 * MIB,
                offset: 0,
            },
        ),
        (
            "block of 128 MiB, at 0",
            Place::In {
                block: 128 * MIB,
                offset: 0,
            },
        ),
        (
            "sparse, one bind",
            Place::Sparse {
                piece: 0,
                offset: 0,
            },
        ),
    ];
    let extents = [
        ("16 MB", 2048u32, 2048u32),
        ("17.7 MB", 2560, 1728),
        ("33 MB", 3840, 2160),
    ];
    let d = &c.device;
    let rig = Rig::new(c)?;
    let bits = {
        let (image, view, memory) = placed(
            c,
            ways[0].1,
            vk::Format::R8G8B8A8_UNORM,
            vk::Extent2D {
                width: 64,
                height: 64,
            },
        )?;
        // SAFETY: ours, idle.
        unsafe {
            let bits = d.get_image_memory_requirements(image).memory_type_bits;
            d.destroy_image_view(view, None);
            d.destroy_image(image, None);
            d.free_memory(memory, None);
            bits
        }
    };
    let pieces = Pieces::new(c, bits)?;
    let set = rig.sets(c, 1)?[0];
    for (size, width, height) in extents {
        let extent = vk::Extent2D { width, height };
        let mut imgs = Vec::new();
        for i in 0..N * ways.len() {
            let w = i % ways.len();
            imgs.push((w, placed(c, ways[w].1, vk::Format::R8G8B8A8_UNORM, extent)?));
            pieces.off_phase(c, i)?;
        }
        let mut ms = vec![Vec::new(); imgs.len()];
        for round in 0..6u32 {
            for (i, (_, img)) in imgs.iter().enumerate() {
                rig.write_set(c, set, img.1, vk::ImageLayout::GENERAL, rig.dummy.1);
                let push = ImagePush {
                    mode: 1,
                    seed: round,
                    w: width,
                    h: height,
                };
                let t = rig.meter.ms(c, |cb| rig.taps(c, cb, set, &push))?;
                if round > 0 {
                    ms[i].push(t);
                }
            }
        }
        let ms: Vec<f64> = ms.into_iter().map(median).collect();
        let best = ms.iter().copied().fold(f64::MAX, f64::min);
        for (w, (name, _)) in ways.iter().enumerate() {
            let mine: Vec<f64> = imgs
                .iter()
                .zip(&ms)
                .filter(|((k, _), _)| *k == w)
                .map(|(_, &t)| t)
                .collect();
            let fast = mine.iter().filter(|&&t| t < best * 1.15).count();
            let list: Vec<String> = mine.iter().map(|t| format!("{t:.2}")).collect();
            report(
                &format!("scaling.luck.{size}"),
                format!("{name:24} {fast:2} of {N} fast  [{}]", list.join(" ")),
            );
        }
        for (_, (image, view, memory)) in imgs {
            // SAFETY: idle; ours.
            unsafe {
                d.destroy_image_view(view, None);
                d.destroy_image(image, None);
                d.free_memory(memory, None);
            }
        }
    }
    pieces.destroy(c);
    rig.destroy(c);
    Ok(())
}

// ---- buffers --------------------------------------------------------------

/// The buffers' size: the longest range read.
pub(crate) const REGION: u64 = 1 << 30;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct BufferPush {
    pub(crate) addr: u64,
    pub(crate) to: u64,
    pub(crate) mask: u32,
    pub(crate) iters: u32,
    pub(crate) mode: u32,
    pub(crate) seed: u32,
    pub(crate) shift: u32,
    pub(crate) pad: u32,
}

/// The buffer reads' pipeline.
pub(crate) struct Reads {
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    out: Buf,
}

impl Reads {
    pub(crate) fn new(c: &Ctx) -> Result<Reads, String> {
        Reads::of(c, spv::buffer_comp())
    }

    fn of(c: &Ctx, spirv: &[u8]) -> Result<Reads, String> {
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(size_of::<BufferPush>() as u32)];
        // SAFETY: valid create info.
        let layout = unsafe {
            c.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push),
                None,
            )
        }
        .map_err(|e| e.to_string())?;
        Ok(Reads {
            layout,
            pipeline: compute_pipeline(c, spirv, layout)?,
            out: c.buffer(
                4096,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )?,
        })
    }

    /// Records `groups` groups of `push`'s reads.
    pub(crate) fn record(&self, c: &Ctx, cb: vk::CommandBuffer, push: &BufferPush, groups: u32) {
        let push = BufferPush {
            to: self.out.address,
            ..*push
        };
        // SAFETY: recording; the addresses are live buffers'.
        unsafe {
            c.device
                .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            c.device.cmd_push_constants(
                cb,
                self.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytes_of(&push),
            );
            c.device.cmd_dispatch(cb, groups, 1, 1);
        }
    }

    pub(crate) fn destroy(self, c: &Ctx) {
        c.free(&self.out);
        // SAFETY: idle; ours.
        unsafe {
            c.device.destroy_pipeline(self.pipeline, None);
            c.device.destroy_pipeline_layout(self.layout, None);
        }
    }
}

pub(crate) struct Region {
    pub(crate) name: &'static str,
    pub(crate) buffer: vk::Buffer,
    pub(crate) address: u64,
    pub(crate) memory: Vec<vk::DeviceMemory>,
}

/// A sparse buffer of [`REGION`] bytes on blocks of `block` bytes, bound
/// `piece` bytes at a time, the pieces of all blocks in order or scattered.
pub(crate) fn sparse_region(
    c: &Ctx,
    name: &'static str,
    block: u64,
    piece: u64,
    scattered: bool,
) -> Result<Region, String> {
    let d = &c.device;
    let ci = vk::BufferCreateInfo::default()
        .size(REGION)
        .flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY)
        .usage(
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        );
    // SAFETY: valid create info.
    let buffer = unsafe { d.create_buffer(&ci, None) }.map_err(|e| format!("buffer: {e}"))?;
    // SAFETY: our buffer.
    let req = unsafe { d.get_buffer_memory_requirements(buffer) };
    let memory = (0..REGION / block)
        .map(|_| card_memory(c, block, req.memory_type_bits, false, vk::Image::null()))
        .collect::<Result<Vec<_>, _>>()?;
    let n = REGION / piece;
    let order = if scattered {
        shuffled(n)
    } else {
        (0..n).collect()
    };
    let binds: Vec<vk::SparseMemoryBind> = order
        .iter()
        .enumerate()
        .map(|(i, &at)| {
            let at = at * piece;
            vk::SparseMemoryBind::default()
                .resource_offset(i as u64 * piece)
                .size(piece)
                .memory(memory[(at / block) as usize])
                .memory_offset(at % block)
        })
        .collect();
    let info = [vk::SparseBufferMemoryBindInfo::default()
        .buffer(buffer)
        .binds(&binds)];
    bind_sparse(c, vk::BindSparseInfo::default().buffer_binds(&info))?;
    // SAFETY: device-address usage.
    let address = unsafe {
        d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
    };
    Ok(Region {
        name,
        buffer,
        address,
        memory,
    })
}

/// 1 M threads of 32 random 16-byte reads over ranges of 2 MiB to 1 GiB, and
/// over a few places spread out over them (a set of rows the card's cache
/// holds, on more pages than its address translation does).
pub fn buffers(c: &Ctx) -> Result<(), String> {
    const GROUPS: u32 = 16384;
    const RANGES_MB: [u64; 6] = [2, 16, 32, 128, 512, 1024];
    const SPREAD_MB: [u64; 5] = [4, 16, 64, 256, 1024];
    const MODES: [(&str, u32, u64); 5] = [
        ("a place a thread", 0, 0),
        ("a place a group", 1, 0),
        ("a place a group, chained", 2, 0),
        ("a place a thread, 4 Ki places over", 0, 4 << 10),
        ("a place a group, chained, 4 Ki places over", 2, 4 << 10),
    ];
    let d = &c.device;
    let reads = Reads::new(c)?;
    let meter = Meter::new(c)?;
    let own = c.buffer(
        REGION,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let regions = [
        Region {
            name: "own memory",
            buffer: own.buffer,
            address: own.address,
            memory: vec![own.memory],
        },
        sparse_region(c, "sparse, one bind", REGION, REGION, false)?,
        sparse_region(c, "sparse, 4 MiB blocks", 4 << 20, 4 << 20, false)?,
        sparse_region(c, "sparse, 64 KiB in order", 4 << 20, TILE, false)?,
        sparse_region(c, "sparse, 64 KiB scattered (ours)", 4 << 20, TILE, true)?,
    ];
    c.once(|cb| {
        for r in &regions {
            // SAFETY: recording; the whole buffer is bound.
            unsafe { d.cmd_fill_buffer(cb, r.buffer, 0, vk::WHOLE_SIZE, 0) };
        }
        c.barrier(cb);
    })?;
    for (what, mode, places) in MODES {
        let ranges: &[u64] = if places == 0 { &RANGES_MB } else { &SPREAD_MB };
        let mut ms = vec![vec![Vec::new(); ranges.len()]; regions.len()];
        for round in 0..=ROUNDS {
            for (r, ms) in regions.iter().zip(&mut ms) {
                for (k, mb) in ranges.iter().enumerate() {
                    let rows = (mb << 20) / 16;
                    let push = BufferPush {
                        addr: r.address,
                        to: 0,
                        mask: (if places == 0 { rows } else { places } - 1) as u32,
                        iters: 32,
                        mode,
                        seed: round as u32 * 7919,
                        shift: rows.checked_div(places).map_or(0, u64::ilog2),
                        pad: 0,
                    };
                    meter.name(format!("{what} | {} | {mb} MiB", r.name));
                    let t = meter.ms(c, |cb| reads.record(c, cb, &push, GROUPS))?;
                    if round > 0 {
                        ms[k].push(t);
                    }
                }
            }
        }
        let columns: Vec<String> = ranges.iter().map(|mb| format!("{mb} MiB")).collect();
        let columns: Vec<&str> = columns.iter().map(String::as_str).collect();
        let rows: Vec<(String, Vec<Vec<f64>>)> = regions
            .iter()
            .zip(ms)
            .map(|(r, ms)| (r.name.to_string(), ms))
            .collect();
        table(&format!("scaling.buffer.{what}"), &columns, &rows);
    }
    meter.destroy(c);
    reads.destroy(c);
    // SAFETY: idle; ours.
    unsafe {
        for r in regions {
            d.destroy_buffer(r.buffer, None);
            for m in r.memory {
                d.free_memory(m, None);
            }
        }
    }
    Ok(())
}

/// `spirv` with the member it declares `NonWritable` (GLSL's `readonly`)
/// decorated `with` this in its place, or not at all.
fn redeclared(spirv: &[u8], with: Option<u32>) -> Vec<u8> {
    const MEMBER_DECORATE: u32 = 4 << 16 | 72;
    const NON_WRITABLE: u32 = 24;
    let mut words: Vec<u32> = spirv
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect();
    let mut at = 5;
    while at < words.len() {
        let n = ((words[at] >> 16) as usize).max(1);
        if words[at] == MEMBER_DECORATE && words[at + 3] == NON_WRITABLE {
            match with {
                Some(d) => words[at + 3] = d,
                None => {
                    words.drain(at..at + n);
                    continue;
                }
            }
        }
        at += n;
    }
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// Random 16-byte reads by address over growing ranges, by how the shader
/// declares the buffer, and dword by dword.
///
/// - On a 5070 Ti with driver 621.40 no declaration sends a read past L1: the
///   driver writes the same plain (`weak`) loads for all four, and they take
///   the same time from L1, L2 and card memory. On a 3070 Ti with 595.99
///   `coherent` does: 2 to 4.6 times as long where L1 would have it.
/// - Dword by dword a row takes up to 3.6 times as long from L1, 15% longer
///   from L2 and the same from card memory, on both.
pub fn declared(c: &Ctx) -> Result<(), String> {
    const GROUPS: u32 = 16384;
    const RANGES_KB: [u64; 4] = [64, 2 << 10, 32 << 10, 512 << 10];
    const MODES: [(&str, u32); 2] = [("a place a thread", 0), ("a place a group, chained", 2)];
    let plain = spv::buffer_comp();
    // (23 and 21: SPIR-V's `Coherent` and `Volatile`)
    let ways: [(&str, Vec<u8>); 5] = [
        ("read only", plain.to_vec()),
        ("may be written", redeclared(plain, None)),
        ("coherent", redeclared(plain, Some(23))),
        ("volatile", redeclared(plain, Some(21))),
        (
            "read only, dword by dword",
            spv::buffer_split_comp().to_vec(),
        ),
    ];
    let own = c.buffer(
        REGION,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    c.once(|cb| {
        // SAFETY: recording; the buffer is live.
        unsafe {
            c.device
                .cmd_fill_buffer(cb, own.buffer, 0, vk::WHOLE_SIZE, 0);
        };
        c.barrier(cb);
    })?;
    let meter = Meter::new(c)?;
    let reads: Vec<Reads> = ways
        .iter()
        .map(|(_, spirv)| Reads::of(c, spirv))
        .collect::<Result<_, _>>()?;
    for (what, mode) in MODES {
        let mut ms = vec![vec![Vec::new(); RANGES_KB.len()]; ways.len()];
        for round in 0..=ROUNDS {
            for (r, ms) in reads.iter().zip(&mut ms) {
                for (k, kb) in RANGES_KB.iter().enumerate() {
                    let push = BufferPush {
                        addr: own.address,
                        to: 0,
                        mask: ((kb << 10) / 16 - 1) as u32,
                        iters: 32,
                        mode,
                        seed: round as u32 * 7919,
                        shift: 0,
                        pad: 0,
                    };
                    let t = meter.ms(c, |cb| r.record(c, cb, &push, GROUPS))?;
                    if round > 0 {
                        ms[k].push(t);
                    }
                }
            }
        }
        let columns: Vec<String> = RANGES_KB.iter().map(|kb| format!("{kb} KiB")).collect();
        let columns: Vec<&str> = columns.iter().map(String::as_str).collect();
        let rows: Vec<(String, Vec<Vec<f64>>)> = ways
            .iter()
            .zip(ms)
            .map(|((name, _), ms)| (name.to_string(), ms))
            .collect();
        table(&format!("scaling.declared.{what}"), &columns, &rows);
    }
    for r in reads {
        r.destroy(c);
    }
    meter.destroy(c);
    c.free(&own);
    Ok(())
}

/// A buffer of `bytes` on its own memory of a type with `want`, with or
/// without `VkMemoryDedicatedAllocateInfo`.
fn own_buffer(
    c: &Ctx,
    bytes: u64,
    want: vk::MemoryPropertyFlags,
    dedicated: bool,
) -> Result<Region, String> {
    let d = &c.device;
    let ci = vk::BufferCreateInfo::default().size(bytes).usage(
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
    );
    // SAFETY: valid create info.
    let buffer = unsafe { d.create_buffer(&ci, None) }.map_err(|e| format!("buffer: {e}"))?;
    // SAFETY: our buffer.
    let req = unsafe { d.get_buffer_memory_requirements(buffer) };
    let ty = c
        .memory_type(req.memory_type_bits, want)
        .ok_or("no such memory type")?;
    let mut flags =
        vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let mut own = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
    let mut ai = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(ty)
        .push_next(&mut flags);
    if dedicated {
        ai = ai.push_next(&mut own);
    }
    // SAFETY: valid allocate info; a fresh buffer and its memory.
    let memory = unsafe {
        let m = d
            .allocate_memory(&ai, None)
            .map_err(|e| format!("memory: {e}"))?;
        d.bind_buffer_memory(buffer, m, 0)
            .map_err(|e| format!("bind: {e}"))?;
        m
    };
    // SAFETY: device-address usage.
    let address = unsafe {
        d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
    };
    Ok(Region {
        name: "",
        buffer,
        address,
        memory: vec![memory],
    })
}

/// [`page_luck`] for buffers: card memory, and card memory the CPU maps.
pub fn buffer_luck(c: &Ctx) -> Result<(), String> {
    const N: usize = 8;
    const GROUPS: u32 = 4096;
    let card = vk::MemoryPropertyFlags::DEVICE_LOCAL;
    let mapped = card | vk::MemoryPropertyFlags::HOST_VISIBLE;
    let ways = [
        ("own (ours)", card, false),
        ("own, dedicated info", card, true),
        ("own, mapped (ours)", mapped, false),
        ("own, mapped, dedicated info", mapped, true),
    ];
    let d = &c.device;
    let reads = Reads::new(c)?;
    let meter = Meter::new(c)?;
    let pieces = Pieces::new(c, u32::MAX)?;
    for mb in [8u64, 16, 32, 64] {
        let mut made = Vec::new();
        for i in 0..N * ways.len() {
            let w = i % ways.len();
            made.push((w, own_buffer(c, mb << 20, ways[w].1, ways[w].2)?));
            pieces.off_phase(c, i)?;
        }
        let mut ms = vec![Vec::new(); made.len()];
        for round in 0..6u32 {
            for (i, (_, r)) in made.iter().enumerate() {
                let push = BufferPush {
                    addr: r.address,
                    to: 0,
                    mask: ((mb << 20) / 16 - 1) as u32,
                    iters: 32,
                    mode: 0,
                    seed: round * 7919,
                    shift: 0,
                    pad: 0,
                };
                let t = meter.ms(c, |cb| reads.record(c, cb, &push, GROUPS))?;
                if round > 0 {
                    ms[i].push(t);
                }
            }
        }
        let ms: Vec<f64> = ms.into_iter().map(median).collect();
        for (w, (name, ..)) in ways.iter().enumerate() {
            let list: Vec<String> = made
                .iter()
                .zip(&ms)
                .filter(|((k, _), _)| *k == w)
                .map(|(_, t)| format!("{t:.3}"))
                .collect();
            report(
                &format!("scaling.buffer_luck.{mb} MiB"),
                format!("{name:30} [{}]", list.join(" ")),
            );
        }
        for (_, r) in made {
            // SAFETY: idle; ours.
            unsafe {
                d.destroy_buffer(r.buffer, None);
                for m in r.memory {
                    d.free_memory(m, None);
                }
            }
        }
    }
    pieces.destroy(c);
    meter.destroy(c);
    reads.destroy(c);
    Ok(())
}

// ---- timestamps and barriers ------------------------------------------------

/// What an `ALL_COMMANDS` timestamp with no barrier before it waits for (the
/// backend's `VICTORY_VK_CARD_TIME` marks), and what barriers cost alone.
pub fn stamps(c: &Ctx) -> Result<(), String> {
    const Q: u32 = 128;
    let d = &c.device;
    let all = vk::PipelineStageFlags2::ALL_COMMANDS;
    let cs = vk::PipelineStageFlags2::COMPUTE_SHADER;
    let reads = Reads::new(c)?;
    let mem = c.buffer(
        64 << 20,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::INDIRECT_BUFFER,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    c.once(|cb| {
        // SAFETY: recording; ours.
        unsafe { d.cmd_fill_buffer(cb, mem.buffer, 0, vk::WHOLE_SIZE, 0) };
        c.barrier(cb);
        // The indirect calls' groups.
        // SAFETY: as above.
        unsafe { d.cmd_update_buffer(cb, mem.buffer, 0, bytes_of(&[4096u32, 1, 1, 0])) };
        c.barrier(cb);
    })?;
    let ci = vk::QueryPoolCreateInfo::default()
        .query_type(vk::QueryType::TIMESTAMP)
        .query_count(Q);
    // SAFETY: valid create info.
    let pool = unsafe { d.create_query_pool(&ci, None) }.map_err(|e| e.to_string())?;
    let push = BufferPush {
        addr: mem.address,
        to: 0,
        mask: (4 << 20) - 1,
        iters: 32,
        mode: 0,
        seed: 1,
        shift: 0,
        pad: 0,
    };
    // Runs `f` (which writes `n` stamps) a few times: the medians of the
    // times between its stamps, in us.
    let run = |n: u32, f: &dyn Fn(vk::CommandBuffer)| -> Result<Vec<f64>, String> {
        let mut us = vec![Vec::new(); n as usize - 1];
        for round in 0..=ROUNDS {
            c.once(|cb| {
                // SAFETY: recording; our pool, whose results were read.
                unsafe { d.cmd_reset_query_pool(cb, pool, 0, Q) };
                c.barrier(cb);
                f(cb);
            })?;
            let mut t = vec![0u64; n as usize];
            // SAFETY: `f` wrote the first `n`.
            unsafe {
                d.get_query_pool_results(
                    pool,
                    0,
                    &mut t,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )
            }
            .map_err(|e| e.to_string())?;
            if round > 0 {
                for (v, w) in us.iter_mut().zip(t.windows(2)) {
                    v.push(
                        (w[1] as f64 - w[0] as f64) * f64::from(c.props.limits.timestamp_period)
                            / 1e3,
                    );
                }
            }
        }
        Ok(us.into_iter().map(median).collect())
    };
    let stamp = |cb: vk::CommandBuffer, stage: vk::PipelineStageFlags2, i: u32| {
        // SAFETY: recording; reset at the start.
        unsafe { d.cmd_write_timestamp2(cb, stage, pool, i) };
    };
    let bar = |cb: vk::CommandBuffer,
               ss: vk::PipelineStageFlags2,
               sa: vk::AccessFlags2,
               ds: vk::PipelineStageFlags2,
               da: vk::AccessFlags2| {
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(ss)
            .src_access_mask(sa)
            .dst_stage_mask(ds)
            .dst_access_mask(da)];
        // SAFETY: recording.
        unsafe { d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb)) };
    };
    let list = |v: &[f64]| {
        v.iter()
            .map(|x| format!("{x:.2}"))
            .collect::<Vec<_>>()
            .join("  ")
    };
    let direct = |cb| reads.record(c, cb, &push, 4096);
    let indirect = |cb: vk::CommandBuffer| {
        reads.record(c, cb, &push, 0);
        // SAFETY: recording; the arguments were written at the start.
        unsafe { d.cmd_dispatch_indirect(cb, mem.buffer, 0) };
    };
    // stamp, dispatch, stamp, barrier, stamp, barrier, stamp
    for (what, stage, ind) in [
        ("direct, ALL_COMMANDS stamps", all, false),
        ("direct, COMPUTE_SHADER stamps", cs, false),
        ("indirect, ALL_COMMANDS stamps", all, true),
    ] {
        let us = run(4, &|cb| {
            stamp(cb, stage, 0);
            if ind {
                indirect(cb)
            } else {
                direct(cb)
            }
            stamp(cb, stage, 1);
            c.barrier(cb);
            stamp(cb, stage, 2);
            c.barrier(cb);
            stamp(cb, stage, 3);
        })?;
        report(
            "scaling.stamps.dispatch | barrier | barrier (us)",
            format!("{what:32} {}", list(&us)),
        );
    }
    // Two dispatches with no barrier, stamped apart.
    let us = run(4, &|cb| {
        stamp(cb, all, 0);
        direct(cb);
        stamp(cb, all, 1);
        direct(cb);
        stamp(cb, all, 2);
        c.barrier(cb);
        stamp(cb, all, 3);
    })?;
    report(
        "scaling.stamps.dispatch | dispatch | barrier (us)",
        format!("{:32} {}", "ALL_COMMANDS stamps", list(&us)),
    );
    // 32 small jobs with a barrier after each: what the barrier's scopes cost.
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let per = |f: &dyn Fn(vk::CommandBuffer), groups: u32| -> Result<f64, String> {
        Ok(run(2, &|cb| {
            stamp(cb, all, 0);
            for _ in 0..32 {
                if groups > 0 {
                    reads.record(c, cb, &push, groups);
                }
                f(cb);
            }
            c.barrier(cb);
            stamp(cb, all, 1);
        })?[0]
            / 32.0)
    };
    let row = |name: &str, f: &dyn Fn(vk::CommandBuffer)| -> Result<(), String> {
        report(
            "scaling.barrier (us each: alone | after 1 group | 64 | 1024)",
            format!(
                "{name:44} {:6.2} {:6.2} {:6.2} {:6.2}",
                per(f, 0)?,
                per(f, 1)?,
                per(f, 64)?,
                per(f, 1024)?
            ),
        );
        Ok(())
    };
    let every = A::MEMORY_READ | A::MEMORY_WRITE;
    row("none", &|_| {})?;
    let to: [(&str, S, A); 24] = [
        ("nothing", S::NONE, A::NONE),
        ("compute, no access", S::COMPUTE_SHADER, A::NONE),
        ("compute read", S::COMPUTE_SHADER, A::SHADER_READ),
        (
            "compute read|write",
            S::COMPUTE_SHADER,
            A::SHADER_READ | A::SHADER_WRITE,
        ),
        (
            "compute sampled read",
            S::COMPUTE_SHADER,
            A::SHADER_SAMPLED_READ,
        ),
        ("compute uniform read", S::COMPUTE_SHADER, A::UNIFORM_READ),
        (
            "compute descriptor buffer read",
            S::COMPUTE_SHADER,
            A::DESCRIPTOR_BUFFER_READ_EXT,
        ),
        ("compute all memory", S::COMPUTE_SHADER, every),
        ("indirect read", S::DRAW_INDIRECT, A::INDIRECT_COMMAND_READ),
        ("indirect, no access", S::DRAW_INDIRECT, A::NONE),
        ("index read", S::INDEX_INPUT, A::INDEX_READ),
        (
            "vertex attribute read",
            S::VERTEX_ATTRIBUTE_INPUT,
            A::VERTEX_ATTRIBUTE_READ,
        ),
        ("vertex shader read", S::VERTEX_SHADER, A::SHADER_READ),
        ("fragment shader read", S::FRAGMENT_SHADER, A::SHADER_READ),
        (
            "colour read|write",
            S::COLOR_ATTACHMENT_OUTPUT,
            A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE,
        ),
        (
            "depth read|write",
            S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
            A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
        ),
        (
            "transfer read|write",
            S::ALL_TRANSFER,
            A::TRANSFER_READ | A::TRANSFER_WRITE,
        ),
        ("host read", S::HOST, A::HOST_READ),
        ("graphics all memory", S::ALL_GRAPHICS, every),
        ("commands all memory (ours)", S::ALL_COMMANDS, every),
        (
            "commands, shader read|write",
            S::ALL_COMMANDS,
            A::SHADER_READ | A::SHADER_WRITE,
        ),
        (
            "commands, shader|uniform|sampled|colour|depth",
            S::ALL_COMMANDS,
            A::SHADER_READ
                | A::SHADER_WRITE
                | A::UNIFORM_READ
                | A::SHADER_SAMPLED_READ
                | A::COLOR_ATTACHMENT_READ
                | A::COLOR_ATTACHMENT_WRITE
                | A::DEPTH_STENCIL_ATTACHMENT_READ
                | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
        ),
        (
            "  ... and transfer",
            S::ALL_COMMANDS,
            A::SHADER_READ
                | A::SHADER_WRITE
                | A::UNIFORM_READ
                | A::SHADER_SAMPLED_READ
                | A::COLOR_ATTACHMENT_READ
                | A::COLOR_ATTACHMENT_WRITE
                | A::DEPTH_STENCIL_ATTACHMENT_READ
                | A::DEPTH_STENCIL_ATTACHMENT_WRITE
                | A::TRANSFER_READ
                | A::TRANSFER_WRITE,
        ),
        (
            "  ... and index, vertex",
            S::ALL_COMMANDS,
            A::SHADER_READ
                | A::SHADER_WRITE
                | A::UNIFORM_READ
                | A::SHADER_SAMPLED_READ
                | A::COLOR_ATTACHMENT_READ
                | A::COLOR_ATTACHMENT_WRITE
                | A::DEPTH_STENCIL_ATTACHMENT_READ
                | A::DEPTH_STENCIL_ATTACHMENT_WRITE
                | A::TRANSFER_READ
                | A::TRANSFER_WRITE
                | A::INDEX_READ
                | A::VERTEX_ATTRIBUTE_READ,
        ),
    ];
    for (name, ds, da) in to {
        row(&format!("compute write > {name}"), &|cb| {
            bar(cb, S::COMPUTE_SHADER, A::SHADER_WRITE, ds, da);
        })?;
    }
    let from: [(&str, S, A); 7] = [
        ("compute, no access", S::COMPUTE_SHADER, A::NONE),
        (
            "compute|transfer|indirect writes",
            S::COMPUTE_SHADER | S::ALL_TRANSFER | S::DRAW_INDIRECT,
            A::SHADER_WRITE | A::TRANSFER_WRITE,
        ),
        (
            "fragment|colour|depth writes",
            S::FRAGMENT_SHADER | S::COLOR_ATTACHMENT_OUTPUT | S::LATE_FRAGMENT_TESTS,
            A::SHADER_WRITE | A::COLOR_ATTACHMENT_WRITE | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
        ),
        ("commands memory write", S::ALL_COMMANDS, A::MEMORY_WRITE),
        ("commands all memory", S::ALL_COMMANDS, every),
        ("commands, no access", S::ALL_COMMANDS, A::NONE),
        ("host write", S::HOST, A::HOST_WRITE),
    ];
    for (name, ss, sa) in from {
        row(&format!("{name} > compute read|write"), &|cb| {
            bar(
                cb,
                ss,
                sa,
                S::COMPUTE_SHADER,
                A::SHADER_READ | A::SHADER_WRITE,
            );
        })?;
        row(&format!("{name} > commands all memory"), &|cb| {
            bar(cb, ss, sa, S::ALL_COMMANDS, every);
        })?;
    }
    row("commands > commands, none at all", &|cb| {
        bar(cb, S::ALL_COMMANDS, A::NONE, S::ALL_COMMANDS, A::NONE);
    })?;
    // SAFETY: idle; ours.
    unsafe { d.destroy_query_pool(pool, None) };
    c.free(&mem);
    reads.destroy(c);
    Ok(())
}

// ---- calls ------------------------------------------------------------------

/// What one dispatch costs the card's front end: direct and indirect, with
/// and without anything to run, and with the state a binned pass changes
/// between its calls (a program a material: most have no tiles).
pub fn calls(c: &Ctx) -> Result<(), String> {
    const N: u32 = 1024;
    const PROGRAMS: u32 = 128;
    let d = &c.device;
    let reads = Reads::new(c)?;
    let programs = (1..=PROGRAMS)
        .map(|v| compute_variant(c, spv::buffer_comp(), reads.layout, v))
        .collect::<Result<Vec<_>, _>>()?;
    let args = c.buffer(
        64 << 10,
        vk::BufferUsageFlags::INDIRECT_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    // Records of 0, 1 and 64 groups at 0, 16 K and 32 K, one a call.
    let groups = [0u32, 1, 64];
    c.once(|cb| {
        for (k, g) in groups.iter().enumerate() {
            let rec: Vec<u32> = (0..N).flat_map(|_| [*g, 1, 1, 0]).collect();
            for (i, part) in rec.chunks(4096).enumerate() {
                let bytes: Vec<u8> = part.iter().flat_map(|w| w.to_le_bytes()).collect();
                // SAFETY: recording; inside the buffer.
                unsafe {
                    d.cmd_update_buffer(
                        cb,
                        args.buffer,
                        (k * (16 << 10) + i * (16 << 10)) as u64,
                        &bytes,
                    )
                };
            }
        }
        c.barrier(cb);
    })?;
    let meter = Meter::new(c)?;
    #[derive(Clone, Copy)]
    enum Kind {
        Direct(u32),
        /// The record set of [`groups`].
        Indirect(usize),
    }
    let kinds = [
        ("direct, 0 groups", Kind::Direct(0)),
        ("direct, 1 group", Kind::Direct(1)),
        ("direct, 64 groups", Kind::Direct(64)),
        ("indirect, 0 groups", Kind::Indirect(0)),
        ("indirect, 1 group", Kind::Indirect(1)),
        ("indirect, 64 groups", Kind::Indirect(2)),
    ];
    // Bytes pushed before each call, programs taken in turn.
    let states = [
        ("nothing", 0usize, 1u32),
        ("push 16 B", 16, 1),
        ("push 48 B", 48, 1),
        ("program", 0, PROGRAMS),
        ("program + push", 48, PROGRAMS),
        ("2 programs + push", 48, 2),
    ];
    let push = BufferPush {
        addr: 0,
        to: reads.out.address,
        mask: 0,
        iters: 0,
        mode: 0,
        seed: 0,
        shift: 0,
        pad: 0,
    };
    let mut rows = Vec::new();
    for (name, kind) in kinds {
        let mut cols = vec![Vec::new(); states.len()];
        for round in 0..=ROUNDS {
            for (col, (_, bytes, programs_n)) in cols.iter_mut().zip(states) {
                let t = meter.ms(c, |cb| {
                    // SAFETY: recording; live pipelines, layout and buffer.
                    unsafe {
                        let bind = |p| {
                            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p);
                        };
                        let stage = vk::ShaderStageFlags::COMPUTE;
                        bind(programs[0]);
                        d.cmd_push_constants(cb, reads.layout, stage, 0, bytes_of(&push));
                        for i in 0..N {
                            if programs_n > 1 {
                                bind(programs[(i % programs_n) as usize]);
                            }
                            if bytes > 0 {
                                let p = BufferPush {
                                    seed: i,
                                    mask: i,
                                    ..push
                                };
                                let b: &[u8] = bytes_of(&p);
                                d.cmd_push_constants(
                                    cb,
                                    reads.layout,
                                    stage,
                                    0,
                                    &b[..bytes.min(b.len())],
                                );
                            }
                            match kind {
                                Kind::Direct(g) => d.cmd_dispatch(cb, g, 1, 1),
                                Kind::Indirect(k) => d.cmd_dispatch_indirect(
                                    cb,
                                    args.buffer,
                                    (k * (16 << 10)) as u64 + u64::from(i) * 16,
                                ),
                            }
                        }
                    }
                })?;
                if round > 0 {
                    // us a call.
                    col.push(t * 1e3 / f64::from(N));
                }
            }
        }
        rows.push((name.to_string(), cols));
    }
    let columns: Vec<&str> = states.iter().map(|s| s.0).collect();
    table("scaling.calls (us a call)", &columns, &rows);
    // SAFETY: idle; ours.
    unsafe {
        for p in programs {
            d.destroy_pipeline(p, None);
        }
    }
    c.free(&args);
    meter.destroy(c);
    reads.destroy(c);
    Ok(())
}
