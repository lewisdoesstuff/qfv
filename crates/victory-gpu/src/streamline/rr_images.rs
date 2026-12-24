//! The images and the state buffer of DLSS Ray Reconstruction and of the
//! SR bias mask (Wave C; `super::rr`, `vklist::rr`), made on the card the
//! first time a size or format is needed:
//!
//! - [`RrImages`], per render size: the two G-buffer copy sets (RT0..2 as
//!   `R8G8B8A8_UNORM`), the guides RR reads (albedo, specular, normals as
//!   `R16G16B16A16_SFLOAT`, hit distance `R16_SFLOAT`) and a 1×1 stand-in
//!   bound where a source is missing (never read: its flag is clear);
//! - [`HitImages`], per hit source format and size: the two snapshot slots;
//! - [`BiasImage`], per render size: the `R8_UNORM` bias mask (SR's merged
//!   `0x108` mask, and RR's), apart so SR allocates no guides;
//! - the state buffer ([`state`]), for the process: the stamps and counters
//!   (`victory_vk::list::rr_guides::STATE_*`), host-visible and zeroed.
//!
//! Every image is put in `GENERAL` once, right after it is made, by one item
//! of its own that is waited for, and stays there (their contents are never
//! needed from one use to the next, only their layout). They are shared over
//! the queue families in use (`CONCURRENT`): the reflections may run on the
//! async compute family. A list that names one holds its `Arc` until it has
//! run; the last holder's drop destroys it once everything submitted has run.

use std::sync::{Arc, Mutex, OnceLock};

use ash::vk;
use victory_vk::backend::Backend;

/// One image of ours with its view (of the whole image, no usage limit).
pub(crate) struct Img {
    pub image: vk::Image,
    pub memory: vk::DeviceMemory,
    pub view: vk::ImageView,
    pub format: vk::Format,
    pub extent: [u32; 2],
    pub usage: vk::ImageUsageFlags,
}

const STORE: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(
    vk::ImageUsageFlags::STORAGE.as_raw()
        | vk::ImageUsageFlags::SAMPLED.as_raw()
        | vk::ImageUsageFlags::TRANSFER_SRC.as_raw(),
);
const COPY_IN: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(
    vk::ImageUsageFlags::TRANSFER_DST.as_raw() | vk::ImageUsageFlags::SAMPLED.as_raw(),
);

/// RR's images at one render size.
pub(crate) struct RrImages {
    pub extent: [u32; 2],
    /// Sets A and B, RT0..2.
    pub gb: [[Img; 3]; 2],
    pub albedo: Img,
    pub specular: Img,
    pub normals: Img,
    pub hit_out: Img,
    pub dummy: Img,
}

/// The two hit snapshot slots for one source format and size.
pub(crate) struct HitImages {
    pub format: vk::Format,
    pub extent: [u32; 2],
    pub slots: [Img; 2],
}

/// The bias mask at one render size.
pub(crate) struct BiasImage {
    pub img: Img,
}

/// The stamps and counters, host-visible and coherent.
pub(crate) struct State {
    pub buffer: vk::Buffer,
    #[allow(dead_code)]
    memory: vk::DeviceMemory,
    mapped: *mut u32,
}

// SAFETY: the mapping is plain memory read racily for counters only.
unsafe impl Send for State {}
// SAFETY: as above.
unsafe impl Sync for State {}

impl State {
    /// The card counters (words 13..18): fresh, held, stale; hit fresh, none
    /// (a racy read of coherent memory, for the log).
    pub fn counters(&self) -> [u32; 5] {
        use victory_vk::list::rr_guides::STATE_FRESH;
        // SAFETY: a live mapping of `STATE_BYTES`; volatile reads of words
        // the card may be writing (a torn count is fine for a log).
        std::array::from_fn(|i| unsafe {
            self.mapped.add(STATE_FRESH as usize + i).read_volatile()
        })
    }
}

/// Destroys `imgs` once everything submitted so far has run.
fn retire(imgs: Vec<(vk::Image, vk::DeviceMemory, vk::ImageView)>) {
    let Some(b) = crate::backend::vk() else {
        return;
    };
    let dev = b.dev.clone();
    b.submit.retire().after(
        b.submit.handle().submitted(),
        Box::new(move || {
            for (image, memory, view) in imgs {
                // SAFETY: nothing still to run names it (each list that did
                // held the holder until it had run).
                unsafe {
                    dev.device.destroy_image_view(view, None);
                    dev.device.destroy_image(image, None);
                    dev.device.free_memory(memory, None);
                }
            }
        }),
    );
}

fn parts(i: &Img) -> (vk::Image, vk::DeviceMemory, vk::ImageView) {
    (i.image, i.memory, i.view)
}

impl Drop for RrImages {
    fn drop(&mut self) {
        let mut all: Vec<_> = self.gb.iter().flatten().map(parts).collect();
        all.extend(
            [
                &self.albedo,
                &self.specular,
                &self.normals,
                &self.hit_out,
                &self.dummy,
            ]
            .map(parts),
        );
        retire(all);
    }
}

impl Drop for HitImages {
    fn drop(&mut self) {
        retire(self.slots.iter().map(parts).collect());
    }
}

impl Drop for BiasImage {
    fn drop(&mut self) {
        retire(vec![parts(&self.img)]);
    }
}

/// The queue families our images and buffer are shared over (`None`: one,
/// `EXCLUSIVE`).
fn families(b: &Backend) -> Option<victory_vk::device::queues::Families> {
    b.dev.queues.share()
}

/// Made images, destroyed on a failure before they are handed out.
struct Made(Vec<Img>);

impl Drop for Made {
    fn drop(&mut self) {
        if !self.0.is_empty() {
            retire(self.0.drain(..).map(|i| parts(&i)).collect());
        }
    }
}

fn make(
    b: &Backend,
    format: vk::Format,
    extent: [u32; 2],
    usage: vk::ImageUsageFlags,
) -> Result<Img, &'static str> {
    let d = &b.dev.device;
    let fams = families(b);
    let mut ci = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(vk::Extent3D {
            width: extent[0].max(1),
            height: extent[1].max(1),
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    ci = match &fams {
        Some(f) => ci
            .sharing_mode(vk::SharingMode::CONCURRENT)
            .queue_family_indices(f.as_slice()),
        None => ci.sharing_mode(vk::SharingMode::EXCLUSIVE),
    };
    // SAFETY: a valid create info; destroyed below on failure, else by the
    // holder's drop.
    let image = unsafe { d.create_image(&ci, None) }.map_err(|_| "vkCreateImage failed")?;
    let free = |memory: Option<vk::DeviceMemory>| {
        // SAFETY: ours, never named by a command.
        unsafe {
            d.destroy_image(image, None);
            if let Some(m) = memory {
                d.free_memory(m, None);
            }
        }
    };
    // SAFETY: our image.
    let req = unsafe { d.get_image_memory_requirements(image) };
    let Some(ty) = b
        .dev
        .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
    else {
        free(None);
        return Err("no device-local memory type");
    };
    let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
    let mut prio = vk::MemoryPriorityAllocateInfoEXT::default();
    let ai = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(ty)
        .push_next(&mut dedicated);
    let ai =
        victory_vk::vram::with_priority(&b.dev, ai, &mut prio, victory_vk::vram::Site::Scratch);
    // SAFETY: a valid allocate info.
    let memory = match unsafe { d.allocate_memory(&ai, None) } {
        Ok(m) => m,
        Err(_) => {
            free(None);
            return Err("vkAllocateMemory failed");
        }
    };
    // SAFETY: a fresh image and its own memory.
    if unsafe { d.bind_image_memory(image, memory, 0) }.is_err() {
        free(Some(memory));
        return Err("vkBindImageMemory failed");
    }
    let info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .level_count(1)
                .layer_count(1),
        );
    // SAFETY: a live, bound image of this device.
    let view = match unsafe { d.create_image_view(&info, None) } {
        Ok(v) => v,
        Err(_) => {
            free(Some(memory));
            return Err("vkCreateImageView failed");
        }
    };
    Ok(Img {
        image,
        memory,
        view,
        format,
        extent,
        usage,
    })
}

/// `imgs` from `UNDEFINED` to `GENERAL`, by one item of their own, waited for.
fn to_general(b: &Backend, imgs: &[&Img]) -> Result<(), &'static str> {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    let barriers: Vec<vk::ImageMemoryBarrier2<'static>> = imgs
        .iter()
        .map(|i| {
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(S::NONE)
                .src_access_mask(A::NONE)
                .dst_stage_mask(S::ALL_COMMANDS)
                .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(i.image)
                .subresource_range(
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .level_count(1)
                        .layer_count(1),
                )
        })
        .collect();
    let h = b.submit.handle();
    let e = h
        .run_item(
            victory_vk::submit::QueueKind::Graphics,
            victory_vk::submit::GpuEpoch::default(),
            &mut |d, cb| {
                // SAFETY: the item's recording command buffer; our images.
                unsafe {
                    d.cmd_pipeline_barrier2(
                        cb,
                        &vk::DependencyInfo::default().image_memory_barriers(&barriers),
                    )
                }
            },
        )
        .map_err(|_| "the layout item could not run")?;
    match h.wait_epoch(e, 10_000_000_000) {
        Ok(true) => Ok(()),
        _ => Err("the layout item did not finish"),
    }
}

fn mb(imgs: &[&Img], texel: &dyn Fn(vk::Format) -> u64) -> u64 {
    imgs.iter()
        .map(|i| u64::from(i.extent[0]) * u64::from(i.extent[1]) * texel(i.format))
        .sum::<u64>()
        >> 20
}

fn texel_bytes(f: vk::Format) -> u64 {
    match f {
        vk::Format::R16G16B16A16_SFLOAT => 8,
        vk::Format::R16_SFLOAT => 2,
        vk::Format::R8_UNORM => 1,
        vk::Format::R32G32B32A32_SFLOAT => 16,
        _ => 4,
    }
}

static RR: Mutex<Option<Arc<RrImages>>> = Mutex::new(None);
static HIT: Mutex<Option<Arc<HitImages>>> = Mutex::new(None);
static BIAS: Mutex<Option<Arc<BiasImage>>> = Mutex::new(None);

/// RR's images for a render size of `extent` (made again when it changes;
/// the old ones go when their last list has run).
pub(crate) fn rr_images(b: &Backend, extent: [u32; 2]) -> Result<Arc<RrImages>, &'static str> {
    let mut g = RR.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(i) = g.as_ref().filter(|i| i.extent == extent) {
        return Ok(i.clone());
    }
    let mut made = Made(Vec::new());
    use vk::Format as F;
    for _ in 0..6 {
        made.0.push(make(b, F::R8G8B8A8_UNORM, extent, COPY_IN)?);
    }
    for f in [
        F::R16G16B16A16_SFLOAT,
        F::R16G16B16A16_SFLOAT,
        F::R16G16B16A16_SFLOAT,
        F::R16_SFLOAT,
    ] {
        made.0.push(make(b, f, extent, STORE)?);
    }
    made.0.push(make(
        b,
        F::R8G8B8A8_UNORM,
        [1, 1],
        vk::ImageUsageFlags::SAMPLED,
    )?);
    to_general(b, &made.0.iter().collect::<Vec<_>>())?;
    let size = mb(&made.0.iter().collect::<Vec<_>>(), &texel_bytes);
    let mut it = std::mem::take(&mut made.0).into_iter();
    let mut n = || it.next().expect("eleven images");
    let gb = [[n(), n(), n()], [n(), n(), n()]];
    let i = Arc::new(RrImages {
        extent,
        gb,
        albedo: n(),
        specular: n(),
        normals: n(),
        hit_out: n(),
        dummy: n(),
    });
    tracing::info!(
        width = extent[0],
        height = extent[1],
        mb = size,
        "DLSS RR: images for the guides and the G-buffer copies"
    );
    *g = Some(i.clone());
    Ok(i)
}

/// The hit snapshot slots for a source of `format` and `extent`.
pub(crate) fn hit_images(
    b: &Backend,
    format: vk::Format,
    extent: [u32; 2],
) -> Result<Arc<HitImages>, &'static str> {
    let mut g = HIT.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(i) = g
        .as_ref()
        .filter(|i| i.extent == extent && i.format == format)
    {
        return Ok(i.clone());
    }
    let mut made = Made(Vec::new());
    for _ in 0..2 {
        made.0.push(make(b, format, extent, COPY_IN)?);
    }
    to_general(b, &made.0.iter().collect::<Vec<_>>())?;
    let mut it = std::mem::take(&mut made.0).into_iter();
    let i = Arc::new(HitImages {
        format,
        extent,
        slots: [it.next().expect("two"), it.next().expect("two")],
    });
    tracing::info!(
        ?format,
        width = extent[0],
        height = extent[1],
        "DLSS RR: hit-distance snapshot slots"
    );
    *g = Some(i.clone());
    Ok(i)
}

/// The hit snapshot slots last made (the ones the current stamps name).
pub(crate) fn current_hit() -> Option<Arc<HitImages>> {
    HIT.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// The bias mask image at a render size of `extent`.
pub(crate) fn bias_image(b: &Backend, extent: [u32; 2]) -> Result<Arc<BiasImage>, &'static str> {
    let mut g = BIAS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(i) = g.as_ref().filter(|i| i.img.extent == extent) {
        return Ok(i.clone());
    }
    let img = make(b, vk::Format::R8_UNORM, extent, STORE)?;
    let made = Made(vec![img]);
    to_general(b, &made.0.iter().collect::<Vec<_>>())?;
    let mut made = made;
    let img = made.0.pop().expect("one");
    let i = Arc::new(BiasImage { img });
    *g = Some(i.clone());
    Ok(i)
}

/// The state buffer (made once, zeroed; `None` if it could not be made).
pub(crate) fn state(b: &Backend) -> Option<&'static State> {
    static S: OnceLock<Option<State>> = OnceLock::new();
    S.get_or_init(|| {
        make_state(b)
            .inspect_err(|why| tracing::warn!("DLSS RR: no state buffer: {why}"))
            .ok()
    })
    .as_ref()
}

fn make_state(b: &Backend) -> Result<State, &'static str> {
    use victory_vk::list::rr_guides::STATE_BYTES;
    let d = &b.dev.device;
    let fams = families(b);
    let mut ci = vk::BufferCreateInfo::default().size(STATE_BYTES).usage(
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST,
    );
    ci = match &fams {
        Some(f) => ci
            .sharing_mode(vk::SharingMode::CONCURRENT)
            .queue_family_indices(f.as_slice()),
        None => ci.sharing_mode(vk::SharingMode::EXCLUSIVE),
    };
    // SAFETY: a valid create info; kept for the process.
    let buffer = unsafe { d.create_buffer(&ci, None) }.map_err(|_| "vkCreateBuffer failed")?;
    // SAFETY: our buffer.
    let req = unsafe { d.get_buffer_memory_requirements(buffer) };
    let ty = b
        .dev
        .memory_type(
            req.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
        .ok_or("no host-visible memory type")?;
    let ai = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(ty);
    // SAFETY: valid infos; the buffer is fresh.
    unsafe {
        let memory = d
            .allocate_memory(&ai, None)
            .map_err(|_| "vkAllocateMemory failed")?;
        d.bind_buffer_memory(buffer, memory, 0)
            .map_err(|_| "vkBindBufferMemory failed")?;
        let mapped = d
            .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
            .map_err(|_| "vkMapMemory failed")?
            .cast::<u32>();
        std::ptr::write_bytes(mapped, 0, (STATE_BYTES / 4) as usize);
        Ok(State {
            buffer,
            memory,
            mapped,
        })
    }
}
