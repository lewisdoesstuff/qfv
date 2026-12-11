//! Main 12-04 (runs 1271-1276): colour twins of depth textures the title
//! also writes as unordered access, the vk side of D3D12's `resource::Twin`.
//!
//! The console lets compute write a depth texture's planes through UAVs (the
//! tiled lighting writes material classes into the depth plane and masks
//! into the stencil plane; the GI's ScreenProbes_TemporalResolve then reads
//! stencil bit 2). The card refuses `STORAGE` on depth formats, so those
//! views were refused and their writes dropped. A twin is a colour image per
//! plane (R8 for stencil; R32 for a 32-bit depth plane, R16 for a 16-bit
//! one) that the UAV views name instead, copied from the depth texture
//! before a dispatch writes it if the depth texture was drawn into since,
//! and back after the dispatch. Copies go through a buffer: Vulkan copies
//! between a depth or stencil aspect and a buffer, not a colour image.
//!
//! A D24 plane (the console's 16-bit depth with stencil, 118-120, is D24S8
//! on the card) has an R16 twin, converted to and from 24 bits by a program
//! of ours (`Recorder::depth24`); a D24 plane of another console format (an
//! R32 twin) is not copied. Shortcuts: whole
//! textures are copied, not the mips and slices written; "drawn into since"
//! is "bound as a writable depth target or cleared since", read at record
//! time (lists recorded at once may interleave); a dropped twin's copy
//! buffer is freed 16 frames later.

use super::*;

/// Twins on (`VICTORY_VK_DEPTH_TWINS`, on; `=0` off: the views stay null).
pub(crate) fn twins_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_DEPTH_TWINS").map_or(true, |v| v != "0"))
}

/// Twins made, copies recorded into twins, copies recorded into depth
/// textures, UAV views of a depth texture that had no twin for their format.
pub(crate) static TWIN_COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Wave 16A audit: the recorder's image/buffer copies by site, per 10 s
/// ([`log_copy_sites`], swapped to 0): the twins' copies (into, back, of
/// them done with one barrier group, bytes through the buffer), the depth
/// planes copied between formats through a buffer (`vklist::copies`, r1z2),
/// and the title's footprint read-backs and uploads (`CopyTextureRegion`
/// with a buffer side), each with its bytes.
pub(crate) static COPY10: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
pub(crate) const C_TWIN_INTO: usize = 0;
pub(crate) const C_TWIN_BACK: usize = 1;
pub(crate) const C_TWIN_MERGED: usize = 2;
pub(crate) const C_TWIN_BYTES: usize = 3;
pub(crate) const C_TRIP: usize = 4;
pub(crate) const C_TRIP_BYTES: usize = 5;
pub(crate) const C_READBACK: usize = 6;
pub(crate) const C_READBACK_BYTES: usize = 7;
pub(crate) const C_UPLOAD: usize = 8;
pub(crate) const C_UPLOAD_BYTES: usize = 9;

/// The 10 s line of [`COPY10`] (called beside `vk RT: 10 s`): which sites
/// make the recorder's `image to buffer` and `buffer to image` copies.
pub(crate) fn log_copy_sites() {
    let c: [u64; 10] = std::array::from_fn(|i| COPY10[i].swap(0, Relaxed));
    let mb = |b: u64| b as f64 / (1024.0 * 1024.0);
    tracing::info!(
        twins = %format_args!(
            "into={} back={} one_group={} {:.0}MB",
            c[C_TWIN_INTO],
            c[C_TWIN_BACK],
            c[C_TWIN_MERGED],
            mb(c[C_TWIN_BYTES])
        ),
        trips = %format_args!("{} {:.0}MB", c[C_TRIP], mb(c[C_TRIP_BYTES])),
        readbacks = %format_args!("{} {:.0}MB", c[C_READBACK], mb(c[C_READBACK_BYTES])),
        uploads = %format_args!("{} {:.0}MB", c[C_UPLOAD], mb(c[C_UPLOAD_BYTES])),
        w16a = u8::from(crate::vkrt::w16a_opt()),
        "vk copy sites (10 s; W16A audit): twins i2b+b2i each, trips i2b+b2i each, readbacks i2b, uploads b2i"
    );
}

pub(crate) struct Twin {
    /// R8 (typeless) twin of the stencil plane, for a format with one.
    stencil: Option<Arc<TexImage>>,
    /// Twin of the depth plane.
    plane: Option<Arc<TexImage>>,
    /// How the depth plane and its twin are copied.
    plane_kind: PlaneKind,
    /// The depth texture was drawn into or cleared since the twins last
    /// took its planes. Starts set.
    stale: AtomicBool,
    /// The buffer copies go through (made at the first copy), and the
    /// device that made it (freed some frames after the twin drops).
    through: Mutex<Option<(victory_vk::device::Buf, Arc<victory_vk::device::Device>)>>,
}

/// How a depth plane and its twin are copied through the buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PlaneKind {
    /// The same bytes a texel (D32 and R32: 4, D16 and R16: 2).
    Exact(u32),
    /// A D24 plane and an R16 twin: converted (`Recorder::depth24`).
    D24From16,
    /// Not copied (a D24 plane with an R32 twin).
    None,
}

/// Copy buffers of dropped twins, with the frame they dropped at: freed 16
/// frames later (lists that copied through them are done by then).
static DEAD_BUFS: Mutex<
    Vec<(
        victory_vk::device::Buf,
        Arc<victory_vk::device::Device>,
        u64,
    )>,
> = Mutex::new(Vec::new());

impl Drop for Twin {
    fn drop(&mut self) {
        if let Some((buf, dev)) = lock(&self.through).take() {
            lock(&DEAD_BUFS).push((buf, dev, crate::frame::current()));
        }
    }
}

/// Frees the dead copy buffers old enough.
fn free_dead_bufs() {
    let now = crate::frame::current();
    let mut g = lock(&DEAD_BUFS);
    if g.is_empty() {
        return;
    }
    g.retain(|(buf, dev, at)| {
        if at + 16 <= now {
            dev.free(buf);
            false
        } else {
            true
        }
    });
}

/// Which planes a copy moves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Planes {
    Stencil,
    Depth,
    Both,
}

impl Twin {
    /// The twin images (stencil, then depth plane), for the slot audit: an
    /// unordered view of the depth texture names one of them, not the
    /// texture's current image.
    pub(crate) fn images(&self) -> impl Iterator<Item = vk::Image> + '_ {
        self.stencil
            .iter()
            .chain(self.plane.iter())
            .map(|t| t.image)
    }

    /// The twin image an unordered view of `format` (a PC format number)
    /// names, and the plane: R8 formats the stencil's, others the depth
    /// plane's.
    pub(crate) fn for_view(&self, format: u32) -> Option<(&Arc<TexImage>, Planes)> {
        if (60..=64).contains(&format) {
            self.stencil.as_ref().map(|s| (s, Planes::Stencil))
        } else {
            self.plane.as_ref().map(|p| (p, Planes::Depth))
        }
    }

    pub(crate) fn mark_stale(&self) {
        if !self.stale.load(Relaxed) {
            self.stale.store(true, Relaxed);
        }
    }

    /// Takes the stale flag: true if the twins must be copied from the depth
    /// texture before a write.
    pub(crate) fn take_stale(&self) -> bool {
        self.stale.load(Relaxed) && self.stale.swap(false, Relaxed)
    }

    /// Records the copies of `planes` between `depth` (the depth texture's
    /// image) and the twins: into the twins if `into_twin`, else back.
    /// Barriers before, between and after. A plane with no twin or not
    /// copied (a D24 plane with an R32 twin) is left out; a D24 plane with
    /// an R16 twin goes through the conversion program, one subresource at
    /// a time.
    pub(crate) fn record_copy(
        &self,
        dev: &Arc<victory_vk::device::Device>,
        rec: &mut victory_vk::list::Recorder,
        depth: &TexImage,
        into_twin: bool,
        planes: Planes,
    ) {
        free_dead_bufs();
        // (twin, aspect, bytes a twin texel, bytes a depth-aspect texel)
        let mut sides: Vec<(&TexImage, vk::ImageAspectFlags, u32, u32)> = Vec::new();
        if matches!(planes, Planes::Stencil | Planes::Both)
            && let Some(s) = &self.stencil
        {
            sides.push((s, vk::ImageAspectFlags::STENCIL, 1, 1));
        }
        if matches!(planes, Planes::Depth | Planes::Both)
            && let Some(p) = &self.plane
        {
            match self.plane_kind {
                PlaneKind::Exact(n) => sides.push((p, vk::ImageAspectFlags::DEPTH, n, n)),
                PlaneKind::D24From16 => sides.push((p, vk::ImageAspectFlags::DEPTH, 2, 4)),
                PlaneKind::None => {}
            }
        }
        if sides.is_empty() {
            return;
        }
        let d = &depth.desc;
        let subs: Vec<(u32, u32, vk::Extent3D)> = (0..d.layers.max(1))
            .flat_map(|layer| {
                (0..d.mips.max(1)).map(move |mip| {
                    (
                        layer,
                        mip,
                        vk::Extent3D {
                            width: (d.extent.width >> mip).max(1),
                            height: (d.extent.height >> mip).max(1),
                            depth: (d.extent.depth >> mip).max(1),
                        },
                    )
                })
            })
            .collect();
        let texels =
            |e: &vk::Extent3D| u64::from(e.width) * u64::from(e.height) * u64::from(e.depth);
        let all: u64 = subs.iter().map(|s| texels(&s.2)).sum();
        // Whole-texture copies: 4 bytes a texel at most, each subresource
        // 4-aligned; a conversion: one subresource's 16-bit and 32-bit sides.
        let size = all * 6 + 512 * subs.len() as u64 + 1024;
        let (buffer, address) = {
            let mut g = lock(&self.through);
            if g.as_ref().is_none_or(|(b, _)| b.size < size) {
                if let Some((old, dev)) = g.take() {
                    lock(&DEAD_BUFS).push((old, dev, crate::frame::current()));
                }
                match dev.buffer(
                    size,
                    vk::BufferUsageFlags::TRANSFER_SRC
                        | vk::BufferUsageFlags::TRANSFER_DST
                        | vk::BufferUsageFlags::STORAGE_BUFFER,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                ) {
                    Ok(b) => *g = Some((b, dev.clone())),
                    Err(e) => {
                        tracing::warn!(error = %e, size, "vk: no copy buffer for a depth twin");
                        return;
                    }
                }
            }
            g.as_ref()
                .map(|(b, _)| (b.buffer, b.address))
                .expect("made above")
        };
        let region = |offset: u64, aspect, layer: u32, mip: u32, e: vk::Extent3D| {
            vk::BufferImageCopy2::default()
                .buffer_offset(offset)
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(aspect)
                        .mip_level(mip)
                        .base_array_layer(layer)
                        .layer_count(1),
                )
                .image_extent(e)
        };
        if sides.len() > 1 && sides.iter().all(|s| s.2 == s.3) && crate::vkrt::w16a_opt() {
            // Wave 16A: every plane a same-size copy (D32S8: stencil and
            // depth). Each plane gets its own place in the buffer, so the
            // planes go out of the depth texture in one copy (a region per
            // aspect) and back in one, with one barrier between the two
            // halves and one before and after, instead of a round trip and a
            // full barrier per plane (the planes reused the buffer's start).
            let mut depth_regions = Vec::with_capacity(sides.len() * subs.len());
            let mut twin_regions: Vec<(&TexImage, Vec<vk::BufferImageCopy2<'_>>)> =
                Vec::with_capacity(sides.len());
            let mut offset = 0u64;
            for &(twin, aspect, twin_bytes, _) in &sides {
                let mut regions = Vec::with_capacity(subs.len());
                for &(layer, mip, e) in &subs {
                    depth_regions.push(region(offset, aspect, layer, mip, e));
                    regions.push(region(offset, vk::ImageAspectFlags::COLOR, layer, mip, e));
                    // Depth and stencil copies want offsets in steps of 4.
                    offset += (texels(&e) * u64::from(twin_bytes)).div_ceil(4) * 4;
                }
                twin_regions.push((twin, regions));
            }
            COPY10[C_TWIN_MERGED].fetch_add(1, Relaxed);
            COPY10[C_TWIN_BYTES].fetch_add(offset, Relaxed);
            rec.full_barrier();
            if into_twin {
                rec.copy_image_to_buffer(buffer, depth.image, &depth_regions);
                copy_to_copy(rec);
                for (twin, regions) in &twin_regions {
                    rec.copy_buffer_to_image(twin.image, buffer, regions);
                }
            } else {
                for (twin, regions) in &twin_regions {
                    rec.copy_image_to_buffer(buffer, twin.image, regions);
                }
                copy_to_copy(rec);
                rec.copy_buffer_to_image(depth.image, buffer, &depth_regions);
            }
            rec.full_barrier();
            TWIN_COUNTS[if into_twin { 1 } else { 2 }].fetch_add(1, Relaxed);
            COPY10[if into_twin { C_TWIN_INTO } else { C_TWIN_BACK }].fetch_add(1, Relaxed);
            return;
        }
        rec.full_barrier();
        for (twin, aspect, twin_bytes, depth_bytes) in sides {
            if twin_bytes != depth_bytes {
                // A D24 plane and its R16 twin: 16-bit side at 0, 32-bit
                // side after it; converted one subresource at a time.
                for &(layer, mip, e) in &subs {
                    let n = texels(&e);
                    COPY10[C_TWIN_BYTES].fetch_add(n * 6, Relaxed);
                    let full = (n * 2 + 4).div_ceil(256) * 256;
                    let pairs = u32::try_from(n.div_ceil(2)).unwrap_or(u32::MAX);
                    let half_r = [region(0, vk::ImageAspectFlags::COLOR, layer, mip, e)];
                    let full_r = [region(full, aspect, layer, mip, e)];
                    if into_twin {
                        rec.copy_image_to_buffer(buffer, depth.image, &full_r);
                        copy_to_compute(rec);
                        if !rec.depth24(address, address + full, pairs, false) {
                            return;
                        }
                        compute_to_copy(rec);
                        rec.copy_buffer_to_image(twin.image, buffer, &half_r);
                    } else {
                        rec.copy_image_to_buffer(buffer, twin.image, &half_r);
                        copy_to_compute(rec);
                        if !rec.depth24(address, address + full, pairs, true) {
                            return;
                        }
                        compute_to_copy(rec);
                        rec.copy_buffer_to_image(depth.image, buffer, &full_r);
                    }
                    rec.full_barrier();
                }
                continue;
            }
            let mut depth_regions = Vec::new();
            let mut twin_regions = Vec::new();
            let mut offset = 0u64;
            for &(layer, mip, e) in &subs {
                depth_regions.push(region(offset, aspect, layer, mip, e));
                twin_regions.push(region(offset, vk::ImageAspectFlags::COLOR, layer, mip, e));
                // Depth and stencil copies want offsets in steps of 4.
                offset += (texels(&e) * u64::from(twin_bytes)).div_ceil(4) * 4;
            }
            if into_twin {
                rec.copy_image_to_buffer(buffer, depth.image, &depth_regions);
                copy_to_copy(rec);
                rec.copy_buffer_to_image(twin.image, buffer, &twin_regions);
            } else {
                rec.copy_image_to_buffer(buffer, twin.image, &twin_regions);
                copy_to_copy(rec);
                rec.copy_buffer_to_image(depth.image, buffer, &depth_regions);
            }
            COPY10[C_TWIN_BYTES].fetch_add(offset, Relaxed);
            rec.full_barrier();
        }
        TWIN_COUNTS[if into_twin { 1 } else { 2 }].fetch_add(1, Relaxed);
        COPY10[if into_twin { C_TWIN_INTO } else { C_TWIN_BACK }].fetch_add(1, Relaxed);
    }
}

/// T2.6(1): the staging round trip of [`Twin::record_copy`] orders its own
/// steps with narrow barriers (copy -> depth24 compute -> copy); the full
/// barriers before and after the whole conversion stay.
fn copy_to_compute(rec: &mut victory_vk::list::Recorder) {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    rec.own_barrier(
        S::ALL_TRANSFER,
        A::TRANSFER_WRITE,
        S::COMPUTE_SHADER,
        A::SHADER_READ | A::SHADER_WRITE,
    );
}

fn compute_to_copy(rec: &mut victory_vk::list::Recorder) {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    rec.own_barrier(
        S::COMPUTE_SHADER,
        A::SHADER_WRITE,
        S::ALL_TRANSFER,
        A::TRANSFER_READ,
    );
}

fn copy_to_copy(rec: &mut victory_vk::list::Recorder) {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    rec.own_barrier(
        S::ALL_TRANSFER,
        A::TRANSFER_WRITE,
        S::ALL_TRANSFER,
        A::TRANSFER_READ,
    );
}

/// The twins of a depth texture of host format `td.dxgi` the title made
/// with unordered access (`console` its own format number: 118-120, its
/// 16-bit depth with stencil, write the depth plane in 16-bit steps).
/// `None` for a multisampled one or one the card could not make.
pub(super) fn make(
    card: &dyn TexCard,
    td: &tex::TextureDesc,
    console: u32,
    next_id: &AtomicU64,
    dead: &Arc<DeadQueue>,
) -> Option<Arc<Twin>> {
    if !twins_on() || td.samples != vk::SampleCountFlags::TYPE_1 {
        return None;
    }
    let stencil = matches!(td.dxgi, 19..=22 | 44..=47);
    let (plane_dxgi, plane_kind) = match td.dxgi {
        19..=22 | 39..=41 => (39, PlaneKind::Exact(4)),
        53..=56 => (53, PlaneKind::Exact(2)),
        44..=47 if (118..=120).contains(&console) => (53, PlaneKind::D24From16),
        44..=47 => (39, PlaneKind::None),
        _ => return None,
    };
    let one = |dxgi: u32| -> Option<Arc<TexImage>> {
        let id = u32::try_from(next_id.fetch_add(1, Relaxed) + 1).ok()?;
        let desc = tex::TextureDesc {
            dxgi,
            image_type: td.image_type,
            extent: td.extent,
            mips: td.mips,
            layers: td.layers,
            samples: vk::SampleCountFlags::TYPE_1,
            usage: vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
            source: None,
        };
        match card.create(TextureId(id), &desc, None) {
            Ok(t) => {
                let img = TexImage::new(t, dead.clone());
                // Retired as a replaced image (no live-texture counters, no
                // source to forget) when the depth texture drops.
                img.replaced.store(true, Relaxed);
                Some(img)
            }
            Err(e) => {
                tracing::warn!(error = %e, dxgi, "vk: no depth twin");
                None
            }
        }
    };
    let twin = Twin {
        stencil: if stencil { one(60) } else { None },
        plane: one(plane_dxgi),
        plane_kind,
        stale: AtomicBool::new(true),
        through: Mutex::new(None),
    };
    TWIN_COUNTS[0].fetch_add(1, Relaxed);
    // The first of each shape (the shadow maps are made again and again).
    static SHAPES: Mutex<Vec<(u32, u32, u32, u32)>> = Mutex::new(Vec::new());
    let shape = (td.dxgi, td.extent.width, td.extent.height, td.layers);
    let fresh = {
        let mut g = lock(&SHAPES);
        let fresh = g.len() < 64 && !g.contains(&shape);
        if fresh {
            g.push(shape);
        }
        fresh
    };
    if fresh {
        tracing::info!(
            dxgi = td.dxgi,
            console,
            width = td.extent.width,
            height = td.extent.height,
            mips = td.mips,
            layers = td.layers,
            stencil = twin.stencil.is_some(),
            plane_made = twin.plane.is_some(),
            plane = ?plane_kind,
            "vk: depth twin made (first of its shape)"
        );
    }
    Some(Arc::new(twin))
}
