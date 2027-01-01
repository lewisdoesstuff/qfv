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
//!
//! Wave 17A (`VICTORY_VK_W17A_OPT`, on; `=0` the above exactly): run 2065
//! moved 23-31 GB / 10 s through the buffers, almost all D16 shadow maps
//! (1 mip, 1-6 layers) under `CS_ShadowRenderTiledCascadesAlphaCB`. Now
//! staleness is kept per subresource ([`sub_mask`]: a depth target marks
//! its view's layers and mip, a clear the same), a dispatch copies into
//! the twin only the stale subresources of the views it writes and back
//! only those views' subresources, and a list keeps the twin's writes
//! there across its later dispatches that write the same twin (copied back
//! once, before anything else that could touch the depth texture, and at
//! Close: `vklist::Side::flush_twins`).
//!
//! Wave 18A (`VICTORY_VK_MAINT8_TWIN`, on; `=0` the buffer copies exactly):
//! no buffer between a plane and its twin where the card allows it
//! ([`maint8_twin_on`], [`route`]).

use super::*;

/// Twins on (`VICTORY_VK_DEPTH_TWINS`, on; `=0` off: the views stay null).
pub(crate) fn twins_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_DEPTH_TWINS").map_or(true, |v| v != "0"))
}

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

/// Wave 17A (`VICTORY_VK_W17A_OPT`): the twins' traffic per 10 s, logged on
/// the [`log_copy_sites`] line: bytes through the buffer into the twins and
/// back (each counted once, as `C_TWIN_BYTES`), copies into a twin not made
/// (its view's subresources were not stale, or the twin held this list's
/// newer writes, or the texture was discarded in the list), copies back
/// deferred into a later one of the same list, copies back dropped (the
/// texture was discarded before them), bytes the scoping to the views'
/// subresources left out (against whole-texture copies), and deferred
/// copies back made at a flush.
pub(crate) static TWIN17: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
pub(crate) const T_INTO_BYTES: usize = 0;
pub(crate) const T_BACK_BYTES: usize = 1;
pub(crate) const T_INTO_SKIPPED: usize = 2;
pub(crate) const T_BACK_DEFERRED: usize = 3;
pub(crate) const T_BACK_DROPPED: usize = 4;
pub(crate) const T_SCOPED_SAVED: usize = 5;
pub(crate) const T_FLUSHED: usize = 6;
/// Of [`T_FLUSHED`]: made by a dispatch that may read the depth texture
/// (`vklist::twins_settle`), not by another call or Close.
pub(crate) const T_FLUSH_SETTLE: usize = 7;
/// W40-4: of [`T_FLUSH_SETTLE`], by why: the dispatch reads the view heap by
/// index (or has no translation), its table SRVs name the texture, or
/// (`VICTORY_VK_TWIN_LAZY_BACK=0`) it does not write the texture.
pub(crate) const T_FLUSH_HEAP: usize = 8;
pub(crate) const T_FLUSH_SRV: usize = 9;
pub(crate) const T_FLUSH_OTHER: usize = 10;
/// W40-4: copies into a pending twin of its other stale subresources.
pub(crate) const T_INTO_PENDING: usize = 11;

/// Wave 18A (`VICTORY_VK_MAINT8_TWIN`, on; `=0` the copies through the
/// buffer exactly as at f09d38d7d; lap-flippable): run 2070 moved ~24 GB /
/// 10 s through the twins' buffers (each a copy out and a copy back), ~2/3
/// of it the 2560x1440 D24S8 scene depth (texture 2188, console 118, 6
/// bytes a texel with its R16 conversion), the rest D16 shadow maps. Now a
/// plane of the same size as its twin (D16 and R16, D32 and R32, stencil and
/// R8) is copied straight between the two images (`VK_KHR_maintenance8`),
/// and a D24 plane by our own programs (`victory_vk::list::twin_copy`: a
/// dispatch into the twin, a depth-writing draw back), with no buffer.
/// What can't (no maintenance8, a depth texture without the usage, a
/// compute-family list) goes through the buffer as before.
pub(crate) fn maint8_twin_on() -> bool {
    crate::toggled!("VICTORY_VK_MAINT8_TWIN", on)
}

/// Wave 18A: the direct copies and programs per 10 s, on the
/// [`log_copy_sites`] twin line: maintenance8 copies into twins and back
/// (a plane each) and their bytes; the D24 programs into twins and back (a
/// plane each) and their twin bytes; planes left to the buffer while the
/// switch was on.
pub(crate) static TWIN18: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
pub(crate) const M_INTO: usize = 0;
pub(crate) const M_BACK: usize = 1;
pub(crate) const M_BYTES: usize = 2;
pub(crate) const S_INTO: usize = 3;
pub(crate) const S_BACK: usize = 4;
pub(crate) const S_BYTES: usize = 5;
pub(crate) const S_FALLBACK: usize = 6;

/// Wave 18A: how a plane is copied between its depth texture and its twin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Route {
    /// One `vkCmdCopyImage` (maintenance8).
    Copy,
    /// Our programs (a D24 plane and its R16 twin).
    Program,
    /// Through the buffer (as before Wave 18A).
    Buffer,
}

/// Wave 18A: the route of a plane: `same_size` (twin and depth-aspect
/// texels of the same bytes, else a D24 plane with an R16 twin), the switch,
/// whether the device has maintenance8, whether the programs can run on the
/// list (`programs`) and whether the depth texture has the usage they need
/// (`usage`: sampled into the twin, a depth attachment back).
pub(crate) fn route(same_size: bool, on: bool, maint8: bool, programs: bool, usage: bool) -> Route {
    if !on {
        Route::Buffer
    } else if same_size {
        if maint8 { Route::Copy } else { Route::Buffer }
    } else if programs && usage {
        Route::Program
    } else {
        Route::Buffer
    }
}

/// Wave 17A: a bit per (layer, mip) subresource, `layer * mips + mip`;
/// a texture of more than 64 subresources has one bit for all of them
/// (every subresource is in every mask, as whole-texture copies were).
pub(crate) const ALL_SUBS: u64 = u64::MAX;

/// Wave 17A: the [`ALL_SUBS`]-style mask of mips `base_mip..base_mip+mips`
/// of layers `base_layer..base_layer+layers` of a texture of `tex_mips`
/// mips and `tex_layers` layers (counts past the texture are cut).
pub(crate) fn sub_mask(
    tex_mips: u32,
    tex_layers: u32,
    base_mip: u32,
    mips: u32,
    base_layer: u32,
    layers: u32,
) -> u64 {
    let (tm, tl) = (tex_mips.max(1), tex_layers.max(1));
    if u64::from(tm) * u64::from(tl) > 64 {
        return ALL_SUBS;
    }
    let mut m = 0u64;
    let mip_end = base_mip.saturating_add(mips).min(tm);
    let layer_end = base_layer.saturating_add(layers).min(tl);
    for layer in base_layer.min(tl)..layer_end {
        for mip in base_mip.min(tm)..mip_end {
            m |= 1u64 << (layer * tm + mip);
        }
    }
    m
}

/// Wave 17A: whether subresource (`layer`, `mip`) of a texture of
/// `tex_mips` mips and `tex_layers` layers is in `mask` ([`sub_mask`]).
pub(crate) fn sub_in(mask: u64, tex_mips: u32, tex_layers: u32, layer: u32, mip: u32) -> bool {
    let (tm, tl) = (tex_mips.max(1), tex_layers.max(1));
    if u64::from(tm) * u64::from(tl) > 64 {
        return mask != 0;
    }
    layer < tl && mip < tm && mask & (1u64 << (layer * tm + mip)) != 0
}

/// The 10 s line of [`COPY10`] (called beside `vk RT: 10 s`): which sites
/// make the recorder's `image to buffer` and `buffer to image` copies.
pub(crate) fn log_copy_sites() {
    let c: [u64; 10] = std::array::from_fn(|i| COPY10[i].swap(0, Relaxed));
    let t: [u64; 12] = std::array::from_fn(|i| TWIN17[i].swap(0, Relaxed));
    let m: [u64; 7] = std::array::from_fn(|i| TWIN18[i].swap(0, Relaxed));
    let p: [u64; 3] = std::array::from_fn(|i| {
        victory_vk::list::twin_copy::TWIN_PROGRAM_COUNTS[i].swap(0, Relaxed)
    });
    let mb = |b: u64| b as f64 / (1024.0 * 1024.0);
    tracing::info!(
        maint8_into = m[M_INTO],
        maint8_back = m[M_BACK],
        maint8_mb = %format_args!("{:.0}", mb(m[M_BYTES])),
        shader_into = m[S_INTO],
        shader_back = m[S_BACK],
        shader_mb = %format_args!("{:.0}", mb(m[S_BYTES])),
        staging_fallback = m[S_FALLBACK],
        programs = %format_args!("into={} back={} refused={}", p[0], p[1], p[2]),
        w18a = u8::from(maint8_twin_on()),
        "vk twin direct (10 s; W18A): planes copied with no buffer (maintenance8 copies, D24 programs), planes left to the buffer"
    );
    tracing::info!(
        twin_into_mb = %format_args!("{:.0}", mb(t[T_INTO_BYTES])),
        twin_back_mb = %format_args!("{:.0}", mb(t[T_BACK_BYTES])),
        twin_into_skipped = t[T_INTO_SKIPPED],
        twin_back_deferred = t[T_BACK_DEFERRED],
        twin_back_dropped = t[T_BACK_DROPPED],
        twin_scoped_saved_mb = %format_args!("{:.0}", mb(t[T_SCOPED_SAVED])),
        twin_flushed = t[T_FLUSHED],
        twin_flushed_by_dispatch = t[T_FLUSH_SETTLE],
        twin_flush_split = %format_args!(
            "heap={} srv={} other={}",
            t[T_FLUSH_HEAP],
            t[T_FLUSH_SRV],
            t[T_FLUSH_OTHER]
        ),
        twin_into_pending = t[T_INTO_PENDING],
        twin_lazy_back = u8::from(crate::vklist::twin_lazy_back_enabled()),
        w17a = u8::from(crate::vkrt::w17a_opt()),
        "vk twin traffic (10 s; W17A)"
    );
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
    log_w19a();
}

/// Wave 19A's 10 s line (beside the copy sites').
fn log_w19a() {
    use victory_vk::list::{FAST_CLEAR_COUNTS as F, FC_COLOR, FC_DEFERRED, FC_DEPTH, FC_FLUSHED};
    let f: [u64; 4] = std::array::from_fn(|i| {
        F[[FC_COLOR, FC_DEPTH, FC_FLUSHED, FC_DEFERRED][i]].swap(0, Relaxed)
    });
    let r: [u64; 2] = std::array::from_fn(|i| crate::vklist::copies::W19A_R1Z2[i].swap(0, Relaxed));
    let d: [u64; 3] =
        std::array::from_fn(|i| victory_vk::list::twin_copy::D2D_COUNTS[i].swap(0, Relaxed));
    let blas = victory_vk::rt::STATIC_TRACE_BUILDS.swap(0, Relaxed);
    tracing::info!(
        fast_clear_color = f[0],
        fast_clear_depth = f[1],
        clear_flushed = f[2],
        r1z2_direct = r[0],
        r1z2_mb = %format_args!("{:.0}", r[1] as f64 / (1024.0 * 1024.0)),
        r1z2_refused = d[2],
        static_blas_fast_trace = blas,
        clears_deferred = f[3],
        bits = crate::vkrt::w19a_bits(),
        "vk w19a (10 s)"
    );
}

pub(crate) struct Twin {
    /// R8 (typeless) twin of the stencil plane, for a format with one.
    stencil: Option<Arc<TexImage>>,
    /// Twin of the depth plane.
    plane: Option<Arc<TexImage>>,
    /// How the depth plane and its twin are copied.
    plane_kind: PlaneKind,
    /// The subresources ([`sub_mask`]) of the depth texture drawn into or
    /// cleared since the twins last took them. Starts all set. (Before Wave
    /// 17A one flag for the whole texture: with the switch off every mark
    /// sets all and every take clears all, which is that flag.)
    stale: AtomicU64,
    /// W40-4: every subresource of the depth texture ([`sub_mask`] of all
    /// its mips and layers; [`ALL_SUBS`] past 64): what "all" is for
    /// `stale`, so no bit of a subresource it lacks stays set.
    all: u64,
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
        self.mark_stale_mask(self.all);
    }

    /// Wave 17A: subresources `mask` ([`sub_mask`]) were drawn into or
    /// cleared.
    pub(crate) fn mark_stale_mask(&self, mask: u64) {
        if self.stale.load(Relaxed) & mask != mask {
            self.stale.fetch_or(mask, Relaxed);
        }
    }

    /// Takes the stale flag: true if the twins must be copied from the depth
    /// texture before a write.
    pub(crate) fn take_stale(&self) -> bool {
        self.stale.load(Relaxed) != 0 && self.stale.swap(0, Relaxed) != 0
    }

    /// Wave 17A: whether any subresource is stale (what [`Self::take_stale`]
    /// would answer), without taking anything.
    pub(crate) fn any_stale(&self) -> bool {
        self.stale.load(Relaxed) != 0
    }

    /// Wave 17A: takes the stale subresources of `mask`: those the twins
    /// must take from the depth texture before a write through a view of
    /// `mask`; the others stay stale.
    pub(crate) fn take_stale_mask(&self, mask: u64) -> u64 {
        if self.stale.load(Relaxed) & mask == 0 {
            return 0;
        }
        self.stale.fetch_and(!mask, Relaxed) & mask
    }

    /// Wave 17A: (mips, layers) of the twins' images (as the depth
    /// texture's), for [`sub_mask`].
    pub(crate) fn shape(&self) -> (u32, u32) {
        self.plane
            .iter()
            .chain(self.stencil.iter())
            .next()
            .map_or((1, 1), |t| (t.desc.mips.max(1), t.desc.layers.max(1)))
    }

    /// Wave 17A: whether this texture has a stencil twin (a discard of it is
    /// only taken as a whole-texture one without).
    pub(crate) fn has_stencil(&self) -> bool {
        self.stencil.is_some()
    }

    /// Wave 17A: [`Self::record_copy`] of the subresources in `mask` alone
    /// ([`sub_mask`]; [`ALL_SUBS`]: all of them, the same copies). Nothing
    /// is recorded for an empty mask.
    pub(crate) fn record_copy_scoped(
        &self,
        dev: &Arc<victory_vk::device::Device>,
        rec: &mut victory_vk::list::Recorder,
        depth: &TexImage,
        into_twin: bool,
        planes: Planes,
        mask: u64,
    ) {
        if mask == 0 {
            return;
        }
        self.record_copy_in(dev, rec, depth, into_twin, planes, mask, true);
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
        self.record_copy_in(dev, rec, depth, into_twin, planes, ALL_SUBS, false);
    }

    /// [`Self::record_copy`] of the subresources in `mask`; `w17` counts the
    /// bytes in [`TWIN17`] (off: exactly the copies before Wave 17A).
    #[allow(clippy::too_many_arguments)]
    fn record_copy_in(
        &self,
        dev: &Arc<victory_vk::device::Device>,
        rec: &mut victory_vk::list::Recorder,
        depth: &TexImage,
        into_twin: bool,
        planes: Planes,
        mask: u64,
        w17: bool,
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
        let (tm, tl) = (d.mips.max(1), d.layers.max(1));
        let texels =
            |e: &vk::Extent3D| u64::from(e.width) * u64::from(e.height) * u64::from(e.depth);
        let mut whole = 0u64;
        let subs: Vec<(u32, u32, vk::Extent3D)> = (0..tl)
            .flat_map(|layer| {
                (0..tm).map(move |mip| {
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
            .filter(|&(layer, mip, e)| {
                whole += texels(&e);
                mask == ALL_SUBS || sub_in(mask, tm, tl, layer, mip)
            })
            .collect();
        if subs.is_empty() {
            return;
        }
        let all: u64 = subs.iter().map(|s| texels(&s.2)).sum();
        if w17 {
            // Bytes a texel through the buffer, summed over the planes.
            let per: u64 = sides.iter().map(|s| u64::from(s.2)).sum();
            TWIN17[if into_twin {
                T_INTO_BYTES
            } else {
                T_BACK_BYTES
            }]
            .fetch_add(all * per, Relaxed);
            TWIN17[T_SCOPED_SAVED].fetch_add((whole - all) * per, Relaxed);
        }
        // Wave 18A: the planes that need no buffer first; the rest (if any)
        // through the buffer below, as before.
        let sides = if maint8_twin_on() {
            let left = self.record_direct(dev, rec, depth, into_twin, &sides, &subs);
            if left.is_empty() {
                return;
            }
            left
        } else {
            sides
        };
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
            COPY10[if into_twin { C_TWIN_INTO } else { C_TWIN_BACK }].fetch_add(1, Relaxed);
            return;
        }
        rec.full_barrier();
        // AMD blocker 2: a D24 plane made as D32S8 has float depths in the
        // buffer (`programs::DEPTH24F`: D24's steps, float storage).
        let full_f32 = victory_vk::fmt::emulated_d24(depth.desc.dxgi, depth.format);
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
                        if !rec.depth24_as(address, address + full, pairs, false, full_f32) {
                            return;
                        }
                        compute_to_copy(rec);
                        rec.copy_buffer_to_image(twin.image, buffer, &half_r);
                    } else {
                        rec.copy_image_to_buffer(buffer, twin.image, &half_r);
                        copy_to_compute(rec);
                        if !rec.depth24_as(address, address + full, pairs, true, full_f32) {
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
        COPY10[if into_twin { C_TWIN_INTO } else { C_TWIN_BACK }].fetch_add(1, Relaxed);
    }

    /// Wave 18A: records the copies of `sides` (as [`Self::record_copy_in`]
    /// builds them) that need no buffer, for subresources `subs`: a plane of
    /// its twin's size with one `vkCmdCopyImage` (maintenance8), a D24 plane
    /// by our programs, a subresource at a time. A full barrier before and
    /// after (and between the copies and the programs: they may write two
    /// aspects of one image). Returns the sides left for the buffer.
    #[allow(clippy::type_complexity)]
    fn record_direct<'a>(
        &self,
        dev: &Arc<victory_vk::device::Device>,
        rec: &mut victory_vk::list::Recorder,
        depth: &TexImage,
        into_twin: bool,
        sides: &[(&'a TexImage, vk::ImageAspectFlags, u32, u32)],
        subs: &[(u32, u32, vk::Extent3D)],
    ) -> Vec<(&'a TexImage, vk::ImageAspectFlags, u32, u32)> {
        let maint8 = dev.has_maintenance8();
        // Sampled into the twin; a depth attachment back.
        let usage = depth.desc.usage.contains(if into_twin {
            vk::ImageUsageFlags::SAMPLED
        } else {
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
        });
        let programs = rec.twin_programs_ok(!into_twin);
        let mut left = Vec::new();
        let mut copies = Vec::new();
        let mut progs = Vec::new();
        for &s in sides {
            let usage_ok = usage && s.0.format == vk::Format::R16_UNORM;
            match route(s.2 == s.3, true, maint8, programs, usage_ok) {
                Route::Copy => copies.push(s),
                Route::Program => progs.push(s),
                Route::Buffer => {
                    TWIN18[S_FALLBACK].fetch_add(1, Relaxed);
                    left.push(s);
                }
            }
        }
        if copies.is_empty() && progs.is_empty() {
            return left;
        }
        let texels =
            |e: &vk::Extent3D| u64::from(e.width) * u64::from(e.height) * u64::from(e.depth);
        let all: u64 = subs.iter().map(|s| texels(&s.2)).sum();
        twin_entry_barrier(rec);
        for &(twin, aspect, bytes, _) in &copies {
            let regions: Vec<vk::ImageCopy2<'_>> = subs
                .iter()
                .map(|&(layer, mip, e)| {
                    let at = |a: vk::ImageAspectFlags| {
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(a)
                            .mip_level(mip)
                            .base_array_layer(layer)
                            .layer_count(1)
                    };
                    let (src, dst) = if into_twin {
                        (at(aspect), at(vk::ImageAspectFlags::COLOR))
                    } else {
                        (at(vk::ImageAspectFlags::COLOR), at(aspect))
                    };
                    vk::ImageCopy2::default()
                        .src_subresource(src)
                        .dst_subresource(dst)
                        .extent(e)
                })
                .collect();
            if into_twin {
                rec.copy_image(twin.image, depth.image, &regions);
            } else {
                rec.copy_image(depth.image, twin.image, &regions);
            }
            TWIN18[if into_twin { M_INTO } else { M_BACK }].fetch_add(1, Relaxed);
            TWIN18[M_BYTES].fetch_add(all * u64::from(bytes), Relaxed);
        }
        if !copies.is_empty() && !progs.is_empty() {
            twin_mid_barrier(rec);
        }
        // Native D24 planes quantize incoming depths to 24-bit unorm steps, so
        // `TWIN_BACK_FS` writes `to24(c) / 16777215`. An emulated D24 plane on
        // `D32_SFLOAT_S8_UINT` (AMD blocker 2) stores raw `f32` without 24-bit
        // unorm quantization: writing `to24(c) / 16777215` differs from
        // `c / 65535.0` by up to 252 ULPs and breaks `EQUAL` depth tests on
        // the `dxgi=45` (`console=118`) tiled-lighting target, so write
        // `c / 65535.0` (`bits24 = false`) instead.
        let bits24 = matches!(
            depth.format,
            vk::Format::D24_UNORM_S8_UINT | vk::Format::X8_D24_UNORM_PACK32
        );
        for s in progs {
            let twin = s.0;
            let mut done = true;
            for &(layer, mip, e) in subs {
                let extent = vk::Extent2D {
                    width: e.width,
                    height: e.height,
                };
                let ok = if into_twin {
                    rec.depth_into_twin(
                        depth.image,
                        depth.format,
                        twin.image,
                        twin.format,
                        mip,
                        layer,
                        extent,
                    )
                } else {
                    rec.twin_into_depth(
                        depth.image,
                        depth.format,
                        twin.image,
                        twin.format,
                        mip,
                        layer,
                        extent,
                        bits24,
                    )
                };
                if !ok {
                    done = false;
                    break;
                }
            }
            if done {
                TWIN18[if into_twin { S_INTO } else { S_BACK }].fetch_add(1, Relaxed);
                TWIN18[S_BYTES].fetch_add(all * u64::from(s.2), Relaxed);
            } else {
                // The buffer copies all of it again (the same bytes).
                TWIN18[S_FALLBACK].fetch_add(1, Relaxed);
                left.push(s);
            }
        }
        twin_exit_barrier(rec);
        left
    }
}

/// GPU Wave 9B (`VICTORY_VK_TWIN_NARROW_BARRIER`, on unless `=0` / `off`):
/// replace the 3 `full_barrier()` (`ALL_COMMANDS`) drains in
/// [`Twin::record_direct`] with narrow barriers covering depth/stencil, color
/// attachment (for R16_UNORM twin targets), transfer, compute, and shader
/// stages.
pub(crate) fn twin_narrow_barrier_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_env_on(
            std::env::var("VICTORY_VK_TWIN_NARROW_BARRIER")
                .ok()
                .as_deref(),
        );
        if !cfg!(test) {
            tracing::info!(
                on,
                "vk VICTORY_VK_TWIN_NARROW_BARRIER (narrow Twin::record_direct barriers)"
            );
        }
        on
    })
}

fn parse_env_on(val: Option<&str>) -> bool {
    !matches!(val, Some("0" | "off"))
}

fn twin_entry_barrier(rec: &mut victory_vk::list::Recorder) {
    if !twin_narrow_barrier_on() {
        rec.full_barrier();
        return;
    }
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    rec.own_barrier(
        S::EARLY_FRAGMENT_TESTS
            | S::LATE_FRAGMENT_TESTS
            | S::COLOR_ATTACHMENT_OUTPUT
            | S::ALL_TRANSFER
            | S::COMPUTE_SHADER,
        A::DEPTH_STENCIL_ATTACHMENT_WRITE
            | A::COLOR_ATTACHMENT_WRITE
            | A::TRANSFER_WRITE
            | A::SHADER_WRITE,
        S::ALL_TRANSFER
            | S::COMPUTE_SHADER
            | S::FRAGMENT_SHADER
            | S::EARLY_FRAGMENT_TESTS
            | S::LATE_FRAGMENT_TESTS,
        A::TRANSFER_READ
            | A::TRANSFER_WRITE
            | A::SHADER_READ
            | A::SHADER_WRITE
            | A::DEPTH_STENCIL_ATTACHMENT_READ
            | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
    );
}

fn twin_mid_barrier(rec: &mut victory_vk::list::Recorder) {
    if !twin_narrow_barrier_on() {
        rec.full_barrier();
        return;
    }
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    rec.own_barrier(
        S::ALL_TRANSFER,
        A::TRANSFER_WRITE,
        S::COMPUTE_SHADER | S::FRAGMENT_SHADER | S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
        A::SHADER_READ
            | A::SHADER_WRITE
            | A::DEPTH_STENCIL_ATTACHMENT_READ
            | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
    );
}

fn twin_exit_barrier(rec: &mut victory_vk::list::Recorder) {
    if !twin_narrow_barrier_on() {
        rec.full_barrier();
        return;
    }
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    rec.own_barrier(
        S::ALL_TRANSFER | S::COMPUTE_SHADER | S::LATE_FRAGMENT_TESTS,
        A::TRANSFER_WRITE | A::SHADER_WRITE | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
        S::PRE_RASTERIZATION_SHADERS
            | S::FRAGMENT_SHADER
            | S::COMPUTE_SHADER
            | S::EARLY_FRAGMENT_TESTS
            | S::LATE_FRAGMENT_TESTS
            | S::COLOR_ATTACHMENT_OUTPUT
            | S::ALL_TRANSFER,
        A::SHADER_READ
            | A::SHADER_WRITE
            | A::DEPTH_STENCIL_ATTACHMENT_READ
            | A::DEPTH_STENCIL_ATTACHMENT_WRITE
            | A::COLOR_ATTACHMENT_READ
            | A::COLOR_ATTACHMENT_WRITE
            | A::TRANSFER_READ
            | A::TRANSFER_WRITE,
    );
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
    // W40-4: the texture's own subresources (was ALL_SUBS, so `stale=true`
    // stayed set by bits of subresources it lacks).
    let all = sub_mask(td.mips, td.layers, 0, u32::MAX, 0, u32::MAX);
    let twin = Twin {
        stencil: if stencil { one(60) } else { None },
        plane: one(plane_dxgi),
        plane_kind,
        stale: AtomicU64::new(all),
        all,
        through: Mutex::new(None),
    };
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

#[cfg(test)]
mod tests {
    use super::*;

    fn bare() -> Twin {
        Twin {
            stencil: None,
            plane: None,
            plane_kind: PlaneKind::Exact(2),
            stale: AtomicU64::new(ALL_SUBS),
            all: ALL_SUBS,
            through: Mutex::new(None),
        }
    }

    #[test]
    fn twin_narrow_barrier_defaults_on_and_respects_off() {
        assert!(parse_env_on(None));
        assert!(parse_env_on(Some("")));
        assert!(parse_env_on(Some("1")));
        assert!(parse_env_on(Some("on")));
        assert!(!parse_env_on(Some("0")));
        assert!(!parse_env_on(Some("off")));
    }

    #[test]
    fn w17a_sub_mask_scopes_layers_and_mips() {
        // A cube shadow map: 1 mip, 6 layers; face 2 alone.
        assert_eq!(sub_mask(1, 6, 0, 1, 2, 1), 0b000100);
        // All six faces.
        assert_eq!(sub_mask(1, 6, 0, 1, 0, 6), 0b111111);
        // Counts past the texture are cut (a view of "all the rest").
        assert_eq!(sub_mask(1, 3, 0, 1, 1, u32::MAX), 0b110);
        // 3 mips x 2 layers: mip 1 of layer 1 is bit 1 * 3 + 1.
        assert_eq!(sub_mask(3, 2, 1, 1, 1, 1), 1 << 4);
        assert!(sub_in(1 << 4, 3, 2, 1, 1));
        assert!(!sub_in(1 << 4, 3, 2, 0, 1));
        // Past 64 subresources: one bit for all.
        assert_eq!(sub_mask(13, 8, 0, 1, 0, 1), ALL_SUBS);
        assert!(sub_in(1, 13, 8, 7, 12));
        // A view of nothing the texture has.
        assert_eq!(sub_mask(1, 6, 0, 1, 6, 1), 0);
    }

    #[test]
    fn w18a_route_picks_copy_program_or_buffer() {
        // Off: always the buffer (f09d38d7d exactly).
        assert_eq!(route(true, false, true, true, true), Route::Buffer);
        assert_eq!(route(false, false, true, true, true), Route::Buffer);
        // Same-size planes (D16/R16, D32/R32, S8/R8): maintenance8 or the
        // buffer, whatever the programs.
        assert_eq!(route(true, true, true, false, false), Route::Copy);
        assert_eq!(route(true, true, false, true, true), Route::Buffer);
        // A D24 plane and its R16 twin: the programs when they can run and
        // the depth texture has the usage, else the buffer (maintenance8
        // has no D24 <-> R16 copy).
        assert_eq!(route(false, true, true, true, true), Route::Program);
        assert_eq!(route(false, true, false, true, true), Route::Program);
        assert_eq!(route(false, true, true, false, true), Route::Buffer);
        assert_eq!(route(false, true, true, true, false), Route::Buffer);
    }

    /// W40-4: a twin's stale mask starts as the texture's own
    /// subresources, so taking them all leaves nothing stale, and a whole
    /// mark sets only those; past 64 subresources it is all bits, as before.
    #[test]
    fn w40_stale_starts_as_the_textures_subresources() {
        let all = sub_mask(1, 6, 0, u32::MAX, 0, u32::MAX);
        assert_eq!(all, 0b11_1111);
        assert_eq!(sub_mask(3, 2, 0, u32::MAX, 0, u32::MAX), 0b11_1111);
        assert_eq!(sub_mask(13, 8, 0, u32::MAX, 0, u32::MAX), ALL_SUBS);
        let t = Twin {
            stencil: None,
            plane: None,
            plane_kind: PlaneKind::Exact(2),
            stale: AtomicU64::new(all),
            all,
            through: Mutex::new(None),
        };
        assert_eq!(t.take_stale_mask(0b00_0011), 0b00_0011);
        assert_eq!(t.take_stale_mask(ALL_SUBS), 0b11_1100, "a view of all");
        assert!(!t.any_stale(), "no bit of a missing subresource stays");
        t.mark_stale();
        assert_eq!(t.stale.load(Relaxed), all);
        assert!(t.take_stale());
        assert!(!t.any_stale());
    }

    #[test]
    fn w17a_stale_mask_state_machine() {
        let t = bare();
        // Starts all stale: the first write through layer 1 takes layer 1
        // alone; the rest stay stale.
        assert_eq!(t.take_stale_mask(0b010), 0b010);
        assert_eq!(t.take_stale_mask(0b010), 0);
        assert!(t.any_stale());
        assert_eq!(t.take_stale_mask(0b101), 0b101);
        assert_eq!(t.take_stale_mask(0b111), 0);
        // A depth target over layer 0 marks layer 0 alone.
        t.mark_stale_mask(0b001);
        assert_eq!(t.take_stale_mask(0b110), 0);
        assert_eq!(t.take_stale_mask(0b111), 0b001);
        // The switch off: a mark sets all, a take clears all (the one flag).
        t.mark_stale();
        assert!(t.take_stale());
        assert!(!t.take_stale());
        assert!(!t.any_stale());
    }
}
