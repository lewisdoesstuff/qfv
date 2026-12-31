//! vk_tex: textures and targets. Package: WP-11 (Haiku; needs WP-01, WP-06,
//! WP-09, WP-14, WP-19). Residency (levels on demand, eviction): WP-20b.
//!
//! - **Creation**: `VK_KHR_image_format_list` + `MUTABLE_FORMAT` +
//!   `EXTENDED_USAGE` with the cast family from [`crate::fmt::view_family`]
//!   (e.g. `R32_UINT` ↔ `RGB9E5`, run 1019), memory from the image arena,
//!   then the one `UNDEFINED → GENERAL` transition and zero fill in the
//!   submission prelude (`sync::Prelude`).
//! - **Uploads** of title texture memory: **detiled on the CPU**
//!   (`victory-formats`, 19–27 GB/s; 4–7 thread-ms in the worst bursts:
//!   `gpu/gpu-detile-2026-12-01.md` §0a) straight into the staging ring,
//!   then one copy. Only subresources a producer wrote (`Drained::dirty_textures`),
//!   never "the whole texture just in case".
//!   The BC7/BCPack decode stays our `bcpack.rs` (L30).
//! - **Readback** of shader-written textures the title's CPU reads
//!   (`texback`): bounded, named subresources only, into the down ring.
//! - Destruction: views nulled in the heap first (`ViewCache::forget_image`),
//!   then retired.
//! - **Invalidation (S7):** `create` registers the texture's title range
//!   with the engine (`engine.textures.watch(id, extent)`) and its levels
//!   with the residency policy; `retire` forgets both. A submission's
//!   `SubmissionPlan::dirty_textures` gives `(TextureId, title Range)`;
//!   [`dirty_subresources`] maps the bytes to the subresources to re-upload.
//! - **Staging epochs:** uploads take ring space with tickets pushed onto
//!   the caller's list (the glue's `ReleaseHook` puts them in
//!   `Prepared::uploads`; `MemRelease::after` commits them at the release
//!   epoch). A readback's down ticket is *not* given to the recorder: the
//!   recorder's tickets are committed at the list's epoch, and the watcher
//!   would then recycle the piece before the CPU has read it. The ticket
//!   stays in the [`Readback`]; [`finish_readback`] copies the bytes out and
//!   only then commits it at the epoch the submission passed (the next
//!   `recycle` frees it), and [`cancel_readback`] (never submitted) or
//!   [`abandon_readback`] (submitted, bytes not wanted) end a readback that
//!   is never finished. A `Readback` dropped unended is counted
//!   ([`leaked_readbacks`]) and panics in a debug build (see `mem::staging`).

mod commit;
pub mod gpu_detile;
pub mod partial;
pub mod pool;
pub mod stripe_hash;

/// A fork-join of this module's (a big subresource's stripe hash, an
/// uncached read) on `vk-par`, or inline, in turn on this thread, when this
/// thread already runs a share of a pool ([`pool::in_pool`], or `vk-par`'s
/// own: `run_parallel` runs nested calls inline itself). `f(tid, nt)` as
/// [`crate::mem::release::run_parallel`] cuts it.
fn par_or_inline<F: Fn(usize, usize) + Sync>(threads: usize, f: F) {
    if pool::in_pool() {
        let nt = threads.max(1);
        for tid in 0..nt {
            f(tid, nt);
        }
        return;
    }
    crate::mem::release::run_parallel(threads, f);
}

use std::cell::RefCell;
use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};

use ash::vk;
use victory_formats::texture as formats;
use victory_mem::log::Producer;
use victory_mem::{Owner, PAGE, PhysPage, PhysRange, Range, TextureId};

use crate::device::Device;
use crate::error::{Error, Result};
use crate::mem::image_arena::{ImageArena, ImagePlace};
use crate::mem::staging::{Direction, Staged, Ticket};

/// Where in a staging slab a subresource starts. 256 is the usual optimal
/// buffer-copy offset alignment and a multiple of every element size here.
const STAGE_ALIGN: u64 = 256;

/// The thread's scratch for class B bytes is dropped after a use above this
/// size (a huge texture must not pin its memory for the life of the thread).
const SCRATCH_KEEP: usize = 128 << 20;

/// Subresources `record_upload` returned as not done because a page they
/// touch is owned by the card (WP-11b: the card-side copy), and because a page
/// they touch has nothing mapped.
static NOT_DONE_CARD_OWNED: AtomicU64 = AtomicU64::new(0);
static NOT_DONE_UNMAPPED: AtomicU64 = AtomicU64::new(0);

/// Wave 17B: depth and stencil subresources left for a graphics-family
/// prelude (`async_compute`, [`set_compute_prelude`]).
pub static NOT_DONE_COMPUTE_DEPTH: AtomicU64 = AtomicU64::new(0);

/// Wave 17B: the release hook now runs for a prelude of the compute-only
/// family (set by the submitter around the hook, under its lock).
static COMPUTE_PRELUDE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn set_compute_prelude(on: bool) {
    COMPUTE_PRELUDE.store(on, Ordering::Release);
}

/// Whether uploads prepared now go into a compute-only family's prelude.
pub fn compute_prelude() -> bool {
    COMPUTE_PRELUDE.load(Ordering::Acquire)
}

/// `(card-owned, unmapped)`: how many subresources `record_upload` has
/// returned as not done for each reason, since the process began.
pub fn not_done_counts() -> (u64, u64) {
    (
        NOT_DONE_CARD_OWNED.load(Ordering::Relaxed),
        NOT_DONE_UNMAPPED.load(Ordering::Relaxed),
    )
}

/// `VICTORY_VK_CLASS_B_GPU_DETILE` (on; `=0` off): class B subresources
/// (section pages through the engine) are detiled on the card
/// ([`gpu_detile`]) instead of on the CPU. The CPU copies the title's tiled
/// bytes out of the section pages into an up piece in order (one pass, the
/// fused stripe hash riding along), and a compute dispatch in the release's
/// prelude writes the linear rows into a card piece
/// ([`Direction::Card`], `staging::detile_vram`) that the image copy reads.
///
/// Seg1 (dock-walk, 12-17, `c2b80a837`): eight R8 video planes
/// (1920x1088 and 960x544, `SW_64KB_*`) were re-uploaded every frame, ~80%
/// of the upload bytes; their CPU detile into the write-combined ring ran at
/// 0.2-2 GB/s and took 5-10 ms of `vk-par` a frame, on the submitter's
/// chain. On the card it is a few microseconds a plane.
///
/// Class A keeps the CPU detile (it reads the title in place); class C has
/// its own switch ([`class_c_gpu_detile_on`]). The old
/// `VICTORY_VK_GPU_DETILE` (all classes, default off) was deleted in
/// 5568bde78 for never being in the profile; this is its class B half,
/// default on.
pub fn class_b_gpu_detile_on() -> bool {
    CLASS_B_GPU_DETILE.load(Ordering::Relaxed)
}

/// [`class_b_gpu_detile_on`]'s state: the environment's at start, then as
/// victory-gpu sets it from its in-run A/B switch at each release
/// ([`set_class_b_gpu_detile`]; a plain run keeps the environment's).
static CLASS_B_GPU_DETILE: std::sync::LazyLock<std::sync::atomic::AtomicBool> =
    std::sync::LazyLock::new(|| {
        std::sync::atomic::AtomicBool::new(
            std::env::var("VICTORY_VK_CLASS_B_GPU_DETILE").map_or(true, |v| v.trim() != "0"),
        )
    });

/// Sets [`class_b_gpu_detile_on`] (uploads prepared from now on).
pub fn set_class_b_gpu_detile(on: bool) {
    CLASS_B_GPU_DETILE.store(on, Ordering::Relaxed);
}

/// `VICTORY_VK_CLASS_C_GPU_DETILE` (on; `=0` off): a tiled class C
/// subresource (card memory in a placed BAR arena) is detiled by the same
/// compute shader as class B, which reads the arena where it is, by device
/// address (`vram::bar_home_address`): no raw piece, and no CPU read across
/// the bus. LINEAR ones keep their copy on the card ([`BarCopy`]). Also off
/// with `VICTORY_VK_CLASS_C_CARD_READ=0` (`vram::class_c_card_read`: no
/// class C upload reads its source on the card then).
///
/// The CPU read ran at 30-100 MB/s on an RTX 5070 Ti laptop: on
/// `vk-pipe-submit` it took up to 29 s in one texture walk, no frame came,
/// and the title's heartbeat stopped the process (GitHub issues #6 and #7).
/// Found and fixed by @Magn-coder (issue #7).
pub fn class_c_gpu_detile_on() -> bool {
    CLASS_C_GPU_DETILE.load(Ordering::Relaxed)
}

/// [`class_c_gpu_detile_on`]'s state, as [`CLASS_B_GPU_DETILE`].
static CLASS_C_GPU_DETILE: std::sync::LazyLock<std::sync::atomic::AtomicBool> =
    std::sync::LazyLock::new(|| {
        std::sync::atomic::AtomicBool::new(
            std::env::var("VICTORY_VK_CLASS_C_GPU_DETILE").map_or(true, |v| v.trim() != "0"),
        )
    });

/// Sets [`class_c_gpu_detile_on`] (uploads prepared from now on).
pub fn set_class_c_gpu_detile(on: bool) {
    CLASS_C_GPU_DETILE.store(on, Ordering::Relaxed);
}

/// `VICTORY_VK_MIPS_GPU_DETILE` (on by default; `=0` / `off` / `false` off):
/// `mips::worker` read regions are sub-allocated out of host-visible,
/// BDA-enabled Vulkan slabs ([`crate::mem::mips_slab::MipsSlabPool`]) and
/// detiled directly on the GPU (`Tiled::Arena(source_bda)`) into
/// `Direction::Card` VRAM scratch — zero CPU detile and zero
/// `StagingRing::Up` raw staging copy.
pub fn mips_gpu_detile_on() -> bool {
    MIPS_GPU_DETILE.load(Ordering::Relaxed)
}

static MIPS_GPU_DETILE: std::sync::LazyLock<std::sync::atomic::AtomicBool> =
    std::sync::LazyLock::new(|| {
        let on = !matches!(
            std::env::var("VICTORY_VK_MIPS_GPU_DETILE")
                .as_deref()
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Ok("0") | Ok("off") | Ok("false")
        );
        std::sync::atomic::AtomicBool::new(on)
    });

/// Sets [`mips_gpu_detile_on`] (used by tests).
pub fn set_mips_gpu_detile(on: bool) {
    MIPS_GPU_DETILE.store(on, Ordering::Relaxed);
}

/// Smaller class B subresources stay on the CPU: a dispatch and a second ring
/// piece cost more than detiling a few KiB. Not class C: the CPU would read
/// the subresource's whole range across the bus first (for a mip in the
/// tail, the 64 KiB tail block, again for each of them).
const GPU_DETILE_MIN_BYTES: u64 = 16 * 1024;

/// Class B subresources (or rectangles) and linear bytes detiled on the card
/// since the last [`take_gpu_detile_counts`].
static GPU_DETILE_SUBS: AtomicU64 = AtomicU64::new(0);
static GPU_DETILE_BYTES: AtomicU64 = AtomicU64::new(0);
/// Class B and C ones since the process began (tests compare these; class C
/// alone: [`class_c_totals`]).
static GPU_DETILE_SUBS_ALL: AtomicU64 = AtomicU64::new(0);
static GPU_DETILE_BYTES_ALL: AtomicU64 = AtomicU64::new(0);

/// Class B `(subresources, bytes)` detiled on the card since the last call
/// (the release hook's 10 s line).
pub fn take_gpu_detile_counts() -> (u64, u64) {
    (
        GPU_DETILE_SUBS.swap(0, Ordering::Relaxed),
        GPU_DETILE_BYTES.swap(0, Ordering::Relaxed),
    )
}

/// `(subresources, bytes)` detiled on the card since the process began.
pub fn gpu_detile_counts() -> (u64, u64) {
    (
        GPU_DETILE_SUBS_ALL.load(Ordering::Relaxed),
        GPU_DETILE_BYTES_ALL.load(Ordering::Relaxed),
    )
}

/// Linear bytes of the class C subresources the card detiled
/// (`vram::CLASS_C_CARD_SUBS` counts them), and the subresources the CPU read
/// across the bus instead (`vram::CLASS_C_CPU_BYTES`), since the process
/// began.
static CLASS_C_CARD_BYTES: AtomicU64 = AtomicU64::new(0);
static CLASS_C_CPU_SUBS: AtomicU64 = AtomicU64::new(0);

/// `mips` zero-copy `source_bda` GPU detile counters: windowed (swapped by
/// [`take_mips_gpu_detile_counts`]) and cumulative ([`mips_gpu_detile_counts`]).
static MIPS_GPU_DETILE_SUBS: AtomicU64 = AtomicU64::new(0);
static MIPS_GPU_DETILE_BYTES: AtomicU64 = AtomicU64::new(0);
static MIPS_CPU_FALLBACK_SUBS: AtomicU64 = AtomicU64::new(0);
static MIPS_GPU_DETILE_SUBS_ALL: AtomicU64 = AtomicU64::new(0);
static MIPS_GPU_DETILE_BYTES_ALL: AtomicU64 = AtomicU64::new(0);
static MIPS_CPU_FALLBACK_SUBS_ALL: AtomicU64 = AtomicU64::new(0);

/// `(subs, linear_bytes, cpu_fallback_subs)` for `source_bda` mips uploads
/// since the last call (zeroed).
pub fn take_mips_gpu_detile_counts() -> (u64, u64, u64) {
    (
        MIPS_GPU_DETILE_SUBS.swap(0, Ordering::Relaxed),
        MIPS_GPU_DETILE_BYTES.swap(0, Ordering::Relaxed),
        MIPS_CPU_FALLBACK_SUBS.swap(0, Ordering::Relaxed),
    )
}

/// Cumulative `(subs, linear_bytes, cpu_fallback_subs)` for `source_bda` mips
/// uploads since process start.
pub fn mips_gpu_detile_counts() -> (u64, u64, u64) {
    (
        MIPS_GPU_DETILE_SUBS_ALL.load(Ordering::Relaxed),
        MIPS_GPU_DETILE_BYTES_ALL.load(Ordering::Relaxed),
        MIPS_CPU_FALLBACK_SUBS_ALL.load(Ordering::Relaxed),
    )
}

/// How class C subresources were uploaded since the process began:
/// `[detiled on the card, their linear bytes, LINEAR ones copied on the card,
/// their bytes, read by the CPU across the bus, the bytes read]`.
pub fn class_c_totals() -> [u64; 6] {
    [
        &crate::vram::CLASS_C_CARD_SUBS,
        &CLASS_C_CARD_BYTES,
        &BAR_COPY_SUBS,
        &BAR_COPY_BYTES,
        &CLASS_C_CPU_SUBS,
        &crate::vram::CLASS_C_CPU_BYTES,
    ]
    .map(|c| c.load(Ordering::Relaxed))
}

/// The detile pipeline per device (by handle), made on first use.
/// `None`: its creation failed (said once; uploads then stay on the CPU).
/// The staging slabs have device addresses, so this is the device-address
/// program ([`gpu_detile::GpuDetiler::new_bda`]): no descriptor sets.
static DETILERS: Mutex<Vec<(u64, Option<&'static gpu_detile::GpuDetiler>)>> =
    Mutex::new(Vec::new());

fn detiler_for(d: &ash::Device) -> Option<&'static gpu_detile::GpuDetiler> {
    let key = vk::Handle::as_raw(d.handle());
    let mut all = DETILERS.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((_, made)) = all.iter().find(|(k, _)| *k == key) {
        return *made;
    }
    let made = match gpu_detile::GpuDetiler::new_bda(d) {
        Ok(g) => Some(&*Box::leak(Box::new(g))),
        Err(e) => {
            tracing::warn!(error = %e, "vk: GPU detile pipeline failed; class B and C uploads detile on the CPU");
            None
        }
    };
    all.push((key, made));
    made
}

/// Destroys `d`'s detile pipeline, if one was made (`Device`'s drop, before
/// the device: a new device with a reused handle must not find it).
///
/// # Safety
/// No pending work uses the pipeline.
pub(crate) unsafe fn destroy_gpu_detiler(d: &ash::Device) {
    let key = vk::Handle::as_raw(d.handle());
    let mut all = DETILERS.lock().unwrap_or_else(PoisonError::into_inner);
    let Some(at) = all.iter().position(|(k, _)| *k == key) else {
        return;
    };
    if let (_, Some(g)) = all.swap_remove(at) {
        // SAFETY: made by `Box::leak` in `detiler_for` and unreachable now
        // (removed above); no pending work, per the contract.
        unsafe {
            g.destroy(d);
            drop(Box::from_raw(std::ptr::from_ref(g).cast_mut()));
        }
    }
}

/// Whether uploads prepared for `d` can detile on the card: a switch is on
/// ([`class_b_gpu_detile_on`], [`class_c_gpu_detile_on`],
/// [`mips_gpu_detile_on`]: each upload looks at its own class's) and the
/// pipeline is made (on the first call).
pub fn gpu_detile_ready(d: &ash::Device) -> bool {
    // The pipeline first, so an in-run A/B's first "on" lap does not make it.
    detiler_for(d).is_some()
        && (class_b_gpu_detile_on() || class_c_gpu_detile_on() || mips_gpu_detile_on())
}

/// A texture source inside the page table's window with no home (a released
/// placeholder, freed memory): `record_upload` returns its subresources not
/// done and `finish_readback` drops the bytes, never touching the address.
static NOT_DONE_HOMELESS: AtomicU64 = AtomicU64::new(0);
static READBACK_HOMELESS: AtomicU64 = AtomicU64::new(0);

/// `(uploads, readbacks)`: subresources `record_upload` returned not done,
/// and readbacks dropped, because the source has no home (since the process
/// began).
pub fn homeless_counts() -> (u64, u64) {
    (
        NOT_DONE_HOMELESS.load(Ordering::Relaxed),
        READBACK_HOMELESS.load(Ordering::Relaxed),
    )
}

/// Where a texture source's bytes are read and written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SourceAt {
    /// Class B: through the page table and `PageBytes`.
    Pages,
    /// Class A or C (or, outside the page table's window, memory the glue
    /// never homed, as before WP-M15): at its own address.
    InPlace,
    /// No home inside the window: not touched.
    Homeless,
}

/// By the address's home, not the page table's window: the window covers
/// class A and C too since WP-M15 (run 1123: class A textures at ~7 GB were
/// read as unmapped class B pages and never uploaded). No home inside the
/// window is a released placeholder or freed memory (vk-lead's review).
fn source_at(engine: &victory_mem::Engine, at: u64) -> SourceAt {
    match engine.home_class(at) {
        Some(victory_mem::Class::Section) => SourceAt::Pages,
        Some(_) => SourceAt::InPlace,
        None if engine.pages.window().contains(at) => SourceAt::Homeless,
        None => SourceAt::InPlace,
    }
}

/// What the frontend asks for (decoded from the title's resource desc).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextureDesc {
    pub dxgi: u32,
    pub image_type: vk::ImageType,
    pub extent: vk::Extent3D,
    pub mips: u32,
    pub layers: u32,
    pub samples: vk::SampleCountFlags,
    pub usage: vk::ImageUsageFlags,
    /// The title memory the texture's bytes live in, if the title writes it.
    pub source: Option<Source>,
}

/// Where a texture's bytes are in title memory and how they are laid out
/// (victory-gpu's decode of the console's tiling; the detile entry point is
/// `victory-formats`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Source {
    pub address: u64,
    pub tiling: u32,
    /// Byte offset and size of each subresource in title memory. The offset
    /// is relative to [`Source::address`]. Subresource `i` is
    /// `layer * mips + mip`.
    pub subresources: Vec<(u64, u64)>,
    /// Optional GPU buffer device address (`VkDeviceAddress`) backing byte 0
    /// of [`Source::address`] directly (used by `mips::worker` blocks from
    /// [`crate::mem::mips_slab::MipsSlabPool`] for zero-copy GPU detile via
    /// `Tiled::Arena(bda)`). `None` for all other texture sources.
    pub source_bda: Option<u64>,
}

/// One image of a texture. Not `Clone`: a copied image handle invites a
/// double retire (it is retired once, by whoever owns it last).
pub struct Texture {
    pub id: TextureId,
    pub image: vk::Image,
    pub format: vk::Format,
    /// The title's description of the whole texture (full extent, all
    /// `mips`, `Source` of every subresource), whatever the image holds.
    pub desc: TextureDesc,
    pub place: ImagePlace,
    /// The finest title level the image holds (WP-20b): image mip `m` is
    /// title level `first_level + m`, its extent `desc.extent >> first_level`
    /// (min 1), its mip count `desc.mips - first_level`; layers as `desc`.
    /// 0 for a texture that holds every level (what [`create`] makes).
    /// `Source::subresources` keeps the title's numbering
    /// (`layer * desc.mips + level`): [`record_upload`] and the readbacks
    /// skip a subresource below `first_level` (not held: counted done, nothing
    /// recorded) and shift the rest by it.
    pub first_level: u32,
}

impl Texture {
    /// Whether the image holds subresource `index` (title numbering): its
    /// level is `first_level` or coarser.
    pub fn holds(&self, index: u32) -> bool {
        self.desc.mips != 0 && index % self.desc.mips >= self.first_level
    }
}

/// Whether residency (WP-20b's grow and shrink) may touch an image made with
/// `usage` (WP-M16): only a sampled-only texture. A render target's view is
/// not offset on a shrunk image by vkdesc, and an unordered view of a dropped
/// level is refused, so a texture with `COLOR_ATTACHMENT`,
/// `DEPTH_STENCIL_ATTACHMENT` or `STORAGE` in its usage is never tracked by
/// the policy, never grown and never shrunk. `TRANSFER_SRC`/`TRANSFER_DST` are
/// on every image (see `make_image`) and do not count.
pub fn residency_eligible(usage: vk::ImageUsageFlags) -> bool {
    !usage.intersects(
        vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
            | vk::ImageUsageFlags::STORAGE,
    )
}

/// Creates texture `id` (image + memory; prelude transition and zero fill
/// queued; its title range watched by the engine and its levels tracked by
/// the residency policy, if it has a [`Source`]). Every level of
/// `desc.mips` is made, and each is reported present to the policy
/// (`set_present`): levels on demand (making fewer, growing later) move to
/// WP-20b. A texture with a source and a [`residency_eligible`] usage is also
/// reported resident from level 0 (`set_resident`), so the policy's bytes and
/// `to_grow` agree with the card; one with a render, depth or storage usage is
/// watched and uploaded but not tracked.
pub fn create(
    dev: &Device,
    arena: &std::sync::Mutex<ImageArena>,
    prelude: &crate::sync::Prelude,
    engine: &victory_mem::Engine,
    policy: &victory_mem::resid::ResidencyPolicy,
    id: TextureId,
    desc: &TextureDesc,
) -> Result<Texture> {
    create_present(dev, arena, prelude, engine, policy, id, desc, None)
}

/// Which levels of `desc` the title has present now ([`create_present`]'s
/// `present`; WP-M17): `Engine::levels_present` over the source's
/// subresources. `None` for a texture that has no source or that residency
/// never touches ([`residency_eligible`]): it is made whole.
pub fn presence(engine: &victory_mem::Engine, desc: &TextureDesc) -> Option<Vec<bool>> {
    let src = desc.source.as_ref()?;
    residency_eligible(desc.usage)
        .then(|| engine.levels_present(src.address, &src.subresources, desc.mips))
}

/// The finest level a texture of `desc` is made at when the title has
/// `present` levels: the unbroken present run down to the mip tail
/// (`victory_mem::resid::wanted_first`), or the tail's first level when the
/// tail is not all there (the image holds at least the tail; a texture with
/// nothing mapped gets the tail only). 0 without a source or with `present`
/// of the wrong length.
pub fn first_level_for(desc: &TextureDesc, present: &[bool]) -> u32 {
    let Some(src) = &desc.source else { return 0 };
    if present.len() != desc.mips as usize || desc.mips == 0 {
        return 0;
    }
    let tail = tail_first(&src.subresources, desc.mips);
    victory_mem::resid::wanted_first(present, tail)
        .unwrap_or_else(|| victory_mem::resid::floor_level(desc.mips, tail))
}

/// [`create`], made at the levels the title has present (WP-M17): the image
/// holds [`first_level_for`]`(desc, present)..` only, `Texture::first_level`
/// says so, and the policy is told each level's presence and that it holds
/// from that level. `present: None` (or one of the wrong length, or a texture
/// residency never touches) is `create`: every level.
#[allow(clippy::too_many_arguments)]
pub fn create_present(
    dev: &Device,
    arena: &std::sync::Mutex<ImageArena>,
    prelude: &crate::sync::Prelude,
    engine: &victory_mem::Engine,
    policy: &victory_mem::resid::ResidencyPolicy,
    id: TextureId,
    desc: &TextureDesc,
    present: Option<&[bool]>,
) -> Result<Texture> {
    create_present_aliased(
        dev, arena, None, prelude, engine, policy, id, desc, present, None, false,
    )
}

/// Alias-pool images made without a creation transition (their first
/// claim's discard is it; [`create_present_aliased`]'s `claim_discards`),
/// and with an ordered one, since the last [`take_alias_creations`].
static ALIAS_CREATED: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// `(without a creation transition, with an ordered one)` since the last
/// call (alias fix, 12-08; for `victory-gpu`'s takeover line).
pub fn take_alias_creations() -> [u64; 2] {
    std::array::from_fn(|i| ALIAS_CREATED[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// Wave 10: [`create_present`] with optional physical-page render-target
/// aliasing via `VK_IMAGE_CREATE_SPARSE_BINDING_BIT | ALIAS_BIT` and
/// `vkQueueBindSparse` into `ImageArena`'s [`AliasPool`]. Falls back cleanly
/// to a normal `ImageArena` allocation if `alias_keys` is `None` or the image
/// cannot use the alias pool.
///
/// `claim_discards` (alias fix, 12-08): the caller discards (`UNDEFINED ->
/// GENERAL`, after all earlier work on the queue) every pooled image ahead
/// of its first use, so a pooled image gets no creation transition. That
/// transition is a write of every tile the image is bound to, made at the
/// next submission whatever the title is doing on those tiles then (other
/// targets' live data). Without it, a pooled image's creation transition is
/// ordered after the queue's earlier work ([`crate::sync::Prelude::
/// add_aliased_image`]).
#[allow(clippy::too_many_arguments)]
pub fn create_present_aliased(
    dev: &Device,
    arena: &std::sync::Mutex<ImageArena>,
    sparse: Option<&std::sync::Mutex<crate::mem::sparse::SparsePool>>,
    prelude: &crate::sync::Prelude,
    engine: &victory_mem::Engine,
    policy: &victory_mem::resid::ResidencyPolicy,
    id: TextureId,
    desc: &TextureDesc,
    present: Option<&[bool]>,
    alias_keys: Option<&[(usize, usize)]>,
    claim_discards: bool,
) -> Result<Texture> {
    let present = present
        .filter(|p| p.len() == desc.mips as usize && residency_eligible(desc.usage))
        .filter(|_| desc.source.is_some());
    let first = present.map_or(0, |p| first_level_for(desc, p));
    let (image, place, info, aliased) = if let (Some(sp), Some(keys)) = (sparse, alias_keys)
        && first == 0
        && let Some(hit) = make_image_aliased(dev, arena, sp, desc, keys)?
    {
        (hit.0, hit.1, hit.2, true)
    } else {
        let (img, pl, inf) = make_image(dev, arena, desc, first)?;
        (img, pl, inf, false)
    };
    // The one UNDEFINED -> GENERAL transition, and the zero fill (block
    // compressed images are filled by their upload instead; aliased targets
    // skip the zero fill so creating target B doesn't clobber live pages of
    // target A, and their transition is the first claim's discard or waits
    // for the queue's earlier work: see `claim_discards`).
    if !aliased {
        prelude.add_image(image, image_aspect(info.vk), info.block == (1, 1));
    } else if claim_discards {
        ALIAS_CREATED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    } else {
        prelude.add_aliased_image(image, image_aspect(info.vk));
        ALIAS_CREATED[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    if is_depth(info.vk) {
        say_depth_image("made", image, id, [0; 3]);
    }

    if let Some(src) = &desc.source {
        // The watch covers every byte of every subresource.
        let start = src.subresources.iter().map(|s| s.0).min();
        let end = src.subresources.iter().map(|s| s.0 + s.1).max();
        if let (Some(start), Some(end)) = (start, end) {
            engine.textures.watch(
                id,
                Range {
                    start: src.address + start,
                    end: src.address + end,
                },
            );
        }
        // Residency only ever touches sampled-only textures (WP-M16). The
        // watch above and the uploads apply to any texture with a source.
        if residency_eligible(desc.usage) {
            policy.track(
                id,
                &level_sizes(desc, &info),
                tail_first(&src.subresources, desc.mips),
            );
            for level in 0..desc.mips {
                let there = present.is_none_or(|p| p[level as usize]);
                policy.set_present(id, level, there);
            }
            policy.set_resident(id, Some(first));
        }
    }
    Ok(Texture {
        id,
        image,
        format: info.vk,
        desc: desc.clone(),
        place,
        first_level: first,
    })
}

/// The image and its arena place for `desc`'s levels `first..` (image mip `m`
/// is title level `first + m`; extent `desc.extent >> first`, `desc.mips -
/// first` mips). Allocates from `arena` (its lock is taken here) and binds.
/// No prelude, no policy, no watch.
fn make_image(
    dev: &Device,
    arena: &std::sync::Mutex<ImageArena>,
    desc: &TextureDesc,
    first: u32,
) -> Result<(vk::Image, ImagePlace, crate::fmt::FormatInfo)> {
    let info = crate::fmt::from_dxgi(desc.dxgi)
        .ok_or(Error::Unsupported("DXGI format with no Vulkan mapping"))?;
    if desc.mips == 0 || desc.layers == 0 {
        return Err(Error::Other("texture with no mips or no layers".into()));
    }
    if first >= desc.mips {
        return Err(Error::Other(format!(
            "first level {first} of a texture of {} levels",
            desc.mips
        )));
    }
    let three_d = desc.image_type == vk::ImageType::TYPE_3D;
    let at = |v: u32| (v >> first.min(31)).max(1);
    let extent = vk::Extent3D {
        width: at(desc.extent.width),
        height: at(desc.extent.height),
        depth: at(desc.extent.depth),
    };
    let layers = if three_d { 1 } else { desc.layers };
    let usage = desc.usage | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;

    // Every format a view of this image may use, the image's own among them.
    let mut list: Vec<vk::Format> = crate::fmt::view_family(desc.dxgi).to_vec();
    if !list.is_empty() && !list.contains(&info.vk) {
        list.push(info.vk);
    }
    let mut flags = vk::ImageCreateFlags::empty();
    if !list.is_empty() {
        flags |= vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
    }
    if desc.image_type == vk::ImageType::TYPE_2D
        && desc.samples == vk::SampleCountFlags::TYPE_1
        && layers >= 6
        && extent.width == extent.height
    {
        flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
    }
    let mut format_list = vk::ImageFormatListCreateInfo::default().view_formats(&list);
    let mut ci = vk::ImageCreateInfo::default()
        .flags(flags)
        .image_type(desc.image_type)
        .format(info.vk)
        .extent(extent)
        .mip_levels(desc.mips - first)
        .array_layers(layers)
        .samples(desc.samples)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    // Wave 17B: `CONCURRENT` over graphics and compute under
    // `async_compute` (title compute lists read and write textures; no
    // ownership transfers anywhere); `EXCLUSIVE` otherwise.
    let mut share = [0u32; 3];
    ci = dev.share_image(ci, &mut share);
    if !list.is_empty() {
        ci = ci.push_next(&mut format_list);
    }
    let d = &dev.device;
    // SAFETY: a valid create info (the format list outlives the call); the
    // image is destroyed below on failure or by `retire`.
    let image = unsafe { d.create_image(&ci, None) }.map_err(|r| Error::vk("create_image", r))?;
    // SAFETY: our image.
    let req = unsafe { d.get_image_memory_requirements(image) };
    let place = match arena
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .alloc(dev, req)
    {
        Ok(p) => p,
        Err(e) => {
            // SAFETY: made above, never used.
            unsafe { d.destroy_image(image, None) };
            return Err(e);
        }
    };
    // SAFETY: a fresh image and a place from its own requirements.
    if let Err(r) = unsafe { d.bind_image_memory(image, place.memory, place.offset) } {
        arena
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .free(d, place);
        // SAFETY: made above, never used.
        unsafe { d.destroy_image(image, None) };
        return Err(Error::vk("bind_image_memory", r));
    }
    Ok((image, place, info))
}

/// Whether alias-pool images are made `SPARSE_ALIASED`
/// (`VICTORY_VK_ALIAS_SPARSE_ALIASED=1`; off by default since run 1622, on
/// with it the magenta blocks stayed: the takeover discards of
/// `victory-gpu` `vk_alias_own` initialise a target that takes tiles over,
/// and the flag may cost the card its compression on every pooled target).
fn sparse_aliased() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_ALIAS_SPARSE_ALIASED").is_ok_and(|v| v == "1"))
}

static ALIAS_NO_DCC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Whether the alias pool's targets are made without compression, once the
/// first was made (`None` before; [`Device::alias_no_dcc`]).
pub fn alias_no_dcc() -> Option<bool> {
    ALIAS_NO_DCC.get().copied()
}

/// One line at the first alias-pool image: whether pooled targets are made
/// without compression ([`Device::alias_no_dcc`]).
fn say_alias_no_dcc(no_dcc: bool) {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        let _ = ALIAS_NO_DCC.set(no_dcc);
        tracing::info!(
            alias_no_dcc = no_dcc,
            "vk alias pool: targets made without compression (VK_IMAGE_COMPRESSION_DISABLED_EXT, VICTORY_VK_ALIAS_NO_DCC; needs VK_EXT_image_compression_control)"
        );
    });
}

/// Wave 10: creates a 2D single-mip single-layer render/depth/UAV target with
/// `VK_IMAGE_CREATE_SPARSE_BINDING_BIT | ALIAS_BIT` (and `SPARSE_ALIASED_BIT`
/// with [`sparse_aliased`]) and binds its opaque 64 KiB
/// tiles into `ImageArena`'s [`AliasPool`] via `vkQueueBindSparse`. Returns
/// `Ok(None)` if the image requirements or pool cannot take it (caller falls
/// back to [`make_image`]).
fn make_image_aliased(
    dev: &Device,
    arena: &std::sync::Mutex<ImageArena>,
    sparse: &std::sync::Mutex<crate::mem::sparse::SparsePool>,
    desc: &TextureDesc,
    keys: &[(usize, usize)],
) -> Result<Option<(vk::Image, ImagePlace, crate::fmt::FormatInfo)>> {
    if dev.feats.core.features.sparse_binding != vk::TRUE
        || (sparse_aliased() && dev.feats.core.features.sparse_residency_aliased != vk::TRUE)
        || desc.image_type != vk::ImageType::TYPE_2D
        || desc.mips != 1
        || desc.layers != 1
        || desc.samples != vk::SampleCountFlags::TYPE_1
        || keys.is_empty()
    {
        return Ok(None);
    }
    let Some(info) = crate::fmt::from_dxgi(desc.dxgi) else {
        return Ok(None);
    };
    let usage = desc.usage | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
    let mut list: Vec<vk::Format> = crate::fmt::view_family(desc.dxgi).to_vec();
    if !list.is_empty() && !list.contains(&info.vk) {
        list.push(info.vk);
    }
    // `SPARSE_ALIASED` (diagnostic, [`sparse_aliased`]): the bytes mean the
    // same through every alias of identical create parameters. Run 1622 had
    // it on and still the 16x8 / 32x16 blocks: what a target that takes
    // tiles over needs is the takeover discard (`vk_alias_own`).
    let mut flags = vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::ALIAS;
    if sparse_aliased() {
        flags |= vk::ImageCreateFlags::SPARSE_ALIASED;
    }
    if !list.is_empty() {
        flags |= vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
    }
    let mut format_list = vk::ImageFormatListCreateInfo::default().view_formats(&list);
    // Alias fix (12-08): no compression state of the image's own over tiles
    // other images write ([`Device::alias_no_dcc`]).
    let no_dcc = dev.alias_no_dcc();
    say_alias_no_dcc(no_dcc);
    let mut compression =
        vk::ImageCompressionControlEXT::default().flags(vk::ImageCompressionFlagsEXT::DISABLED);
    let mut ci = vk::ImageCreateInfo::default()
        .flags(flags)
        .image_type(vk::ImageType::TYPE_2D)
        .format(info.vk)
        .extent(desc.extent)
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    // Wave 17B: as `make_image` (`Device::share_image`).
    let mut share = [0u32; 3];
    ci = dev.share_image(ci, &mut share);
    if !list.is_empty() {
        ci = ci.push_next(&mut format_list);
    }
    if no_dcc {
        ci = ci.push_next(&mut compression);
    }
    let d = &dev.device;
    // SAFETY: valid create info; destroyed below on fallback/error.
    let Ok(image) = (unsafe { d.create_image(&ci, None) }) else {
        return Ok(None);
    };
    // SAFETY: our image.
    let req = unsafe { d.get_image_memory_requirements(image) };
    let allocated = arena
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .alloc_aliased(dev, req, keys);
    let (place, binds) = match allocated {
        Ok(Some(hit)) => hit,
        Ok(None) => {
            // SAFETY: never bound or used.
            unsafe { d.destroy_image(image, None) };
            return Ok(None);
        }
        Err(e) => {
            unsafe { d.destroy_image(image, None) };
            return Err(e);
        }
    };
    let opaque = [vk::SparseImageOpaqueMemoryBindInfo::default()
        .image(image)
        .binds(&binds)];
    let bind_info = [vk::BindSparseInfo::default().image_opaque_binds(&opaque)];
    // SAFETY: plain fence, waited and destroyed below.
    let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }
        .map_err(|r| Error::vk("vkCreateFence (alias bind)", r))?;
    let bound = {
        // Hold `sparse` and leaf `transfer_queue` locks to serialize
        // `dev.queues.transfer` with both SparsePool and Submitter.
        let _sp = sparse.lock().unwrap_or_else(|e| e.into_inner());
        let _tq = dev.transfer_queue.lock().unwrap_or_else(|e| e.into_inner());
        let t_bind = std::time::Instant::now();
        // SAFETY: image and pool memory are live; transfer queue is serialized
        // by `transfer_queue`.
        let r = unsafe { d.queue_bind_sparse(dev.queues.transfer, &bind_info, fence) }
            .map_err(|r| Error::vk("vkQueueBindSparse (alias target)", r));
        // H28: on the card timeline's host intervals (window only).
        crate::list::card_gap::host(crate::list::card_gap::Host::BindSparse, t_bind);
        r
    };
    let waited = match bound {
        Ok(()) => unsafe { d.wait_for_fences(&[fence], true, 10_000_000_000) }
            .map_err(|r| Error::vk("vkWaitForFences (alias target)", r)),
        Err(e) => Err(e),
    };
    if let Err(e) = waited {
        arena
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .free(d, place);
        unsafe { d.destroy_image(image, None) };
        return Err(e);
    }
    // SAFETY: fence signalled.
    unsafe { d.destroy_fence(fence, None) };
    Ok(Some((image, place, info)))
}

/// A new image for texture `id` that holds title levels `first..` only
/// (WP-20b phase 1's allocation; `first < desc.mips`), no engine watch and no
/// policy entry (the texture already has both: this is its next image, not a
/// texture). Allocates from `arena` (its lock is taken here, never under the
/// submitter's) and binds. It is *not* put through the creation prelude: the
/// swap's own item transitions it to `GENERAL` before its first use
/// ([`crate::mem::residency`]), because the prelude flushes at the next title
/// release, which is after the copy.
///
/// Image creation is [`create`]'s with the extent and mip count of `first`'s
/// level (`Texture::first_level`).
pub fn create_levels(
    dev: &Device,
    arena: &std::sync::Mutex<ImageArena>,
    id: TextureId,
    desc: &TextureDesc,
    first: u32,
) -> Result<Texture> {
    let (image, place, info) = make_image(dev, arena, desc, first)?;
    Ok(Texture {
        id,
        image,
        format: info.vk,
        desc: desc.clone(),
        place,
        first_level: first,
    })
}

/// The aspects of an image of `format` (a layout transition or a clear of a
/// depth-stencil image names both).
pub(crate) fn image_aspect(format: vk::Format) -> vk::ImageAspectFlags {
    match format {
        vk::Format::D32_SFLOAT_S8_UINT | vk::Format::D24_UNORM_S8_UINT => {
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
        }
        vk::Format::D32_SFLOAT | vk::Format::D16_UNORM => vk::ImageAspectFlags::DEPTH,
        _ => vk::ImageAspectFlags::COLOR,
    }
}

/// Bytes of each level on the card, all layers.
fn level_sizes(desc: &TextureDesc, info: &crate::fmt::FormatInfo) -> Vec<u64> {
    let layers = if desc.image_type == vk::ImageType::TYPE_3D {
        1
    } else {
        u64::from(desc.layers)
    };
    (0..desc.mips)
        .map(|m| {
            let at = |v: u32| (v >> m.min(31)).max(1);
            let depth = if desc.image_type == vk::ImageType::TYPE_3D {
                at(desc.extent.depth)
            } else {
                1
            };
            crate::fmt::level_bytes(info, at(desc.extent.width), at(desc.extent.height), depth)
                * layers
        })
        .collect()
}

/// The first level of the mip tail: the first mip that shares its bytes with
/// the next one (the tail mips all own the one tail block). `mips`: none.
fn tail_first(subresources: &[(u64, u64)], mips: u32) -> u32 {
    (0..mips.saturating_sub(1))
        .find(|&m| {
            let at = |i: u32| subresources.get(i as usize).map(|s| s.0);
            at(m).is_some() && at(m) == at(m + 1)
        })
        .unwrap_or(mips)
}

/// The null of a slot whose image goes, for
/// [`crate::desc::ViewCache::forget_images_held`], which calls it under the
/// slot's index shard.
fn null_in(heap: &crate::desc::Heap) -> impl FnMut(u32, crate::desc::NullKind) + '_ {
    // A slot the heap no longer has holds nothing of ours: nothing to null.
    |slot, kind| drop(heap.write_null(slot, kind))
}

/// Retires `t`: every heap slot naming it gets a same-kind null first, the
/// engine watch and the policy entry are dropped at once, and the image and
/// its arena place are freed after `last` by a [`crate::submit::Retire`]
/// closure that holds a clone of `dev.device` and of `arena`.
pub fn retire(
    t: Texture,
    dev: &Device,
    views: &crate::desc::ViewCache,
    heap: &crate::desc::Heap,
    arena: &std::sync::Arc<std::sync::Mutex<ImageArena>>,
    engine: &victory_mem::Engine,
    policy: &victory_mem::resid::ResidencyPolicy,
    retire: &crate::submit::Retire,
    last: victory_mem::GpuEpoch,
) {
    engine.textures.forget(t.id);
    policy.forget(t.id);
    retire_image(t, dev, views, heap, arena, retire, last);
}

/// [`retire`] of several textures, each after its own `last`
/// (vk-desc-sync-fast): the view cache's index gives up all their slots in
/// one pass over its shards ([`crate::desc::ViewCache::forget_images_held`])
/// instead of one an image. Each image's order is [`retire_image`]'s: its
/// slots nulled, then its views and the image retired, its tombstone lifted
/// once it is destroyed.
#[allow(clippy::too_many_arguments)]
pub fn retire_many(
    ts: Vec<(Texture, victory_mem::GpuEpoch)>,
    dev: &Device,
    views: &crate::desc::ViewCache,
    heap: &crate::desc::Heap,
    arena: &std::sync::Arc<std::sync::Mutex<ImageArena>>,
    engine: &victory_mem::Engine,
    policy: &victory_mem::resid::ResidencyPolicy,
    retire: &crate::submit::Retire,
) {
    for (t, _) in &ts {
        engine.textures.forget(t.id);
        policy.forget(t.id);
    }
    if ts.len() == 1 || audit_retire() {
        for (t, last) in ts {
            retire_image(t, dev, views, heap, arena, retire, last);
        }
        return;
    }
    let images: Vec<(vk::Image, victory_mem::GpuEpoch)> =
        ts.iter().map(|(t, last)| (t.image, *last)).collect();
    let (_, tombs) = views.forget_images_held(&images, retire, &mut null_in(heap));
    for ((t, last), tomb) in ts.into_iter().zip(tombs) {
        retire_image_after(t, dev, arena, retire, last, tomb);
    }
}

/// Retires one image of a live or dying texture (WP-20b: the image a swap
/// replaced): the heap slots still naming it get a same-kind null, its cached
/// views go to the retire queue, and the image and its place are freed, all
/// after `last`. The engine watch and the policy entry are not touched (a
/// replaced image's texture keeps both).
/// Run 1122: the device was lost while a depth clear ran. Depth images'
/// lives are logged (made, retired with the epoch they wait for, destroyed;
/// the first 256 of each) so a breadcrumb's image can be looked up.
fn say_depth_image(what: &str, image: vk::Image, id: TextureId, epoch: [u64; 3]) {
    use std::sync::atomic::{AtomicU32, Ordering};
    static SAID: [AtomicU32; 3] = [const { AtomicU32::new(0) }; 3];
    let i = match what {
        "made" => 0,
        "retired" => 1,
        _ => 2,
    };
    if SAID[i].fetch_add(1, Ordering::Relaxed) < 256 {
        eprintln!(
            "victory-vk: depth image {:#x} {what} (texture {}, epoch {epoch:?})",
            vk::Handle::as_raw(image),
            id.0
        );
    }
}

/// Whether `format` has a depth or stencil aspect.
fn is_depth(format: vk::Format) -> bool {
    image_aspect(format).intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
}

/// `VICTORY_VK_KEEP_IMAGES=1`: retired images are never destroyed or freed
/// (their heap slots still go null). An A/B for run 1122's device loss: if it
/// goes away with this, an image was used after its retire.
fn keep_images() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_KEEP_IMAGES").is_ok_and(|v| v == "1"))
}

fn audit_retire() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_AUDIT_RETIRE").is_ok_and(|v| v == "1"))
}

pub fn retire_image(
    t: Texture,
    dev: &Device,
    views: &crate::desc::ViewCache,
    heap: &crate::desc::Heap,
    arena: &std::sync::Arc<std::sync::Mutex<ImageArena>>,
    retire: &crate::submit::Retire,
    last: victory_mem::GpuEpoch,
) {
    let audit = audit_retire();
    let audit_descs = if audit {
        views.image_descriptors(t.image)
    } else {
        Vec::new()
    };
    // The heap slots first: a descriptor must never name an image on its way
    // out. Each gets a null of its own kind (the program would misread another).
    // vk-fix-slot-audit: the image is dying from here (a copy of one of its
    // slots that notes the copy later is refused) until the tombstone is
    // lifted, after the destroy below: no image can have its handle before.
    let (_, tomb) = views.forget_image_held(t.image, retire, last, &mut null_in(heap));
    if audit && !audit_descs.is_empty() {
        let stale = heap.find_image_descriptors(&audit_descs);
        if !stale.is_empty() {
            eprintln!(
                "victory-vk: AUDIT_RETIRE stale image descriptors survived forget_image! image={:#x} tex={} slots={stale:?}",
                vk::Handle::as_raw(t.image),
                t.id.0,
            );
            for &slot in &stale {
                let _ = heap.write_null(slot, crate::desc::NullKind::SampledImage);
            }
        }
    }
    retire_image_after(t, dev, arena, retire, last, tomb);
}

/// [`retire_image`]'s second half, once the image's slots are nulled: the
/// image, then its place, retired after `last` (after the view closures
/// `forget_image` queued: same epoch, pushed first), and `tomb` lifted once
/// the image is destroyed.
fn retire_image_after(
    t: Texture,
    dev: &Device,
    arena: &std::sync::Arc<std::sync::Mutex<ImageArena>>,
    retire: &crate::submit::Retire,
    last: victory_mem::GpuEpoch,
    tomb: crate::desc::cache::Tombstone,
) {
    let (d, arena) = (dev.device.clone(), std::sync::Arc::clone(arena));
    let (image, place) = (t.image, t.place);
    let (depth, id) = (is_depth(t.format), t.id);
    if depth {
        say_depth_image("retired", image, id, last.0);
    }
    if keep_images() {
        retire.after(last, Box::new(move || tomb.lift()));
        return;
    }
    retire.after(
        last,
        Box::new(move || {
            if depth {
                say_depth_image("destroyed", image, id, last.0);
            }
            // The retire queue runs this once `last` has passed on every
            // queue, so no work of ours uses the image; the views are gone
            // (queued before this), the device outlives the queue. The arena
            // destroys it now, or holds an alias-pool image's address until
            // the card has moved on (`mem::grace`, vk-fix-early-world-lost).
            arena
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retire_image(&d, image, place);
            // Destroyed or held for good: no new image takes the handle while
            // it lives.
            tomb.lift();
        }),
    );
}

/// The subresources of `t` whose title bytes overlap `r` (a dirty range from
/// the engine), in subresource order. Any count (no 64-entry mask).
pub fn dirty_subresources(t: &Texture, r: victory_mem::Range) -> Vec<u32> {
    let Some(src) = &t.desc.source else {
        return Vec::new();
    };
    src.subresources
        .iter()
        .enumerate()
        .filter(|&(_, &(off, len))| {
            let start = src.address.saturating_add(off);
            let own = Range {
                start,
                end: start.saturating_add(len),
            };
            own.intersect(&r).is_some()
        })
        .map(|(i, _)| i as u32)
        .collect()
}

/// The console layout of `t`'s title bytes and its element size.
struct Shape {
    layout: formats::Layout,
}

fn shape(t: &Texture, src: &Source) -> Result<Shape> {
    let d = &t.desc;
    // The depth-stencil formats keep stencil in a plane of its own on the
    // console; no copy of them yet.
    let f = formats::format(d.dxgi)
        .filter(|f| !f.stencil)
        .ok_or(Error::Unsupported("title layout of this texture format"))?;
    let (dimension, depth) = match d.image_type {
        vk::ImageType::TYPE_1D => (formats::Dimension::Tex1d, d.layers),
        vk::ImageType::TYPE_3D => (formats::Dimension::Tex3d, d.extent.depth),
        _ => (formats::Dimension::Tex2d, d.layers),
    };
    let layout = formats::Layout::new(&formats::Desc {
        dimension,
        width: d.extent.width,
        height: d.extent.height,
        depth,
        mips: d.mips,
        element_bytes: f.bytes,
        block: f.block,
        samples: d.samples.as_raw(),
        swizzle: formats::Swizzle(src.tiling),
    })
    .map_err(|e| Error::Other(format!("title layout of texture {:?}: {e:?}", t.id)))?;
    if !layout.addressable() {
        return Err(Error::Unsupported("title tiling mode with no addressing"));
    }
    Ok(Shape { layout })
}

/// One subresource: its place in the title's bytes and its Vulkan extent.
#[derive(Clone, Copy)]
struct Sub {
    layer: u32,
    /// The title's level (what the layout and the tiling address).
    mip: u32,
    /// The image's mip level: `mip - first_level`. Only meaningful when the
    /// image holds the level ([`Texture::holds`]).
    image_mip: u32,
    /// The Vulkan level's size in texels.
    extent: vk::Extent3D,
    /// Tight rows of the staged copy.
    row_bytes: u64,
    rows: u64,
    depth: u64,
    /// The title bytes it owns.
    range: Range,
}

impl Sub {
    fn bytes(&self) -> u64 {
        self.row_bytes * self.rows * self.depth
    }

    fn region(
        &self,
        buffer_offset: u64,
        aspect: vk::ImageAspectFlags,
    ) -> vk::BufferImageCopy2<'static> {
        vk::BufferImageCopy2::default()
            .buffer_offset(buffer_offset)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(aspect)
                    .mip_level(self.image_mip)
                    .base_array_layer(self.layer)
                    .layer_count(1),
            )
            .image_extent(self.extent)
    }
}

fn sub_of(t: &Texture, src: &Source, shape: &Shape, index: u32) -> Result<Sub> {
    let (off, len) = *src.subresources.get(index as usize).ok_or_else(|| {
        Error::Other(format!(
            "texture {:?} has no subresource {index} ({} in its source)",
            t.id,
            src.subresources.len()
        ))
    })?;
    let (layer, mip) = (index / t.desc.mips, index % t.desc.mips);
    let three_d = t.desc.image_type == vk::ImageType::TYPE_3D;
    let level = shape
        .layout
        .mips
        .get(mip as usize)
        .filter(|_| layer < if three_d { 1 } else { t.desc.layers })
        .ok_or_else(|| Error::Other(format!("subresource {index} is outside the texture")))?;
    let at = |v: u32| (v >> mip.min(31)).max(1);
    let depth = if three_d { at(t.desc.extent.depth) } else { 1 };
    let start = src
        .address
        .checked_add(off)
        .ok_or_else(|| Error::Other("title address overflow".into()))?;
    let end = start
        .checked_add(len)
        .ok_or_else(|| Error::Other("title address overflow".into()))?;
    Ok(Sub {
        layer,
        mip,
        image_mip: mip.saturating_sub(t.first_level),
        extent: vk::Extent3D {
            width: at(t.desc.extent.width),
            height: at(t.desc.extent.height),
            depth,
        },
        row_bytes: u64::from(level.width) * u64::from(shape.layout.desc.element_bytes),
        rows: u64::from(level.height),
        depth: u64::from(level.depth),
        range: Range { start, end },
    })
}

/// The bytes of a title texture at `address`, as the layout reads them.
///
/// # Safety
/// `address..address + len` is readable in this process (class A or C
/// memory: title memory is mapped at its own addresses) for as long as the
/// slice is used, and nothing writes it meanwhile.
/// Bytes of class C texture sources copied out of the BAR in bulk.
pub static BAR_READ_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Class A textures whose bytes were not all committed (not uploaded).
pub static UNREADABLE_SOURCES: AtomicU64 = AtomicU64::new(0);
static UNREADABLE_LOGGED: AtomicU64 = AtomicU64::new(0);

unsafe fn title_bytes<'a>(address: u64, len: u64) -> &'a [u8] {
    // SAFETY: the caller's contract.
    unsafe { std::slice::from_raw_parts(address as usize as *const u8, len as usize) }
}

/// One 64 KiB virtual page's share of a class B range.
struct Piece {
    /// The page's title address.
    va: u64,
    /// The bytes `from..to` of the page.
    from: usize,
    to: usize,
    phys: Option<PhysPage>,
}

/// `range` (inside the page table's window) cut at its virtual pages, with
/// the physical page each shows (`None`: nothing mapped).
fn pieces(engine: &victory_mem::Engine, range: Range) -> Result<Vec<Piece>> {
    let w = engine.pages.window();
    if range.start < w.start || range.end > w.end {
        return Err(Error::Other(
            "a class B subresource reaches outside the page table".into(),
        ));
    }
    let mut out = Vec::new();
    let mut va = range.start & !(PAGE - 1);
    while va < range.end {
        out.push(Piece {
            va,
            from: (range.start.max(va) - va) as usize,
            to: (range.end.min(va + PAGE) - va) as usize,
            phys: engine.pages.phys_at(va),
        });
        va += PAGE;
    }
    Ok(out)
}

/// Every mapped page of `pieces` once: their virtual pages (ascending) and
/// physical pages.
fn distinct_pages(pieces: &[&Piece]) -> (Vec<u64>, Vec<PhysPage>) {
    let map: BTreeMap<u64, PhysPage> = pieces
        .iter()
        .filter_map(|p| p.phys.map(|phys| (p.va, phys)))
        .collect();
    map.into_iter().unzip()
}

/// Copies the bytes of `pieces` between the section pages (`ptrs`, in the
/// order of `vas`) and `scratch` (where title address `base` is byte 0): into
/// the scratch, or `to_pages` back. False if a page's section is gone or a
/// piece lies outside the scratch (that piece is skipped).
fn move_pieces(
    ptrs: &[Option<std::ptr::NonNull<u8>>],
    vas: &[u64],
    pieces: &[&Piece],
    base: u64,
    scratch: &mut [u8],
    to_pages: bool,
) -> bool {
    let mut whole = true;
    for p in pieces.iter().filter(|p| p.phys.is_some()) {
        let len = p.to - p.from;
        let at = (p.va + p.from as u64 - base) as usize;
        let ptr = vas
            .binary_search(&p.va)
            .ok()
            .and_then(|k| ptrs.get(k).copied().flatten());
        let (Some(ptr), true) = (ptr, at.checked_add(len).is_some_and(|e| e <= scratch.len()))
        else {
            whole = false;
            continue;
        };
        // SAFETY: `PageBytes` makes `PAGE` bytes from `ptr` readable and
        // writable for the duration of the call this runs in, and `from + len
        // <= to <= PAGE`; the scratch range was checked above; the two are
        // different allocations.
        unsafe {
            let page = ptr.as_ptr().add(p.from);
            let mine = scratch.as_mut_ptr().add(at);
            if to_pages {
                victory_mem::fast_copy::copy_fast_avx2(page, mine, len);
            } else {
                victory_mem::fast_copy::copy_fast_avx2(mine, page, len);
            }
        }
    }
    whole
}

thread_local! {
    static SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// Runs `f` on this thread's scratch of at least `len` bytes (not cleared:
/// only what `f` puts there is read back).
fn with_scratch<R>(len: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
    let mut v = SCRATCH.with(|s| std::mem::take(&mut *s.borrow_mut()));
    crate::mem::hostmem::scratch_taken(v.capacity());
    if v.len() < len {
        // Zeroed pages the OS hands out lazily: only touched bytes cost.
        v = vec![0u8; len];
    }
    let r = f(&mut v[..len]);
    if v.len() <= SCRATCH_KEEP {
        crate::mem::hostmem::scratch_kept(v.capacity());
        SCRATCH.with(|s| *s.borrow_mut() = v);
    }
    r
}

/// Wave 40-5 (`VICTORY_VK_CLASS_A_WC_SCRATCH`, on; `=0` off): a class A
/// source in an import whose memory type is not `HOST_CACHED`
/// ([`crate::mem::host_import::uncached_at`]) is copied once into this
/// thread's cached scratch with streaming loads, then hashed and detiled
/// there (stripes cut at the same 64 KiB title pages: the same digests).
/// victory-gpu sets it from its in-run A/B switch at each release.
static CLASS_A_WC_SCRATCH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Sets [`CLASS_A_WC_SCRATCH`].
pub fn set_class_a_wc_scratch(on: bool) {
    CLASS_A_WC_SCRATCH.store(on, Ordering::Relaxed);
}

/// Wave 40-5: `[uploads, bytes]` copied into the scratch since the last
/// [`take_wc_scratch`].
static WC_SCRATCH: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// `(uploads, bytes)` of class A sources read through the scratch
/// ([`CLASS_A_WC_SCRATCH`]) since the last call.
pub fn take_wc_scratch() -> (u64, u64) {
    (
        WC_SCRATCH[0].swap(0, Ordering::Relaxed),
        WC_SCRATCH[1].swap(0, Ordering::Relaxed),
    )
}

/// W42-2 (F0): [`prepare_upload_ring_planned`]'s steps by source class
/// (A: class A title memory in place, B: section pages, C: card memory
/// through the BAR), since the last [`take_prep_split_report`]: the calls
/// that got as far as their class, then the ns of each step.
/// - [`PREP_RESOLVE`]: the layout, shape, pieces and presence of the jobs;
/// - [`PREP_HASH`]: the hash before staging (`First`, or the stripes a
///   partial upload compares);
/// - [`PREP_RING`]: the staging ring's room;
/// - [`PREP_DETILE`]: the copy (with its fused hash), the BAR read and the
///   detile;
/// - [`PREP_QUERY`] (W43): class A's "all committed?" checks
///   ([`commit::class_a_committed`]: before the detile, and the scratch
///   copy's).
static PREP_SPLIT: [[AtomicU64; 6]; 3] = [const { [const { AtomicU64::new(0) }; 6] }; 3];
const PREP_RESOLVE: usize = 1;
const PREP_HASH: usize = 2;
const PREP_RING: usize = 3;
const PREP_DETILE: usize = 4;
const PREP_QUERY: usize = 5;

/// One call's clock for [`PREP_SPLIT`]: each [`lap`](Self::lap) adds the
/// time since the last one to a step.
struct PrepLap {
    class: usize,
    at: std::time::Instant,
}

impl PrepLap {
    /// From `start` (the call's start), the call counted under `class`.
    fn start(class: usize, start: std::time::Instant) -> PrepLap {
        PREP_SPLIT[class][0].fetch_add(1, Ordering::Relaxed);
        PrepLap { class, at: start }
    }

    fn lap(&mut self, step: usize) {
        let now = std::time::Instant::now();
        let ns = now.duration_since(self.at).as_nanos() as u64;
        PREP_SPLIT[self.class][step].fetch_add(ns, Ordering::Relaxed);
        PREP_TOTAL[step].fetch_add(ns, Ordering::Relaxed);
        self.at = now;
    }
}

/// H31: [`PREP_SPLIT`]'s steps over every class, since the start (never
/// reset: [`prep_totals`]'s readers keep their own last values, so the
/// 10 s `prep_split` report and the per-release split don't take each
/// other's counts).
static PREP_TOTAL: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// H31: ns of every prepare's steps since the start, all classes, CPU summed
/// over the threads that ran them: `[_, resolve, hash, ring, detile, commit
/// query]` (index 0 unused).
pub fn prep_totals() -> [u64; 6] {
    std::array::from_fn(|i| PREP_TOTAL[i].load(Ordering::Relaxed))
}

/// `A[n=.. r=.. h=.. g=.. q=.. d=.. qk=w/t/o] B[...] C[...]` since the last
/// call: per source class, the calls, then the ms of resolve, hash, ring,
/// commit query and detile ([`PREP_SPLIT`]); a class with no call is left
/// out (`-` for none). Class A adds how its commit checks were answered
/// (`qk=`: read whole / table / OS, [`commit::take_ways`]).
pub fn take_prep_split_report() -> String {
    let mut out = String::new();
    let ways = commit::take_ways();
    for (k, name) in ["A", "B", "C"].iter().enumerate() {
        let c: [u64; 6] = std::array::from_fn(|i| PREP_SPLIT[k][i].swap(0, Ordering::Relaxed));
        if c[0] == 0 {
            continue;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        let ms = |ns: u64| ns as f64 / 1e6;
        let qk = if k == 0 {
            format!(" qk={}/{}/{}", ways[0], ways[1], ways[2])
        } else {
            String::new()
        };
        out.push_str(&format!(
            "{name}[n={} r={:.1} h={:.1} g={:.1} q={:.1} d={:.1}{qk}]",
            c[0],
            ms(c[PREP_RESOLVE]),
            ms(c[PREP_HASH]),
            ms(c[PREP_RING]),
            ms(c[PREP_QUERY]),
            ms(c[PREP_DETILE])
        ));
    }
    if out.is_empty() {
        out.push('-');
    }
    out
}

/// Where a class A title address's bytes are read: at `to + (va - base)`
/// (the scratch they were copied into), or at the address itself
/// ([`Rebase::NONE`]).
#[derive(Clone, Copy, Debug)]
struct Rebase {
    base: u64,
    to: usize,
}

impl Rebase {
    const NONE: Rebase = Rebase { base: 0, to: 0 };

    fn at(self, va: u64) -> usize {
        self.to.wrapping_add(va.wrapping_sub(self.base) as usize)
    }
}

/// Copies `len` bytes from `src` to `dst` with streaming loads
/// ([`crate::mem::bar::read_bar`]) in pieces cut at `src`'s 256 KiB
/// boundaries: on the `vk-par` pool (up to 6 threads) from 1 MiB when `par`
/// and this thread is not in the pool; else in turn on this thread (so
/// `read_bar` never starts threads of its own from a pool job).
///
/// # Safety
/// `len` bytes readable at `src` and writable at `dst`, not overlapping,
/// nothing writing `dst` meanwhile.
unsafe fn read_uncached(dst: *mut u8, src: *const u8, len: usize, par: bool) {
    const CHUNK: usize = 256 << 10;
    const PAR_MIN: usize = 1 << 20;
    if len == 0 {
        return;
    }
    let (s, d) = (src as usize, dst as usize);
    let first = s / CHUNK;
    let n = (s + len - 1) / CHUNK - first + 1;
    // Piece `c`: `(offset, len)` from `src`.
    let piece = move |c: usize| {
        let from = ((first + c) * CHUNK).max(s);
        let to = ((first + c + 1) * CHUNK).min(s + len);
        (from - s, to - from)
    };
    if par && len >= PAR_MIN && !crate::mem::release::in_pool() && !pool::in_pool() {
        // At most the texture pool's width (6 on a 12-thread CPU).
        let width = victory_mem::cpu::threads(victory_mem::cpu::Pool::TexPar);
        crate::mem::release::run_parallel(n.min(width), |tid, nt| {
            for c in tid * n / nt..(tid + 1) * n / nt {
                let (o, l) = piece(c);
                // SAFETY: the caller's; disjoint pieces of its ranges.
                unsafe { crate::mem::bar::read_bar((d + o) as *mut u8, (s + o) as *const u8, l) };
            }
        });
    } else {
        for c in 0..n {
            let (o, l) = piece(c);
            // SAFETY: as above.
            unsafe { crate::mem::bar::read_bar((d + o) as *mut u8, (s + o) as *const u8, l) };
        }
    }
}

/// Wave 40-5: one upload's class A source bytes in this thread's scratch
/// (taken from [`SCRATCH`], given back on drop): byte `va - base` holds title
/// byte `va`, for the subresources (or rectangles) copied so far; the rest
/// is stale and never read.
struct WcCopy {
    buf: Vec<u8>,
    base: u64,
    size: u64,
    /// Subresources copied whole.
    copied: Vec<u32>,
    bytes: u64,
    par: bool,
}

impl WcCopy {
    /// For a class A source at `base` of `size` bytes, as
    /// [`CLASS_A_WC_SCRATCH`] and the imports say ([`Self::when`]).
    fn for_source(base: u64, size: u64, ranges: impl Iterator<Item = Range>) -> Option<Self> {
        let on = CLASS_A_WC_SCRATCH.load(Ordering::Relaxed);
        Self::when(
            on,
            || crate::mem::host_import::uncached_at(base),
            base,
            size,
            ranges,
        )
    }

    /// A copy when `on`, the jobs' `ranges` all lie inside the source, the
    /// texture fits [`SCRATCH_KEEP`], the source is `uncached` and its bytes
    /// are all committed; `None` otherwise (read in place, as before).
    fn when(
        on: bool,
        uncached: impl FnOnce() -> bool,
        base: u64,
        size: u64,
        mut ranges: impl Iterator<Item = Range>,
    ) -> Option<Self> {
        if !on {
            return None;
        }
        let end = base.checked_add(size)?;
        let fits = size > 0
            && size as usize <= SCRATCH_KEEP
            && ranges.all(|r| base <= r.start && r.start <= r.end && r.end <= end);
        // W43: nothing read yet (the table, else the OS).
        if !(fits && uncached() && commit::class_a_committed(base, size, &[])) {
            return None;
        }
        Some(Self::new(base, size, true))
    }

    fn new(base: u64, size: u64, par: bool) -> Self {
        WcCopy {
            buf: Vec::new(),
            base,
            size,
            copied: Vec::new(),
            bytes: 0,
            par,
        }
    }

    /// The thread's scratch, taken at the first copy (an upload that reads
    /// nothing whole, e.g. only narrowed stripes, never takes it).
    fn grab(&mut self) {
        if self.buf.len() >= self.size as usize {
            return;
        }
        let mut buf = SCRATCH.with(|s| std::mem::take(&mut *s.borrow_mut()));
        crate::mem::hostmem::scratch_taken(buf.capacity());
        if buf.len() < self.size as usize {
            // Zeroed pages the OS hands out lazily: only touched bytes cost.
            buf = vec![0u8; self.size as usize];
        }
        self.buf = buf;
    }

    fn rebase(&self) -> Rebase {
        Rebase {
            base: self.base,
            to: self.buf.as_ptr() as usize,
        }
    }

    fn has(&self, index: u32) -> bool {
        self.copied.contains(&index)
    }

    /// Copies title bytes `va..va + len` (inside the source) into place.
    /// False (nothing copied) outside it.
    fn copy_span(&mut self, va: u64, len: usize) -> bool {
        let Some(off) = va.checked_sub(self.base) else {
            return false;
        };
        if off.checked_add(len as u64).is_none_or(|e| e > self.size) {
            return false;
        }
        self.grab();
        // SAFETY: `for_source`: the source's `size` bytes are committed
        // class A title memory at their own address; `off + len <= size <=
        // buf.len()`; different allocations.
        unsafe {
            read_uncached(
                self.buf.as_mut_ptr().add(off as usize),
                va as usize as *const u8,
                len,
                self.par,
            )
        };
        self.bytes += len as u64;
        true
    }

    /// Subresource `index` (its title `range`), copied once.
    fn ensure(&mut self, index: u32, range: Range) -> bool {
        if self.has(index) {
            return true;
        }
        let ok = self.copy_span(range.start, (range.end - range.start) as usize);
        if ok {
            self.copied.push(index);
        }
        ok
    }

    /// Whether the scratch is taken ([`Self::bytes`] may be called).
    fn taken(&self) -> bool {
        self.buf.len() >= self.size as usize
    }

    /// The source's `size` bytes as the layout reads them (see the type).
    fn bytes(&self) -> &[u8] {
        &self.buf[..self.size as usize]
    }
}

impl Drop for WcCopy {
    fn drop(&mut self) {
        if self.bytes > 0 {
            WC_SCRATCH[0].fetch_add(1, Ordering::Relaxed);
            WC_SCRATCH[1].fetch_add(self.bytes, Ordering::Relaxed);
        }
        let v = std::mem::take(&mut self.buf);
        // Nothing taken: the thread's scratch was never touched.
        if v.capacity() == 0 {
            return;
        }
        if v.len() <= SCRATCH_KEEP {
            crate::mem::hostmem::scratch_kept(v.capacity());
            SCRATCH.with(|s| *s.borrow_mut() = v);
        }
    }
}

/// One subresource on its way into the ring, or one dirty rectangle of it
/// (vk-dirty-stripe-upload: a partial subresource is several jobs with the
/// same `index`, consecutive).
struct Job {
    index: u32,
    sub: Sub,
    pieces: Vec<Piece>,
    /// A partial upload's rectangle (and its mip's block grid): only it is
    /// staged, detiled and copied.
    rect: Option<(partial::Rect, partial::Geometry)>,
    /// Hashed before staging: its digest is in `new_hashes` already, the
    /// copy does not hash it again.
    prehashed: bool,
    /// A LINEAR class B subresource staged raw ([`linear_raw_rows`]): its
    /// piece holds the title's range as it is, and the copy reads rows this
    /// many texels apart. Set when its ring piece is taken.
    raw_rows: Option<u32>,
    /// A class C subresource the card detiles whose rows are not whole words
    /// (R8 and RG8 of some widths): its piece's rows are padded to words,
    /// this many texels apart. Set when its ring piece is taken.
    padded_rows: Option<u32>,
}

impl Job {
    fn whole(index: u32, sub: Sub, pieces: Vec<Piece>) -> Job {
        Job {
            index,
            sub,
            pieces,
            rect: None,
            prehashed: false,
            raw_rows: None,
            padded_rows: None,
        }
    }

    /// Bytes its staged piece takes.
    fn bytes(&self) -> u64 {
        self.rect
            .as_ref()
            .map_or_else(|| self.sub.bytes(), |(r, _)| r.staged_bytes())
    }

    /// Its copy into the image: the whole subresource, or the rectangle at
    /// its place.
    fn region(
        &self,
        buffer_offset: u64,
        aspect: vk::ImageAspectFlags,
    ) -> vk::BufferImageCopy2<'static> {
        let whole = self.sub.region(buffer_offset, aspect);
        let Some((r, g)) = &self.rect else {
            return match self.raw_rows.or(self.padded_rows) {
                Some(texels) => whole.buffer_row_length(texels).buffer_image_height(0),
                None => whole,
            };
        };
        let (block, element_bytes) = (g.texel_block, g.element_bytes);
        let e = self.sub.extent;
        let (tx, ty) = (r.x0 * block, r.y0 * block);
        whole
            .buffer_row_length(r.pitch / element_bytes * block)
            .buffer_image_height(0)
            .image_offset(vk::Offset3D {
                x: tx as i32,
                y: ty as i32,
                z: 0,
            })
            .image_extent(vk::Extent3D {
                width: ((r.x0 + r.w) * block).min(e.width) - tx,
                height: ((r.y0 + r.h) * block).min(e.height) - ty,
                depth: 1,
            })
    }
}

/// A job whose LINEAR class C rows are copied on the card, with no CPU read of
/// the BAR: the UI glyph cache's refresh (`victory-gpu`'s
/// `vk_tex/class_c_refresh.rs`). Straight from the BAR arena's buffer into the
/// image where the image copy can take the rows as they lie (`texels`); else
/// into the job's `staged` piece first (`vkCmdCopyBuffer`, tight rows).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BarCopy {
    /// The arena's buffer.
    buffer: vk::Buffer,
    /// Row 0's offset in it.
    first: u64,
    /// Bytes from one row to the next there.
    pitch: u64,
    /// The same in texels, for a copy out of the arena into the image.
    texels: Option<u32>,
}

/// Subresources and bytes [`BarCopy`] jobs copied on the card, and the
/// subresources among them that went straight into their images.
pub static BAR_COPY_SUBS: AtomicU64 = AtomicU64::new(0);
pub static BAR_COPY_BYTES: AtomicU64 = AtomicU64::new(0);
pub static BAR_DIRECT_SUBS: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_VK_CLASS_C_DIRECT` (on; `=0` off): [`BarCopy::texels`]. A piece in
/// between took a copy region a row where the rows are not tight: about 45 of
/// the House's mips a frame, 0.3 ms of the graphics queue (run 2774).
fn class_c_direct() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_CLASS_C_DIRECT").as_deref() != Ok("0"))
}

/// The buffer row length (texels) with which an image copy reads rows `pitch`
/// bytes apart from `first`, when Vulkan lets it: whole blocks, at least the
/// image's width, from an offset that is a multiple of the block and of 4.
fn direct_texels(layout: &formats::Layout, sub: &Sub, first: u64, pitch: u64) -> Option<u32> {
    let block_bytes = u64::from(layout.desc.element_bytes);
    if block_bytes == 0
        || !pitch.is_multiple_of(block_bytes)
        || !first.is_multiple_of(block_bytes)
        || !first.is_multiple_of(4)
    {
        return None;
    }
    let texels = u32::try_from(pitch / block_bytes)
        .ok()?
        .checked_mul(layout.desc.block)?;
    (texels >= sub.extent.width).then_some(texels)
}

/// The [`BarCopy`] of `job` (a subresource of a LINEAR class C source at
/// `address`), when its rows lie whole in one placed BAR arena.
fn bar_copy(layout: &formats::Layout, address: u64, sub: &Sub) -> Option<BarCopy> {
    if layout.desc.swizzle != formats::Swizzle::LINEAR || sub.depth != 1 || sub.rows == 0 {
        return None;
    }
    let first = layout.offset(sub.mip, 0, 0, sub.layer).ok()?;
    let pitch = if sub.rows > 1 {
        layout.offset(sub.mip, 0, 1, sub.layer).ok()? - first
    } else {
        sub.row_bytes
    };
    if pitch < sub.row_bytes {
        return None;
    }
    let start = address + first;
    let end = start + pitch * (sub.rows - 1) + sub.row_bytes;
    let (buffer, at) = crate::vram::bar_home_buffer(start, end)?;
    Some(BarCopy {
        buffer,
        first: at,
        pitch,
        texels: direct_texels(layout, sub, at, pitch).filter(|_| class_c_direct()),
    })
}

/// The buffer copy regions of a [`BarCopy`] into a tight piece at `to`: one
/// when the rows are tight in the arena too, else one a row.
fn bar_regions(b: &BarCopy, row_bytes: u64, rows: u64, to: u64) -> Vec<vk::BufferCopy> {
    if b.pitch == row_bytes {
        return vec![vk::BufferCopy {
            src_offset: b.first,
            dst_offset: to,
            size: row_bytes * rows,
        }];
    }
    (0..rows)
        .map(|r| vk::BufferCopy {
            src_offset: b.first + r * b.pitch,
            dst_offset: to + r * row_bytes,
            size: row_bytes,
        })
        .collect()
}

/// A job detiled on the card: the dispatch reads the title's tiled bytes
/// and writes the linear rows into the job's `staged` piece (on the card when
/// it can be), which the image copy then reads as before.
struct GpuSrc {
    tiled: Tiled,
    params: gpu_detile::GpuDetileParams,
    /// True when `tiled` is a `mips::worker` `source_bda` host-written slab
    /// buffer rather than a Class C BAR arena (kept apart in counters and
    /// barriers).
    mips: bool,
}

/// Where a [`GpuSrc`]'s tiled bytes are.
enum Tiled {
    /// Class B ([`class_b_gpu_detile_on`]): copied raw into an up piece.
    Piece {
        /// The raw bytes (`bytes` of them; the piece is `bytes` rounded up
        /// to 4).
        src: Staged,
        bytes: usize,
        /// Texture-relative offset of the first raw byte (`range.start -
        /// Source::address`): the shader addresses the texture from its
        /// byte 0. 0 for a rectangle (its params address the raw piece
        /// itself).
        delta: u64,
    },
    /// Class C ([`class_c_gpu_detile_on`]): where the title has them, in a
    /// placed BAR arena: the device address of the texture's byte 0 (which
    /// may lie before the arena; only the subresource's range is read).
    Arena(u64),
}

impl GpuSrc {
    /// The raw piece's ticket; `None` in an arena (no piece was taken).
    fn ticket(&self) -> Option<Ticket> {
        match &self.tiled {
            Tiled::Piece { src, .. } => Some(src.ticket),
            Tiled::Arena(_) => None,
        }
    }

    /// The raw piece as the slice the title's bytes are copied into (empty
    /// for an arena, which no class B job has).
    ///
    /// # Safety
    /// Nothing else touches the piece (it is ours until its ticket is
    /// committed and its epoch passes).
    unsafe fn raw<'a>(&self) -> &'a mut [u8] {
        match &self.tiled {
            // SAFETY: `src` is a ring piece of at least `bytes` bytes.
            Tiled::Piece { src, bytes, .. } => unsafe {
                std::slice::from_raw_parts_mut(src.ptr, *bytes)
            },
            Tiled::Arena(_) => &mut [],
        }
    }
}

const WAY_NAMES: [&str; 9] = [
    "card", "linear", "small", "layout", "rect", "shape", "ring", "row4", "arena",
];
/// Why a job stayed on the CPU (with its class's switch on), or how it went:
/// the 10 s line's `gpu_detile` (class B) and `class_c_detile` counts, by
/// [`Reject`] index (0: on the card; 1: LINEAR, staged raw or, class C,
/// copied on the card).
type Ways = [AtomicU64; WAY_NAMES.len()];
static CARD_WAYS: Ways = [const { AtomicU64::new(0) }; WAY_NAMES.len()];
static CLASS_C_WAYS: Ways = [const { AtomicU64::new(0) }; WAY_NAMES.len()];
static MIPS_WAYS: Ways = [const { AtomicU64::new(0) }; WAY_NAMES.len()];

/// Why [`gpu_source`] left a job on the CPU.
#[derive(Clone, Copy, Debug)]
enum Reject {
    /// Under [`GPU_DETILE_MIN_BYTES`].
    Small = 2,
    /// A swizzle mode, depth or element size the shader cannot address.
    Layout = 3,
    /// A rectangle `for_rect` refuses (in the tail, off a block edge).
    Rect = 4,
    /// The title's range is not where the layout puts the subresource, or
    /// shorter than the span the shader reads.
    Shape = 5,
    /// No ring room for the raw piece.
    Ring = 6,
    /// Rows not a multiple of 4 bytes (the shader writes whole words).
    Row4 = 7,
    /// Class C: the range is not whole in one placed BAR arena.
    Arena = 8,
}

/// Class B's [`WAY_NAMES`] counts since the last call (see [`CARD_WAYS`]), as
/// one string for the 10 s line.
pub fn take_gpu_detile_ways() -> String {
    take_ways(&CARD_WAYS)
}

/// [`take_gpu_detile_ways`] of class C.
pub fn take_class_c_detile_ways() -> String {
    take_ways(&CLASS_C_WAYS)
}

/// [`take_gpu_detile_ways`] of `mips` `source_bda` uploads.
pub fn take_mips_gpu_detile_ways() -> String {
    take_ways(&MIPS_WAYS)
}

fn take_ways(ways: &Ways) -> String {
    let mut out = String::new();
    for (n, name) in ways.iter().zip(WAY_NAMES) {
        let n = n.swap(0, Ordering::Relaxed);
        if !out.is_empty() {
            out.push('/');
        }
        out.push_str(&format!("{name}:{n}"));
    }
    out
}

/// The first few large jobs of each class left on the CPU (`bar`: class C),
/// said once each (the reason, the layout and the range), so a run shows why.
/// Class C from 64 KiB: that is already ~1 ms of reading across the bus.
fn say_reject(why: Reject, shape: &Shape, src_address: u64, job: &Job, bar: bool) {
    static SAID: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    let least = if bar { 64 << 10 } else { 1 << 20 };
    if job.sub.bytes() < least || SAID[usize::from(bar)].fetch_add(1, Ordering::Relaxed) >= 12 {
        return;
    }
    let d = &shape.layout.desc;
    let m = shape.layout.mips.get(job.sub.mip as usize);
    tracing::info!(
        class = if bar { "C" } else { "B" },
        why = ?why,
        swizzle = d.swizzle.0,
        width = d.width,
        height = d.height,
        mips = d.mips,
        element_bytes = d.element_bytes,
        mip = job.sub.mip,
        layer = job.sub.layer,
        rect = job.rect.is_some(),
        delta = job.sub.range.start.wrapping_sub(src_address),
        len = job.sub.range.end - job.sub.range.start,
        mip_offset = m.map_or(0, |m| m.offset),
        mip_pitch = m.map_or(0, |m| m.pitch),
        slice_size = shape.layout.slice_size,
        "vk: a subresource left on the CPU detile (VICTORY_VK_CLASS_B_GPU_DETILE, VICTORY_VK_CLASS_C_GPU_DETILE)"
    );
}

/// Zero-copy GPU detile source from a caller-provided Vulkan buffer device
/// address (`Source::source_bda`, e.g. `MipsSlabPool`). Takes zero
/// `StagingRing::Up` raw piece.
fn gpu_source_bda(
    shape: &Shape,
    src_address: u64,
    job: &Job,
    base_bda: u64,
) -> std::result::Result<GpuSrc, Reject> {
    let sub = &job.sub;
    let layout = &shape.layout;
    if sub.depth != 1 || !gpu_detile::can_gpu_detile(layout) {
        return Err(Reject::Layout);
    }
    if job.rect.is_some() {
        return Err(Reject::Rect);
    }
    if base_bda == 0 || base_bda % 4 != 0 {
        return Err(Reject::Shape);
    }
    let params = gpu_detile::GpuDetileParams::for_layout(
        layout,
        sub.mip,
        sub.layer,
        0,
        0,
        u32::try_from(sub.row_bytes.next_multiple_of(4)).map_err(|_| Reject::Shape)?,
    )
    .ok_or(Reject::Shape)?;
    let delta = sub
        .range
        .start
        .checked_sub(src_address)
        .ok_or(Reject::Shape)?;
    let bytes = sub
        .range
        .end
        .checked_sub(sub.range.start)
        .ok_or(Reject::Shape)?;
    let starts_at =
        u64::from(params.array_slice) * u64::from(params.slice_size) + u64::from(params.mip_offset);
    if u64::from(params.width) * u64::from(params.bpp) != sub.row_bytes
        || u64::from(params.height) != sub.rows
        || delta % 4 != 0
        || delta != starts_at
        || bytes < params.read_span()
    {
        return Err(Reject::Shape);
    }
    Ok(GpuSrc {
        tiled: Tiled::Arena(base_bda),
        params,
        mips: true,
    })
}

/// Whether `job` is detiled on the card, and if so from where: its raw ring
/// piece (class B), the BAR arena its bytes are in (`bar`, class C), or a
/// `source_bda` Vulkan slab (`mips::worker`).
/// `Err` (the CPU path): too small, a layout or pitch the shader cannot
/// address, a title range that is not the whole span the shader reads (it
/// is not robust), no ring room for the raw piece, or a range that is not
/// whole in one arena. A class C or `source_bda` rectangle is refused.
fn gpu_source(
    ring: &crate::mem::staging::StagingRing,
    shape: &Shape,
    src_address: u64,
    job: &Job,
    bar: bool,
    source_bda: Option<u64>,
) -> std::result::Result<GpuSrc, Reject> {
    if !bar && let Some(base_bda) = source_bda {
        return gpu_source_bda(shape, src_address, job, base_bda);
    }
    let sub = &job.sub;
    let layout = &shape.layout;
    if sub.depth != 1 || !gpu_detile::can_gpu_detile(layout) {
        return Err(Reject::Layout);
    }
    if bar && job.rect.is_some() {
        return Err(Reject::Rect);
    }
    // A dirty rectangle: a raw piece of only its blocks, detiled as a
    // texture of its own (`GpuDetileParams::for_rect`).
    if let Some((r, g)) = &job.rect {
        let params =
            gpu_detile::GpuDetileParams::for_rect(layout, sub.mip, r).ok_or(Reject::Rect)?;
        let bytes = r.raw_bytes(g);
        if bytes == 0 {
            return Err(Reject::Rect);
        }
        let src = ring
            .take(Direction::Up, bytes.next_multiple_of(4), STAGE_ALIGN)
            .map_err(|_| Reject::Ring)?;
        return Ok(GpuSrc {
            tiled: Tiled::Piece {
                src,
                bytes: bytes as usize,
                delta: 0,
            },
            params,
            mips: false,
        });
    }
    if !bar && sub.bytes() < GPU_DETILE_MIN_BYTES {
        return Err(Reject::Small);
    }
    if !bar && sub.row_bytes % 4 != 0 {
        return Err(Reject::Row4);
    }
    // Rows land tight in the piece (`row_bytes` apart, as the copy reads
    // them); class C ones that are not whole words, padded (`padded_rows`).
    let params = gpu_detile::GpuDetileParams::for_layout(
        layout,
        sub.mip,
        sub.layer,
        0,
        0,
        u32::try_from(sub.row_bytes.next_multiple_of(4)).map_err(|_| Reject::Shape)?,
    )
    .ok_or(Reject::Shape)?;
    let delta = sub
        .range
        .start
        .checked_sub(src_address)
        .ok_or(Reject::Shape)?;
    let bytes = sub
        .range
        .end
        .checked_sub(sub.range.start)
        .ok_or(Reject::Shape)?;
    let starts_at =
        u64::from(params.array_slice) * u64::from(params.slice_size) + u64::from(params.mip_offset);
    if u64::from(params.width) * u64::from(params.bpp) != sub.row_bytes
        || u64::from(params.height) != sub.rows
        || delta % 4 != 0
        || delta != starts_at
        || bytes < params.read_span()
    {
        return Err(Reject::Shape);
    }
    if bar {
        // The whole range (`read_span` or more, checked above) is in one
        // arena, so every byte the shader reads is.
        let at =
            crate::vram::bar_home_address(sub.range.start, sub.range.end).ok_or(Reject::Arena)?;
        let from = at.wrapping_sub(delta);
        // The shader loads whole words.
        if from % 4 != 0 {
            return Err(Reject::Shape);
        }
        return Ok(GpuSrc {
            tiled: Tiled::Arena(from),
            params,
            mips: false,
        });
    }
    let src = ring
        .take(Direction::Up, bytes.next_multiple_of(4), STAGE_ALIGN)
        .map_err(|_| Reject::Ring)?;
    Ok(GpuSrc {
        tiled: Tiled::Piece {
            src,
            bytes: bytes as usize,
            delta,
        },
        params,
        mips: false,
    })
}

/// A LINEAR class B subresource staged raw (with the switch on): the
/// title's rows as they are, `pitch` apart, copied out of the section pages
/// into the up piece in one pass (the fused hash rides along), and the image
/// copy reads them with this buffer row length (texels). No detile pass and
/// no scratch. `None` (the CPU path): not LINEAR, a rectangle, 3D, or a
/// range that is not where the layout puts the subresource or too short for
/// its rows.
fn linear_raw_rows(shape: &Shape, src_address: u64, job: &Job) -> Option<u32> {
    let layout = &shape.layout;
    let sub = &job.sub;
    if layout.desc.swizzle != formats::Swizzle::LINEAR
        || job.rect.is_some()
        || sub.depth != 1
        || sub.rows == 0
    {
        return None;
    }
    let m = layout.mips.get(sub.mip as usize)?;
    let pitch = u64::from(m.pitch) * u64::from(layout.desc.element_bytes);
    if pitch < sub.row_bytes {
        return None;
    }
    let delta = sub.range.start.checked_sub(src_address)?;
    let len = sub.range.end.checked_sub(sub.range.start)?;
    let first = layout.offset(sub.mip, 0, 0, sub.layer).ok()?;
    let need = (sub.rows - 1) * pitch + sub.row_bytes;
    if delta != first || len < need {
        return None;
    }
    // In texels (a block format's row of blocks is `block` texels high and
    // wide); at least the image's width.
    let texels = m.pitch.checked_mul(layout.desc.block)?;
    (texels >= sub.extent.width).then_some(texels)
}

/// Gives back the raw pieces of a call that failed before recording.
fn cancel_gpu(ring: &crate::mem::staging::StagingRing, gpu: &[Option<GpuSrc>]) {
    let tickets: Vec<Ticket> = gpu.iter().flatten().filter_map(GpuSrc::ticket).collect();
    if !tickets.is_empty() {
        ring.cancel(&tickets);
    }
}

/// Detiles `subresources` of `t` from title memory into the staging ring and
/// records the copies into `cb`. An `Exhausted` ring returns the
/// subresources not done, for the next submission.
///
/// The caller guarantees `cb` is recording, outside a render pass (the
/// release's prelude command buffer). The copies are made visible to every
/// later command by one barrier at the end of this call. Each ring ticket
/// taken is pushed onto `tickets`; the caller commits them at the release
/// epoch (`MemRelease::after`).
///
/// **Where the bytes are read.** Class B source bytes (title addresses in
/// the engine's page-table window) are read only through
/// `engine.with_page_bytes`, never at title addresses: this runs inside the
/// release under the submitter's lock, where a fault on a card-owned page
/// would deadlock. Class A and C bytes stay at the address. A subresource
/// touching a card-owned class B page (owner not CPU) is returned as not
/// done and counted: the card-side copy is WP-11b.
///
/// **Barriers.** When anything is staged: one barrier before the copies
/// (all commands' writes → transfer writes, whose execution dependency orders
/// the copies after earlier work on the queue that may still read the image:
/// write-after-read) and one after (transfer writes → every later command).
pub fn record_upload(
    d: &ash::Device,
    cb: vk::CommandBuffer,
    ring: &crate::mem::staging::StagingRing,
    engine: &victory_mem::Engine,
    t: &Texture,
    subresources: &[u32],
    tickets: &mut Vec<crate::mem::staging::Ticket>,
) -> Result<Vec<u32>> {
    record_upload_ring(d, cb, ring, engine, t, subresources, tickets).map(|u| u.not_done)
}

/// What [`record_upload_ring`] left: the subresources not done, and whether
/// this call's own ring take was refused for room (WP-M23b: the release
/// hook's walk stops on it; other users' refusals of the ring don't count).
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Uploaded {
    pub not_done: Vec<u32>,
    pub ring_full: bool,
}

/// CPU/staging work for one texture's upload, ready to emit into a command
/// buffer via [`emit_uploads`]. Contains no `vk::CommandBuffer` state and is
/// `Send`, so multiple textures can be staged and detiled in parallel before
/// recording a single batched barrier + copy sequence.
pub struct PreparedUpload {
    image: vk::Image,
    format: vk::Format,
    jobs: Vec<Job>,
    staged: Vec<Staged>,
    /// Per job: its raw piece when the card detiles it ([`GpuSrc`]); empty
    /// when no job is.
    gpu: Vec<Option<GpuSrc>>,
    /// Per job: its rows copied on the card from a BAR arena ([`BarCopy`]);
    /// empty when no job is.
    bar: Vec<Option<BarCopy>>,
    pub not_done: Vec<u32>,
    pub ring_full: bool,
    /// `(subresource, digest)` content hashes ([`stripe_hash`]) of the
    /// jobs this call stages, when `prev_hashes` was given: the bytes the
    /// image holds for them once the copy runs.
    pub new_hashes: Vec<(u32, u64)>,
    /// Source bytes skipped because the subresource's content hash matched
    /// the previously uploaded bytes.
    pub hash_skipped_bytes: u64,
    /// The subresources skipped for that reason (neither staged nor in
    /// `not_done`): the image already holds their bytes.
    pub hash_skipped: Vec<u32>,
    /// With [`HashPlan::stripes`] or [`HashPlan::keep`]: the stripe hashes
    /// of the subresources in `new_hashes` (the image's once the copy runs).
    pub stripe_hashes: Vec<(u32, Vec<u64>)>,
    /// Of `hash_skipped`, those found by their copy ([`HashMode::Fused`] /
    /// [`HashMode::CopyOnly`]): ring pieces taken and given back.
    pub skipped_after_copy: u32,
    /// [`Narrow`] subresources hashed: the bytes read for them, and their
    /// whole size (what a whole hash would have read).
    pub narrow_bytes: u64,
    pub narrow_full_bytes: u64,
    /// vk-dirty-stripe-upload ([`partial`]): subresources staged in part
    /// (only their changed rectangles), and the staged bytes that saved.
    pub partial_subs: u32,
    pub partial_saved_bytes: u64,
    /// Changed subresources that could have gone in part but went whole
    /// (too much of them changed, or too many rectangles).
    pub partial_dense: u32,
}

impl PreparedUpload {
    /// Cancels any ring pieces held by this prepared upload if it will not be
    /// emitted.
    pub fn cancel(self, ring: &crate::mem::staging::StagingRing) {
        cancel(ring, &self.staged);
        cancel_gpu(ring, &self.gpu);
    }

    /// A prepared upload of `t` that stages nothing (no ring, no engine):
    /// what a test card's `prepare_upload` answers. [`emit_uploads`] records
    /// nothing for it.
    #[doc(hidden)]
    pub fn unstaged(
        t: &Texture,
        not_done: Vec<u32>,
        new_hashes: Vec<(u32, u64)>,
        hash_skipped: Vec<u32>,
        hash_skipped_bytes: u64,
    ) -> PreparedUpload {
        PreparedUpload {
            image: t.image,
            format: t.format,
            jobs: Vec::new(),
            staged: Vec::new(),
            gpu: Vec::new(),
            bar: Vec::new(),
            not_done,
            ring_full: false,
            new_hashes,
            hash_skipped_bytes,
            hash_skipped,
            stripe_hashes: Vec::new(),
            skipped_after_copy: 0,
            narrow_bytes: 0,
            narrow_full_bytes: 0,
            partial_subs: 0,
            partial_saved_bytes: 0,
            partial_dense: 0,
        }
    }

    /// Result summary matching [`record_upload_ring`].
    pub fn uploaded(&self) -> Uploaded {
        Uploaded {
            not_done: self.not_done.clone(),
            ring_full: self.ring_full,
        }
    }
}

/// Phase 1 of [`record_upload_ring`]: resolves pages, takes staging ring space,
/// copies title bytes, and runs the CPU detile. Touches no `vk::CommandBuffer`,
/// so callers may run this in parallel across distinct textures and then call
/// [`emit_uploads`] once.
pub fn prepare_upload_ring(
    ring: &crate::mem::staging::StagingRing,
    engine: &victory_mem::Engine,
    t: &Texture,
    subresources: &[u32],
) -> Result<PreparedUpload> {
    prepare_upload_ring_hashed(ring, engine, t, subresources, None)
}

/// How a prepared upload hashes its subresources (vk-reup-killer, 12-09;
/// the hash itself: [`stripe_hash`]). Every mode skips a subresource whose
/// digest is in [`HashPlan::prev`] (the image already holds those bytes),
/// and returns the digests of what it stages ([`PreparedUpload::new_hashes`]).
/// The modes differ only in when the title's bytes are read for the hash.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HashMode {
    /// Hash every subresource before any ring space is taken: a match
    /// costs one read and nothing else. For a texture whose last hashed
    /// re-upload skipped.
    First,
    /// Hash while copying: a subresource whose bytes are copied anyway (raw
    /// into a GPU-detile piece, or a class B source into the scratch) is
    /// hashed by that copy (one read for both); one detiled on the CPU
    /// straight from title memory (class A) is hashed first. A match found
    /// by the copy is skipped after it (its ring pieces given back). For a
    /// texture whose last hashed re-upload missed: its bytes are read once,
    /// not twice.
    Fused,
    /// Hash only what a copy reads anyway (no read of its own at all); a
    /// subresource with no copy gets no hash. A match is skipped as in
    /// `Fused`. For a texture's first upload: its hashes let the first
    /// re-upload of unchanged bytes skip.
    CopyOnly,
}

/// What [`prepare_upload_ring_planned`] compares with, and how it hashes.
#[derive(Clone, Copy, Debug)]
pub struct HashPlan<'a> {
    /// `(subresource, digest)` of the bytes the image holds.
    pub prev: &'a [(u32, u64)],
    pub mode: HashMode,
    /// Also return the stripe hashes of every subresource hashed
    /// ([`PreparedUpload::stripe_hashes`]; diagnostics).
    pub stripes: bool,
    /// Return the stripe hashes of every subresource hashed, for the caller
    /// to keep with the image ([`Narrow`]).
    pub keep: bool,
    /// [`HashMode::First`] only: subresources hashed only where they may
    /// have changed ([`Narrow`]).
    pub narrow: &'a [Narrow],
    /// vk-dirty-stripe-upload: `(subresource, stripe hashes)` of the bytes
    /// the image holds ([`partial`]; `VICTORY_VK_PARTIAL_UPLOAD=0`: ignored).
    /// A changed subresource listed here is hashed before staging (in any
    /// mode), and only its changed rectangles are staged. Used only where
    /// the stripes combine to that subresource's digest in `prev`.
    pub prev_stripes: &'a [(u32, Vec<u64>)],
}

impl HashPlan<'_> {
    fn holds(&self, index: u32, digest: u64) -> bool {
        self.prev.iter().any(|&(i, d)| i == index && d == digest)
    }

    /// The stripe hashes of `index` (over `range`) the image holds: listed,
    /// the right count, and combining to its digest in `prev`.
    fn stripes_of(&self, index: u32, range: Range) -> Option<&[u64]> {
        // BCPack direct (off by default): a subresource's bytes may come
        // from the decoder's slab; it always goes whole.
        if self.prev_stripes.is_empty() || !partial::on() || crate::produced::direct_on() {
            return None;
        }
        let len = range.end - range.start;
        if len < partial::MIN_BYTES {
            return None;
        }
        let (_, s) = self.prev_stripes.iter().find(|(i, _)| *i == index)?;
        (s.len() == stripe_hash::stripe_count(range)
            && self.holds(index, stripe_hash::combine(len, s.iter().copied())))
        .then_some(&s[..])
    }

    fn has(&self, index: u32) -> bool {
        self.prev.iter().any(|&(i, _)| i == index)
    }
}

/// vk-reup-narrow (12-09): a subresource whose title bytes can differ from
/// the image's last upload of them only inside `dirty`, with that upload's
/// stripe hashes (`stripes`, one per 64 KiB stripe, [`stripe_hash`]).
///
/// Run 1827: superseded textures that live heap slots name (no longer let
/// go stale, 21e31b532) were marked dirty about once a frame by sparse
/// title writes (one or two 4 KiB guard units of 16 MiB), and every mark
/// hashed the whole subresource to find it unchanged: 13-18 GB a 10 s pan.
/// The guard says where bytes can have changed: a fault reports its whole
/// unit, a remap or first-use mark its range, and nothing else changes a
/// guarded source's bytes. So the digest is rebuilt from the kept stripe
/// hashes with only the stripes over `dirty` read again, which is the
/// digest a whole hash would give unless a byte outside `dirty` changed
/// with no mark, and then the whole-subresource rule (marks name the
/// subresources to upload) would miss it too.
///
/// The caller passes one only when every mark since the image's last
/// upload of the subresource reached this upload as a range; a
/// subresource asked whole (pending, deferred, revived, a first upload)
/// is hashed whole.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Narrow {
    pub index: u32,
    pub stripes: Vec<u64>,
    pub dirty: Vec<Range>,
}

/// [`Narrow`]'s digest: `prev` (the kept stripe hashes, one per stripe)
/// with the stripes that meet `dirty` hashed again. `n` stripes; `va(i)` is
/// stripe `i`'s title range, `at(i)` where its bytes can be read. `None`
/// when `prev` is not `n` long (another cut). Returns the digest, the new
/// stripe hashes (in `out`) and the bytes read.
///
/// # Safety
/// Every `at(i)` of a stripe that meets `dirty` is readable for its length
/// for the whole call, and nothing writes it meanwhile.
pub unsafe fn narrow_digest(
    len: u64,
    n: usize,
    prev: &[u64],
    dirty: &[Range],
    va: impl Fn(usize) -> (u64, u64),
    at: impl Fn(usize) -> (usize, usize) + Sync,
    out: &mut Vec<u64>,
) -> Option<(u64, u64)> {
    if prev.len() != n {
        return None;
    }
    let idx: Vec<usize> = (0..n)
        .filter(|&i| {
            let (s, e) = va(i);
            dirty.iter().any(|r| r.start < e && s < r.end)
        })
        .collect();
    let mut fresh = Vec::new();
    // SAFETY: the caller's contract, for the stripes that meet `dirty`.
    unsafe { hash_stripes(idx.len(), |k| at(idx[k]), &mut fresh) };
    out.clear();
    out.extend_from_slice(prev);
    let mut bytes = 0u64;
    for (k, &i) in idx.iter().enumerate() {
        out[i] = fresh[k];
        bytes += at(i).1 as u64;
    }
    Some((stripe_hash::combine(len, out.iter().copied()), bytes))
}

/// [`prepare_upload_ring`] with the re-upload content-hash skip, hashing
/// first ([`HashMode::First`]) when `prev_hashes` is given.
pub fn prepare_upload_ring_hashed(
    ring: &crate::mem::staging::StagingRing,
    engine: &victory_mem::Engine,
    t: &Texture,
    subresources: &[u32],
    prev_hashes: Option<&[(u32, u64)]>,
) -> Result<PreparedUpload> {
    prepare_upload_ring_planned(
        ring,
        engine,
        false,
        t,
        subresources,
        prev_hashes.map(|prev| HashPlan {
            prev,
            mode: HashMode::First,
            stripes: false,
            keep: false,
            narrow: &[],
            prev_stripes: &[],
        }),
    )
}

/// The subresources asked that the image holds, each once, in the order
/// asked (ascending ids, the usual case, need no set).
fn asked_of(t: &Texture, subresources: &[u32]) -> Vec<u32> {
    if subresources.windows(2).all(|w| w[0] < w[1]) {
        return subresources
            .iter()
            .copied()
            .filter(|&i| t.holds(i))
            .collect();
    }
    let mut seen = HashSet::with_capacity(subresources.len());
    subresources
        .iter()
        .copied()
        .filter(|i| seen.insert(*i) && t.holds(*i))
        .collect()
}

/// Every mapped page of the jobs' pieces once: virtual pages ascending and
/// their physical pages (no map, no per-job vectors).
fn job_pages(jobs: &[Job]) -> (Vec<u64>, Vec<PhysPage>) {
    let mut v: Vec<(u64, PhysPage)> = jobs
        .iter()
        .flat_map(|j| j.pieces.iter())
        .filter_map(|p| p.phys.map(|phys| (p.va, phys)))
        .collect();
    v.sort_unstable_by_key(|&(va, _)| va);
    v.dedup_by_key(|&mut (va, _)| va);
    v.into_iter().unzip()
}

use stripe_hash::stripe_at;

/// Hashes `n` stripes, `at(i)` giving stripe `i`'s `(address, len)`, into
/// `out` (cleared first): on several threads when there are 16 or more
/// (1 MiB and up; twice the pool's width from 8 threads up), as the old hash
/// did, one more thread past 6 for every 4 stripes (`cpu::par_threads`).
///
/// # Safety
/// Every `at(i)` is readable for its length for the whole call, and nothing
/// writes it meanwhile.
unsafe fn hash_stripes(n: usize, at: impl Fn(usize) -> (usize, usize) + Sync, out: &mut Vec<u64>) {
    out.clear();
    out.resize(n, 0);
    let width = victory_mem::cpu::threads(victory_mem::cpu::Pool::TexPar);
    if n >= 16.max(2 * width) {
        let h_ptr = out.as_mut_ptr() as usize;
        par_or_inline(victory_mem::cpu::par_threads(n, 4, width), |tid, nt| {
            for i in tid * n / nt..(tid + 1) * n / nt {
                let (addr, len) = at(i);
                // SAFETY: the caller's contract.
                let s = unsafe { std::slice::from_raw_parts(addr as *const u8, len) };
                // SAFETY: disjoint `i` per thread, inside `out`.
                unsafe { *(h_ptr as *mut u64).add(i) = stripe_hash::hash(s) };
            }
        });
    } else {
        for (i, h) in out.iter_mut().enumerate() {
            let (addr, len) = at(i);
            // SAFETY: the caller's contract.
            *h = stripe_hash::hash(unsafe { std::slice::from_raw_parts(addr as *const u8, len) });
        }
    }
}

/// A class A subresource's digest, read at its title address.
///
/// # Safety
/// `range` is class A (or C) title memory readable at its own address.
unsafe fn class_a_digest(range: Range, out: &mut Vec<u64>) -> u64 {
    // SAFETY: the caller's contract.
    unsafe { class_a_digest_in(range, Rebase::NONE, out) }
}

/// [`class_a_digest`] of subresource `index` (its title `range`), read in
/// `wc`'s scratch when there is one (copied there first, once).
///
/// # Safety
/// As [`class_a_digest`].
unsafe fn class_a_digest_wc(
    wc: &mut Option<WcCopy>,
    index: u32,
    range: Range,
    out: &mut Vec<u64>,
) -> u64 {
    if let Some(w) = wc.as_mut()
        && w.ensure(index, range)
    {
        // SAFETY: the scratch holds the subresource's bytes (`ensure`).
        return unsafe { class_a_digest_in(range, w.rebase(), out) };
    }
    // SAFETY: the caller's contract.
    unsafe { class_a_digest(range, out) }
}

/// [`class_a_digest`] with the bytes read where `at` puts them (Wave 40-5:
/// the scratch a [`WcCopy`] made): the stripes are cut at the title
/// addresses all the same, so the digest and the stripe hashes are the
/// title's.
///
/// # Safety
/// `at.at(va)` is readable for every byte `va` of `range`, and nothing
/// writes it meanwhile.
unsafe fn class_a_digest_in(range: Range, at: Rebase, out: &mut Vec<u64>) -> u64 {
    let n = stripe_hash::stripe_count(range);
    // SAFETY: the caller's contract; every stripe is inside `range`.
    unsafe {
        hash_stripes(
            n,
            |i| {
                let (a, l) = stripe_at(range, i);
                (at.at(a), l)
            },
            out,
        )
    };
    stripe_hash::combine(range.end - range.start, out.iter().copied())
}

/// `move_pieces` into the scratch or a GPU piece, one job's pieces (no
/// per-job vector), optionally hashing each piece as it is copied (a piece
/// is a stripe). `None` if a page's section is gone or a piece lies outside
/// `dst` (that piece is skipped; the upload fails as a whole).
fn copy_job_pieces(
    ptrs: &[Option<std::ptr::NonNull<u8>>],
    vas: &[u64],
    pieces: &[Piece],
    base: u64,
    dst: &mut [u8],
    hashes: Option<&mut Vec<u64>>,
) -> bool {
    let mut whole = true;
    let mut hashes = hashes;
    if let Some(h) = hashes.as_deref_mut() {
        h.clear();
    }
    for p in pieces {
        let len = p.to - p.from;
        let at = (p.va + p.from as u64).wrapping_sub(base) as usize;
        let ptr = vas
            .binary_search(&p.va)
            .ok()
            .and_then(|k| ptrs.get(k).copied().flatten());
        let (Some(ptr), true) = (ptr, at.checked_add(len).is_some_and(|e| e <= dst.len())) else {
            whole = false;
            continue;
        };
        // SAFETY: `PageBytes` keeps `PAGE` bytes from `ptr` readable for the
        // call this runs in and `from + len <= PAGE`; `at + len` is inside
        // `dst`; different allocations.
        unsafe {
            let page = ptr.as_ptr().add(p.from);
            let mine = dst.as_mut_ptr().add(at);
            match hashes.as_deref_mut() {
                Some(h) => h.push(stripe_hash::copy_hash(mine, page, len)),
                None => victory_mem::fast_copy::copy_fast_avx2(mine, page, len),
            }
        }
    }
    whole
}

/// Title bytes `at..at + len` of a class B source copied out of its section
/// pages (`ptrs` in the order of `vas`, ascending page addresses) into
/// `dst` (exactly `len` bytes). False if a page is missing or `dst` is not
/// there (nothing more is copied).
fn copy_span_from_pages(
    ptrs: &[Option<std::ptr::NonNull<u8>>],
    vas: &[u64],
    at: u64,
    len: usize,
    dst: Option<&mut [u8]>,
) -> bool {
    let Some(dst) = dst.filter(|d| d.len() == len) else {
        return false;
    };
    let mut done = 0usize;
    while done < len {
        let va = at + done as u64;
        let page = va & !(PAGE - 1);
        let from = (va - page) as usize;
        let n = (PAGE as usize - from).min(len - done);
        let Some(ptr) = vas
            .binary_search(&page)
            .ok()
            .and_then(|k| ptrs.get(k).copied().flatten())
        else {
            return false;
        };
        // SAFETY: `PageBytes` keeps `PAGE` bytes from `ptr` readable for the
        // call this runs in, `from + n <= PAGE`; `done + n <= len` of `dst`;
        // different allocations.
        unsafe {
            victory_mem::fast_copy::copy_fast_avx2(
                dst.as_mut_ptr().add(done),
                ptr.as_ptr().add(from),
                n,
            )
        };
        done += n;
    }
    true
}

/// [`prepare_upload_ring`] with the re-upload content-hash skip as `plan`
/// asks ([`HashMode`]); `None`: no hashing. Class C sources (card memory
/// seen through the BAR) are never hashed.
///
/// `use_gpu_detile` ([`gpu_detile_ready`] for the device whose command
/// buffer [`emit_uploads`] records into): a class B or C subresource the
/// shader can address is detiled on the card ([`class_b_gpu_detile_on`],
/// [`class_c_gpu_detile_on`]).
pub fn prepare_upload_ring_planned(
    ring: &crate::mem::staging::StagingRing,
    engine: &victory_mem::Engine,
    use_gpu_detile: bool,
    t: &Texture,
    subresources: &[u32],
    plan: Option<HashPlan<'_>>,
) -> Result<PreparedUpload> {
    // W42-2 (F0): the call's steps ([`PREP_SPLIT`]).
    let t_start = std::time::Instant::now();
    let Some(src) = &t.desc.source else {
        return Err(Error::Other(format!(
            "texture {:?} has no title source to upload",
            t.id
        )));
    };
    // A subresource below `first_level` is not in the image (WP-20b): done,
    // nothing recorded (its title bytes are uploaded when the level grows in).
    let asked = asked_of(t, subresources);
    if asked.is_empty() {
        return Ok(PreparedUpload::unstaged(
            t,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            0,
        ));
    }
    // Wave 17B: a depth or stencil upload is a graphics queue's: in the
    // compute timeline's prelude (`async_compute`) it is left for a later
    // release, as any other not-done subresource.
    if compute_prelude()
        && image_aspect(t.format)
            .intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
    {
        NOT_DONE_COMPUTE_DEPTH.fetch_add(asked.len() as u64, Ordering::Relaxed);
        return Ok(PreparedUpload::unstaged(
            t,
            asked,
            Vec::new(),
            Vec::new(),
            0,
        ));
    }
    let shape = shape(t, src)?;
    let class_b = match source_at(engine, src.address) {
        SourceAt::Pages => true,
        SourceAt::InPlace => false,
        SourceAt::Homeless => {
            NOT_DONE_HOMELESS.fetch_add(asked.len() as u64, Ordering::Relaxed);
            return Ok(PreparedUpload::unstaged(
                t,
                asked,
                Vec::new(),
                Vec::new(),
                0,
            ));
        }
    };

    // Which can be read now: a class B subresource on a page the card owns
    // (or with nothing mapped) is left for a later call.
    let mut jobs = Vec::with_capacity(asked.len());
    for &index in &asked {
        let sub = sub_of(t, src, &shape, index)?;
        let pieces = if class_b {
            let pieces = pieces(engine, sub.range)?;
            if pieces.iter().any(|p| p.phys.is_none()) {
                NOT_DONE_UNMAPPED.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            let on_card = |p: &Piece| {
                p.phys
                    .is_some_and(|ph| engine.owners.owner(ph) != Owner::Cpu)
            };
            if pieces.iter().any(on_card) {
                NOT_DONE_CARD_OWNED.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            pieces
        } else {
            Vec::new()
        };
        jobs.push(Job::whole(index, sub, pieces));
    }

    let is_bar = !class_b && engine.home_class(src.address) == Some(victory_mem::Class::CardArena);
    let mips_bda = (!class_b && !is_bar && mips_gpu_detile_on())
        .then_some(src.source_bda)
        .flatten();
    // Class C: no hashing (its bytes are read across the bus; unchanged).
    let plan = plan.filter(|_| !is_bar && !jobs.is_empty());
    let mut lap = PrepLap::start(
        if class_b {
            1
        } else if is_bar {
            2
        } else {
            0
        },
        t_start,
    );
    lap.lap(PREP_RESOLVE);
    // Wave 40-5: a class A source the CPU reads uncached, copied into the
    // scratch as its bytes are first needed (hash or detile). Skip the
    // `VirtualQuery` probe for zero-copy `mips` slabs (they are host-cached
    // and detiled on the GPU).
    let mut wc = if class_b
        || is_bar
        || jobs.is_empty()
        || (use_gpu_detile && mips_bda.is_some() && plan.is_none())
    {
        None
    } else {
        WcCopy::for_source(
            src.address,
            shape.layout.size,
            jobs.iter().map(|j| j.sub.range),
        )
    };
    lap.lap(PREP_QUERY);
    // W43: class A title ranges this call read in full (whole-subresource
    // hashes), so known committed for its "all committed?" check below.
    let mut read_whole: Vec<Range> = Vec::new();
    let mut hash_skipped: Vec<u32> = Vec::new();
    let mut hash_skipped_bytes = 0u64;
    let mut new_hashes: Vec<(u32, u64)> = Vec::new();
    let mut stripe_hashes: Vec<(u32, Vec<u64>)> = Vec::new();
    // One buffer of stripe hashes for the whole call.
    let mut buf: Vec<u64> = Vec::new();

    // Hashed before any ring space is taken: every job (`First`), or (any
    // mode; vk-dirty-stripe-upload) a job whose stripe hashes the image
    // holds, so that only its changed rectangles are staged. Unchanged ones
    // are skipped before allocating staging ring space or doing any GPU
    // work.
    let pre: Vec<bool> = match plan {
        Some(p) if p.mode == HashMode::First => vec![true; jobs.len()],
        Some(p) => jobs
            .iter()
            .map(|j| p.stripes_of(j.index, j.sub.range).is_some())
            .collect(),
        None => Vec::new(),
    };
    let (mut partial_subs, mut partial_saved, mut partial_dense) = (0u32, 0u64, 0u32);
    let mut narrow_bytes = 0u64;
    let mut narrow_full_bytes = 0u64;
    if let Some(p) = plan.filter(|_| pre.iter().any(|&b| b)) {
        let mut digests: Vec<Option<u64>> = vec![None; jobs.len()];
        let mut keep_stripes: Vec<Option<Vec<u64>>> = vec![None; jobs.len()];
        let want = p.stripes || p.keep;
        // The stripes are kept for the caller, or to find what changed.
        let keep = |job: &Job| want || p.stripes_of(job.index, job.sub.range).is_some();
        // vk-reup-narrow: the [`Narrow`] one of a job, when the image has a
        // digest of it to compare with.
        let narrow_of = |job: &Job| {
            p.narrow
                .iter()
                .find(|n| n.index == job.index)
                .filter(|_| p.has(job.index))
        };
        if class_b {
            let (vas, pages) = job_pages(&jobs);
            // `(address, len)` of one job's pieces (one vector for the call).
            let mut slices: Vec<(usize, usize)> = Vec::new();
            engine.with_page_bytes(&pages, &mut |ptrs| {
                for (ji, job) in jobs.iter().enumerate().filter(|(ji, _)| pre[*ji]) {
                    slices.clear();
                    let mut whole = true;
                    for p in &job.pieces {
                        let ptr = vas
                            .binary_search(&p.va)
                            .ok()
                            .and_then(|k| ptrs.get(k).copied().flatten());
                        let Some(ptr) = ptr else {
                            whole = false;
                            break;
                        };
                        slices.push((ptr.as_ptr() as usize + p.from, p.to - p.from));
                    }
                    if !whole {
                        continue;
                    }
                    let sl = &slices;
                    let len = job.sub.range.end - job.sub.range.start;
                    // A piece is a stripe (cut at the 64 KiB pages).
                    let narrowed = narrow_of(job).and_then(|nw| {
                        let pc = &job.pieces;
                        // SAFETY: as below, for the pieces read.
                        let r = unsafe {
                            narrow_digest(
                                len,
                                sl.len(),
                                &nw.stripes,
                                &nw.dirty,
                                |i| (pc[i].va + pc[i].from as u64, pc[i].va + pc[i].to as u64),
                                |i| sl[i],
                                &mut buf,
                            )
                        };
                        r.map(|(d, b)| {
                            narrow_bytes += b;
                            narrow_full_bytes += len;
                            d
                        })
                    });
                    digests[ji] = Some(match narrowed {
                        Some(d) => d,
                        None => {
                            // SAFETY: `PageBytes` keeps every piece's page
                            // readable for this call (all of them present:
                            // checked above).
                            unsafe { hash_stripes(sl.len(), |i| sl[i], &mut buf) };
                            stripe_hash::combine(len, buf.iter().copied())
                        }
                    });
                    if keep(job) {
                        keep_stripes[ji] = Some(buf.clone());
                    }
                }
            });
        } else {
            for (ji, job) in jobs.iter().enumerate().filter(|(ji, _)| pre[*ji]) {
                let range = job.sub.range;
                let len = range.end - range.start;
                let narrowed = narrow_of(job).and_then(|nw| {
                    // SAFETY: class A title memory at its own address.
                    let r = unsafe {
                        narrow_digest(
                            len,
                            stripe_hash::stripe_count(range),
                            &nw.stripes,
                            &nw.dirty,
                            |i| {
                                let (a, l) = stripe_at(range, i);
                                (a, a + l as u64)
                            },
                            |i| {
                                let (a, l) = stripe_at(range, i);
                                (a as usize, l)
                            },
                            &mut buf,
                        )
                    };
                    r.map(|(d, b)| {
                        narrow_bytes += b;
                        narrow_full_bytes += len;
                        d
                    })
                });
                digests[ji] = Some(match narrowed {
                    Some(d) => d,
                    None => {
                        // SAFETY: class A title memory at its own address.
                        let d = unsafe { class_a_digest_wc(&mut wc, job.index, range, &mut buf) };
                        // Every byte of `range` read (a narrowed digest
                        // reads only the dirty stripes: not counted).
                        read_whole.push(range);
                        d
                    }
                });
                if keep(job) {
                    keep_stripes[ji] = Some(buf.clone());
                }
            }
        }
        let mut kept = Vec::with_capacity(jobs.len());
        for ((mut job, digest), stripes) in jobs.into_iter().zip(digests).zip(keep_stripes) {
            let Some(d) = digest else {
                kept.push(job);
                continue;
            };
            if p.holds(job.index, d) {
                hash_skipped.push(job.index);
                hash_skipped_bytes += job.sub.bytes();
                continue;
            }
            new_hashes.push((job.index, d));
            job.prehashed = true;
            // vk-dirty-stripe-upload: in part, the rectangles over the
            // stripes that changed, when the image holds the old stripes
            // and the mip is a block grid.
            let rects = stripes.as_deref().and_then(|now| {
                let old = p.stripes_of(job.index, job.sub.range)?;
                let src_rel = job.sub.range.start.checked_sub(src.address)?;
                let len = job.sub.range.end - job.sub.range.start;
                let g =
                    partial::Geometry::of(&shape.layout, job.sub.mip, job.sub.layer, src_rel, len)?;
                Some(partial::dirty_rects(&g, job.sub.range, old, now).map(|r| (r, g)))
            });
            if want && let Some(s) = stripes {
                stripe_hashes.push((job.index, s));
            }
            match rects {
                // Only padding changed (no texel reads it): whole, as before.
                Some(Some((rs, _))) if rs.is_empty() => kept.push(job),
                Some(Some((rs, g))) => {
                    // One job a rectangle, consecutive; the first keeps the
                    // pieces (class B: the call's page list is every job's).
                    let mut pieces = std::mem::take(&mut job.pieces);
                    for r in rs {
                        kept.push(Job {
                            index: job.index,
                            sub: job.sub,
                            pieces: std::mem::take(&mut pieces),
                            rect: Some((r, g)),
                            prehashed: true,
                            raw_rows: None,
                            padded_rows: None,
                        });
                    }
                }
                Some(None) => {
                    partial_dense += 1;
                    kept.push(job);
                }
                None => kept.push(job),
            }
        }
        jobs = kept;
        if jobs.is_empty() {
            lap.lap(PREP_HASH);
            hash_skipped.sort_unstable();
            let not_done = asked
                .into_iter()
                .filter(|i| hash_skipped.binary_search(i).is_err())
                .collect();
            let mut out =
                PreparedUpload::unstaged(t, not_done, Vec::new(), hash_skipped, hash_skipped_bytes);
            out.stripe_hashes = stripe_hashes;
            out.narrow_bytes = narrow_bytes;
            out.narrow_full_bytes = narrow_full_bytes;
            out.partial_dense = partial_dense;
            return Ok(out);
        }
    }
    lap.lap(PREP_HASH);
    // `Fused` / `CopyOnly`: hashed by the copy below.
    let fuse = plan.filter(|p| p.mode != HashMode::First);

    // Ring space, in order, until it runs out. A class B job the card
    // detiles ([`class_b_gpu_detile_on`]) also takes a raw piece for the
    // tiled bytes; `staged[i]` stays the linear piece the image copy reads,
    // whichever side detiled it. The card's linear piece is on the card
    // (`Direction::Card`, `staging::detile_vram`): only the shader writes it
    // and only the image copy reads it. A card refusal falls back to an up
    // piece. A class C job ([`class_c_gpu_detile_on`]) takes no raw piece:
    // the shader reads its BAR arena.
    let gpu_on = use_gpu_detile
        && if class_b {
            class_b_gpu_detile_on()
        } else if is_bar {
            class_c_gpu_detile_on() && crate::vram::class_c_card_read()
        } else {
            mips_bda.is_some()
        };
    let ways = if is_bar {
        &CLASS_C_WAYS
    } else if mips_bda.is_some() {
        &MIPS_WAYS
    } else {
        &CARD_WAYS
    };
    let mut staged: Vec<Staged> = Vec::with_capacity(jobs.len());
    let mut gpu: Vec<Option<GpuSrc>> = Vec::with_capacity(if gpu_on { jobs.len() } else { 0 });
    let mut ring_full = false;
    let card = crate::mem::staging::detile_vram();
    for job in &mut jobs {
        // LINEAR: staged raw, no dispatch (the copy applies the pitch).
        job.raw_rows = if gpu_on && class_b {
            linear_raw_rows(&shape, src.address, job)
        } else {
            None
        };
        // Class C LINEAR rows go by `BarCopy` (copied on the card).
        let bar_linear = is_bar && shape.layout.desc.swizzle == formats::Swizzle::LINEAR;
        let g = if gpu_on && job.raw_rows.is_none() && !bar_linear {
            match gpu_source(ring, &shape, src.address, job, is_bar, mips_bda) {
                Ok(g) => {
                    ways[0].fetch_add(1, Ordering::Relaxed);
                    Some(g)
                }
                Err(why) => {
                    ways[why as usize].fetch_add(1, Ordering::Relaxed);
                    if mips_bda.is_none() {
                        say_reject(why, &shape, src.address, job, is_bar);
                    }
                    None
                }
            }
        } else {
            None
        };
        if job.raw_rows.is_some() || (gpu_on && bar_linear) {
            ways[1].fetch_add(1, Ordering::Relaxed);
        }
        // Bytes from one of its rows to the next in the piece, when padded
        // (elements of 1 or 2 bytes, a texel each).
        let padded = g
            .as_ref()
            .map(|g| u64::from(g.params.pitch_bytes))
            .filter(|&p| job.rect.is_none() && p != job.sub.row_bytes);
        job.padded_rows = padded.map(|p| (p / u64::from(shape.layout.desc.element_bytes)) as u32);
        let linear_len = padded.map_or(job.bytes(), |p| p * job.sub.rows);
        let on_card = if card && g.is_some() {
            ring.take(Direction::Card, linear_len, STAGE_ALIGN).ok()
        } else {
            None
        };
        // A raw linear piece holds the subresource's whole title range.
        let up_len = match job.raw_rows {
            Some(_) => job.sub.range.end - job.sub.range.start,
            None => linear_len,
        };
        let linear = match on_card {
            Some(s) => Ok(s),
            None => ring.take(Direction::Up, up_len, STAGE_ALIGN),
        };
        match linear {
            Ok(s) => {
                staged.push(s);
                if gpu_on {
                    gpu.push(g);
                }
            }
            Err(Error::Exhausted(_)) => {
                cancel_gpu(ring, std::slice::from_ref(&g));
                ring_full = true;
                break;
            }
            Err(e) => {
                cancel_gpu(ring, std::slice::from_ref(&g));
                cancel(ring, &staged);
                cancel_gpu(ring, &gpu);
                return Err(e);
            }
        }
    }
    // A partial subresource is all its rectangles or none: one the ring cut
    // through gives back the pieces of those it got (it is not done; the
    // image keeps its old bytes and digests there).
    let mut keep = staged.len();
    if keep < jobs.len() && keep > 0 && jobs[keep].index == jobs[keep - 1].index {
        let cut = jobs[keep].index;
        while keep > 0 && jobs[keep - 1].index == cut {
            keep -= 1;
        }
        cancel(ring, &staged[keep..]);
        staged.truncate(keep);
        if gpu_on {
            cancel_gpu(ring, &gpu[keep..]);
            gpu.truncate(keep);
        }
    }
    jobs.truncate(staged.len());
    lap.lap(PREP_RING);
    let gpu_of = |ji: usize| gpu.get(ji).and_then(Option::as_ref);
    // A job the CPU detiles: not on the card and not staged raw.
    let any_cpu = (0..jobs.len()).any(|ji| gpu_of(ji).is_none() && jobs[ji].raw_rows.is_none());
    // Class C jobs whose rows the card copies out of the BAR arena (below).
    let mut bar: Vec<Option<BarCopy>> = Vec::new();
    // The digest each job's copy (or, `Fused`, its own read) found, and
    // with it whether the job is skipped after all (decided before any
    // CPU detile).
    let mut fused: Vec<Option<u64>> = vec![None; jobs.len()];
    let mut fused_stripes: Vec<Option<Vec<u64>>> = vec![None; jobs.len()];
    let mut skip: Vec<bool> = vec![false; jobs.len()];
    let want_stripes = fuse.is_some_and(|p| p.stripes || p.keep);
    let decide = |fused: &[Option<u64>], skip: &mut [bool]| {
        if let Some(p) = fuse {
            for (ji, job) in jobs.iter().enumerate() {
                skip[ji] = fused[ji].is_some_and(|d| p.holds(job.index, d));
            }
        }
    };

    // The title's bytes: detiled straight into the slabs on the CPU, or
    // (class B on the card) copied raw into the jobs' raw pieces.
    let size = shape.layout.size;
    let detiled = if class_b {
        let (vas, pages) = job_pages(&jobs);
        // Only the CPU jobs need the whole-texture scratch.
        with_scratch(if any_cpu { size as usize } else { 0 }, |scratch| {
            let mut whole = true;
            engine.with_page_bytes(&pages, &mut |ptrs| {
                for (ji, job) in jobs.iter().enumerate() {
                    let g = gpu_of(ji);
                    // A rectangle: only its blocks, into its raw piece (card)
                    // or the scratch at their texture offsets (CPU). Hashed
                    // before staging.
                    if let Some((r, geo)) = &job.rect {
                        let mip_at = job.sub.range.start;
                        let mut raw_at = 0usize;
                        for (o, len) in r.segments(geo) {
                            let len = len as usize;
                            whole &= match g {
                                // SAFETY: the piece is ours (`GpuSrc::raw`),
                                // `raw_bytes` long: the segments' sum.
                                Some(g) => {
                                    copy_span_from_pages(ptrs, &vas, mip_at + o, len, unsafe {
                                        g.raw().get_mut(raw_at..raw_at + len)
                                    })
                                }
                                None => {
                                    let at = (mip_at + o - src.address) as usize;
                                    copy_span_from_pages(
                                        ptrs,
                                        &vas,
                                        mip_at + o,
                                        len,
                                        scratch.get_mut(at..at + len),
                                    )
                                }
                            };
                            raw_at += len;
                        }
                        continue;
                    }
                    let hashes = if fuse.is_some() && !job.prehashed {
                        Some(&mut buf)
                    } else {
                        None
                    };
                    let ok = match g {
                        // LINEAR, staged raw: in order into its own staged
                        // piece (the copy reads it with the title's pitch).
                        None if job.raw_rows.is_some() => {
                            let s = &staged[ji];
                            let len = (job.sub.range.end - job.sub.range.start) as usize;
                            // SAFETY: an up piece of the range's length
                            // (taken for it above), ours until its ticket is
                            // committed and its epoch passes.
                            let dst = unsafe { std::slice::from_raw_parts_mut(s.ptr, len) };
                            copy_job_pieces(
                                ptrs,
                                &vas,
                                &job.pieces,
                                job.sub.range.start,
                                dst,
                                hashes,
                            )
                        }
                        // In order into the raw piece (the fused hash rides
                        // along). SAFETY: the piece is ours (`GpuSrc::raw`),
                        // the subresource's bytes long; its pieces start at
                        // `range.start`.
                        Some(g) => copy_job_pieces(
                            ptrs,
                            &vas,
                            &job.pieces,
                            job.sub.range.start,
                            unsafe { g.raw() },
                            hashes,
                        ),
                        None => {
                            copy_job_pieces(ptrs, &vas, &job.pieces, src.address, scratch, hashes)
                        }
                    };
                    whole &= ok;
                    if ok && fuse.is_some() && !job.prehashed {
                        let len = job.sub.range.end - job.sub.range.start;
                        fused[ji] = Some(stripe_hash::combine(len, buf.iter().copied()));
                        if want_stripes {
                            fused_stripes[ji] = Some(buf.clone());
                        }
                    }
                }
            });
            if !whole {
                return Err(Error::Other(
                    "a title page vanished during an upload".into(),
                ));
            }
            decide(&fused, &mut skip);
            // A job the card detiles is left for its dispatch; one staged
            // raw is done.
            let cpu_skip: Vec<bool> = skip
                .iter()
                .enumerate()
                .map(|(ji, &s)| s || gpu_of(ji).is_some() || jobs[ji].raw_rows.is_some())
                .collect();
            detile_all(&shape, scratch, &jobs, &staged, &cpu_skip)
        })
    } else if is_bar {
        // Class C: card memory seen through the BAR. Scattered CPU loads
        // there run far below 44 MB/s (main 12-04, run 1295: the submit
        // thread sat in `detile` over a class C source until the title's
        // heartbeat fired). Copy the bytes out in bulk with streaming loads
        // first, then detile from RAM.
        //
        // Only for what the card cannot detile where it is
        // ([`class_c_gpu_detile_on`]; `CLASS_C_WAYS` says why).
        //
        // T3.2 (`vram::class_c_card_read`, on): a job reads only its own
        // subresource's bytes (as class B's pieces), not the whole texture.
        let copy = crate::vram::class_c_card_read();
        // A LINEAR subresource: its rows are copied on the card from the
        // arena's buffer ([`BarCopy`]), not read on the CPU (a 4 MiB glyph
        // cache read at ~100 MB/s is ~40 ms).
        if copy {
            bar = jobs
                .iter()
                .map(|job| bar_copy(&shape.layout, src.address, &job.sub))
                .collect();
        }
        let on_card = |ji: usize| bar.get(ji).is_some_and(Option::is_some) || gpu_of(ji).is_some();
        let cpu_jobs = (0..jobs.len()).filter(|&ji| !on_card(ji)).count();
        let any_cpu = cpu_jobs > 0;
        CLASS_C_CPU_SUBS.fetch_add(cpu_jobs as u64, Ordering::Relaxed);
        let cpu_skip: Vec<bool> = (0..jobs.len()).map(|ji| skip[ji] || on_card(ji)).collect();
        with_scratch(if any_cpu { size as usize } else { 0 }, |scratch| {
            if any_cpu && copy {
                for (job, _) in jobs
                    .iter()
                    .enumerate()
                    .filter(|(ji, _)| !on_card(*ji))
                    .map(|(ji, job)| (job, ji))
                {
                    let off = job.sub.range.start.saturating_sub(src.address);
                    let len =
                        (job.sub.range.end - job.sub.range.start).min(size.saturating_sub(off));
                    if len == 0 {
                        continue;
                    }
                    // SAFETY: class C title memory at its own address, the
                    // subresource's bytes inside the texture's `size`;
                    // `scratch` is `size` bytes, written at the same offset.
                    unsafe {
                        crate::mem::bar::read_bar(
                            scratch.as_mut_ptr().add(off as usize),
                            job.sub.range.start as usize as *const u8,
                            len as usize,
                        )
                    };
                    BAR_READ_BYTES.fetch_add(len, Ordering::Relaxed);
                    crate::vram::CLASS_C_CPU_BYTES.fetch_add(len, Ordering::Relaxed);
                }
            } else if any_cpu {
                // SAFETY: class C title memory at its own address, `size`
                // bytes of the texture it is; `scratch` is `size` bytes.
                unsafe {
                    crate::mem::bar::read_bar(
                        scratch.as_mut_ptr(),
                        src.address as usize as *const u8,
                        size as usize,
                    )
                };
                BAR_READ_BYTES.fetch_add(size, Ordering::Relaxed);
                crate::vram::CLASS_C_CPU_BYTES.fetch_add(size, Ordering::Relaxed);
            }
            detile_all(&shape, scratch, &jobs, &staged, &cpu_skip)
        })
    } else {
        for (ji, job) in jobs.iter().enumerate() {
            // A rectangle is detiled from title memory below.
            if job.rect.is_some() {
                continue;
            }
            // Detiled from title memory on the CPU: no copy to hash in.
            // `Fused` reads it for the hash first; `CopyOnly` doesn't.
            if !job.prehashed && fuse.is_some_and(|p| p.mode == HashMode::Fused) {
                // SAFETY: class A title memory at its own address.
                fused[ji] =
                    Some(unsafe { class_a_digest_wc(&mut wc, job.index, job.sub.range, &mut buf) });
                read_whole.push(job.sub.range);
            } else {
                continue;
            }
            if want_stripes && fused[ji].is_some() {
                fused_stripes[ji] = Some(buf.clone());
            }
        }
        decide(&fused, &mut skip);
        let cpu_skip: Vec<bool> = skip
            .iter()
            .enumerate()
            .map(|(ji, &s)| s || gpu_of(ji).is_some())
            .collect();
        if src.source_bda.is_some() {
            let fb = cpu_skip.iter().filter(|&&s| !s).count() as u64;
            if fb > 0 {
                MIPS_CPU_FALLBACK_SUBS.fetch_add(fb, Ordering::Relaxed);
                MIPS_CPU_FALLBACK_SUBS_ALL.fetch_add(fb, Ordering::Relaxed);
            }
        }
        // W43: timed apart ([`PREP_QUERY`]); the hashes above stay detile.
        let from = if any_cpu {
            lap.lap(PREP_DETILE);
            let from = commit::class_a_source(src.address, size, &read_whole, wc.is_none());
            lap.lap(PREP_QUERY);
            from
        } else {
            commit::Source::Title
        };
        if matches!(from, commit::Source::None) {
            // Main 12-12 (runs 2182 and a launcher run: the detile read past
            // a small class A block at 0x100000000 into reserved or unmapped
            // memory): a texture whose bytes are not all committed is not
            // read; its image keeps what it had.
            UNREADABLE_SOURCES.fetch_add(1, Ordering::Relaxed);
            let n = UNREADABLE_LOGGED.fetch_add(1, Ordering::Relaxed);
            if n < 8 {
                tracing::warn!(
                    address = format_args!("{:#x}", src.address),
                    size,
                    "vk: a class A texture whose bytes are not all committed: not uploaded"
                );
            }
            // Every subresource as a match: its ring pieces go back and
            // nothing is recorded (below).
            skip.iter_mut().for_each(|s| *s = true);
            Ok(())
        } else if let commit::Source::Copy(c) = &from {
            detile_all(&shape, c.bytes(), &jobs, &staged, &cpu_skip)
        } else if any_cpu {
            // Wave 40-5: what is detiled is copied into the scratch first
            // (once): whole subresources, or a rectangle's blocks.
            let in_scratch = wc.as_mut().is_some_and(|w| {
                jobs.iter()
                    .zip(&cpu_skip)
                    .filter(|(_, sk)| !**sk)
                    .all(|(job, _)| match &job.rect {
                        Some((r, geo)) if !w.has(job.index) => r
                            .segments(geo)
                            .all(|(o, len)| w.copy_span(job.sub.range.start + o, len as usize)),
                        _ => w.ensure(job.index, job.sub.range),
                    })
            });
            match wc.as_ref().filter(|w| in_scratch && w.taken()) {
                Some(w) => detile_all(&shape, w.bytes(), &jobs, &staged, &cpu_skip),
                None => {
                    // SAFETY: class A title memory at its own address (the
                    // module's contract), `size` bytes of the texture it is,
                    // all committed (checked above).
                    let tiled = unsafe { title_bytes(src.address, size) };
                    detile_all(&shape, tiled, &jobs, &staged, &cpu_skip)
                }
            }
        } else {
            Ok(())
        }
    };
    lap.lap(PREP_DETILE);
    if let Err(e) = detiled {
        cancel(ring, &staged);
        cancel_gpu(ring, &gpu);
        return Err(e);
    }

    // A match the copy found: its ring pieces go back, nothing is recorded.
    let mut skipped_after_copy = 0u32;
    if skip.iter().any(|&s| s) {
        let mut back: Vec<Ticket> = Vec::new();
        let (mut j2, mut s2) = (
            Vec::with_capacity(jobs.len()),
            Vec::with_capacity(jobs.len()),
        );
        let mut f2 = Vec::with_capacity(jobs.len());
        let mut fs2 = Vec::with_capacity(jobs.len());
        let keep_bar = !bar.is_empty();
        let mut bar_in = std::mem::take(&mut bar).into_iter();
        let keep_gpu = !gpu.is_empty();
        let mut gpu_in = std::mem::take(&mut gpu).into_iter();
        for (((job, s), (f, fs)), sk) in jobs
            .into_iter()
            .zip(staged)
            .zip(fused.into_iter().zip(fused_stripes))
            .zip(skip)
        {
            let b = if keep_bar {
                bar_in.next().flatten()
            } else {
                None
            };
            let g = if keep_gpu {
                gpu_in.next().flatten()
            } else {
                None
            };
            if sk {
                back.push(s.ticket);
                back.extend(g.as_ref().and_then(GpuSrc::ticket));
                hash_skipped.push(job.index);
                hash_skipped_bytes += job.sub.bytes();
                skipped_after_copy += 1;
                continue;
            }
            j2.push(job);
            s2.push(s);
            f2.push(f);
            fs2.push(fs);
            if keep_bar {
                bar.push(b);
            }
            if keep_gpu {
                gpu.push(g);
            }
        }
        ring.cancel(&back);
        jobs = j2;
        staged = s2;
        fused = f2;
        fused_stripes = fs2;
    }
    for ((job, f), fs) in jobs.iter().zip(&fused).zip(fused_stripes) {
        if let Some(d) = f {
            new_hashes.push((job.index, *d));
            if let Some(s) = fs {
                stripe_hashes.push((job.index, s));
            }
        }
    }

    // Only return hashes for jobs that actually fit in the staging ring.
    let mut done: Vec<u32> = jobs.iter().map(|j| j.index).collect();
    done.sort_unstable();
    new_hashes.retain(|(idx, _)| done.binary_search(idx).is_ok());
    stripe_hashes.retain(|(idx, _)| done.binary_search(idx).is_ok());
    hash_skipped.sort_unstable();
    let not_done = asked
        .into_iter()
        .filter(|i| done.binary_search(i).is_err() && hash_skipped.binary_search(i).is_err())
        .collect();
    // What the partial ones that are staged saved.
    let mut last = None;
    for job in &jobs {
        if job.rect.is_none() {
            continue;
        }
        if last != Some(job.index) {
            last = Some(job.index);
            partial_subs += 1;
            partial_saved += job.sub.bytes();
        }
        partial_saved = partial_saved.saturating_sub(job.bytes());
    }
    Ok(PreparedUpload {
        image: t.image,
        format: t.format,
        jobs,
        staged,
        gpu,
        bar,
        not_done,
        ring_full,
        new_hashes,
        hash_skipped_bytes,
        hash_skipped,
        stripe_hashes,
        skipped_after_copy,
        narrow_bytes,
        narrow_full_bytes,
        partial_subs,
        partial_saved_bytes: partial_saved,
        partial_dense,
    })
}

/// Phase 2 of [`record_upload_ring`]: records one pre-copy barrier, all
/// `cmd_copy_buffer_to_image2` calls, and one post-copy barrier for a batch of
/// distinct textures.
pub fn emit_uploads(
    d: &ash::Device,
    cb: vk::CommandBuffer,
    batch: &[PreparedUpload],
    tickets: &mut Vec<crate::mem::staging::Ticket>,
) {
    // Jobs the card detiles: their dispatches first (raw piece or BAR arena
    // -> linear piece), then one compute -> copy barrier. The raw pieces' and
    // the arena's host writes are visible to the card at the submission.
    let any_gpu = batch.iter().any(|p| p.gpu.iter().any(Option::is_some));
    if any_gpu {
        // Prepared with `gpu_detile_ready(d)`, so the pipeline is there; a
        // job with no pipeline would copy unwritten rows, so it is checked.
        let det = detiler_for(d).expect("a GPU detile job prepared without the pipeline");
        // A slab's device address asked of the driver once a call (a
        // batch's pieces sit in a handful of slabs), not twice a job.
        let mut known: Vec<(vk::Buffer, u64)> = Vec::new();
        let mut address = |b: vk::Buffer| {
            if let Some(&(_, a)) = known.iter().find(|(k, _)| *k == b) {
                return a;
            }
            // SAFETY: a staging slab, made with `SHADER_DEVICE_ADDRESS`.
            let a = unsafe {
                d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(b))
            };
            known.push((b, a));
            a
        };
        // Class B, class C, mips `source_bda`.
        let (mut bytes, mut subs) = ([0u64; 3], [0u64; 3]);
        if batch
            .iter()
            .flat_map(|p| p.gpu.iter().flatten())
            .any(|g| matches!(g.tiled, Tiled::Arena(_)) && !g.mips)
        {
            // A Class C BAR arena is card memory that earlier work on this
            // queue may have written, by a copy or a shader (`MEMORY_WRITE` of
            // all commands is every such write). Host-written mips slabs and
            // raw pieces need no pre-barrier: `vkQueueSubmit2` makes host
            // writes before it visible to the whole submission. Later writes
            // wait for the dispatches through the chain of barriers below,
            // whose last one is to all commands.
            let before = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ)];
            // SAFETY: recording into `cb` outside a pass.
            unsafe {
                d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&before))
            };
        }
        // One bind for every dispatch below (nothing else is recorded
        // between them). SAFETY: recording into `cb` outside a pass.
        unsafe { det.bind(d, cb) };
        for p in batch {
            for (job, (s, g)) in p.jobs.iter().zip(p.staged.iter().zip(&p.gpu)) {
                let Some(g) = g else { continue };
                let (from, class) = match &g.tiled {
                    Tiled::Piece { src, delta, .. } => {
                        ((address(src.buffer) + src.offset).wrapping_sub(*delta), 0)
                    }
                    Tiled::Arena(from) if g.mips => (*from, 2),
                    Tiled::Arena(from) => (*from, 1),
                };
                let to = address(s.buffer) + s.offset;
                // SAFETY: recording into `cb` outside a pass; the pieces
                // are in slabs that live until the submission's epoch passes
                // (their tickets go to the caller below), an arena until
                // every epoch reserved when it goes has passed, and a mips
                // slab block until `finish_round` waits for `e_copy` (or
                // `Retire` after `e_copy`); the raw piece, arena, or mips
                // block holds the span the shader reads (`gpu_source`: at
                // least `read_span` bytes from the subresource's first), the
                // linear piece the rows it writes (`pitch_bytes` apart, a
                // multiple of 4); the pipeline is bound above.
                unsafe { det.dispatch_bda_bound(d, cb, &g.params, from, to) };
                bytes[class] += job.bytes();
                subs[class] += 1;
            }
            tickets.extend(p.gpu.iter().flatten().filter_map(GpuSrc::ticket));
        }
        let compute_done = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
        // SAFETY: recording into `cb`.
        unsafe {
            d.cmd_pipeline_barrier2(
                cb,
                &vk::DependencyInfo::default().memory_barriers(&compute_done),
            )
        };
        GPU_DETILE_SUBS.fetch_add(subs[0], Ordering::Relaxed);
        GPU_DETILE_BYTES.fetch_add(bytes[0], Ordering::Relaxed);
        crate::vram::CLASS_C_CARD_SUBS.fetch_add(subs[1], Ordering::Relaxed);
        CLASS_C_CARD_BYTES.fetch_add(bytes[1], Ordering::Relaxed);
        MIPS_GPU_DETILE_SUBS.fetch_add(subs[2], Ordering::Relaxed);
        MIPS_GPU_DETILE_BYTES.fetch_add(bytes[2], Ordering::Relaxed);
        MIPS_GPU_DETILE_SUBS_ALL.fetch_add(subs[2], Ordering::Relaxed);
        MIPS_GPU_DETILE_BYTES_ALL.fetch_add(bytes[2], Ordering::Relaxed);
        GPU_DETILE_SUBS_ALL.fetch_add(subs[0] + subs[1] + subs[2], Ordering::Relaxed);
        GPU_DETILE_BYTES_ALL.fetch_add(bytes[0] + bytes[1] + bytes[2], Ordering::Relaxed);
    }
    let any_staged = batch.iter().any(|p| !p.staged.is_empty());
    if any_staged {
        // Write-after-read: earlier work on this queue may still be sampling
        // the images the copies overwrite, and submission order alone doesn't
        // wait for it.
        let before = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE)];
        // SAFETY: recording into `cb`.
        unsafe {
            d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&before))
        };
        // LINEAR class C rows out of the BAR arena into their pieces
        // ([`BarCopy`]), before the image copies read the pieces. Those the
        // image copies take from the arena themselves need none.
        let mut bar_subs = 0u64;
        for p in batch {
            for ((job, s), b) in p.jobs.iter().zip(&p.staged).zip(&p.bar) {
                let Some(b) = b else { continue };
                if b.texels.is_some() {
                    BAR_DIRECT_SUBS.fetch_add(1, Ordering::Relaxed);
                    BAR_COPY_SUBS.fetch_add(1, Ordering::Relaxed);
                    BAR_COPY_BYTES.fetch_add(job.sub.row_bytes * job.sub.rows, Ordering::Relaxed);
                    continue;
                }
                let regions = bar_regions(b, job.sub.row_bytes, job.sub.rows, s.offset);
                // SAFETY: recording into `cb` outside a pass; the arena's
                // buffer lives as long as the process (`vram::bar_home_add`),
                // the piece until the submission's epoch passes.
                unsafe { d.cmd_copy_buffer(cb, b.buffer, s.buffer, &regions) };
                bar_subs += 1;
                BAR_COPY_BYTES.fetch_add(job.sub.row_bytes * job.sub.rows, Ordering::Relaxed);
            }
        }
        if bar_subs > 0 {
            BAR_COPY_SUBS.fetch_add(bar_subs, Ordering::Relaxed);
            let copied = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
            // SAFETY: recording into `cb`.
            unsafe {
                d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&copied))
            };
        }
        for p in batch {
            if p.staged.is_empty() {
                continue;
            }
            let aspect = image_aspect(p.format);
            // Wave 17B: never a depth copy on a compute-only family's
            // command buffer (prepared outside `compute_prelude`).
            if aspect.intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
                && crate::device::cq::is_compute(cb)
            {
                NOT_DONE_COMPUTE_DEPTH.fetch_add(1, Ordering::Relaxed);
                tickets.extend(p.staged.iter().map(|s| s.ticket));
                continue;
            }
            // Where job `x`'s bytes are: its piece, or the BAR arena.
            let arena = |x: usize| {
                let b = p.bar.get(x)?.as_ref()?;
                Some((b, b.texels?))
            };
            let buffer_of = |x: usize| arena(x).map_or(p.staged[x].buffer, |(b, _)| b.buffer);
            let region_of = |x: usize| match arena(x) {
                Some((b, texels)) => p.jobs[x]
                    .sub
                    .region(b.first, aspect)
                    .buffer_row_length(texels),
                None => p.jobs[x].region(p.staged[x].offset, aspect),
            };
            let mut k = 0;
            while k < p.staged.len() {
                let buffer = buffer_of(k);
                let mut j = k;
                while j < p.staged.len() && buffer_of(j) == buffer {
                    j += 1;
                }
                let regions: Vec<_> = (k..j).map(region_of).collect();
                let info = vk::CopyBufferToImageInfo2::default()
                    .src_buffer(buffer)
                    .dst_image(p.image)
                    .dst_image_layout(vk::ImageLayout::GENERAL)
                    .regions(&regions);
                // SAFETY: `cb` is recording outside a pass (the caller's
                // contract); the slab and the image are alive until the submission
                // that carries the tickets has run, the arena's buffer as long
                // as the process (`vram::bar_home_add`).
                unsafe { d.cmd_copy_buffer_to_image2(cb, &info) };
                k = j;
            }
            tickets.extend(p.staged.iter().map(|s| s.ticket));
        }
        let barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
        // SAFETY: recording into `cb`.
        unsafe {
            d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&barrier))
        };
    }
}

/// [`record_upload`], also saying whether the ring ran out in this call.
pub fn record_upload_ring(
    d: &ash::Device,
    cb: vk::CommandBuffer,
    ring: &crate::mem::staging::StagingRing,
    engine: &victory_mem::Engine,
    t: &Texture,
    subresources: &[u32],
    tickets: &mut Vec<crate::mem::staging::Ticket>,
) -> Result<Uploaded> {
    let prepared =
        prepare_upload_ring_planned(ring, engine, gpu_detile_ready(d), t, subresources, None)?;
    emit_uploads(d, cb, std::slice::from_ref(&prepared), tickets);
    Ok(prepared.uploaded())
}

/// Which of `subresources` (title numbering) of `t` have a 64 KiB page of their
/// title bytes with nothing mapped now (WP-M20b). Only a class B source has
/// such; anything else (class A or C, homeless, no source, an error) answers
/// none. Lock-free reads of the page table. For the caller of
/// [`record_upload`] that got these back as not done: an unmapped one needs no
/// retry (xmem's map of its pages marks the texture again), a card-owned one
/// does (its pages come back to the CPU with no map event). A subresource
/// mapped by the time this looks is not reported (kept for the retry), which
/// is safe: the map's mark comes after the map.
pub fn unmapped_subresources(
    engine: &victory_mem::Engine,
    t: &Texture,
    subresources: &[u32],
) -> Vec<u32> {
    let Some(src) = &t.desc.source else {
        return Vec::new();
    };
    if source_at(engine, src.address) != SourceAt::Pages {
        return Vec::new();
    }
    let Ok(shape) = shape(t, src) else {
        return Vec::new();
    };
    subresources
        .iter()
        .copied()
        .filter(|&i| {
            sub_of(t, src, &shape, i)
                .and_then(|sub| pieces(engine, sub.range))
                .is_ok_and(|ps| ps.iter().any(|p| p.phys.is_none()))
        })
        .collect()
}

/// Whether `t`'s source lies inside the page table's window with no home
/// ([`SourceAt::Homeless`]). Lock-free, so the release hook can park
/// homeless retries out of its hot `pending` walk until a dirty mark or
/// periodic recheck sees the source homed again.
pub fn is_source_homeless(engine: &victory_mem::Engine, t: &Texture) -> bool {
    let Some(src) = &t.desc.source else {
        return false;
    };
    source_at(engine, src.address) == SourceAt::Homeless
}

/// Gives back ring space taken for a call that failed before recording.
fn cancel(ring: &crate::mem::staging::StagingRing, staged: &[Staged]) {
    let tickets: Vec<Ticket> = staged.iter().map(|s| s.ticket).collect();
    ring.cancel(&tickets);
}

/// Detiles each job's subresource from `tiled` (the whole texture, as the
/// layout reads it) into its staged piece.
fn detile_all(
    shape: &Shape,
    tiled: &[u8],
    jobs: &[Job],
    staged: &[Staged],
    skip: &[bool],
) -> Result<()> {
    for ((job, s), _) in jobs.iter().zip(staged).zip(skip).filter(|(_, sk)| !**sk) {
        let sub = &job.sub;
        // SAFETY: `s` is a ring piece of `sub.bytes()` bytes that nothing
        // else touches until its ticket is committed and its epoch passes.
        let linear = unsafe { std::slice::from_raw_parts_mut(s.ptr, s.len as usize) };
        // A rectangle: only it (its blocks are in `tiled`: the title, or
        // the scratch they were copied into).
        if let Some((r, _)) = &job.rect {
            partial::detile_rect(&shape.layout, tiled, sub.mip, sub.layer, r, linear).map_err(
                |e| {
                    Error::Other(format!(
                        "detile of a rectangle of subresource {}: {e:?}",
                        job.index
                    ))
                },
            )?;
            continue;
        }
        shape
            .layout
            .detile(
                tiled,
                sub.mip,
                sub.layer,
                linear,
                sub.row_bytes as usize,
                (sub.row_bytes * sub.rows) as usize,
            )
            .map_err(|e| Error::Other(format!("detile of subresource {}: {e:?}", job.index)))?;
    }
    Ok(())
}

/// A readback in flight: where its bytes land, and the subresource. It owns
/// its down-ring ticket (uncommitted): end it with [`finish_readback`] or
/// [`cancel_readback`] or [`abandon_readback`], or the piece stays taken for
/// good. Dropping one unended is counted ([`leaked_readbacks`]) and, in a
/// debug build, panics (`debug_assert!`), so a glue bug fails a test instead
/// of slowly exhausting the down ring.
#[must_use = "a readback owns ring space: finish_readback, cancel_readback or abandon_readback it"]
pub struct Readback {
    pub staged: crate::mem::staging::Staged,
    pub subresource: u32,
    pub row_pitch: u64,
    /// Set by the calls that end the readback (the ticket is committed or
    /// cancelled); `Drop` checks it.
    done: bool,
}

/// Readbacks dropped without `finish_readback`, `cancel_readback` or
/// `abandon_readback` (each leaked a down-ring piece), since the process began.
static LEAKED_READBACKS: AtomicU64 = AtomicU64::new(0);

/// How many readbacks were dropped unended since the process began.
pub fn leaked_readbacks() -> u64 {
    LEAKED_READBACKS.load(Ordering::Relaxed)
}

impl Drop for Readback {
    fn drop(&mut self) {
        if !self.done {
            LEAKED_READBACKS.fetch_add(1, Ordering::Relaxed);
            // Not while unwinding: a second panic would abort the process
            // and hide the first one.
            debug_assert!(
                std::thread::panicking(),
                "a Readback of subresource {} was dropped without finish_readback, \
                 cancel_readback or abandon_readback: its down-ring piece leaks",
                self.subresource
            );
        }
    }
}

/// Records a readback of one subresource into the down ring. The ticket stays
/// in the returned [`Readback`], not in the recorder (`Recorder::hold` would
/// let the watcher recycle the piece at the list's epoch, before the CPU has
/// read it). When the submission's epoch has passed, the caller re-tiles
/// [`Readback::staged`] into title memory with [`finish_readback`]. If the
/// recording is dropped unsubmitted, use [`cancel_readback`].
pub fn record_readback(
    rec: &mut crate::list::Recorder,
    ring: &crate::mem::staging::StagingRing,
    t: &Texture,
    subresource: u32,
) -> Result<Readback> {
    let Some(src) = &t.desc.source else {
        return Err(Error::Other(format!(
            "texture {:?} has no title source to read back into",
            t.id
        )));
    };
    if !t.holds(subresource) {
        return Err(Error::Other(format!(
            "texture {:?} holds levels {}.. only: subresource {subresource} is not in the image",
            t.id, t.first_level
        )));
    }
    let sub = sub_of(t, src, &shape(t, src)?, subresource)?;
    let staged = ring.take(Direction::Down, sub.bytes(), STAGE_ALIGN)?;
    rec.copy_image_to_buffer(
        staged.buffer,
        t.image,
        &[sub.region(staged.offset, image_aspect(t.format))],
    );
    Ok(Readback {
        staged,
        subresource,
        row_pitch: sub.row_bytes,
        done: false,
    })
}

/// Writes a landed readback into the title's memory (re-tiled as the
/// texture's `Source` says). Class B bytes are written only through
/// `engine.with_page_bytes` (class A and C at the address), and the write is
/// logged as `Producer::Hle` so the pages are pushed back to the card.
///
/// `epoch` is the epoch of the submission that carried the readback: it must
/// have passed (the caller waited for it), or the card may still be writing
/// the piece. The readback's ticket is committed at `epoch` after the bytes
/// are copied out, on success and on error alike, so the next
/// `ring.recycle(done)` with `done` at or past `epoch` frees the piece.
pub fn finish_readback(
    engine: &victory_mem::Engine,
    ring: &crate::mem::staging::StagingRing,
    t: &Texture,
    mut r: Readback,
    epoch: victory_mem::GpuEpoch,
) -> Result<()> {
    let out = copy_out(engine, t, &r);
    ring.commit(&[r.staged.ticket], epoch);
    r.done = true;
    out
}

/// [`finish_readback`]'s copy without ending the readback: for a recording
/// that runs more than once (a title list executed again), whose piece the
/// card writes at every execution. After each execution's epoch has passed,
/// the bytes are written into the title's memory again; the ticket stays in
/// `r`. End it once, when no execution is left to come: [`abandon_readback`]
/// at the latest execution's epoch, or [`cancel_readback`] if it never ran.
pub fn land_readback(engine: &victory_mem::Engine, t: &Texture, r: &Readback) -> Result<()> {
    copy_out(engine, t, r)
}

/// Whether `t`'s readbacks land at the title address itself (class A, class
/// C, memory the engine does not hold): then [`tile_readbacks`] and
/// [`store_tiled`] can split [`land_readback`]'s work, the tiling into a
/// buffer of the caller's and the store into title memory. Elsewhere (class
/// B pages, or nothing there) only [`land_readback`] does it.
pub fn lands_in_place(engine: &victory_mem::Engine, t: &Texture) -> bool {
    t.desc
        .source
        .as_ref()
        .is_some_and(|src| source_at(engine, src.address) == SourceAt::InPlace)
}

/// Byte runs `(offset, len)` from the source address, sorted and merged.
pub type Runs = std::sync::Arc<[(usize, usize)]>;

/// The bytes the tiling of a subresource writes, by shape (computed once a
/// shape: what a tile of zero texels into a buffer of 0xff turns to zero).
type CoverKey = (u32, i32, [u32; 3], u32, u32, u32, u32, Vec<(u64, u64)>, u32);
static COVER: Mutex<Option<std::collections::HashMap<CoverKey, Runs>>> = Mutex::new(None);

fn cover(t: &Texture, src: &Source, shape: &Shape, sub: &Sub, index: u32) -> Result<Runs> {
    let d = &t.desc;
    let key: CoverKey = (
        d.dxgi,
        d.image_type.as_raw(),
        [d.extent.width, d.extent.height, d.extent.depth],
        d.mips,
        d.layers,
        d.samples.as_raw(),
        src.tiling,
        src.subresources.clone(),
        index,
    );
    if let Some(r) = COVER
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&key))
    {
        return Ok(r.clone());
    }
    let size = shape.layout.size as usize;
    let row = sub.row_bytes as usize;
    let depth_pitch = row * sub.rows as usize;
    let linear = vec![0u8; (sub.depth as usize) * depth_pitch];
    let mut tiled = vec![0xffu8; size];
    shape
        .layout
        .tile(&mut tiled, sub.mip, sub.layer, &linear, row, depth_pitch)
        .map_err(|e| Error::Other(format!("tile of subresource {index}: {e:?}")))?;
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < size {
        if tiled[i] != 0 {
            i += 1;
            continue;
        }
        let start = i;
        while i < size && tiled[i] == 0 {
            i += 1;
        }
        runs.push((start, i - start));
    }
    let runs: Runs = runs.into();
    COVER
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(std::collections::HashMap::new)
        .insert(key, runs.clone());
    Ok(runs)
}

/// [`land_readback`] of each of `rs` (readbacks of `t`), into `scratch`
/// instead of title memory: `scratch` becomes the texture's title bytes
/// from its source address (its layout's size), with the readbacks' texels
/// tiled in, and the runs of it they wrote are returned (sorted, merged).
/// The rest of `scratch` is not title memory's: [`store_tiled`] writes only
/// the runs. For a texture that [`lands_in_place`]: the tiling (the slow
/// part) runs before any lock the store needs, and the store is plain
/// sequential copies (write-combined class C memory takes them at speed;
/// the tiling's scattered small stores into it would not).
pub fn tile_readbacks(t: &Texture, rs: &[Readback], scratch: &mut Vec<u8>) -> Result<Runs> {
    let Some(src) = &t.desc.source else {
        return Err(Error::Other(format!(
            "texture {:?} has no title source to write back to",
            t.id
        )));
    };
    let shape = shape(t, src)?;
    let size = shape.layout.size as usize;
    if scratch.len() < size {
        scratch.resize(size, 0);
    }
    let tiled = &mut scratch[..size];
    let mut all: Vec<(usize, usize)> = Vec::new();
    for r in rs {
        let sub = sub_of(t, src, &shape, r.subresource)?;
        let row = r.row_pitch as usize;
        let depth_pitch = row * sub.rows as usize;
        let need =
            (sub.depth - 1) * depth_pitch as u64 + (sub.rows - 1) * r.row_pitch + sub.row_bytes;
        if r.row_pitch < sub.row_bytes || r.staged.len < need {
            return Err(Error::Other(format!(
                "readback of subresource {} is smaller than its rows",
                r.subresource
            )));
        }
        // SAFETY: as in `copy_out`: a piece of the down ring the card has
        // finished writing, not reused until its ticket's epoch has passed.
        let linear = unsafe { std::slice::from_raw_parts(r.staged.ptr, r.staged.len as usize) };
        shape
            .layout
            .tile(tiled, sub.mip, sub.layer, linear, row, depth_pitch)
            .map_err(|e| Error::Other(format!("tile of subresource {}: {e:?}", r.subresource)))?;
        all.extend_from_slice(&cover(t, src, &shape, &sub, r.subresource)?);
    }
    all.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(all.len());
    for (off, len) in all {
        match merged.last_mut() {
            Some((o, l)) if off <= *o + *l => *l = (*l).max(off + len - *o),
            _ => merged.push((off, len)),
        }
    }
    Ok(merged.into())
}

/// Writes the `runs` of `tiled` ([`tile_readbacks`]) into `t`'s title
/// memory at its source address. Only for a texture that
/// [`lands_in_place`]; the caller holds what keeps the allocation there.
pub fn store_tiled(t: &Texture, tiled: &[u8], runs: &[(usize, usize)]) -> Result<()> {
    let Some(src) = &t.desc.source else {
        return Err(Error::Other("no title source".into()));
    };
    for &(off, len) in runs {
        if off + len > tiled.len() {
            return Err(Error::Other("a tiled run past the buffer".into()));
        }
        // SAFETY: class A or C title memory (or memory the engine does not
        // hold) at the texture's own address: `runs` lie inside its
        // layout's size (`tile_readbacks`); the caller's ticket keeps the
        // allocation. As `copy_out`'s in-place tiling, written only by us.
        unsafe {
            std::ptr::copy_nonoverlapping(
                tiled.as_ptr().add(off),
                (src.address as usize + off) as *mut u8,
                len,
            );
        }
    }
    Ok(())
}

/// Gives back the ring space of a readback that is never finished, at once.
/// Only when the card is not going to write the piece: the recording was
/// dropped unsubmitted. For a readback whose list was submitted, use
/// [`abandon_readback`], so the piece is free only after the card is done
/// with it.
pub fn cancel_readback(ring: &crate::mem::staging::StagingRing, mut r: Readback) {
    ring.cancel(&[r.staged.ticket]);
    r.done = true;
}

/// Ends a readback whose list was submitted but whose bytes are not wanted
/// (no copy-out): its ticket is committed at `epoch`, the list's, and the
/// next `ring.recycle(done)` with `done` at or past it frees the piece.
pub fn abandon_readback(
    ring: &crate::mem::staging::StagingRing,
    mut r: Readback,
    epoch: victory_mem::GpuEpoch,
) {
    ring.commit(&[r.staged.ticket], epoch);
    r.done = true;
}

/// The copy of [`finish_readback`]: the landed piece into title memory.
fn copy_out(engine: &victory_mem::Engine, t: &Texture, r: &Readback) -> Result<()> {
    let Some(src) = &t.desc.source else {
        return Err(Error::Other(format!(
            "texture {:?} has no title source to write back to",
            t.id
        )));
    };
    let shape = shape(t, src)?;
    let sub = sub_of(t, src, &shape, r.subresource)?;
    let row = r.row_pitch as usize;
    let depth_pitch = row * sub.rows as usize;
    let need = (sub.depth - 1) * depth_pitch as u64 + (sub.rows - 1) * r.row_pitch + sub.row_bytes;
    if r.row_pitch < sub.row_bytes || r.staged.len < need {
        return Err(Error::Other(format!(
            "readback of subresource {} is smaller than its rows",
            r.subresource
        )));
    }
    // SAFETY: a piece of the down ring of `staged.len` bytes the card has
    // finished writing (the caller waited for its epoch); not reused until
    // its ticket's epoch has passed.
    let linear = unsafe { std::slice::from_raw_parts(r.staged.ptr, r.staged.len as usize) };
    let tile = |tiled: &mut [u8]| {
        shape
            .layout
            .tile(tiled, sub.mip, sub.layer, linear, row, depth_pitch)
            .map_err(|e| Error::Other(format!("tile of subresource {}: {e:?}", r.subresource)))
    };
    let size = shape.layout.size;

    let at = source_at(engine, src.address);
    if at == SourceAt::Homeless {
        // Nothing there to write to: dropped, counted.
        READBACK_HOMELESS.fetch_add(1, Ordering::Relaxed);
        return Ok(());
    }
    if at == SourceAt::InPlace {
        // SAFETY: class A or C title memory at its own address, `size`
        // bytes of the texture, written only by us here (the module's contract).
        let tiled = unsafe {
            std::slice::from_raw_parts_mut(src.address as usize as *mut u8, size as usize)
        };
        return tile(tiled);
    }

    // Class B: read-modify-write of the subresource's own bytes (the padding
    // and the tail mips that share its block keep what the pages hold), all
    // inside one hold on the pages.
    let all = pieces(engine, sub.range)?;
    let mine: Vec<&Piece> = all.iter().filter(|p| p.phys.is_some()).collect();
    let (vas, pages) = distinct_pages(&mine);
    let mut outcome = Ok(());
    let mut whole = true;
    with_scratch(size as usize, |scratch| {
        engine.with_page_bytes(&pages, &mut |ptrs| {
            whole = move_pieces(ptrs, &vas, &mine, src.address, scratch, false);
            outcome = tile(scratch);
            if whole && outcome.is_ok() {
                move_pieces(ptrs, &vas, &mine, src.address, scratch, true);
            }
        });
    });
    outcome?;
    if !whole {
        return Err(Error::Other(
            "a title page vanished during a readback".into(),
        ));
    }
    // Logged after the hold is let go (the log is the engine's).
    let runs: Vec<PhysRange> = mine
        .iter()
        .filter_map(|p| {
            p.phys.map(|page| PhysRange {
                page,
                offset: p.from as u32,
                len: (p.to - p.from) as u32,
            })
        })
        .collect();
    engine.log.record_phys(&runs, Producer::Hle);
    Ok(())
}

#[cfg(test)]
mod tests {
    //! WP-11's tests, written before its body (phase 1). Conventions the tests
    //! rely on, where the module doc leaves room (each is also listed for
    //! vk-mem in the hand-over notes):
    //!
    //! - A class A or C `Source::address` is an address readable and writable
    //!   in this process (title memory is mapped at its own addresses); those
    //!   tests give it a host buffer outside the engine's page-table window.
    //!   A class B one is an address inside the window, mapped to physical
    //!   pages with `engine.map`; it is *not* dereferenceable (a direct read
    //!   faults), and its bytes live in pages a fake `PageBytes` hands out.
    //! - `Source::subresources[i].0` is relative to `Source::address`;
    //!   subresource `i` is `layer * mips + mip`.
    //! - `Source::tiling` is the `victory_formats::texture::Swizzle` number.
    //! - `create` makes every level in `desc.mips` of a texture and reports
    //!   each present to the residency policy (levels on demand are WP-20b),
    //!   and adds `TRANSFER_SRC | TRANSFER_DST` itself or finds them in
    //!   `desc.usage` (the tests pass them).
    //! - A subresource's entry in `Source::subresources` is the whole byte
    //!   extent it owns in title memory: tail mips all own the tail block.

    use std::sync::{Arc, Mutex};

    use victory_formats::texture as formats;
    use victory_mem::engine::PageBytes;
    use victory_mem::resid::ResidencyPolicy;
    use victory_mem::{
        ArenaId, Class, Engine, GpuEpoch, Home, Kind, Owner, PAGE, PhysPage, PhysRange, Range,
        SectionId,
    };

    use super::*;
    use crate::desc::{BufferDesc, Heap, NullKind, SamplerHeap, ViewCache, ViewDesc};
    use crate::list::{CmdArenaPool, Recorded, Recorder, ValueWriter};
    use crate::mem::staging::{Direction, StagingRing, Ticket};
    use crate::submit::Retire;
    use crate::sync::{ConsoleBarrier, Prelude};
    use crate::testkit::Kit;

    fn e(n: u64) -> GpuEpoch {
        GpuEpoch([n, 0, 0])
    }

    /// W42-2 (F0): a call's laps land in its class's steps, and the report
    /// takes them (only this test takes the report; other tests' prepares
    /// may add calls meanwhile, never take them away).
    #[test]
    fn prep_split_counts_a_calls_steps_under_its_class() {
        let start = std::time::Instant::now() - std::time::Duration::from_millis(3);
        let mut lap = PrepLap::start(2, start);
        lap.lap(PREP_RESOLVE);
        std::thread::sleep(std::time::Duration::from_millis(2));
        lap.lap(PREP_QUERY);
        lap.lap(PREP_DETILE);
        let report = take_prep_split_report();
        let at = report.find("C[n=").expect("class C reported");
        let c = &report[at + 2..at + report[at..].find(']').unwrap()];
        let field = |k: &str| -> f64 {
            c.split(' ')
                .find_map(|kv| kv.strip_prefix(k))
                .unwrap()
                .parse()
                .unwrap()
        };
        assert!(field("n=") >= 1.0, "{report}");
        assert!(
            field("r=") >= 2.9,
            "the resolve lap holds the 3 ms before it: {report}"
        );
        // W43: the commit query's own bucket; its ways only under class A.
        assert!(
            field("q=") >= 1.9,
            "the query lap holds the 2 ms before it: {report}"
        );
        assert!(field("d=") >= 0.0, "{report}");
        assert!(!c.contains("qk="), "{report}");
    }

    // ---- CPU: `dirty_subresources` ------------------------------------------

    fn null_place() -> ImagePlace {
        ImagePlace {
            memory: vk::DeviceMemory::null(),
            offset: 0,
            size: 0,
            block: 0,
        }
    }

    fn desc_with(mips: u32, layers: u32, source: Option<Source>) -> TextureDesc {
        TextureDesc {
            dxgi: 28,
            image_type: vk::ImageType::TYPE_2D,
            extent: vk::Extent3D {
                width: 64,
                height: 64,
                depth: 1,
            },
            mips,
            layers,
            samples: vk::SampleCountFlags::TYPE_1,
            usage: vk::ImageUsageFlags::SAMPLED,
            source,
        }
    }

    /// A texture value with null Vulkan handles: all `dirty_subresources` reads
    /// is the source.
    fn cpu_tex(address: u64, mips: u32, layers: u32, subs: &[(u64, u64)]) -> Texture {
        let source = Source {
            address,
            tiling: 0,
            subresources: subs.to_vec(),
            source_bda: None,
        };
        Texture {
            id: TextureId(7),
            image: vk::Image::null(),
            format: vk::Format::R8G8B8A8_UNORM,
            desc: desc_with(mips, layers, Some(source)),
            place: null_place(),
            first_level: 0,
        }
    }

    /// Subresources `[a + from, a + to)` touches.
    fn dirty(t: &Texture, from: u64, to: u64) -> Vec<u32> {
        let a = t.desc.source.as_ref().unwrap().address;
        dirty_subresources(
            t,
            Range {
                start: a + from,
                end: a + to,
            },
        )
    }

    const A: u64 = 0x2_0000_0000;

    /// Two array layers of three mips, the console's way round: in each layer
    /// the tail mip is at offset 0 and mip 0 last, so byte order is the
    /// reverse of subresource order inside a layer. Index = layer * 3 + mip.
    fn array_of_reversed_chains() -> Texture {
        cpu_tex(
            A,
            3,
            2,
            &[
                (0x2_0000, 0x2_0000), // layer 0, mip 0
                (0x1_0000, 0x1_0000), // mip 1
                (0, 0x1_0000),        // mip 2 (the tail)
                (0x6_0000, 0x2_0000), // layer 1, mip 0
                (0x5_0000, 0x1_0000),
                (0x4_0000, 0x1_0000),
            ],
        )
    }

    #[test]
    fn vk_cpu_dirty_bytes_inside_one_subresource_name_only_it() {
        let t = array_of_reversed_chains();
        assert_eq!(
            dirty(&t, 0x1_8000, 0x1_8010),
            vec![1],
            "inside layer 0 mip 1"
        );
        assert_eq!(
            dirty(&t, 0x7_0000, 0x7_0004),
            vec![3],
            "inside layer 1 mip 0"
        );
        assert_eq!(dirty(&t, 0, 1), vec![2], "the first byte of the tail");
        assert_eq!(
            dirty(&t, 0x2_0000, 0x4_0000),
            vec![0],
            "exactly one subresource's bytes"
        );
    }

    #[test]
    fn vk_cpu_dirty_range_spanning_several_lists_them_in_subresource_order() {
        let t = array_of_reversed_chains();
        // Bytes run tail, mip 1, mip 0 (2, 1, 0); the answer is index order.
        assert_eq!(dirty(&t, 0x8000, 0x2_8000), vec![0, 1, 2]);
        // Across the layer boundary: layer 0 mip 0, then layer 1's tail and mip 1.
        assert_eq!(dirty(&t, 0x3_8000, 0x5_8000), vec![0, 4, 5]);
        // The whole texture.
        assert_eq!(
            dirty(&t, 0, 0x8_0000),
            vec![0, 1, 2, 3, 4, 5],
            "every subresource, once each"
        );
        // A range larger than the texture on both sides.
        assert_eq!(dirty(&t, 0, 0x100_0000).len(), 6);
    }

    #[test]
    fn vk_cpu_dirty_range_touching_none_is_empty() {
        let t = cpu_tex(A, 2, 1, &[(0x1000, 0x100), (0x3000, 0x100)]);
        assert!(dirty(&t, 0x2000, 0x2100).is_empty(), "in the gap");
        assert!(dirty(&t, 0x4000, 0x5000).is_empty(), "past the last");
        assert!(dirty(&t, 0, 0x800).is_empty(), "before the first");
        assert!(dirty(&t, 0x1010, 0x1010).is_empty(), "an empty range");
        // Another address range of title memory altogether.
        let far = dirty_subresources(&t, Range::new(0x9_0000_0000, 0x1000));
        assert!(far.is_empty(), "far away");
        let below = dirty_subresources(&t, Range::new(0x1000, 0x1000));
        assert!(below.is_empty(), "offsets are relative to the address");
    }

    #[test]
    fn vk_cpu_dirty_exact_edges_are_not_touches() {
        // Three subresources, the first two adjacent, a gap, the third.
        let t = cpu_tex(
            A,
            3,
            1,
            &[(0x1000, 0x1000), (0x2000, 0x1000), (0x4000, 0x1000)],
        );
        assert!(
            dirty(&t, 0, 0x1000).is_empty(),
            "ends where the first starts"
        );
        assert_eq!(dirty(&t, 0x1000, 0x2000), vec![0], "exactly the first");
        assert!(
            dirty(&t, 0x3000, 0x4000).is_empty(),
            "starts where the second ends, ends where the third starts"
        );
        assert!(
            dirty(&t, 0x5000, 0x6000).is_empty(),
            "starts where the last ends"
        );
        // One byte over each edge does touch.
        assert_eq!(dirty(&t, 0x1fff, 0x2001), vec![0, 1], "one byte each side");
        assert_eq!(
            dirty(&t, 0x2fff, 0x3000),
            vec![1],
            "the last byte of the second"
        );
        assert_eq!(
            dirty(&t, 0x3fff, 0x4001),
            vec![2],
            "the first byte of the third"
        );
        assert_eq!(
            dirty(&t, 0x4fff, 0x5001),
            vec![2],
            "the last byte of the third"
        );
    }

    #[test]
    fn vk_cpu_dirty_has_no_64_subresource_limit() {
        // 130 subresources of 0x100 bytes, back to back from 0x1000.
        let subs: Vec<(u64, u64)> = (0..130).map(|i| (0x1000 + i * 0x100, 0x100)).collect();
        let t = cpu_tex(A, 130, 1, &subs);
        assert_eq!(
            dirty(&t, 0x1000 + 100 * 0x100 + 8, 0x1000 + 100 * 0x100 + 9),
            vec![100]
        );
        let want: Vec<u32> = (63..=70).collect();
        let at = |i: u64| 0x1000 + i * 0x100;
        assert_eq!(
            dirty(&t, at(63) + 0xff, at(70) + 1),
            want,
            "across the 64th"
        );
        assert_eq!(dirty(&t, at(128), at(130)), vec![128, 129]);
        assert_eq!(dirty(&t, 0, 0x10_0000).len(), 130);
    }

    #[test]
    fn vk_cpu_dirty_mips_sharing_bytes_are_all_reported() {
        // Tail mips share one block: three subresources own the same bytes.
        let t = cpu_tex(
            A,
            4,
            1,
            &[(0x1000, 0x4000), (0, 0x1000), (0, 0x1000), (0, 0x1000)],
        );
        assert_eq!(dirty(&t, 0x10, 0x14), vec![1, 2, 3], "the shared block");
        assert_eq!(
            dirty(&t, 0x1000, 0x1004),
            vec![0],
            "the block's end is not a touch"
        );
        assert_eq!(dirty(&t, 0xfff, 0x1001), vec![0, 1, 2, 3]);
    }

    #[test]
    fn vk_cpu_dirty_without_a_source_is_empty() {
        let mut t = cpu_tex(A, 1, 1, &[(0, 0x1000)]);
        t.desc.source = None;
        assert!(dirty_subresources(&t, Range::new(A, 0x1000)).is_empty());
    }

    // ---- GPU: the rig ---------------------------------------------------------

    fn host() -> vk::MemoryPropertyFlags {
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
    }

    fn all_uses() -> vk::ImageUsageFlags {
        vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST
    }

    /// The title's page-table window for the engine.
    const POOL: u64 = 0x40_0000_0000;

    /// What one test needs around the textures: the memory side (arena,
    /// engine, policy, ring), the descriptor side (heap, view cache), the
    /// retire queue and a recorder's world. Submits `Recorded` lists itself
    /// as the list tests do (no `Submitter` yet), committing ring tickets
    /// with epochs of its own.
    struct Rig {
        dir: std::path::PathBuf,
        heap: Heap,
        samplers: SamplerHeap,
        views: ViewCache,
        arena: Arc<Mutex<ImageArena>>,
        prelude: Prelude,
        engine: Engine,
        policy: ResidencyPolicy,
        retired: Retire,
        ring: StagingRing,
        arenas: Arc<CmdArenaPool>,
        writer: Arc<ValueWriter>,
        /// The class B section bytes the engine reads through.
        fake: Arc<FakePages>,
        epoch: std::cell::Cell<u64>,
    }

    /// The title's xmem section 1, faked: `PAGES` pages of host memory (leaked:
    /// tests are short), and a log of every page the engine was asked for.
    struct FakePages {
        base: usize,
        asked: Mutex<Vec<PhysPage>>,
    }

    const PAGES: u32 = 160;

    struct FakeBytes(Arc<FakePages>);

    impl PageBytes for FakeBytes {
        fn with(&self, pages: &[PhysPage], f: &mut dyn FnMut(&[Option<std::ptr::NonNull<u8>>])) {
            self.0.asked.lock().unwrap().extend_from_slice(pages);
            let v: Vec<_> = pages
                .iter()
                .map(|p| {
                    (p.section == SectionId(1) && p.page < PAGES).then(|| {
                        std::ptr::NonNull::new(
                            (self.0.base + p.page as usize * PAGE as usize) as *mut u8,
                        )
                        .unwrap()
                    })
                })
                .collect();
            f(&v)
        }
    }

    fn pg(page: u32) -> PhysPage {
        PhysPage {
            section: SectionId(1),
            page,
        }
    }

    impl FakePages {
        fn new() -> FakePages {
            let mem = vec![0u8; PAGES as usize * PAGE as usize].leak();
            FakePages {
                base: mem.as_mut_ptr() as usize,
                asked: Mutex::new(Vec::new()),
            }
        }

        /// `len` bytes from `at` (section 1's pages are contiguous here).
        fn read(&self, at: u64, len: usize) -> Vec<u8> {
            // SAFETY: inside the leaked buffer (the callers stay under `PAGES`);
            // no engine call is writing it while a test reads.
            unsafe { std::slice::from_raw_parts((self.base + at as usize) as *const u8, len) }
                .to_vec()
        }

        fn write(&self, at: u64, bytes: &[u8]) {
            // SAFETY: as `read`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    (self.base + at as usize) as *mut u8,
                    bytes.len(),
                )
            };
        }

        /// Every page the engine has been asked for so far, sorted, once each.
        fn asked(&self) -> Vec<PhysPage> {
            let mut v = self.asked.lock().unwrap().clone();
            v.sort();
            v.dedup();
            v
        }
    }

    impl Rig {
        fn new(dev: &Device, tag: &str, slab: u64, max_slabs: u32) -> Rig {
            let dir = std::env::temp_dir().join(format!("vk-tex-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let heap = Heap::new(dev, 256).unwrap();
            let samplers = SamplerHeap::new(dev, 16, &dir).unwrap();
            // The pool window is class B; section 1's bytes come from `fake`.
            let engine = Engine::new(Range::new(POOL, 64 << 20));
            engine.edit_ranges(|t| {
                t.insert(
                    Range::new(POOL, 64 << 20),
                    Home {
                        class: Class::Section,
                        kind: Kind::CardOnly,
                        arena: ArenaId(1),
                        offset: 0,
                    },
                )
                .unwrap()
            });
            let fake = Arc::new(FakePages::new());
            engine.set_page_bytes(Box::new(FakeBytes(fake.clone())));
            Rig {
                dir,
                heap,
                samplers,
                views: ViewCache::new(),
                arena: Arc::new(Mutex::new(ImageArena::new(16 << 20))),
                prelude: Prelude::default(),
                engine,
                fake,
                policy: ResidencyPolicy::new(),
                retired: Retire::new(),
                ring: StagingRing::new(dev, slab, max_slabs).unwrap(),
                arenas: Arc::new(CmdArenaPool::new(dev)),
                writer: Arc::new(ValueWriter::new(dev).unwrap()),
                epoch: std::cell::Cell::new(0),
            }
        }

        fn create(&self, dev: &Device, id: u32, desc: &TextureDesc) -> Texture {
            super::create(
                dev,
                &self.arena,
                &self.prelude,
                &self.engine,
                &self.policy,
                TextureId(id),
                desc,
            )
            .unwrap()
        }

        /// Runs the creation prelude (transition to GENERAL, zero fill) on the card.
        fn flush_prelude(&self, dev: &Device) {
            dev.once(|cb| self.prelude.record(&dev.device, cb)).unwrap();
        }

        fn retire(&self, dev: &Device, t: Texture, last: u64) {
            super::retire(
                t,
                dev,
                &self.views,
                &self.heap,
                &self.arena,
                &self.engine,
                &self.policy,
                &self.retired,
                e(last),
            );
        }

        /// Bytes of arena places in use.
        fn in_use(&self) -> u64 {
            self.arena.lock().unwrap().counters().1
        }

        /// A recorder whose first command is a full barrier, so the writes of
        /// every earlier (waited-for) submission are visible to it.
        fn recorder(&self, dev: &Device) -> Box<Recorder> {
            let mut r = Recorder::begin(
                dev,
                &self.arenas,
                &self.writer,
                self.heap.addrs(&self.samplers),
            )
            .unwrap();
            r.barrier(&[ConsoleBarrier::Global {
                sync_before: 0,
                sync_after: 0,
                access_before: 0,
                access_after: 0,
            }]);
            r
        }

        /// Submits the segments in order (their waits are met), waits, hands the
        /// arena back and makes the card's writes visible to the host. Returns
        /// the ring tickets the list held (not yet committed).
        fn run(&self, dev: &Device, rec: Recorded) -> Vec<Ticket> {
            let d = &dev.device;
            let cbs: Vec<_> = rec
                .segments
                .iter()
                .map(|s| vk::CommandBufferSubmitInfo::default().command_buffer(s.cb))
                .collect();
            // SAFETY: recorded, ended command buffers of ours; waited below.
            unsafe {
                let fence = d
                    .create_fence(&vk::FenceCreateInfo::default(), None)
                    .unwrap();
                d.queue_submit2(
                    dev.queue,
                    &[vk::SubmitInfo2::default().command_buffer_infos(&cbs)],
                    fence,
                )
                .unwrap();
                d.wait_for_fences(&[fence], true, u64::MAX).unwrap();
                d.destroy_fence(fence, None);
            }
            let Recorded { staged, arena, .. } = rec;
            self.arenas.give_back(arena);
            dev.once(|cb| dev.host_read_barrier(cb)).unwrap();
            staged
        }

        /// `record_upload` of `subs` into a one-shot command buffer (as the
        /// release's prelude one), run and waited for. Returns what was not
        /// done and the ring tickets taken (not yet committed).
        fn upload(&self, dev: &Device, t: &Texture, subs: &[u32]) -> (Vec<u32>, Vec<Ticket>) {
            let (u, tickets) = self.upload_ring(dev, t, subs);
            (u.not_done, tickets)
        }

        /// [`Rig::upload`] through `record_upload_ring` (WP-M23b's flag).
        fn upload_ring(&self, dev: &Device, t: &Texture, subs: &[u32]) -> (Uploaded, Vec<Ticket>) {
            let mut tickets = Vec::new();
            let mut rest = Uploaded::default();
            dev.once(|cb| {
                // Earlier waited-for submissions' writes before the copies.
                dev.barrier(cb);
                rest = record_upload_ring(
                    &dev.device,
                    cb,
                    &self.ring,
                    &self.engine,
                    t,
                    subs,
                    &mut tickets,
                )
                .unwrap();
            })
            .unwrap();
            (rest, tickets)
        }

        /// The submission carrying `tickets` was released and its epoch passed.
        fn release(&self, tickets: &[Ticket]) {
            let n = self.epoch.get() + 1;
            self.epoch.set(n);
            self.ring.commit(tickets, e(n));
            self.ring.recycle(e(n));
        }

        /// Retires `textures` (last use long past), checks nothing leaked, and
        /// destroys everything.
        fn end(self, dev: &Device, textures: Vec<Texture>) {
            for t in textures {
                self.retire(dev, t, 1_000);
            }
            // SAFETY: every submission of ours was waited for.
            unsafe { dev.device.device_wait_idle() }.unwrap();
            self.retired.reached(e(1_000));
            assert_eq!(self.retired.pending(), 0, "every retired closure ran");
            assert_eq!(self.in_use(), 0, "every arena place was freed");
            assert_eq!(
                self.arenas.counts().0,
                self.arenas.counts().1,
                "every command arena is back"
            );
            let Rig {
                dir,
                heap,
                samplers,
                views,
                ring,
                arenas,
                writer,
                ..
            } = self;
            ring.destroy(dev);
            Arc::into_inner(arenas).unwrap().destroy(dev);
            Arc::into_inner(writer).unwrap().destroy(dev);
            views.destroy(dev);
            heap.destroy(dev);
            samplers.destroy(dev);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// Title memory for a test: a host buffer at an aligned address.
    struct TitleMem {
        v: Vec<u8>,
        at: usize,
        len: usize,
    }

    impl TitleMem {
        fn new(len: usize, align: usize) -> TitleMem {
            let v = vec![0u8; len + align];
            let at = (v.as_ptr() as usize).next_multiple_of(align) - v.as_ptr() as usize;
            TitleMem { v, at, len }
        }

        fn address(&self) -> u64 {
            self.v.as_ptr() as u64 + self.at as u64
        }

        fn bytes(&self) -> &[u8] {
            &self.v[self.at..self.at + self.len]
        }

        fn bytes_mut(&mut self) -> &mut [u8] {
            let (at, len) = (self.at, self.len);
            &mut self.v[at..at + len]
        }
    }

    /// A texture's title bytes as the console lays them out (made by
    /// `victory-formats`' own `tile`), and the desc that names them.
    struct Subject {
        desc: TextureDesc,
        layout: formats::Layout,
        mem: TitleMem,
    }

    fn pattern(layer: u32, mip: u32, i: usize) -> u8 {
        ((layer as usize * 977 + mip as usize * 131 + i * 31 + (i >> 8) * 7) % 251 + 1) as u8
    }

    /// An RGBA8 2D texture of `layers` layers and `mips` mips in swizzle mode
    /// `sw`, every texel byte distinct-looking and non-zero. Subresource `i` is
    /// `layer * mips + mip`; its entry is the extent it owns in its slice (a
    /// mip owns the bytes up to the next larger offset; the tail mips own
    /// the tail block).
    fn subject(sw: formats::Swizzle, width: u32, height: u32, mips: u32, layers: u32) -> Subject {
        let layout = formats::Layout::new(&formats::Desc {
            dimension: formats::Dimension::Tex2d,
            width,
            height,
            depth: layers,
            mips,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: sw,
        })
        .unwrap();
        assert!(layout.addressable(), "a mode victory-formats can tile");
        let mut mem = TitleMem::new(layout.size as usize, layout.alignment.max(256) as usize);
        let mut subs = Vec::new();
        for layer in 0..layers {
            for mip in 0..mips {
                let m = &layout.mips[mip as usize];
                let row = m.width as usize * 4;
                let rows = m.height as usize;
                let linear: Vec<u8> = (0..row * rows).map(|i| pattern(layer, mip, i)).collect();
                layout
                    .tile(mem.bytes_mut(), mip, layer, &linear, row, row * rows)
                    .unwrap();
                let next = layout
                    .mips
                    .iter()
                    .map(|o| o.offset)
                    .filter(|&o| o > m.offset)
                    .min()
                    .unwrap_or(layout.slice_size);
                subs.push((
                    u64::from(layer) * layout.slice_size + m.offset,
                    next - m.offset,
                ));
            }
        }
        let desc = TextureDesc {
            dxgi: 28,
            image_type: vk::ImageType::TYPE_2D,
            extent: vk::Extent3D {
                width,
                height,
                depth: 1,
            },
            mips,
            layers,
            samples: vk::SampleCountFlags::TYPE_1,
            usage: all_uses(),
            source: Some(Source {
                address: mem.address(),
                tiling: sw.0,
                subresources: subs,
                source_bda: None,
            }),
        };
        Subject { desc, layout, mem }
    }

    /// Reads every subresource of `t` back through the down ring and writes
    /// it, re-tiled, into a second zeroed title buffer (a second `Texture`
    /// value over the same image whose `Source` points there); the bytes must
    /// equal `s`'s, padding included (the padding is zero in both).
    fn read_back_and_compare(rig: &Rig, dev: &Device, t: &Texture, s: &Subject) {
        let src = s.desc.source.as_ref().unwrap();
        let copy = TitleMem::new(s.layout.size as usize, s.layout.alignment.max(256) as usize);
        read_back_into(
            rig,
            dev,
            t,
            Source {
                address: copy.address(),
                ..src.clone()
            },
        );
        let (want, got) = (s.mem.bytes(), copy.bytes());
        let diff = want.iter().zip(got).position(|(a, b)| a != b);
        assert_eq!(
            diff, None,
            "title bytes differ after the round trip (first at {diff:?})"
        );
    }

    /// Reads every subresource of `t` back and `finish_readback`s each into
    /// `dst` (a second `Texture` value over the same image whose `Source` is
    /// `dst`).
    fn read_back_into(rig: &Rig, dev: &Device, t: &Texture, dst: Source) {
        let n = dst.subresources.len() as u32;
        let t2 = Texture {
            id: t.id,
            image: t.image,
            format: t.format,
            place: t.place,
            first_level: t.first_level,
            desc: TextureDesc {
                source: Some(dst),
                ..t.desc.clone()
            },
        };
        let mut rec = rig.recorder(dev);
        let backs: Vec<Readback> = (0..n)
            .map(|i| record_readback(&mut rec, &rig.ring, t, i).unwrap())
            .collect();
        let recorded = rec.finish().unwrap();
        for (i, b) in backs.iter().enumerate() {
            assert_eq!(b.subresource, i as u32);
            assert!(
                !recorded.staged.contains(&b.staged.ticket),
                "readback {i}: its ticket stayed with the readback (no hold)"
            );
        }
        let tickets = rig.run(dev, recorded);
        rig.release(&tickets);
        let epoch = e(rig.epoch.get());
        for b in backs {
            finish_readback(&rig.engine, &rig.ring, &t2, b, epoch).unwrap();
        }
        rig.ring.recycle(epoch);
    }

    // ---- GPU: reading heap slots ------------------------------------------------

    /// Reads texels (0,0)..(1,1) of the image at heap slot `float_s` as float
    /// RGB (out words 0..12), of the one at `uint_s` as `uint` (words 12..16),
    /// and texel (0,0) of the storage image at `image_s` (word 16), into the
    /// storage buffer at `out_s`. The GLSL (set 0 binding 0 is the heap, as
    /// in desc/test_shaders.rs; compiled with glslang 16.1 from
    /// `~/vb/vktools/native/bin/glslang -V --target-env vulkan1.3 -x`, checked
    /// with `spirv-val --target-env vulkan1.3`):
    ///
    /// ```glsl
    /// #version 460
    /// #extension GL_EXT_samplerless_texture_functions : require
    /// #extension GL_EXT_nonuniform_qualifier : require
    /// layout(local_size_x = 1) in;
    /// layout(set = 0, binding = 0) uniform texture2D sampledf[];
    /// layout(set = 0, binding = 0) uniform utexture2D sampledu[];
    /// layout(set = 0, binding = 0, r32ui) uniform readonly uimage2D simage[];
    /// layout(set = 0, binding = 0, std430) buffer Out { uint o[]; } outb[];
    /// layout(push_constant) uniform P { uint float_s, uint_s, image_s, out_s; } p;
    /// void main() {
    ///     for (uint i = 0; i < 4; i++) {
    ///         ivec2 at = ivec2(int(i & 1u), int(i >> 1));
    ///         vec4 f = texelFetch(sampledf[p.float_s], at, 0);
    ///         outb[p.out_s].o[i * 3 + 0] = floatBitsToUint(f.x);
    ///         outb[p.out_s].o[i * 3 + 1] = floatBitsToUint(f.y);
    ///         outb[p.out_s].o[i * 3 + 2] = floatBitsToUint(f.z);
    ///         outb[p.out_s].o[12 + i] = texelFetch(sampledu[p.uint_s], at, 0).x;
    ///     }
    ///     outb[p.out_s].o[16] = imageLoad(simage[p.image_s], ivec2(0)).x;
    /// }
    /// ```
    const CAST_READ: &[u32] = &[
        0x07230203, 0x00010600, 0x0008000b, 0x00000081, 0x00000000, 0x00020011, 0x00000001,
        0x00020011, 0x000014b6, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
        0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x000a000f, 0x00000005, 0x00000004,
        0x6e69616d, 0x00000000, 0x00000027, 0x0000002a, 0x00000038, 0x00000061, 0x00000074,
        0x00060010, 0x00000004, 0x00000011, 0x00000001, 0x00000001, 0x00000001, 0x00030003,
        0x00000002, 0x000001cc, 0x00080004, 0x455f4c47, 0x6e5f5458, 0x6e756e6f, 0x726f6669,
        0x75715f6d, 0x66696c61, 0x00726569, 0x000b0004, 0x455f4c47, 0x735f5458, 0x6c706d61,
        0x656c7265, 0x745f7373, 0x75747865, 0x665f6572, 0x74636e75, 0x736e6f69, 0x00000000,
        0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00030005, 0x00000008, 0x00000069,
        0x00030005, 0x00000016, 0x00007461, 0x00030005, 0x00000023, 0x00000066, 0x00050005,
        0x00000027, 0x706d6173, 0x6664656c, 0x00000000, 0x00030005, 0x00000028, 0x00000050,
        0x00050006, 0x00000028, 0x00000000, 0x616f6c66, 0x00735f74, 0x00050006, 0x00000028,
        0x00000001, 0x746e6975, 0x0000735f, 0x00050006, 0x00000028, 0x00000002, 0x67616d69,
        0x00735f65, 0x00050006, 0x00000028, 0x00000003, 0x5f74756f, 0x00000073, 0x00030005,
        0x0000002a, 0x00000070, 0x00030005, 0x00000035, 0x0074754f, 0x00040006, 0x00000035,
        0x00000000, 0x0000006f, 0x00040005, 0x00000038, 0x6274756f, 0x00000000, 0x00050005,
        0x00000061, 0x706d6173, 0x7564656c, 0x00000000, 0x00040005, 0x00000074, 0x616d6973,
        0x00006567, 0x00040047, 0x00000027, 0x00000021, 0x00000000, 0x00040047, 0x00000027,
        0x00000022, 0x00000000, 0x00030047, 0x00000028, 0x00000002, 0x00050048, 0x00000028,
        0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x00000028, 0x00000001, 0x00000023,
        0x00000004, 0x00050048, 0x00000028, 0x00000002, 0x00000023, 0x00000008, 0x00050048,
        0x00000028, 0x00000003, 0x00000023, 0x0000000c, 0x00040047, 0x00000034, 0x00000006,
        0x00000004, 0x00030047, 0x00000035, 0x00000002, 0x00050048, 0x00000035, 0x00000000,
        0x00000023, 0x00000000, 0x00040047, 0x00000038, 0x00000021, 0x00000000, 0x00040047,
        0x00000038, 0x00000022, 0x00000000, 0x00040047, 0x00000061, 0x00000021, 0x00000000,
        0x00040047, 0x00000061, 0x00000022, 0x00000000, 0x00030047, 0x00000074, 0x00000018,
        0x00040047, 0x00000074, 0x00000021, 0x00000000, 0x00040047, 0x00000074, 0x00000022,
        0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00040015,
        0x00000006, 0x00000020, 0x00000000, 0x00040020, 0x00000007, 0x00000007, 0x00000006,
        0x0004002b, 0x00000006, 0x00000009, 0x00000000, 0x0004002b, 0x00000006, 0x00000010,
        0x00000004, 0x00020014, 0x00000011, 0x00040015, 0x00000013, 0x00000020, 0x00000001,
        0x00040017, 0x00000014, 0x00000013, 0x00000002, 0x00040020, 0x00000015, 0x00000007,
        0x00000014, 0x0004002b, 0x00000006, 0x00000018, 0x00000001, 0x0004002b, 0x00000013,
        0x0000001c, 0x00000001, 0x00030016, 0x00000020, 0x00000020, 0x00040017, 0x00000021,
        0x00000020, 0x00000004, 0x00040020, 0x00000022, 0x00000007, 0x00000021, 0x00090019,
        0x00000024, 0x00000020, 0x00000001, 0x00000000, 0x00000000, 0x00000000, 0x00000001,
        0x00000000, 0x0003001d, 0x00000025, 0x00000024, 0x00040020, 0x00000026, 0x00000000,
        0x00000025, 0x0004003b, 0x00000026, 0x00000027, 0x00000000, 0x0006001e, 0x00000028,
        0x00000006, 0x00000006, 0x00000006, 0x00000006, 0x00040020, 0x00000029, 0x00000009,
        0x00000028, 0x0004003b, 0x00000029, 0x0000002a, 0x00000009, 0x0004002b, 0x00000013,
        0x0000002b, 0x00000000, 0x00040020, 0x0000002c, 0x00000009, 0x00000006, 0x00040020,
        0x0000002f, 0x00000000, 0x00000024, 0x0003001d, 0x00000034, 0x00000006, 0x0003001e,
        0x00000035, 0x00000034, 0x0003001d, 0x00000036, 0x00000035, 0x00040020, 0x00000037,
        0x0000000c, 0x00000036, 0x0004003b, 0x00000037, 0x00000038, 0x0000000c, 0x0004002b,
        0x00000013, 0x00000039, 0x00000003, 0x0004002b, 0x00000006, 0x0000003d, 0x00000003,
        0x00040020, 0x00000040, 0x00000007, 0x00000020, 0x00040020, 0x00000044, 0x0000000c,
        0x00000006, 0x0004002b, 0x00000006, 0x00000053, 0x00000002, 0x0004002b, 0x00000006,
        0x0000005b, 0x0000000c, 0x00090019, 0x0000005e, 0x00000006, 0x00000001, 0x00000000,
        0x00000000, 0x00000000, 0x00000001, 0x00000000, 0x0003001d, 0x0000005f, 0x0000005e,
        0x00040020, 0x00000060, 0x00000000, 0x0000005f, 0x0004003b, 0x00000060, 0x00000061,
        0x00000000, 0x00040020, 0x00000064, 0x00000000, 0x0000005e, 0x00040017, 0x00000068,
        0x00000006, 0x00000004, 0x0004002b, 0x00000013, 0x00000070, 0x00000010, 0x00090019,
        0x00000071, 0x00000006, 0x00000001, 0x00000000, 0x00000000, 0x00000000, 0x00000002,
        0x00000021, 0x0003001d, 0x00000072, 0x00000071, 0x00040020, 0x00000073, 0x00000000,
        0x00000072, 0x0004003b, 0x00000073, 0x00000074, 0x00000000, 0x0004002b, 0x00000013,
        0x00000075, 0x00000002, 0x00040020, 0x00000078, 0x00000000, 0x00000071, 0x0005002c,
        0x00000014, 0x0000007b, 0x0000002b, 0x0000002b, 0x00040017, 0x0000007f, 0x00000006,
        0x00000003, 0x0006002c, 0x0000007f, 0x00000080, 0x00000018, 0x00000018, 0x00000018,
        0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005,
        0x0004003b, 0x00000007, 0x00000008, 0x00000007, 0x0004003b, 0x00000015, 0x00000016,
        0x00000007, 0x0004003b, 0x00000022, 0x00000023, 0x00000007, 0x0003003e, 0x00000008,
        0x00000009, 0x000200f9, 0x0000000a, 0x000200f8, 0x0000000a, 0x000400f6, 0x0000000c,
        0x0000000d, 0x00000000, 0x000200f9, 0x0000000e, 0x000200f8, 0x0000000e, 0x0004003d,
        0x00000006, 0x0000000f, 0x00000008, 0x000500b0, 0x00000011, 0x00000012, 0x0000000f,
        0x00000010, 0x000400fa, 0x00000012, 0x0000000b, 0x0000000c, 0x000200f8, 0x0000000b,
        0x0004003d, 0x00000006, 0x00000017, 0x00000008, 0x000500c7, 0x00000006, 0x00000019,
        0x00000017, 0x00000018, 0x0004007c, 0x00000013, 0x0000001a, 0x00000019, 0x0004003d,
        0x00000006, 0x0000001b, 0x00000008, 0x000500c2, 0x00000006, 0x0000001d, 0x0000001b,
        0x0000001c, 0x0004007c, 0x00000013, 0x0000001e, 0x0000001d, 0x00050050, 0x00000014,
        0x0000001f, 0x0000001a, 0x0000001e, 0x0003003e, 0x00000016, 0x0000001f, 0x00050041,
        0x0000002c, 0x0000002d, 0x0000002a, 0x0000002b, 0x0004003d, 0x00000006, 0x0000002e,
        0x0000002d, 0x00050041, 0x0000002f, 0x00000030, 0x00000027, 0x0000002e, 0x0004003d,
        0x00000024, 0x00000031, 0x00000030, 0x0004003d, 0x00000014, 0x00000032, 0x00000016,
        0x0007005f, 0x00000021, 0x00000033, 0x00000031, 0x00000032, 0x00000002, 0x0000002b,
        0x0003003e, 0x00000023, 0x00000033, 0x00050041, 0x0000002c, 0x0000003a, 0x0000002a,
        0x00000039, 0x0004003d, 0x00000006, 0x0000003b, 0x0000003a, 0x0004003d, 0x00000006,
        0x0000003c, 0x00000008, 0x00050084, 0x00000006, 0x0000003e, 0x0000003c, 0x0000003d,
        0x00050080, 0x00000006, 0x0000003f, 0x0000003e, 0x00000009, 0x00050041, 0x00000040,
        0x00000041, 0x00000023, 0x00000009, 0x0004003d, 0x00000020, 0x00000042, 0x00000041,
        0x0004007c, 0x00000006, 0x00000043, 0x00000042, 0x00070041, 0x00000044, 0x00000045,
        0x00000038, 0x0000003b, 0x0000002b, 0x0000003f, 0x0003003e, 0x00000045, 0x00000043,
        0x00050041, 0x0000002c, 0x00000046, 0x0000002a, 0x00000039, 0x0004003d, 0x00000006,
        0x00000047, 0x00000046, 0x0004003d, 0x00000006, 0x00000048, 0x00000008, 0x00050084,
        0x00000006, 0x00000049, 0x00000048, 0x0000003d, 0x00050080, 0x00000006, 0x0000004a,
        0x00000049, 0x00000018, 0x00050041, 0x00000040, 0x0000004b, 0x00000023, 0x00000018,
        0x0004003d, 0x00000020, 0x0000004c, 0x0000004b, 0x0004007c, 0x00000006, 0x0000004d,
        0x0000004c, 0x00070041, 0x00000044, 0x0000004e, 0x00000038, 0x00000047, 0x0000002b,
        0x0000004a, 0x0003003e, 0x0000004e, 0x0000004d, 0x00050041, 0x0000002c, 0x0000004f,
        0x0000002a, 0x00000039, 0x0004003d, 0x00000006, 0x00000050, 0x0000004f, 0x0004003d,
        0x00000006, 0x00000051, 0x00000008, 0x00050084, 0x00000006, 0x00000052, 0x00000051,
        0x0000003d, 0x00050080, 0x00000006, 0x00000054, 0x00000052, 0x00000053, 0x00050041,
        0x00000040, 0x00000055, 0x00000023, 0x00000053, 0x0004003d, 0x00000020, 0x00000056,
        0x00000055, 0x0004007c, 0x00000006, 0x00000057, 0x00000056, 0x00070041, 0x00000044,
        0x00000058, 0x00000038, 0x00000050, 0x0000002b, 0x00000054, 0x0003003e, 0x00000058,
        0x00000057, 0x00050041, 0x0000002c, 0x00000059, 0x0000002a, 0x00000039, 0x0004003d,
        0x00000006, 0x0000005a, 0x00000059, 0x0004003d, 0x00000006, 0x0000005c, 0x00000008,
        0x00050080, 0x00000006, 0x0000005d, 0x0000005b, 0x0000005c, 0x00050041, 0x0000002c,
        0x00000062, 0x0000002a, 0x0000001c, 0x0004003d, 0x00000006, 0x00000063, 0x00000062,
        0x00050041, 0x00000064, 0x00000065, 0x00000061, 0x00000063, 0x0004003d, 0x0000005e,
        0x00000066, 0x00000065, 0x0004003d, 0x00000014, 0x00000067, 0x00000016, 0x0007005f,
        0x00000068, 0x00000069, 0x00000066, 0x00000067, 0x00002002, 0x0000002b, 0x00050051,
        0x00000006, 0x0000006a, 0x00000069, 0x00000000, 0x00070041, 0x00000044, 0x0000006b,
        0x00000038, 0x0000005a, 0x0000002b, 0x0000005d, 0x0003003e, 0x0000006b, 0x0000006a,
        0x000200f9, 0x0000000d, 0x000200f8, 0x0000000d, 0x0004003d, 0x00000006, 0x0000006c,
        0x00000008, 0x00050080, 0x00000006, 0x0000006d, 0x0000006c, 0x0000001c, 0x0003003e,
        0x00000008, 0x0000006d, 0x000200f9, 0x0000000a, 0x000200f8, 0x0000000c, 0x00050041,
        0x0000002c, 0x0000006e, 0x0000002a, 0x00000039, 0x0004003d, 0x00000006, 0x0000006f,
        0x0000006e, 0x00050041, 0x0000002c, 0x00000076, 0x0000002a, 0x00000075, 0x0004003d,
        0x00000006, 0x00000077, 0x00000076, 0x00050041, 0x00000078, 0x00000079, 0x00000074,
        0x00000077, 0x0004003d, 0x00000071, 0x0000007a, 0x00000079, 0x00060062, 0x00000068,
        0x0000007c, 0x0000007a, 0x0000007b, 0x00002000, 0x00050051, 0x00000006, 0x0000007d,
        0x0000007c, 0x00000000, 0x00070041, 0x00000044, 0x0000007e, 0x00000038, 0x0000006f,
        0x0000002b, 0x00000070, 0x0003003e, 0x0000007e, 0x0000007d, 0x000100fd, 0x00010038,
    ];

    /// The slots of `CAST_READ`'s reads and where its output goes.
    struct Reader {
        out: crate::device::Buf,
        pipe: vk::Pipeline,
        layout: vk::PipelineLayout,
        out_slot: u32,
    }

    impl Reader {
        /// Makes the program, an output buffer and its heap slot `out_slot`.
        fn new(dev: &Device, rig: &Rig, out_slot: u32) -> Reader {
            let d = &dev.device;
            let out = dev
                .buffer(256, vk::BufferUsageFlags::STORAGE_BUFFER, host())
                .unwrap();
            out.words().fill(0);
            rig.heap
                .write_buffer(
                    dev,
                    out_slot,
                    &BufferDesc::Storage {
                        address: out.address,
                        len: 256,
                        writable: true,
                    },
                    None,
                )
                .unwrap();
            let sets = [rig.heap.set_layout, rig.samplers.set_layout];
            let push = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .size(16)];
            // SAFETY: valid create infos; destroyed in `destroy`.
            let layout = unsafe {
                d.create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&sets)
                        .push_constant_ranges(&push),
                    None,
                )
            }
            .unwrap();
            // SAFETY: SPIR-V checked by spirv-val (see `CAST_READ`).
            let module = unsafe {
                d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(CAST_READ), None)
            }
            .unwrap();
            let ci = [vk::ComputePipelineCreateInfo::default()
                .flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT)
                .stage(
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::COMPUTE)
                        .module(module)
                        .name(c"main"),
                )
                .layout(layout)];
            // D3: not robust. The chain is added on the stage (it is only
            // read by the create call below, while `rob` is alive).
            let mut rob = crate::shader::pipeline::robustness(false);
            let mut ci = ci;
            ci[0].stage.p_next = crate::shader::pipeline::robustness_p_next(&mut rob);
            // SAFETY: valid create info; the module is no longer needed after.
            let pipe = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &ci, None) }
                .map_err(|(_, r)| r)
                .unwrap()[0];
            // SAFETY: the pipeline holds what it needs.
            unsafe { d.destroy_shader_module(module, None) };
            Reader {
                out,
                pipe,
                layout,
                out_slot,
            }
        }

        /// One dispatch: the 17 output words.
        fn read(
            &self,
            dev: &Device,
            rig: &Rig,
            float_s: u32,
            uint_s: u32,
            image_s: u32,
        ) -> Vec<u32> {
            let d = &dev.device;
            let words = [float_s, uint_s, image_s, self.out_slot];
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            self.out.words().fill(0);
            dev.once(|cb| {
                // Earlier submissions' writes (the uploads) before the reads.
                dev.barrier(cb);
                // SAFETY: recording into `cb`; every object is alive until the wait.
                unsafe { d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipe) };
                rig.heap.bind(
                    dev,
                    &rig.samplers,
                    cb,
                    self.layout,
                    vk::PipelineBindPoint::COMPUTE,
                );
                // SAFETY: as above; the range is the layout's.
                unsafe {
                    d.cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
                    d.cmd_dispatch(cb, 1, 1, 1);
                }
                dev.host_read_barrier(cb);
            })
            .unwrap();
            self.out.words()[..17].to_vec()
        }

        fn destroy(self, dev: &Device) {
            // SAFETY: idle (`once` waited); ours.
            unsafe {
                dev.device.destroy_pipeline(self.pipe, None);
                dev.device.destroy_pipeline_layout(self.layout, None);
            }
            dev.free(&self.out);
        }
    }

    /// A 2x2 `R32_UINT` texture with no title bytes (its texels are written by
    /// `fill_2x2`).
    fn r32_desc(usage: vk::ImageUsageFlags) -> TextureDesc {
        TextureDesc {
            dxgi: 42,
            image_type: vk::ImageType::TYPE_2D,
            extent: vk::Extent3D {
                width: 2,
                height: 2,
                depth: 1,
            },
            mips: 1,
            layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            usage,
            source: None,
        }
    }

    /// Writes `texels` (row by row) into mip 0 of the 2x2 texture `t` with a
    /// buffer copy of the test's own (no `tex` upload involved); the image is
    /// in `GENERAL` after the creation prelude.
    fn fill_2x2(dev: &Device, t: &Texture, texels: [u32; 4]) {
        let stage = dev
            .buffer(512, vk::BufferUsageFlags::TRANSFER_SRC, host())
            .unwrap();
        let w = stage.words();
        w.fill(0);
        // Rows are 256 bytes apart in the staging buffer (`buffer_row_length`).
        (w[0], w[1], w[64], w[65]) = (texels[0], texels[1], texels[2], texels[3]);
        let region = [vk::BufferImageCopy::default()
            .buffer_row_length(64)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width: 2,
                height: 2,
                depth: 1,
            })];
        dev.once(|cb| {
            // SAFETY: recording; the buffer and the image (in GENERAL) are alive until the wait.
            unsafe {
                dev.device.cmd_copy_buffer_to_image(
                    cb,
                    stage.buffer,
                    t.image,
                    vk::ImageLayout::GENERAL,
                    &region,
                )
            };
            dev.barrier(cb);
        })
        .unwrap();
        dev.free(&stage);
    }

    /// A view of `image` over mip 0, layer 0, in `format`.
    fn view_desc(image: vk::Image, format: vk::Format, storage: bool) -> ViewDesc {
        ViewDesc {
            image,
            view_type: vk::ImageViewType::TYPE_2D,
            format,
            components: [vk::ComponentSwizzle::IDENTITY; 4],
            base_mip: 0,
            mips: 1,
            base_layer: 0,
            layers: 1,
            aspect: vk::ImageAspectFlags::COLOR,
            storage,
            twin: false,
            ring: None,
        }
    }

    /// A view of `t` written to heap `slot` and noted in the view cache as `kind`.
    fn put_view(
        dev: &Device,
        rig: &Rig,
        t: &Texture,
        format: vk::Format,
        storage: bool,
        slot: u32,
        kind: NullKind,
    ) {
        let (_, bytes) = rig
            .views
            .get(dev, &view_desc(t.image, format, storage), 1)
            .unwrap();
        rig.heap.write_image(slot, &bytes).unwrap();
        rig.views.note_slot(t.image, slot, kind);
    }

    // ---- GPU tests --------------------------------------------------------------

    #[test]
    fn vk_gpu_r32_uint_texture_reads_as_rgb9e5() {
        // Run 1019: an R32_UINT texture the title reads as R9G9B9E5. `create`
        // lists the cast family, so a view in the other format is legal and
        // decodes the same bits.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let rig = Rig::new(dev, "cast", 1 << 20, 1);
        let t = rig.create(
            dev,
            1,
            &r32_desc(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST),
        );
        assert_eq!(t.format, vk::Format::R32_UINT);
        assert!(rig.prelude.pending() >= 1, "the creation prelude is queued");
        rig.flush_prelude(dev);

        // RGB9E5: bits 0..9 red, 9..18 green, 18..27 blue (mantissas over
        // 512), 27..32 the exponent, bias 15.
        let rgb9e5 = |exp: u32, r: u32, g: u32, b: u32| (exp << 27) | (b << 18) | (g << 9) | r;
        let texels = [
            rgb9e5(15, 256, 128, 384), // 0.5, 0.25, 0.75
            rgb9e5(16, 256, 128, 384), // twice that
            rgb9e5(0, 0, 0, 0),
            rgb9e5(15, 511, 1, 0),
        ];
        let decode = |bits: u32| -> [f32; 3] {
            let exp = (bits >> 27) as i32 - 24;
            let m = |shift: u32| ((bits >> shift) & 0x1ff) as f32 * 2f32.powi(exp);
            [m(0), m(9), m(18)]
        };
        fill_2x2(dev, &t, texels);

        let rd = Reader::new(dev, &rig, 4);
        put_view(
            dev,
            &rig,
            &t,
            vk::Format::E5B9G9R9_UFLOAT_PACK32,
            false,
            1,
            NullKind::SampledImage,
        );
        put_view(
            dev,
            &rig,
            &t,
            vk::Format::R32_UINT,
            false,
            2,
            NullKind::SampledImage,
        );
        rig.heap.write_null(3, NullKind::StorageImage).unwrap();
        let got = rd.read(dev, &rig, 1, 2, 3);
        for (i, &bits) in texels.iter().enumerate() {
            let want = decode(bits);
            for c in 0..3 {
                assert_eq!(
                    f32::from_bits(got[i * 3 + c]),
                    want[c],
                    "texel {i} channel {c} through the RGB9E5 view"
                );
            }
            assert_eq!(got[12 + i], bits, "texel {i} through the R32_UINT view");
        }
        assert_eq!(decode(texels[0]), [0.5, 0.25, 0.75], "the test's decode");
        assert_eq!(decode(texels[3]), [511.0 / 512.0, 1.0 / 512.0, 0.0]);
        rd.destroy(dev);
        rig.end(dev, vec![t]);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_upload_and_readback_round_trip_linear_and_tiled() {
        // Title bytes -> detile -> staging ring -> image -> down ring -> re-tile
        // -> title bytes, for a linear texture and a 64 KiB-tiled one, each an
        // array of two chains of several mips (the tiled one has a mip tail and
        // more than one block). The second title buffer equals the first.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let rig = Rig::new(dev, "roundtrip", 4 << 20, 2);
        let cases = [
            subject(formats::Swizzle::LINEAR, 33, 17, 4, 2),
            subject(formats::Swizzle::SW_64KB_S, 300, 200, 6, 2),
        ];
        let mut textures = Vec::new();
        for (n, s) in cases.iter().enumerate() {
            let t = rig.create(dev, n as u32 + 1, &s.desc);
            rig.flush_prelude(dev);
            let count = s.desc.source.as_ref().unwrap().subresources.len() as u32;
            let all: Vec<u32> = (0..count).collect();
            let (rest, tickets) = rig.upload(dev, &t, &all);
            assert!(
                rest.is_empty(),
                "case {n}: the ring holds it all, got {rest:?} back"
            );
            assert!(
                !tickets.is_empty(),
                "case {n}: the upload's ring tickets came back for the caller to commit"
            );
            rig.release(&tickets);
            read_back_and_compare(&rig, dev, &t, s);
            textures.push(t);
        }
        rig.end(dev, textures);
        k.vvl_check().unwrap();
    }

    /// What one [`Rig::upload_planned`] did.
    struct Planned {
        up: Uploaded,
        fresh: Vec<(u32, u64)>,
        skipped: Vec<u32>,
        after_copy: u32,
        tickets: Vec<Ticket>,
        stripes: Vec<(u32, Vec<u64>)>,
        narrow: (u64, u64),
        /// vk-dirty-stripe-upload: (partial subresources, bytes saved,
        /// dense ones).
        partial: (u32, u64, u32),
    }

    impl Rig {
        /// `prepare_upload_ring_planned` + `emit_uploads` of `subs` with
        /// `plan` (GPU detile as the real hook has it), run and waited for.
        fn upload_planned(
            &self,
            dev: &Device,
            t: &Texture,
            subs: &[u32],
            plan: Option<HashPlan<'_>>,
        ) -> Planned {
            self.upload_planned_gpu(dev, t, subs, plan, gpu_detile_ready(&dev.device))
        }

        /// [`Rig::upload_planned`] with the GPU detile on or off.
        fn upload_planned_gpu(
            &self,
            dev: &Device,
            t: &Texture,
            subs: &[u32],
            plan: Option<HashPlan<'_>>,
            gpu: bool,
        ) -> Planned {
            let mut tickets = Vec::new();
            let mut out = None;
            dev.once(|cb| {
                dev.barrier(cb);
                let p = prepare_upload_ring_planned(&self.ring, &self.engine, gpu, t, subs, plan)
                    .unwrap();
                emit_uploads(&dev.device, cb, std::slice::from_ref(&p), &mut tickets);
                out = Some((
                    p.uploaded(),
                    p.new_hashes.clone(),
                    p.hash_skipped.clone(),
                    p.skipped_after_copy,
                    p.stripe_hashes.clone(),
                    (p.narrow_bytes, p.narrow_full_bytes),
                    (p.partial_subs, p.partial_saved_bytes, p.partial_dense),
                ));
            })
            .unwrap();
            let (up, fresh, skipped, after_copy, stripes, narrow, partial) = out.unwrap();
            Planned {
                up,
                fresh,
                skipped,
                after_copy,
                tickets,
                stripes,
                narrow,
                partial,
            }
        }
    }

    #[test]
    fn vk_gpu_a_narrowed_first_hash_is_the_whole_hash_through_the_real_prepare_path() {
        // vk-reup-narrow: class A (64 KiB-tiled, at its own address) and
        // class B (pages through the engine; a piece is a stripe). A first
        // whole hash keeps the stripes; a byte changes; a `First` upload
        // narrowed to a mark over that byte stages exactly the subresources
        // under it, with the digest and stripes a whole hash gives, reading
        // a stripe or so of each; the image reads back as the new bytes; and
        // the same narrowed ask again skips them, reading as little.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let rig = Rig::new(dev, "narrow", 4 << 20, 4);
        let mut a = subject(formats::Swizzle::SW_64KB_S, 300, 200, 6, 2);
        let b = subject(formats::Swizzle::LINEAR, 64, 64, 4, 3);
        let b_va = POOL + 0x40_0000;
        let b_src = put_class_b(&rig, &b, b_va, 0);
        let mut b_desc = b.desc.clone();
        b_desc.source = Some(b_src.clone());
        let ta = rig.create(dev, 1, &a.desc);
        let tb = rig.create(dev, 2, &b_desc);
        rig.flush_prelude(dev);
        let all_of = |d: &TextureDesc| -> Vec<u32> {
            (0..d.source.as_ref().unwrap().subresources.len() as u32).collect()
        };
        for (t, desc, class_b) in [(&ta, a.desc.clone(), false), (&tb, b_desc.clone(), true)] {
            let src = desc.source.clone().unwrap();
            let all = all_of(&desc);
            // The whole first hash: digests and stripes of everything.
            let p = rig.upload_planned(
                dev,
                t,
                &all,
                Some(HashPlan {
                    prev: &[],
                    mode: HashMode::First,
                    stripes: false,
                    keep: true,
                    narrow: &[],
                    prev_stripes: &[],
                }),
            );
            assert_eq!(p.fresh.len(), all.len());
            assert_eq!(p.stripes.len(), all.len(), "stripes of every one kept");
            rig.release(&p.tickets);
            let (hashes, stripes) = (p.fresh, p.stripes);
            // The largest subresource; a byte in its middle changes.
            let s = *all
                .iter()
                .max_by_key(|&&s| src.subresources[s as usize].1)
                .unwrap();
            let (off, len) = src.subresources[s as usize];
            let at = src.address + off + len / 2;
            if class_b {
                let old = rig.fake.read(at - b_va, 1)[0];
                rig.fake.write(at - b_va, &[old ^ 0xA5]);
            } else {
                let i = (off + len / 2) as usize;
                a.mem.bytes_mut()[i] ^= 0xA5;
            }
            let hit: Vec<u32> = all
                .iter()
                .copied()
                .filter(|&s| {
                    let (o, l) = src.subresources[s as usize];
                    let st = src.address + o;
                    st <= at && at < st + l
                })
                .collect();
            assert!(hit.contains(&s));
            let mark = Range {
                start: at,
                end: at + 1,
            };
            let narrow: Vec<Narrow> = hit
                .iter()
                .map(|&i| Narrow {
                    index: i,
                    stripes: stripes.iter().find(|e| e.0 == i).unwrap().1.clone(),
                    dirty: vec![mark],
                })
                .collect();
            let p = rig.upload_planned(
                dev,
                t,
                &hit,
                Some(HashPlan {
                    prev: &hashes,
                    mode: HashMode::First,
                    stripes: false,
                    keep: true,
                    narrow: &narrow,
                    prev_stripes: &[],
                }),
            );
            assert!(
                p.skipped.is_empty(),
                "class_b {class_b}: the changed ones staged"
            );
            let (read, full) = p.narrow;
            assert!(
                full >= len && read <= 2 * PAGE * hit.len() as u64,
                "{read}/{full}"
            );
            rig.release(&p.tickets);
            // The whole hash of the new bytes (a plain First, no narrow).
            let w = rig.upload_planned(
                dev,
                t,
                &hit,
                Some(HashPlan {
                    prev: &[],
                    mode: HashMode::First,
                    stripes: false,
                    keep: true,
                    narrow: &[],
                    prev_stripes: &[],
                }),
            );
            rig.release(&w.tickets);
            let sorted = |mut v: Vec<(u32, u64)>| {
                v.sort_unstable();
                v
            };
            assert_eq!(
                sorted(p.fresh.clone()),
                sorted(w.fresh.clone()),
                "class_b {class_b}"
            );
            let mut ps = p.stripes.clone();
            let mut ws = w.stripes.clone();
            ps.sort_unstable();
            ws.sort_unstable();
            assert_eq!(ps, ws, "class_b {class_b}: the stripes a whole hash gives");
            // Unchanged since: the same narrowed ask skips, reading as little.
            let mut hashes2 = hashes.clone();
            for &(i, d) in &p.fresh {
                hashes2.iter_mut().find(|h| h.0 == i).unwrap().1 = d;
            }
            let narrow2: Vec<Narrow> = ps
                .into_iter()
                .map(|(i, st)| Narrow {
                    index: i,
                    stripes: st,
                    dirty: vec![mark],
                })
                .collect();
            let q = rig.upload_planned(
                dev,
                t,
                &hit,
                Some(HashPlan {
                    prev: &hashes2,
                    mode: HashMode::First,
                    stripes: false,
                    keep: true,
                    narrow: &narrow2,
                    prev_stripes: &[],
                }),
            );
            let mut sk = q.skipped.clone();
            sk.sort_unstable();
            assert_eq!(sk, hit, "class_b {class_b}: unchanged: skipped");
            assert!(q.tickets.is_empty());
            assert!(q.narrow.0 <= 2 * PAGE * hit.len() as u64);
        }
        read_back_and_compare(&rig, dev, &ta, &a);
        rig.end(dev, vec![ta, tb]);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_hashed_uploads_skip_exactly_the_unchanged_subresources_in_every_mode() {
        // vk-reup-killer: the real prepare path, class A (a 64 KiB-tiled
        // array, at its own address) and class B (pages through the
        // engine), all through the CPU detile. For every mode: the digests agree, unchanged bytes
        // are skipped (no ticket for them), a changed subresource is staged
        // and reads back as the new bytes, and nothing else moves.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let rig = Rig::new(dev, "hashmodes", 4 << 20, 4);
        let mut a = subject(formats::Swizzle::SW_64KB_S, 300, 200, 6, 2);
        let b = subject(formats::Swizzle::LINEAR, 64, 64, 4, 3);
        let b_va = POOL + 0x40_0000;
        let b_src = put_class_b(&rig, &b, b_va, 0);
        let mut b_desc = b.desc.clone();
        b_desc.source = Some(b_src.clone());
        let ta = rig.create(dev, 1, &a.desc);
        let tb = rig.create(dev, 2, &b_desc);
        rig.flush_prelude(dev);
        let all_of = |d: &TextureDesc| -> Vec<u32> {
            (0..d.source.as_ref().unwrap().subresources.len() as u32).collect()
        };
        let (all_a, all_b) = (all_of(&a.desc), all_of(&b_desc));

        // A first hashed upload of everything: every subresource staged and
        // hashed.
        let mut held: Vec<(&Texture, Vec<u32>, Vec<(u32, u64)>)> = Vec::new();
        for (t, all) in [(&ta, &all_a), (&tb, &all_b)] {
            let plan = HashPlan {
                prev: &[],
                mode: HashMode::First,
                stripes: false,
                keep: false,
                narrow: &[],
                prev_stripes: &[],
            };
            let p = rig.upload_planned(dev, t, all, Some(plan));
            assert!(p.up.not_done.is_empty() && p.skipped.is_empty());
            let mut fresh = p.fresh.clone();
            fresh.sort_unstable();
            assert_eq!(
                fresh.iter().map(|f| f.0).collect::<Vec<_>>(),
                *all,
                "all hashed"
            );
            rig.release(&p.tickets);
            held.push((t, all.clone(), fresh));
        }
        read_back_and_compare(&rig, dev, &ta, &a);

        // Unchanged bytes, every mode: the digests are the same, and only a
        // subresource that has no hash in that mode (CopyOnly: a CPU detile
        // from class A memory) is staged.
        for (t, all, hashes) in &held {
            for mode in [HashMode::First, HashMode::Fused, HashMode::CopyOnly] {
                let plan = HashPlan {
                    prev: hashes,
                    mode,
                    stripes: true,
                    keep: false,
                    narrow: &[],
                    prev_stripes: &[],
                };
                let p = rig.upload_planned(dev, t, all, Some(plan));
                assert!(p.up.not_done.is_empty(), "{mode:?}: {:?}", p.up.not_done);
                for &(s, d) in &p.fresh {
                    assert!(
                        hashes.contains(&(s, d)),
                        "{mode:?}: subresource {s} hashed as before"
                    );
                }
                let mut staged: Vec<u32> = all
                    .iter()
                    .copied()
                    .filter(|s| !p.skipped.contains(s))
                    .collect();
                staged.sort_unstable();
                match mode {
                    HashMode::First | HashMode::Fused => {
                        assert_eq!(staged, Vec::<u32>::new(), "{mode:?}: all skipped");
                    }
                    HashMode::CopyOnly => {
                        // Every staged one is one with no hash (it would
                        // have matched).
                        assert!(
                            staged.iter().all(|s| !p.fresh.iter().any(|f| f.0 == *s)),
                            "{mode:?}"
                        );
                    }
                }
                if mode == HashMode::First {
                    assert!(p.tickets.is_empty(), "First: no ring space for skips");
                    assert_eq!(p.after_copy, 0);
                }
                rig.release(&p.tickets);
            }
        }

        // One texel changes in subresource 0 and in the first subresource of
        // the last layer: exactly those are staged, in every mode, and the
        // image reads back as the new bytes.
        let (t, all, hashes) = &held[0];
        let src = a.desc.source.clone().unwrap();
        let changed = [0u32, a.desc.mips * (a.desc.layers - 1)];
        let mut hashes = hashes.clone();
        for (round, mode) in [HashMode::First, HashMode::Fused, HashMode::CopyOnly]
            .into_iter()
            .enumerate()
        {
            for &s in &changed {
                let off = src.subresources[s as usize].0 as usize;
                let v = a.mem.bytes()[off];
                a.mem.bytes_mut()[off] = v.wrapping_add(1 + round as u8);
            }
            let p = rig.upload_planned(
                dev,
                t,
                all,
                Some(HashPlan {
                    prev: &hashes,
                    mode,
                    stripes: false,
                    keep: false,
                    narrow: &[],
                    prev_stripes: &[],
                }),
            );
            for &s in &changed {
                assert!(!p.skipped.contains(&s), "{mode:?}: changed {s} staged");
            }
            for &(s, d) in &p.fresh {
                if changed.contains(&s) {
                    assert!(!hashes.contains(&(s, d)), "{mode:?}: a new digest for {s}");
                } else {
                    assert!(hashes.contains(&(s, d)), "{mode:?}: {s} unchanged");
                }
            }
            if mode != HashMode::CopyOnly {
                let mut skipped = p.skipped.clone();
                skipped.sort_unstable();
                let want: Vec<u32> = all
                    .iter()
                    .copied()
                    .filter(|s| !changed.contains(s))
                    .collect();
                assert_eq!(skipped, want, "{mode:?}: everything else skipped");
            }
            rig.release(&p.tickets);
            read_back_and_compare(&rig, dev, t, &a);
            // The image holds the new bytes: their digests from now.
            for (s, d) in p.fresh {
                match hashes.iter_mut().find(|h| h.0 == s) {
                    Some(h) => h.1 = d,
                    None => hashes.push((s, d)),
                }
            }
        }

        // Class B: a byte of its second page changes (a mip across the
        // seam or past it): staged and read back as the new bytes.
        let (t, all, hashes) = &held[1];
        let at = PAGE + 7;
        let old = rig.fake.read(at, 1)[0];
        rig.fake.write(at, &[old ^ 0xA5]);
        let hit: Vec<u32> = all
            .iter()
            .copied()
            .filter(|&s| {
                let (o, l) = b_src.subresources[s as usize];
                o <= at && at < o + l
            })
            .collect();
        assert!(!hit.is_empty());
        let p = rig.upload_planned(
            dev,
            t,
            all,
            Some(HashPlan {
                prev: hashes,
                mode: HashMode::Fused,
                stripes: false,
                keep: false,
                narrow: &[],
                prev_stripes: &[],
            }),
        );
        let mut staged: Vec<u32> = all
            .iter()
            .copied()
            .filter(|s| !p.skipped.contains(s))
            .collect();
        staged.sort_unstable();
        assert_eq!(staged, hit, "only the subresources over the changed byte");
        rig.release(&p.tickets);
        let dst_va = POOL + 0x80_0000;
        let pages = b.layout.size.div_ceil(PAGE) as u32;
        map_pages(&rig, dst_va, 40, pages);
        read_back_into(
            &rig,
            dev,
            t,
            Source {
                address: dst_va,
                ..b_src.clone()
            },
        );
        let got = rig.fake.read(40 * PAGE, b.layout.size as usize);
        let want = rig.fake.read(0, b.layout.size as usize);
        assert_eq!(got.iter().zip(&want).position(|(x, y)| x != y), None);

        drop(held);
        rig.end(dev, vec![ta, tb]);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_a_sourced_depth_texture_uploads_and_reads_back_through_its_depth_aspect() {
        // r1w (runs 1148/1149): a title depth buffer of R32_TYPELESS is a D32 image
        // now (vk_tex::image_dxgi), and one with a title source uploads into the depth
        // aspect. Depth values in [0, 1] (a copy to D32_SFLOAT is defined there).
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let rig = Rig::new(dev, "depth-upload", 4 << 20, 2);
        let mut s = subject(formats::Swizzle::LINEAR, 64, 16, 1, 1);
        s.desc.dxgi = 40;
        s.desc.usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
        let (at, len) = s.desc.source.as_ref().unwrap().subresources[0];
        let bytes = &mut s.mem.bytes_mut()[at as usize..(at + len) as usize];
        for (i, w) in bytes.chunks_exact_mut(4).enumerate() {
            w.copy_from_slice(&((i % 1024) as f32 / 1024.0).to_le_bytes());
        }
        let t = rig.create(dev, 1, &s.desc);
        assert_eq!(t.format, vk::Format::D32_SFLOAT);
        assert_eq!(image_aspect(t.format), vk::ImageAspectFlags::DEPTH);
        rig.flush_prelude(dev);
        let (rest, tickets) = rig.upload(dev, &t, &[0]);
        assert!(rest.is_empty(), "the ring holds it: {rest:?}");
        rig.release(&tickets);
        read_back_and_compare(&rig, dev, &t, &s);
        rig.end(dev, vec![t]);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_cpu_an_image_copy_takes_padded_rows_only_where_it_may() {
        let s = subject(formats::Swizzle::LINEAR, 33, 17, 1, 1);
        let layout = &s.layout;
        let sub = Sub {
            layer: 0,
            mip: 0,
            image_mip: 0,
            extent: s.desc.extent,
            range: Range::new(0, layout.size),
            row_bytes: 33 * 4,
            rows: 17,
            depth: 1,
        };
        let take = |first, pitch| direct_texels(layout, &sub, first, pitch);
        assert_eq!(take(0, 256), Some(64));
        assert_eq!(take(1024, 33 * 4), Some(33), "tight rows");
        assert_eq!(take(0, 258), None, "not whole texels");
        assert_eq!(take(2, 256), None, "not on a texel");
        assert_eq!(take(0, 128), None, "narrower than the image");
    }

    #[test]
    fn vk_gpu_class_c_rows_go_straight_from_the_arena_into_the_image() {
        // Card memory seen through the BAR, bound to one buffer: a LINEAR
        // texture in it whose rows are padded, with mips and layers. It
        // uploads by either way with the title's bytes in the image, and with
        // no copy region a row where the image copy can take the rows.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let mut rig = Rig::new(dev, "classc-direct", 4 << 20, 2);
        let s = subject(formats::Swizzle::LINEAR, 33, 17, 4, 2);
        let src0 = s.desc.source.clone().unwrap();
        let size = s.layout.size as usize;
        let len = (size as u64).next_multiple_of(PAGE);
        use vk::MemoryPropertyFlags as P;
        let room = 3 * len;
        let arena = dev
            .buffer(
                room,
                vk::BufferUsageFlags::TRANSFER_SRC,
                P::DEVICE_LOCAL | P::HOST_VISIBLE | P::HOST_COHERENT,
            )
            .unwrap();
        let at = arena.mapped as u64;
        crate::vram::bar_home_add(at, room, arena.address, arena.buffer);
        let home = |class| Home {
            class,
            kind: Kind::PcCached,
            arena: ArenaId(2),
            offset: 0,
        };
        let count = src0.subresources.len() as u32;
        let all: Vec<u32> = (0..count).collect();
        let mut textures = Vec::new();
        // Two bytes further on, no image copy may read the rows: by the piece.
        for (n, (first, direct)) in [(0u64, true), (len + 2, false)].into_iter().enumerate() {
            // The rows read back into a class A copy of the source.
            let mut back = TitleMem::new(len as usize, PAGE as usize);
            let engine = Engine::new(Range::new(back.address(), len));
            engine.edit_ranges(|t| {
                t.insert(Range::new(at, room), home(Class::CardArena))
                    .unwrap();
                t.insert(Range::new(back.address(), len), home(Class::InPlace))
                    .unwrap()
            });
            engine.set_page_bytes(Box::new(FakeBytes(rig.fake.clone())));
            rig.engine = engine;
            let source = |address| Source {
                address,
                ..src0.clone()
            };
            assert!(first + size as u64 <= room);
            // SAFETY: inside the mapped arena; nothing reads it yet.
            unsafe {
                arena
                    .mapped
                    .add(first as usize)
                    .copy_from_nonoverlapping(s.mem.bytes().as_ptr(), size);
            }
            let desc = TextureDesc {
                source: Some(source(at + first)),
                ..s.desc.clone()
            };
            let t = rig.create(dev, n as u32 + 1, &desc);
            rig.flush_prelude(dev);
            let before = BAR_DIRECT_SUBS.load(Ordering::Relaxed);
            let (rest, tickets) = rig.upload(dev, &t, &all);
            assert!(rest.is_empty(), "case {n}: got {rest:?} back");
            rig.release(&tickets);
            let went = BAR_DIRECT_SUBS.load(Ordering::Relaxed) - before;
            if direct && class_c_direct() {
                assert!(went >= u64::from(count), "case {n}: {went} of {count}");
            }
            read_back_into(&rig, dev, &t, source(back.address()));
            // Nothing is between the rows, here and there.
            let (want, got) = (&s.mem.bytes()[..size], &back.bytes_mut()[..size]);
            let bad = want.iter().zip(got).position(|(a, b)| a != b);
            assert_eq!(bad, None, "case {n}: the first byte that differs");
            textures.push(t);
        }
        crate::vram::bar_home_remove(at);
        rig.end(dev, textures);
        dev.free(&arena);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_a_class_a_source_inside_the_page_table_window_uploads_and_reads_back() {
        // Run 1123: since WP-M15 the page table's window covers class A and C
        // too, and `record_upload` took "in the window" for "class B": class A
        // textures (the Bink planes at ~7 GB) were looked up as pool pages,
        // found unmapped and never uploaded (0 first + 0 again of 361). Here
        // the window covers a class A source (an `InPlace` home, no Section):
        // the upload reads it at its address, and the readback writes it back
        // there (`finish_readback`'s own class test).
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let mut rig = Rig::new(dev, "classa-window", 4 << 20, 2);
        let s = subject(formats::Swizzle::LINEAR, 33, 17, 1, 1);
        let src0 = s.desc.source.clone().unwrap();
        let size = s.layout.size as usize;
        let stride = (size as u64).next_multiple_of(PAGE);
        // One allocation for the source, the read-back copy and a third
        // stride with no home, so one 64 KiB-aligned window covers all three.
        let mut mem = TitleMem::new(3 * stride as usize, PAGE as usize);
        mem.bytes_mut()[..size].copy_from_slice(s.mem.bytes());
        mem.bytes_mut()[2 * stride as usize..2 * stride as usize + size]
            .copy_from_slice(s.mem.bytes());
        let at = mem.address();
        let window = Range::new(at, 3 * stride);
        let engine = Engine::new(window);
        engine.edit_ranges(|t| {
            t.insert(
                Range::new(at, 2 * stride),
                Home {
                    class: Class::InPlace,
                    kind: Kind::PcCached,
                    arena: ArenaId(2),
                    offset: 0,
                },
            )
            .unwrap()
        });
        engine.set_page_bytes(Box::new(FakeBytes(rig.fake.clone())));
        rig.engine = engine;
        assert!(
            rig.engine.pages.window().contains(at),
            "the source is in the window"
        );

        let desc = TextureDesc {
            source: Some(Source {
                address: at,
                ..src0.clone()
            }),
            ..s.desc.clone()
        };
        let t = rig.create(dev, 1, &desc);
        rig.flush_prelude(dev);
        let (rest, tickets) = rig.upload(dev, &t, &[0]);
        assert!(
            rest.is_empty(),
            "a class A source in the window is read at its address, got {rest:?} back"
        );
        rig.release(&tickets);
        read_back_into(
            &rig,
            dev,
            &t,
            Source {
                address: at + stride,
                ..src0.clone()
            },
        );
        let bytes = mem.bytes();
        let (want, got) = (
            &bytes[..size],
            &bytes[stride as usize..stride as usize + size],
        );
        let diff = want.iter().zip(got).position(|(a, b)| a != b);
        assert_eq!(
            diff, None,
            "title bytes differ after the round trip (first at {diff:?})"
        );

        // vk-lead's review: a source in the window with no home (a released
        // placeholder, freed memory) is neither read nor written: the upload
        // returns it not done and the readback is dropped, both counted.
        let homeless = at + 2 * stride;
        let desc2 = TextureDesc {
            source: Some(Source {
                address: homeless,
                ..src0.clone()
            }),
            ..s.desc.clone()
        };
        let t2 = rig.create(dev, 2, &desc2);
        rig.flush_prelude(dev);
        let (up0, back0) = homeless_counts();
        let (rest, tickets) = rig.upload(dev, &t2, &[0]);
        assert_eq!(rest, vec![0], "a homeless source in the window is not read");
        assert!(tickets.is_empty(), "nothing staged for it");
        assert_eq!(homeless_counts().0, up0 + 1, "counted");
        // Its readback (of t's image, into the homeless stride) writes nothing.
        let before = mem.bytes()[2 * stride as usize..].to_vec();
        read_back_into(
            &rig,
            dev,
            &t,
            Source {
                address: homeless,
                ..src0
            },
        );
        assert_eq!(
            homeless_counts().1,
            back0 + 1,
            "the dropped readback is counted"
        );
        assert_eq!(
            &mem.bytes()[2 * stride as usize..],
            &before[..],
            "nothing written into the homeless stride"
        );
        rig.end(dev, vec![t, t2]);
        k.vvl_check().unwrap();
    }

    /// A readback over a made-up piece (no card, no ring): only `Drop` and
    /// its flag are looked at.
    fn fake_readback() -> Readback {
        Readback {
            staged: Staged {
                ptr: std::ptr::null_mut(),
                buffer: vk::Buffer::null(),
                offset: 0,
                len: 0,
                ticket: Ticket(1),
            },
            subresource: 3,
            row_pitch: 0,
            done: false,
        }
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "dropped without finish_readback")]
    fn vk_cpu_dropping_an_unfinished_readback_panics_in_debug() {
        drop(fake_readback());
    }

    #[test]
    fn vk_cpu_dropping_an_unfinished_readback_is_counted_and_an_ended_one_is_not() {
        let before = leaked_readbacks();
        let r = std::panic::catch_unwind(|| drop(fake_readback()));
        assert_eq!(
            r.is_err(),
            cfg!(debug_assertions),
            "panics in debug builds only"
        );
        assert!(leaked_readbacks() > before, "the leak was counted");
        // An ended one is quiet; the card tests end theirs with each call
        // (`finish_readback`, `cancel_readback`, `abandon_readback`) and
        // would panic here in a debug build if one left its flag unset.
        let mut ended = fake_readback();
        ended.done = true;
        drop(ended);
    }

    #[test]
    fn vk_gpu_readback_piece_is_not_reused_before_finish_readback() {
        // The submitter commits `Recorded::staged` at the list's epoch and the
        // watcher recycles at it. A readback's down piece must not be in that
        // list: with the epoch passed and the ring recycled, another take must
        // still not get the piece until `finish_readback` has copied it out
        // (WP-M12; the as-built review's Top 1).
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let slab: u64 = 64 << 10;
        let rig = Rig::new(dev, "rbheld", slab, 1);
        let s = subject(formats::Swizzle::LINEAR, 33, 17, 1, 1);
        let src = s.desc.source.clone().unwrap();
        let t = rig.create(dev, 1, &s.desc);
        rig.flush_prelude(dev);
        let (rest, tickets) = rig.upload(dev, &t, &[0]);
        assert!(rest.is_empty());
        rig.release(&tickets);

        let copy = TitleMem::new(s.layout.size as usize, s.layout.alignment.max(256) as usize);
        let t2 = Texture {
            id: t.id,
            image: t.image,
            format: t.format,
            place: t.place,
            first_level: t.first_level,
            desc: TextureDesc {
                source: Some(Source {
                    address: copy.address(),
                    ..src
                }),
                ..t.desc.clone()
            },
        };
        let mut rec = rig.recorder(dev);
        let b = record_readback(&mut rec, &rig.ring, &t, 0).unwrap();
        let held = rig.run(dev, rec.finish().unwrap());
        // The submission is released and its epoch has passed.
        rig.release(&held);
        let epoch = e(rig.epoch.get());

        // The whole slab is free only if the readback's piece was let go.
        match rig.ring.take(Direction::Down, slab, 1) {
            Err(Error::Exhausted(_)) => {}
            Ok(again) => {
                rig.ring.cancel(&[again.ticket]);
                panic!("the readback's piece was handed out again before finish_readback");
            }
            Err(err) => panic!("{err}"),
        }
        assert!(rig.ring.counts()[1].0 > 0, "the readback's piece is held");

        finish_readback(&rig.engine, &rig.ring, &t2, b, epoch).unwrap();
        // Committed at a passed epoch: held until the next recycle, then free.
        assert!(rig.ring.counts()[1].0 > 0, "not freed before a recycle");
        rig.ring.recycle(epoch);
        assert_eq!(rig.ring.counts()[1].0, 0, "freed by the recycle");
        let again = rig.ring.take(Direction::Down, slab, 1).unwrap();
        rig.ring.cancel(&[again.ticket]);
        // The first mip of the title bytes came back whole.
        let (off, len) = s.desc.source.as_ref().unwrap().subresources[0];
        assert_eq!(
            &copy.bytes()[off as usize..(off + len) as usize],
            &s.mem.bytes()[off as usize..(off + len) as usize]
        );
        rig.end(dev, vec![t]);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_cancel_readback_frees_the_piece_and_a_failed_finish_still_releases_it() {
        // A readback never finished (its recording dropped unsubmitted) gives
        // its space back at once; one whose copy-out fails (no title source)
        // still commits its ticket, so it is not leaked.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let slab: u64 = 64 << 10;
        let rig = Rig::new(dev, "rbcancel", slab, 1);
        let s = subject(formats::Swizzle::LINEAR, 33, 17, 1, 1);
        let t = rig.create(dev, 1, &s.desc);
        rig.flush_prelude(dev);

        let mut rec = rig.recorder(dev);
        let b = record_readback(&mut rec, &rig.ring, &t, 0).unwrap();
        let Recorded { staged, arena, .. } = rec.finish().unwrap();
        rig.arenas.give_back(arena);
        assert!(staged.is_empty(), "the recorder holds no readback ticket");
        assert!(rig.ring.counts()[1].0 > 0);
        cancel_readback(&rig.ring, b);
        assert_eq!(rig.ring.counts()[1].0, 0, "cancelled space is free at once");

        // A failing finish: the texture handed to it has no source.
        let mut rec = rig.recorder(dev);
        let b = record_readback(&mut rec, &rig.ring, &t, 0).unwrap();
        rig.arenas.give_back(rec.finish().unwrap().arena);
        let mut bare = t.desc.clone();
        bare.source = None;
        let no_src = Texture {
            id: t.id,
            image: t.image,
            format: t.format,
            place: t.place,
            first_level: t.first_level,
            desc: bare,
        };
        finish_readback(&rig.engine, &rig.ring, &no_src, b, e(7)).unwrap_err();
        assert!(rig.ring.counts()[1].0 > 0, "held until its epoch passes");
        rig.ring.recycle(e(6));
        assert!(rig.ring.counts()[1].0 > 0, "epoch 6 has not passed 7");
        rig.ring.recycle(e(7));
        assert_eq!(rig.ring.counts()[1].0, 0, "committed even though it failed");

        // Abandoned after a submission: held until the list's epoch passes.
        let mut rec = rig.recorder(dev);
        let b = record_readback(&mut rec, &rig.ring, &t, 0).unwrap();
        rig.arenas.give_back(rec.finish().unwrap().arena);
        abandon_readback(&rig.ring, b, e(9));
        rig.ring.recycle(e(8));
        assert!(rig.ring.counts()[1].0 > 0, "epoch 8 has not passed 9");
        rig.ring.recycle(e(9));
        assert_eq!(rig.ring.counts()[1].0, 0, "free once the epoch passed");
        rig.end(dev, vec![t]);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_land_readback_lands_again_and_keeps_the_piece_until_abandoned() {
        // A list the title executes again lands its readback after each run
        // (`land_readback`, victory-gpu's texback): the bytes go into title
        // memory each time, the piece stays held through any recycle, and
        // `abandon_readback` at the last run's epoch ends it with no leak.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let slab: u64 = 64 << 10;
        let rig = Rig::new(dev, "rbland", slab, 1);
        let s = subject(formats::Swizzle::LINEAR, 33, 17, 1, 1);
        let src = s.desc.source.clone().unwrap();
        let t = rig.create(dev, 1, &s.desc);
        rig.flush_prelude(dev);
        let (rest, tickets) = rig.upload(dev, &t, &[0]);
        assert!(rest.is_empty());
        rig.release(&tickets);

        let copy = TitleMem::new(s.layout.size as usize, s.layout.alignment.max(256) as usize);
        let t2 = Texture {
            id: t.id,
            image: t.image,
            format: t.format,
            place: t.place,
            first_level: t.first_level,
            desc: TextureDesc {
                source: Some(Source {
                    address: copy.address(),
                    ..src
                }),
                ..t.desc.clone()
            },
        };
        let leaked = leaked_readbacks();
        let mut rec = rig.recorder(dev);
        let b = record_readback(&mut rec, &rig.ring, &t, 0).unwrap();
        let held = rig.run(dev, rec.finish().unwrap());
        rig.release(&held);
        let epoch = e(rig.epoch.get());
        let (off, len) = s.desc.source.as_ref().unwrap().subresources[0];
        let (off, len) = (off as usize, len as usize);
        let want = s.mem.bytes()[off..off + len].to_vec();

        land_readback(&rig.engine, &t2, &b).unwrap();
        assert_eq!(&copy.bytes()[off..off + len], &want[..], "first landing");
        // The title (or anyone) changes the bytes; a later landing of the
        // same piece writes them again.
        // SAFETY: our own title buffer, `len` bytes from `off`.
        unsafe { std::ptr::write_bytes((copy.address() as usize + off) as *mut u8, 0xa5, len) };
        land_readback(&rig.engine, &t2, &b).unwrap();
        // The texels again; the row padding (zero in the source) keeps what
        // title memory held, as a landing writes texels only.
        let got = &copy.bytes()[off..off + len];
        let wrong = got
            .iter()
            .zip(&want)
            .position(|(&g, &w)| g != w && !(w == 0 && g == 0xa5));
        assert_eq!(wrong, None, "landed again (first difference)");
        assert!(got.iter().zip(&want).filter(|(g, w)| g == w).count() > len / 2);
        // Landing ends nothing: a recycle past the epoch keeps the piece.
        rig.ring.recycle(epoch);
        assert!(rig.ring.counts()[1].0 > 0, "held by the readback");
        abandon_readback(&rig.ring, b, epoch);
        rig.ring.recycle(epoch);
        assert_eq!(rig.ring.counts()[1].0, 0, "free once abandoned");
        assert_eq!(leaked_readbacks(), leaked, "nothing leaked");
        rig.end(dev, vec![t]);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_tile_readbacks_and_store_tiled_write_what_land_readback_writes() {
        // victory-gpu's texback lands a list's readbacks in two steps: the
        // tiling into a buffer of its own with no lock held
        // (`tile_readbacks`), then the tiled runs into title memory
        // (`store_tiled`). Title memory ends up byte for byte as
        // `land_readback` leaves it, whatever the buffer held before and
        // whatever lies between the runs (padding, subresources not read
        // back keep the title's bytes): a linear texture with row padding
        // (33x17) and a 64 KiB-swizzled one with mips and layers, part of
        // whose subresources are read back.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let rig = Rig::new(dev, "rbtile", 4 << 20, 4);
        let leaked = leaked_readbacks();
        let mut made = Vec::new();
        for (id, (s, picked)) in [
            (subject(formats::Swizzle::LINEAR, 33, 17, 1, 1), vec![0u32]),
            (
                subject(formats::Swizzle::SW_64KB_S, 300, 200, 6, 2),
                vec![0, 3, 5, 7],
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let src = s.desc.source.clone().unwrap();
            let t = rig.create(dev, id as u32 + 1, &s.desc);
            rig.flush_prelude(dev);
            let all: Vec<u32> = (0..src.subresources.len() as u32).collect();
            let (rest, tickets) = rig.upload(dev, &t, &all);
            assert!(rest.is_empty());
            rig.release(&tickets);
            let mut rec = rig.recorder(dev);
            let rbs: Vec<Readback> = picked
                .iter()
                .map(|&i| record_readback(&mut rec, &rig.ring, &t, i).unwrap())
                .collect();
            let held = rig.run(dev, rec.finish().unwrap());
            rig.release(&held);
            let epoch = e(rig.epoch.get());

            let size = s.layout.size as usize;
            let align = s.layout.alignment.max(256) as usize;
            let at = |mem: &TitleMem| Texture {
                id: t.id,
                image: t.image,
                format: t.format,
                place: t.place,
                first_level: t.first_level,
                desc: TextureDesc {
                    source: Some(Source {
                        address: mem.address(),
                        ..src.clone()
                    }),
                    ..t.desc.clone()
                },
            };
            let mut by_land = TitleMem::new(size, align);
            let mut by_store = TitleMem::new(size, align);
            by_land.bytes_mut().fill(0xa5);
            by_store.bytes_mut().fill(0xa5);
            let (tl, ts) = (at(&by_land), at(&by_store));
            for r in &rbs {
                land_readback(&rig.engine, &tl, r).unwrap();
            }
            assert!(
                lands_in_place(&rig.engine, &ts),
                "memory the engine does not hold"
            );
            // A buffer that held other bytes (another texture's).
            let mut scratch = vec![0x3cu8; size + 4096];
            let runs = tile_readbacks(&ts, &rbs, &mut scratch).unwrap();
            assert!(!runs.is_empty());
            assert!(
                runs.windows(2).all(|w| w[0].0 + w[0].1 < w[1].0),
                "sorted and merged: {runs:?}"
            );
            store_tiled(&ts, &scratch, &runs).unwrap();
            let (a, b) = (by_land.bytes(), by_store.bytes());
            assert_eq!(
                a.iter().zip(b).position(|(x, y)| x != y),
                None,
                "{:?}: the same bytes as land_readback (first difference)",
                s.desc.extent
            );
            // The runs are what the readbacks cover: the texels of the
            // subresources read back, nothing else.
            let covered: usize = runs.iter().map(|r| r.1).sum();
            assert!(covered < size || (picked.len() == all.len() && s.desc.mips == 1));
            assert!(a.iter().filter(|&&x| x != 0xa5).count() <= covered);
            for r in rbs {
                abandon_readback(&rig.ring, r, epoch);
            }
            rig.ring.recycle(epoch);
            made.push(t);
        }
        rig.end(dev, made);
        assert_eq!(leaked_readbacks(), leaked, "nothing leaked");
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_create_registers_the_source_range_and_retire_forgets_it() {
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let rig = Rig::new(dev, "register", 1 << 20, 1);
        let s = subject(formats::Swizzle::LINEAR, 33, 17, 4, 2);
        let src = s.desc.source.clone().unwrap();
        let with_source = TextureId(1);
        let plain = TextureId(2);

        let t = rig.create(dev, 1, &s.desc);
        assert!(rig.prelude.pending() >= 1, "the creation prelude is queued");
        assert_eq!(rig.engine.textures.len(), 1);
        // The engine reports the id over every subresource's bytes (the watch
        // covers them all), and not below the texture.
        for (i, &(off, len)) in src.subresources.iter().enumerate() {
            let r = Range::new(src.address + off, len);
            assert_eq!(
                rig.engine.textures.over(r),
                vec![(with_source, r)],
                "subresource {i}"
            );
        }
        let end = src.subresources.iter().map(|&(o, l)| o + l).max().unwrap();
        assert!(
            rig.engine
                .textures
                .over(Range::new(src.address - 4096, 4096))
                .is_empty(),
            "nothing watched below the texture"
        );
        assert!(
            rig.engine
                .textures
                .over(Range::new(src.address + end + (1 << 20), 4096))
                .is_empty(),
            "nothing watched far above it"
        );
        // `create` tracked its levels with the residency policy and reported
        // every one present (no `set_present` of the test's): the policy
        // wants the finest. An id it was never told about wants nothing.
        assert_eq!(rig.policy.wanted(with_source), Some(0));
        // And resident from level 0 (WP-20b: `create` says what it made, so
        // the policy's bytes and eviction see the texture).
        let held = rig.policy.resident(with_source).expect("reported resident");
        assert_eq!(held.first_level, 0);
        assert_eq!(rig.policy.resident_bytes(), held.bytes);
        assert!(held.bytes > 0);
        assert_eq!(rig.policy.wanted(plain), None);

        // A texture without a Source registers nothing, with either.
        let mut no_source = s.desc.clone();
        no_source.source = None;
        let t2 = rig.create(dev, 2, &no_source);
        rig.flush_prelude(dev);
        assert_eq!(
            rig.engine.textures.len(),
            1,
            "no watch for a texture with no Source"
        );
        assert_eq!(rig.policy.wanted(plain), None, "no levels tracked for it");
        rig.retire(dev, t2, 3);
        assert_eq!(rig.engine.textures.len(), 1, "retiring it leaves the other");
        assert_eq!(rig.policy.wanted(with_source), Some(0));

        // Retire forgets both at once, long before the image goes.
        rig.retire(dev, t, 7);
        assert!(rig.engine.textures.is_empty());
        let r = Range::new(src.address, 1);
        assert!(rig.engine.textures.over(r).is_empty());
        assert_eq!(rig.policy.wanted(with_source), None, "the policy forgot it");
        assert!(
            rig.in_use() > 0,
            "the image's place is not freed before `last`"
        );
        rig.end(dev, vec![]);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_create_tracks_only_sampled_only_textures() {
        // WP-M16: residency may only ever touch sampled-only textures. A
        // render target, depth target or storage image with a source (an
        // addressable layout) is watched and uploaded like any other, but
        // never tracked: vkdesc does not offset render-target views on a
        // shrunk image, and an unordered view of a dropped level is refused.
        use vk::ImageUsageFlags as U;
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let rig = Rig::new(dev, "track-usage", 1 << 20, 1);
        // (name, dxgi, usage, tracked). Format 40 is D32_FLOAT (4 bytes a
        // texel, as the subject's RGBA8).
        let cases = [
            ("sampled", 28, U::SAMPLED, true),
            ("color", 28, U::SAMPLED | U::COLOR_ATTACHMENT, false),
            ("storage", 28, U::SAMPLED | U::STORAGE, false),
            ("depth", 40, U::SAMPLED | U::DEPTH_STENCIL_ATTACHMENT, false),
            (
                "color+storage",
                28,
                U::SAMPLED | U::COLOR_ATTACHMENT | U::STORAGE,
                false,
            ),
        ];
        let mut made = Vec::new();
        for (n, &(name, dxgi, usage, tracked)) in cases.iter().enumerate() {
            let id = n as u32 + 1;
            let mut s = subject(formats::Swizzle::LINEAR, 33, 17, 4, 2);
            s.desc.dxgi = dxgi;
            s.desc.usage = usage | U::TRANSFER_SRC | U::TRANSFER_DST;
            let t = rig.create(dev, id, &s.desc);
            let tid = TextureId(id);
            assert_eq!(
                rig.policy.wanted(tid),
                tracked.then_some(0),
                "{name}: tracked by the policy only if sampled-only"
            );
            assert_eq!(
                rig.policy.resident(tid).is_some(),
                tracked,
                "{name}: reported resident only if tracked"
            );
            // The watch is not the policy's: every texture with a source has it.
            let src = s.desc.source.clone().unwrap();
            let r = Range::new(src.address, 1);
            assert!(
                rig.engine.textures.over(r).iter().any(|&(i, _)| i == tid),
                "{name}: the engine watches it"
            );
            made.push((t, s));
        }
        // Retire forgets the watch and the policy for all of them, tracked or
        // not (the policy's forget of an id it never had is a no-op).
        for (i, (t, _)) in made.into_iter().enumerate() {
            rig.retire(dev, t, 10 + i as u64);
        }
        assert!(rig.engine.textures.is_empty());
        assert_eq!(rig.policy.resident_bytes(), 0);
        rig.end(dev, vec![]);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_upload_past_an_almost_full_ring_returns_the_rest_and_a_later_call_finishes() {
        // One 64 KiB slab with 56 KiB taken: the 16 KiB first mip (and with it
        // some others) cannot be staged. The call returns them (`Ok`, not an
        // error), the ring counts a refusal, and once the filler and the
        // first batch are released a second call stages the rest.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let rig = Rig::new(dev, "exhaust", 64 << 10, 1);
        let s = subject(formats::Swizzle::LINEAR, 64, 64, 4, 1);
        let t = rig.create(dev, 1, &s.desc);
        rig.flush_prelude(dev);
        let all: Vec<u32> = (0..4).collect();

        let filler = rig.ring.take(Direction::Up, 56 << 10, 256).unwrap();
        let before = rig.ring.counts()[0].1;
        let (up, tickets) = rig.upload_ring(dev, &t, &all);
        assert!(up.ring_full, "WP-M23b: this call's own take was refused");
        let rest = up.not_done;
        assert!(!rest.is_empty(), "8 KiB of ring cannot take a 16 KiB mip");
        assert!(
            rest.contains(&0),
            "the 16 KiB mip is among those not done: {rest:?}"
        );
        let mut sorted = rest.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), rest.len(), "each at most once: {rest:?}");
        assert!(
            rest.iter().all(|i| all.contains(i)),
            "only ones asked for: {rest:?}"
        );
        assert!(
            rig.ring.counts()[0].1 > before,
            "the ring refused (Exhausted, counted)"
        );
        let done = all.len() - rest.len();
        assert_eq!(
            tickets.is_empty(),
            done == 0,
            "tickets exactly when something was staged ({done} done)"
        );
        rig.release(&tickets);
        rig.ring.cancel(&[filler.ticket]);

        // WP-M23b: another ring user refused just before (the release path's
        // page uploads share the up ring) doesn't make this call's flag. The
        // hog is the whole up slab: the rig's single 64 KiB slab (`Rig::new`
        // above); change both together.
        let hog = rig.ring.take(Direction::Up, 64 << 10, 256).unwrap();
        let other = rig.ring.counts()[0].1;
        assert!(rig.ring.take(Direction::Up, 4 << 10, 256).is_err());
        assert!(
            rig.ring.counts()[0].1 > other,
            "the other user's refusal counted"
        );
        rig.ring.cancel(&[hog.ticket]);

        let (up2, tickets) = rig.upload_ring(dev, &t, &rest);
        assert!(!up2.ring_full, "no refusal of its own: {up2:?}");
        let rest2 = up2.not_done;
        assert!(rest2.is_empty(), "the later call finishes them: {rest2:?}");
        assert!(!tickets.is_empty());
        rig.release(&tickets);
        // Every subresource made it, the early ones and the late ones.
        read_back_and_compare(&rig, dev, &t, &s);
        rig.end(dev, vec![t]);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_retire_nulls_its_heap_slots_first_and_frees_after_last() {
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let rig = Rig::new(dev, "retire", 1 << 20, 1);
        let usage = vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::TRANSFER_DST;
        let t = rig.create(dev, 1, &r32_desc(usage));
        rig.flush_prelude(dev);
        const V: u32 = 0xA1B2_C3D4;
        fill_2x2(dev, &t, [V, 0, 0, 0]);

        // Slot 1 reads the texture as a sampled image, slot 2 as a storage
        // image; slot 3 is a null sampled image the program reads as floats.
        let rd = Reader::new(dev, &rig, 4);
        put_view(
            dev,
            &rig,
            &t,
            vk::Format::R32_UINT,
            false,
            1,
            NullKind::SampledImage,
        );
        put_view(
            dev,
            &rig,
            &t,
            vk::Format::R32_UINT,
            true,
            2,
            NullKind::StorageImage,
        );
        rig.heap.write_null(3, NullKind::SampledImage).unwrap();
        let live = rd.read(dev, &rig, 3, 1, 2);
        assert_eq!((live[12], live[16]), (V, V), "both slots read the texel");
        assert_eq!(rig.views.counts().0, 2, "two views of the image");

        let size = t.place.size;
        assert!(size > 0);
        let held = rig.in_use();
        assert!(held >= size);
        rig.retire(dev, t, 5);

        // Back from `retire`, nothing has run on the card side yet: the slots
        // already read as nulls (of their own kinds: the program would
        // misread a null of another), the image's place is still held.
        let gone = rd.read(dev, &rig, 3, 1, 2);
        assert_eq!(
            (gone[12], gone[16]),
            (0, 0),
            "both slots were nulled before the image goes"
        );
        assert_eq!(rig.views.counts().0, 0, "the image's views left the cache");
        assert!(
            rig.retired.pending() > 0,
            "the image and its views wait for `last`"
        );
        assert_eq!(rig.in_use(), held, "the place is still held");
        assert_eq!(rig.retired.reached(e(4)), 0, "epoch 4 has not passed 5");
        assert_eq!(rig.in_use(), held, "still held at epoch 4");
        assert!(rig.retired.reached(e(5)) >= 1, "epoch 5 has");
        assert_eq!(rig.retired.pending(), 0);
        assert_eq!(rig.in_use(), held - size, "the place is free after `last`");
        rd.destroy(dev);
        rig.end(dev, vec![]);
        k.vvl_check().unwrap();
    }

    /// Textures retire on one thread (as on `vk-dead-drain`) while two others
    /// give the slots that name them to buffers: no buffer's descriptor is
    /// replaced by a null of the retire. (With the nulls written after the
    /// index had been let go of, some were in nearly every round.)
    #[test]
    fn vk_gpu_a_buffer_in_a_retiring_textures_slot_is_not_nulled() {
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let rig = Rig::new(dev, "retire-race", 1 << 20, 1);
        let buffer = dev
            .buffer(256, vk::BufferUsageFlags::STORAGE_BUFFER, host())
            .unwrap();
        let desc = crate::desc::BufferDesc::Storage {
            address: buffer.address,
            len: 256,
            writable: false,
        };
        const SLOTS: u32 = 240;
        const SPARE: u32 = 250;
        rig.heap.write_buffer(dev, SPARE, &desc, None).unwrap();
        let want = rig.heap.slot_bytes(SPARE);
        for round in 0..100u32 {
            let ts: Vec<_> = (0..4)
                .map(|i| {
                    let usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
                    rig.create(dev, round * 4 + i + 1, &r32_desc(usage))
                })
                .collect();
            rig.flush_prelude(dev);
            for slot in 0..SLOTS {
                put_view(
                    dev,
                    &rig,
                    &ts[slot as usize % ts.len()],
                    vk::Format::R32_UINT,
                    false,
                    slot,
                    NullKind::SampledImage,
                );
            }
            let start = std::sync::Barrier::new(3);
            let (heap, views) = (&rig.heap, &rig.views);
            std::thread::scope(|s| {
                for w in 0..2u32 {
                    let (start, desc) = (&start, &desc);
                    s.spawn(move || {
                        start.wait();
                        // As `vkdesc` writes a buffer over an image.
                        for slot in (0..SLOTS).rev().filter(|s| s % 2 == w) {
                            if views.maybe_noted(slot) {
                                views.slot_cleared(slot);
                            }
                            heap.write_buffer(dev, slot, desc, None).unwrap();
                        }
                    });
                }
                start.wait();
                super::retire_many(
                    ts.into_iter().map(|t| (t, e(1))).collect(),
                    dev,
                    views,
                    heap,
                    &rig.arena,
                    &rig.engine,
                    &rig.policy,
                    &rig.retired,
                );
            });
            for slot in 0..SLOTS {
                assert_eq!(heap.slot_bytes(slot), want, "round {round}, slot {slot}");
            }
            rig.retired.reached(e(1));
        }
        dev.free(&buffer);
        rig.end(dev, vec![]);
        k.vvl_check().unwrap();
    }

    // ---- GPU: class B sources ---------------------------------------------------

    /// Maps `n` pages of section 1 from `first` at `va` (class B).
    fn map_pages(rig: &Rig, va: u64, first: u32, n: u32) {
        for i in 0..n {
            rig.engine.map(va + u64::from(i) * PAGE, pg(first + i));
        }
    }

    /// Puts `s`'s title bytes into section 1 from page `first` and maps them
    /// at `va`; returns the `Source` that names them there. `va` is not an
    /// address of this process: only `with_page_bytes` reaches the bytes.
    fn put_class_b(rig: &Rig, s: &Subject, va: u64, first: u32) -> Source {
        rig.fake.write(u64::from(first) * PAGE, s.mem.bytes());
        map_pages(rig, va, first, s.layout.size.div_ceil(PAGE) as u32);
        Source {
            address: va,
            ..s.desc.source.clone().unwrap()
        }
    }

    #[test]
    fn vk_gpu_class_b_source_is_read_and_written_through_page_bytes_only() {
        // A class B texture's bytes are in section pages the engine hands out
        // (`with_page_bytes`); its title address is not dereferenceable here,
        // so any direct read or write would fault. The round trip lands in
        // other pages, and the write-back is logged as `Producer::Hle`
        // (so the pages are pushed back to the card).
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let rig = Rig::new(dev, "classb", 4 << 20, 1);
        // 92160 bytes of title memory: two pages, with a mip across the seam.
        let s = subject(formats::Swizzle::LINEAR, 64, 64, 4, 3);
        let pages = s.layout.size.div_ceil(PAGE) as u32;
        assert_eq!(pages, 2);
        let (src_va, dst_va) = (POOL + 0x10_0000, POOL + 0x20_0000);
        let src = put_class_b(&rig, &s, src_va, 0);
        map_pages(&rig, dst_va, 32, pages);
        let mut desc = s.desc.clone();
        desc.source = Some(src.clone());
        let t = rig.create(dev, 1, &desc);
        rig.flush_prelude(dev);
        assert_eq!(
            rig.engine.textures.over(Range::new(src_va, 1)),
            vec![(TextureId(1), Range::new(src_va, 1))],
            "watched at its class B address"
        );

        let all: Vec<u32> = (0..src.subresources.len() as u32).collect();
        let (rest, tickets) = rig.upload(dev, &t, &all);
        assert!(rest.is_empty(), "nothing is card-owned: {rest:?}");
        rig.release(&tickets);
        let asked = rig.fake.asked();
        assert!(!asked.is_empty(), "the bytes were read through page bytes");
        assert!(
            asked
                .iter()
                .all(|p| p.section == SectionId(1) && p.page < pages),
            "only the source's pages were asked for: {asked:?}"
        );

        let dst = Source {
            address: dst_va,
            ..src.clone()
        };
        read_back_into(&rig, dev, &t, dst);
        let got = rig.fake.read(32 * PAGE, s.layout.size as usize);
        let diff = got.iter().zip(s.mem.bytes()).position(|(a, b)| a != b);
        assert_eq!(
            diff, None,
            "the destination pages hold the bytes (first diff at {diff:?})"
        );
        let dst_pages: Vec<PhysPage> = (32..32 + pages).map(pg).collect();
        let logged = rig.engine.log.pending_on(&dst_pages);
        assert!(
            !logged.is_empty(),
            "the write-back was logged for the pages"
        );
        assert!(logged.iter().all(|(r, _)| dst_pages.contains(&r.page)));
        let src_pages: Vec<PhysPage> = (0..pages).map(pg).collect();
        assert!(
            rig.engine.log.pending_on(&src_pages).is_empty(),
            "nothing was written to the source's pages"
        );
        rig.end(dev, vec![t]);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_class_b_subresources_on_a_card_owned_page_come_back_not_done_and_unread() {
        // Page 1 of the source is claimed by the card: every subresource with
        // a byte on it is returned as not done, the others are uploaded, and
        // the card-owned page's bytes are never asked for (a fault there
        // would deadlock the release). Its page 0 is untouched.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let rig = Rig::new(dev, "cardowned", 4 << 20, 1);
        let s = subject(formats::Swizzle::LINEAR, 64, 64, 4, 3);
        let src_va = POOL + 0x10_0000;
        let src = put_class_b(&rig, &s, src_va, 0);
        let mut desc = s.desc.clone();
        desc.source = Some(src.clone());
        let t = rig.create(dev, 1, &desc);
        rig.flush_prelude(dev);

        rig.engine.owners.note_gpu_write(
            &[PhysRange {
                page: pg(1),
                offset: 0,
                len: PAGE as u32,
            }],
            e(9),
        );
        assert!(matches!(rig.engine.owners.owner(pg(1)), Owner::Gpu(_)));
        assert_eq!(rig.engine.owners.owner(pg(0)), Owner::Cpu);
        let on_page_1 = |&(off, len): &(u64, u64)| off + len > PAGE && off < 2 * PAGE;
        let want: Vec<u32> = (0..src.subresources.len() as u32)
            .filter(|&i| on_page_1(&src.subresources[i as usize]))
            .collect();
        assert!(
            !want.is_empty() && want.len() < src.subresources.len(),
            "some subresources on the card's page, some not: {want:?}"
        );

        let all: Vec<u32> = (0..src.subresources.len() as u32).collect();
        let (mut rest, tickets) = rig.upload(dev, &t, &all);
        rest.sort_unstable();
        assert_eq!(rest, want, "the subresources touching the card-owned page");
        assert!(
            unmapped_subresources(&rig.engine, &t, &rest).is_empty(),
            "card-owned is not unmapped: those are retried"
        );
        assert!(
            !rig.fake.asked().contains(&pg(1)),
            "the card-owned page's bytes were never read: {:?}",
            rig.fake.asked()
        );
        assert!(!tickets.is_empty(), "the others were staged");
        rig.release(&tickets);
        assert!(matches!(rig.engine.owners.owner(pg(1)), Owner::Gpu(_)));
        rig.end(dev, vec![t]);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_class_b_subresources_on_an_unmapped_page_are_told_apart_from_card_owned_ones() {
        // WP-M20b: page 1 of the source has nothing mapped. `record_upload`
        // returns the subresources touching it as not done, and
        // `unmapped_subresources` names exactly those (the caller drops them
        // from its retry set: xmem's map marks the texture again), none of the
        // others.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let rig = Rig::new(dev, "unmapped", 4 << 20, 1);
        let s = subject(formats::Swizzle::LINEAR, 64, 64, 4, 3);
        let src_va = POOL + 0x10_0000;
        let src = put_class_b(&rig, &s, src_va, 0);
        let mut desc = s.desc.clone();
        desc.source = Some(src.clone());
        let t = rig.create(dev, 1, &desc);
        rig.flush_prelude(dev);
        assert_eq!(rig.engine.unmap(src_va + PAGE), Some(pg(1)));
        let on_page_1 = |&(off, len): &(u64, u64)| off + len > PAGE && off < 2 * PAGE;
        let want: Vec<u32> = (0..src.subresources.len() as u32)
            .filter(|&i| on_page_1(&src.subresources[i as usize]))
            .collect();
        assert!(!want.is_empty() && want.len() < src.subresources.len());
        let all: Vec<u32> = (0..src.subresources.len() as u32).collect();
        assert_eq!(unmapped_subresources(&rig.engine, &t, &all), want);
        let (mut rest, tickets) = rig.upload(dev, &t, &all);
        rest.sort_unstable();
        assert_eq!(rest, want, "not done: the same ones");
        // Mapped again: none.
        rig.engine.map(src_va + PAGE, pg(1));
        assert!(unmapped_subresources(&rig.engine, &t, &all).is_empty());
        rig.release(&tickets);
        rig.end(dev, vec![t]);
        k.vvl_check().unwrap();
    }

    // ---- CPU: presence and the level a texture is made at (WP-M17) ----

    /// A class B texture's subresources: level 0 = 4 pages, level 1 = 2, level
    /// 2 = 1, levels 3 and 4 the tail (one shared page).
    fn streamed_subs() -> Vec<(u64, u64)> {
        vec![
            (0, 4 * PAGE),
            (4 * PAGE, 2 * PAGE),
            (6 * PAGE, PAGE),
            (7 * PAGE, PAGE),
            (7 * PAGE, PAGE),
        ]
    }

    fn streamed_desc(address: u64) -> TextureDesc {
        let source = Source {
            address,
            tiling: 0,
            subresources: streamed_subs(),
            source_bda: None,
        };
        desc_with(5, 1, Some(source))
    }

    fn class_b_engine() -> Engine {
        let window = Range::new(A, 1 << 30);
        let e = Engine::new(window);
        e.edit_ranges(|t| {
            t.insert(
                window,
                Home {
                    class: Class::Section,
                    kind: Kind::CardOnly,
                    arena: ArenaId(1),
                    offset: 0,
                },
            )
            .unwrap()
        });
        e
    }

    fn stream_in(e: &Engine, first: u64, n: u64) {
        for k in 0..n {
            let page = PhysPage {
                section: SectionId(1),
                page: (first + k) as u32,
            };
            e.map(A + (first + k) * PAGE, page);
        }
    }

    #[test]
    fn vk_cpu_presence_is_what_the_page_table_maps_and_only_for_tracked_textures() {
        let e = class_b_engine();
        let d = streamed_desc(A);
        assert_eq!(presence(&e, &d), Some(vec![false; 5]));
        stream_in(&e, 6, 2); // level 2 and the tail
        assert_eq!(presence(&e, &d), Some(vec![false, false, true, true, true]));
        stream_in(&e, 0, 6);
        assert_eq!(presence(&e, &d), Some(vec![true; 5]));
        // No source: nothing to follow. A render target is never traced.
        let mut none = d.clone();
        none.source = None;
        assert_eq!(presence(&e, &none), None);
        let mut rt = d.clone();
        rt.usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
        assert_eq!(presence(&e, &rt), None);
    }

    #[test]
    fn vk_cpu_a_texture_is_made_at_the_unbroken_present_run() {
        let d = streamed_desc(A);
        let first = |p: &[bool]| first_level_for(&d, p);
        assert_eq!(first(&[true; 5]), 0, "everything mapped: everything");
        assert_eq!(first(&[false, true, true, true, true]), 1);
        assert_eq!(first(&[false, false, true, true, true]), 2);
        // A hole: level 0 present but level 1 not is only a broken run.
        assert_eq!(first(&[true, false, true, true, true]), 2);
        assert_eq!(first(&[true, true, false, true, true]), 3);
        // The tail not whole, or nothing mapped: the tail only (the image holds
        // at least the tail, a texture with nothing mapped is not refused).
        assert_eq!(first(&[true, true, true, false, true]), 3);
        assert_eq!(first(&[false; 5]), 3);
        // Wrong length, no source: whole.
        assert_eq!(first(&[true; 4]), 0);
        let mut none = d.clone();
        none.source = None;
        assert_eq!(first_level_for(&none, &[false; 5]), 0);
        // No tail (every level its own bytes): the last level stands in.
        let source = Source {
            address: A,
            tiling: 0,
            subresources: vec![(0, 4 * PAGE), (4 * PAGE, 2 * PAGE), (6 * PAGE, PAGE)],
            source_bda: None,
        };
        let d3 = desc_with(3, 1, Some(source));
        assert_eq!(first_level_for(&d3, &[false; 3]), 2);
        assert_eq!(first_level_for(&d3, &[false, true, true]), 1);
    }

    #[test]
    fn vk_cpu_source_bda_uses_zero_copy_arena_and_falls_back_on_unsupported() {
        let s = subject(formats::Swizzle::SW_64KB_S, 256, 256, 5, 2);
        let src = s.desc.source.as_ref().unwrap();
        let t = Texture {
            id: TextureId(42),
            image: vk::Image::null(),
            format: vk::Format::R8G8B8A8_UNORM,
            desc: s.desc.clone(),
            place: null_place(),
            first_level: 0,
        };
        let sh = shape(&t, src).unwrap();
        let base_bda = 0x10_0000_0000u64;

        // Every mip and array slice of a supported tiled 2D layout resolves to
        // `Tiled::Arena(base_bda)` with zero `StagingRing::Up` raw ticket.
        for idx in 0..src.subresources.len() as u32 {
            let job = Job::whole(idx, sub_of(&t, src, &sh, idx).unwrap(), Vec::new());
            let g = gpu_source_bda(&sh, src.address, &job, base_bda)
                .expect("supported tiled mip uses source_bda");
            assert_eq!(g.ticket(), None, "zero Direction::Up raw piece taken");
            assert!(g.mips);
            assert!(matches!(g.tiled, Tiled::Arena(a) if a == base_bda));
        }

        // Non-4-byte row widths (e.g. R8 33x17) pad `pitch_bytes` cleanly.
        let r8_layout = formats::Layout::new(&formats::Desc {
            dimension: formats::Dimension::Tex2d,
            width: 33,
            height: 17,
            depth: 1,
            mips: 4,
            samples: 1,
            element_bytes: 1,
            block: 1,
            swizzle: formats::Swizzle::SW_64KB_D,
        })
        .unwrap();
        let r8_subs: Vec<(u64, u64)> = (0..4)
            .map(|m| {
                let off = r8_layout.mips[m].offset;
                let next = r8_layout
                    .mips
                    .iter()
                    .map(|o| o.offset)
                    .filter(|&o| o > off)
                    .min()
                    .unwrap_or(r8_layout.slice_size);
                (off, next - off)
            })
            .collect();
        let r8_src = Source {
            address: 0x2_0000_0000,
            tiling: formats::Swizzle::SW_64KB_D.0,
            subresources: r8_subs,
            source_bda: Some(base_bda),
        };
        let r8_tex = Texture {
            id: TextureId(43),
            image: vk::Image::null(),
            format: vk::Format::R8_UNORM,
            desc: TextureDesc {
                dxgi: 61,
                image_type: vk::ImageType::TYPE_2D,
                extent: vk::Extent3D {
                    width: 33,
                    height: 17,
                    depth: 1,
                },
                mips: 4,
                layers: 1,
                samples: vk::SampleCountFlags::TYPE_1,
                usage: vk::ImageUsageFlags::SAMPLED,
                source: Some(r8_src.clone()),
            },
            place: null_place(),
            first_level: 0,
        };
        let r8_sh = shape(&r8_tex, &r8_src).unwrap();
        let r8_job = Job::whole(0, sub_of(&r8_tex, &r8_src, &r8_sh, 0).unwrap(), Vec::new());
        let g = gpu_source_bda(&r8_sh, r8_src.address, &r8_job, base_bda)
            .expect("R8 unaligned row width pads cleanly on source_bda");
        assert_eq!(g.params.pitch_bytes, 36);
        assert!(matches!(g.tiled, Tiled::Arena(a) if a == base_bda));

        // Unaligned BDA, zero BDA, short range, wrong delta -> Shape reject (CPU fallback).
        let mut job = Job::whole(0, sub_of(&t, src, &sh, 0).unwrap(), Vec::new());
        assert!(matches!(
            gpu_source_bda(&sh, src.address, &job, 0),
            Err(Reject::Shape)
        ));
        assert!(matches!(
            gpu_source_bda(&sh, src.address, &job, base_bda + 2),
            Err(Reject::Shape)
        ));
        let full_range = job.sub.range;
        job.sub.range.end -= 1;
        assert!(matches!(
            gpu_source_bda(&sh, src.address, &job, base_bda),
            Err(Reject::Shape)
        ));
        job.sub.range = full_range;
        assert!(matches!(
            gpu_source_bda(&sh, src.address - 256, &job, base_bda),
            Err(Reject::Shape)
        ));

        // LINEAR layout -> Layout reject (CPU fallback).
        let lin = subject(formats::Swizzle::LINEAR, 64, 64, 1, 1);
        let lin_src = lin.desc.source.as_ref().unwrap();
        let lin_tex = Texture {
            id: TextureId(44),
            image: vk::Image::null(),
            format: vk::Format::R8G8B8A8_UNORM,
            desc: lin.desc.clone(),
            place: null_place(),
            first_level: 0,
        };
        let lin_sh = shape(&lin_tex, lin_src).unwrap();
        let lin_job = Job::whole(
            0,
            sub_of(&lin_tex, lin_src, &lin_sh, 0).unwrap(),
            Vec::new(),
        );
        assert!(matches!(
            gpu_source_bda(&lin_sh, lin_src.address, &lin_job, base_bda),
            Err(Reject::Layout)
        ));
    }

    #[test]
    fn vk_gpu_mips_source_bda_zero_copy_detile_and_fallback() {
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        if !gpu_detile_ready(&dev.device) {
            return;
        }
        let rig = Rig::new(dev, "mips-bda", 16 << 20, 2);
        let pool = crate::mem::mips_slab::MipsSlabPool::with_limits(dev, 4 << 20, 8 << 20);
        let s = subject(formats::Swizzle::SW_64KB_S, 256, 256, 5, 2);
        let block = pool.alloc(s.layout.size as usize).expect("mips slab block");
        assert_eq!(block.ptr % crate::mem::mips_slab::MIPS_BLOCK_ALIGN, 0);
        assert_eq!(block.bda % 256, 0);
        assert!(
            crate::mem::mips_slab::outside_page_window(block.ptr as u64, block.cap as u64),
            "mips slab block must lie outside victory-mem page-table window"
        );
        let st = pool.stats();
        assert_eq!(st.slabs, 1);
        assert!(st.host_cached, "mips slab should select HOST_CACHED memory");
        // SAFETY: `block` is host-visible mapped for `block.cap >= s.layout.size`.
        unsafe {
            (block.ptr as *mut u8)
                .copy_from_nonoverlapping(s.mem.bytes().as_ptr(), s.layout.size as usize);
        }
        let src0 = s.desc.source.as_ref().unwrap();
        let n = src0.subresources.len() as u32;
        let all: Vec<u32> = (0..n).collect();
        let desc = TextureDesc {
            source: Some(Source {
                address: block.ptr as u64,
                tiling: src0.tiling,
                subresources: src0.subresources.clone(),
                source_bda: Some(block.bda),
            }),
            ..s.desc.clone()
        };
        let t = rig.create(dev, 1, &desc);
        rig.flush_prelude(dev);

        let before = mips_gpu_detile_counts();
        let up_before = rig.ring.counts()[0].0;
        let prepared =
            prepare_upload_ring_planned(&rig.ring, &rig.engine, true, &t, &all, None).unwrap();
        assert!(prepared.not_done.is_empty());
        assert_eq!(prepared.gpu.iter().flatten().count(), n as usize);
        assert!(
            prepared.gpu.iter().flatten().all(|g| g.mips
                && g.ticket().is_none()
                && matches!(g.tiled, Tiled::Arena(a) if a == block.bda)),
            "every subresource uses zero-copy Tiled::Arena(bda) with no raw Up ticket"
        );
        if crate::mem::staging::detile_vram() {
            assert_eq!(
                rig.ring.counts()[0].0,
                up_before,
                "zero Direction::Up staging bytes consumed when Card VRAM scratch is available"
            );
        }
        let mut tickets = Vec::new();
        dev.once(|cb| {
            emit_uploads(
                &dev.device,
                cb,
                std::slice::from_ref(&prepared),
                &mut tickets,
            )
        })
        .unwrap();
        assert_eq!(
            tickets.len(),
            n as usize,
            "only linear tickets, no raw tickets"
        );
        rig.release(&tickets);
        let after = mips_gpu_detile_counts();
        assert_eq!(after.0 - before.0, u64::from(n));
        assert!(after.1 > before.1);
        assert_eq!(after.2 - before.2, 0);
        read_back_and_compare(&rig, dev, &t, &s);

        // `source_bda: None` falls back cleanly to CPU detile.
        let desc_cpu = TextureDesc {
            source: Some(Source {
                address: block.ptr as u64,
                tiling: src0.tiling,
                subresources: src0.subresources.clone(),
                source_bda: None,
            }),
            ..s.desc.clone()
        };
        let t_cpu = rig.create(dev, 2, &desc_cpu);
        rig.flush_prelude(dev);
        let p_cpu =
            prepare_upload_ring_planned(&rig.ring, &rig.engine, true, &t_cpu, &all, None).unwrap();
        assert!(p_cpu.gpu.is_empty());
        let mut tickets2 = Vec::new();
        dev.once(|cb| emit_uploads(&dev.device, cb, std::slice::from_ref(&p_cpu), &mut tickets2))
            .unwrap();
        rig.release(&tickets2);
        read_back_and_compare(&rig, dev, &t_cpu, &s);

        pool.free(block);
        rig.end(dev, vec![t, t_cpu]);
        pool.destroy(dev);
        k.vvl_check().unwrap();
    }

    // WP-20b's card tests (`src/tex/tests/residency.rs`): a child of this
    // module, because they use its rig and its private fields.
    mod residency;

    // vk-dirty-stripe-upload's card tests (`src/tex/tests/partial_upload.rs`).
    mod partial_upload;

    // `VICTORY_VK_CLASS_B_GPU_DETILE`'s card tests
    // (`src/tex/tests/gpu_detile_cmp.rs`).
    mod gpu_detile_cmp;

    // `VICTORY_VK_CLASS_C_GPU_DETILE`'s card tests
    // (`src/tex/tests/class_c_detile.rs`).
    mod class_c_detile;
}

#[cfg(test)]
mod narrow_tests {
    //! vk-reup-narrow: [`narrow_digest`] over class A bytes at their own
    //! address (a heap buffer), against the whole hash.
    use super::*;

    fn range_of(b: &[u8]) -> Range {
        let start = b.as_ptr() as u64;
        Range {
            start,
            end: start + b.len() as u64,
        }
    }

    /// `narrow_digest` of `range` with `prev` and `dirty`, class A cut.
    fn narrow(range: Range, prev: &[u64], dirty: &[Range]) -> Option<(u64, u64, Vec<u64>)> {
        let mut out = Vec::new();
        // SAFETY: `range` is a live buffer of the test.
        let r = unsafe {
            narrow_digest(
                range.end - range.start,
                stripe_hash::stripe_count(range),
                prev,
                dirty,
                |i| {
                    let (a, l) = stripe_at(range, i);
                    (a, a + l as u64)
                },
                |i| {
                    let (a, l) = stripe_at(range, i);
                    (a as usize, l)
                },
                &mut out,
            )
        };
        r.map(|(d, b)| (d, b, out))
    }

    #[test]
    fn a_narrowed_digest_is_the_whole_hash_when_only_marked_bytes_changed() {
        // Five-odd stripes, not 64 KiB aligned (a heap buffer).
        let mut buf: Vec<u8> = (0..(5 * PAGE as usize + 777))
            .map(|i| (i * 7 + 3) as u8)
            .collect();
        let range = range_of(&buf);
        let n = stripe_hash::stripe_count(range);
        assert!(n >= 6);
        let mut prev = Vec::new();
        // SAFETY: a live buffer of the test.
        let d0 = unsafe { class_a_digest(range, &mut prev) };
        // Nothing changed, a mark somewhere inside: the same digest, and
        // only the stripes over the mark were read.
        let mark = Range {
            start: range.start + 2 * PAGE + 5,
            end: range.start + 2 * PAGE + 9,
        };
        let (d, read, stripes) = narrow(range, &prev, &[mark]).unwrap();
        assert_eq!(d, d0);
        assert_eq!(stripes, prev);
        assert!(read <= PAGE && read > 0, "{read}");
        // A byte under the mark changes: the digest of the new bytes, as a
        // whole hash gives, and the new stripes are the whole hash's.
        let at = (mark.start - range.start) as usize;
        buf[at] ^= 0x5A;
        let mut whole = Vec::new();
        // SAFETY: a live buffer of the test.
        let d1 = unsafe { class_a_digest(range, &mut whole) };
        assert_ne!(d1, d0);
        let (d, _, stripes) = narrow(range, &prev, &[mark]).unwrap();
        assert_eq!((d, &stripes), (d1, &whole));
        // Marks across a stripe seam and at both ends: still the whole hash.
        buf[0] ^= 1;
        let last = buf.len() - 1;
        buf[last] ^= 1;
        let seam = Range {
            start: (range.start & !(PAGE - 1)) + 3 * PAGE - 2,
            end: (range.start & !(PAGE - 1)) + 3 * PAGE + 2,
        };
        let ends = [
            Range {
                start: range.start,
                end: range.start + 1,
            },
            Range {
                start: range.end - 1,
                end: range.end,
            },
            seam,
        ];
        let mut whole2 = Vec::new();
        // SAFETY: a live buffer of the test.
        let d2 = unsafe { class_a_digest(range, &mut whole2) };
        let (d, read, _) = narrow(range, &whole, &ends).unwrap();
        assert_eq!(d, d2);
        assert!(read <= 4 * PAGE, "four stripes at most: {read}");
        // A mark outside the subresource reads nothing and keeps `prev`.
        let (d, read, _) = narrow(
            range,
            &whole2,
            &[Range {
                start: range.end + PAGE,
                end: range.end + 2 * PAGE,
            }],
        )
        .unwrap();
        assert_eq!((d, read), (d2, 0));
        // Another cut (a stale stripe count): no narrowed digest.
        assert!(narrow(range, &whole2[1..], &[mark]).is_none());
    }
}

#[cfg(test)]
mod wc_scratch_tests {
    //! Wave 40-5: a class A source copied into the scratch
    //! ([`WcCopy`], [`read_uncached`]) hashes as the title's own bytes.
    use super::*;

    fn bytes(n: usize, seed: usize) -> Vec<u8> {
        (0..n)
            .map(|i| ((i.wrapping_mul(2654435761) >> 7) ^ seed ^ (i >> 13)) as u8)
            .collect()
    }

    fn range_at(b: &[u8], from: usize, len: usize) -> Range {
        let start = b.as_ptr() as u64 + from as u64;
        Range {
            start,
            end: start + len as u64,
        }
    }

    /// `range`'s digest and stripes read at its own address, and read from
    /// a copy of `title` (whose byte 0 is title address `base`) placed at
    /// byte `shift` of another buffer.
    fn both(title: &[u8], range: Range, shift: usize) -> ((u64, Vec<u64>), (u64, Vec<u64>)) {
        let base = title.as_ptr() as u64;
        let mut copy = vec![0u8; title.len() + shift];
        copy[shift..].copy_from_slice(title);
        let (mut a, mut b) = (Vec::new(), Vec::new());
        // SAFETY: `range` lies in `title`, a live buffer of the test.
        let da = unsafe { class_a_digest(range, &mut a) };
        let at = Rebase {
            base,
            to: copy.as_ptr() as usize + shift,
        };
        // SAFETY: byte `va - base` of the copy's tail is title byte `va`.
        let db = unsafe { class_a_digest_in(range, at, &mut b) };
        ((da, a), (db, b))
    }

    #[test]
    fn vk_cpu_wc_rebased_stripe_digests_are_the_titles() {
        // Over 16 stripes (the hash's threaded cut) and under; starts and
        // ends off the 64 KiB pages; copies at odd alignments.
        let title = bytes(20 * PAGE as usize + 4321, 0x3C);
        let p = PAGE as usize;
        for (from, len) in [
            (0, title.len()),
            (1, 17 * p + 3),
            (7, 3 * p),
            (p - 1, 2),
            (p + 13, 18 * p + 999),
            (5 * p, p),
            (333, 100),
        ] {
            let range = range_at(&title, from, len);
            for shift in [0usize, 1, 3, 16, 63, 4097] {
                let ((da, a), (db, b)) = both(&title, range, shift);
                assert_eq!(a, b, "stripes from={from} len={len} shift={shift}");
                assert_eq!(da, db, "digest from={from} len={len} shift={shift}");
                assert_eq!(a.len(), stripe_hash::stripe_count(range));
            }
        }
    }

    #[test]
    fn vk_cpu_wc_rebased_changes_mark_the_same_stripes() {
        // A byte changed: the same stripes differ from the old ones whether
        // read in place or from the copy (the dirty mask is the same).
        let mut title = bytes(9 * PAGE as usize + 77, 0x11);
        let range = range_at(&title, 5, title.len() - 9);
        let ((_, old), _) = both(&title, range, 0);
        let marks = [
            6usize,
            PAGE as usize - 1,
            PAGE as usize,
            4 * PAGE as usize + 3,
        ];
        for at in marks {
            title[at] ^= 0xA5;
        }
        let ((da, now_a), (db, now_b)) = both(&title, range, 9);
        assert_eq!((da, &now_a), (db, &now_b));
        let changed =
            |now: &[u64]| -> Vec<usize> { (0..now.len()).filter(|&i| now[i] != old[i]).collect() };
        assert_eq!(changed(&now_a), changed(&now_b));
        // The stripes over the changed bytes (cut at the title's own pages).
        let mut want: Vec<usize> = marks
            .iter()
            .map(|&at| ((title.as_ptr() as u64 + at as u64) / PAGE - range.start / PAGE) as usize)
            .collect();
        want.dedup();
        assert_eq!(changed(&now_a), want);
        // The narrowed digest over the copy is the in-place one too.
        let dirty = [Range {
            start: range.start + PAGE,
            end: range.start + PAGE + 1,
        }];
        let base = title.as_ptr() as u64;
        let copy = title.clone();
        let at = Rebase {
            base,
            to: copy.as_ptr() as usize,
        };
        let narrow = |rb: Rebase| {
            let mut out = Vec::new();
            // SAFETY: `rb` reads `title` or its copy, live buffers.
            let r = unsafe {
                narrow_digest(
                    range.end - range.start,
                    stripe_hash::stripe_count(range),
                    &old,
                    &dirty,
                    |i| {
                        let (a, l) = stripe_at(range, i);
                        (a, a + l as u64)
                    },
                    |i| {
                        let (a, l) = stripe_at(range, i);
                        (rb.at(a), l)
                    },
                    &mut out,
                )
            };
            (r, out)
        };
        assert_eq!(narrow(Rebase::NONE), narrow(at));
    }

    #[test]
    fn vk_cpu_wc_read_uncached_copies_every_byte() {
        let src = bytes(3 * (1 << 20) + 4096, 0x77);
        for len in [
            0usize,
            1,
            15,
            63,
            64,
            65,
            (256 << 10) - 1,
            (256 << 10) + 17,
            (1 << 20) + 33,
            3 << 20,
        ] {
            for s_off in [0usize, 1, 15, 17, 63] {
                for d_off in [0usize, 3] {
                    for par in [false, true] {
                        let mut dst = vec![0xEEu8; len + d_off + 8];
                        // SAFETY: `len` bytes of `src` from `s_off` (inside
                        // it) into `dst` from `d_off` (inside it).
                        unsafe {
                            read_uncached(
                                dst.as_mut_ptr().add(d_off),
                                src.as_ptr().add(s_off),
                                len,
                                par,
                            )
                        };
                        assert_eq!(
                            &dst[d_off..d_off + len],
                            &src[s_off..s_off + len],
                            "len={len} s_off={s_off} d_off={d_off} par={par}"
                        );
                        assert!(dst[..d_off].iter().all(|&b| b == 0xEE));
                        assert!(dst[d_off + len..].iter().all(|&b| b == 0xEE));
                    }
                }
            }
        }
    }

    #[test]
    fn vk_cpu_wc_copy_holds_the_titles_bytes_at_their_offsets() {
        let title = bytes(4 * PAGE as usize + 300, 0x42);
        let base = title.as_ptr() as u64;
        let size = title.len() as u64;
        let sub = range_at(&title, PAGE as usize + 7, 2 * PAGE as usize);
        let mut w = WcCopy::when(true, || true, base, size, [sub].into_iter()).expect("a copy");
        assert!(!w.taken());
        assert!(w.ensure(3, sub));
        assert!(w.has(3) && w.taken());
        // Copied once: a second ask reads nothing.
        assert!(w.ensure(3, sub));
        assert_eq!(w.bytes, sub.end - sub.start);
        let (s, e) = ((sub.start - base) as usize, (sub.end - base) as usize);
        assert_eq!(&w.bytes()[s..e], &title[s..e]);
        assert_eq!(w.bytes().len(), title.len());
        // A span outside the source is refused, nothing copied.
        assert!(!w.copy_span(base + size - 4, 8));
        assert!(!w.copy_span(base - 1, 4));
        assert_eq!(w.bytes, sub.end - sub.start);
        // The digest over the copy is the title's.
        let (mut a, mut b) = (Vec::new(), Vec::new());
        // SAFETY: `sub` lies in `title`; the copy holds it.
        let (da, db) = unsafe {
            (
                class_a_digest(sub, &mut a),
                class_a_digest_in(sub, w.rebase(), &mut b),
            )
        };
        assert_eq!((da, a), (db, b));
    }

    #[test]
    fn vk_cpu_wc_off_or_cached_or_outside_reads_in_place() {
        let title = bytes(2 * PAGE as usize, 0x01);
        let base = title.as_ptr() as u64;
        let size = title.len() as u64;
        let sub = range_at(&title, 0, PAGE as usize);
        // `=0`: never a copy, the source's memory never asked about.
        let asked = std::cell::Cell::new(false);
        let off = WcCopy::when(
            false,
            || {
                asked.set(true);
                true
            },
            base,
            size,
            [sub].into_iter(),
        );
        assert!(off.is_none() && !asked.get());
        // A cached import: in place.
        assert!(WcCopy::when(true, || false, base, size, [sub].into_iter()).is_none());
        // A job reaching past the source: in place.
        let past = Range {
            start: sub.start,
            end: base + size + 1,
        };
        assert!(WcCopy::when(true, || true, base, size, [sub, past].into_iter()).is_none());
        // Empty, or bigger than the kept scratch: in place.
        assert!(WcCopy::when(true, || true, base, 0, std::iter::empty()).is_none());
        let huge = SCRATCH_KEEP as u64 + 1;
        assert!(WcCopy::when(true, || true, base, huge, std::iter::empty()).is_none());
        // On, uncached, inside: a copy.
        assert!(WcCopy::when(true, || true, base, size, [sub].into_iter()).is_some());
    }
}
