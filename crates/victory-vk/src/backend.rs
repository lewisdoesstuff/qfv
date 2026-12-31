//! The backend object victory-gpu holds when `VICTORY_BACKEND=vk`: every
//! per-device piece, made once at the title's device creation.
//!
//! The frontend seam (victory-gpu `backend.rs`) picks D3D12 or this once;
//! with `d3d12` nothing here is touched. Wiring the frontend's calls to
//! these pieces is the integration step (vk-lead + main), after the
//! packages land.

use std::sync::Arc;

use ash::vk;

use crate::addr::AddrTable;
use crate::desc::{Heap, SamplerHeap, StridesTable, ViewCache};
use crate::device::Device;
use crate::error::Result;
use crate::mem::image_arena::ImageArena;
use crate::mem::residency::Residency;
use crate::mem::sparse::SparsePool;
use crate::mem::staging::StagingRing;
use crate::shader::cache::Cache;
use crate::shader::pipeline::{CompilePool, Layouts};
use crate::submit::{FenceSlab, QueueKind, Submitter};
use crate::sync::Prelude;

/// Start-up settings (from the frontend's env and config).
#[derive(Clone, Debug)]
pub struct Config {
    /// Validation layer (`VICTORY_VK_VVL=1`).
    pub vvl: bool,
    /// Heap slots: the title's heap size (`desc::TITLE_SLOTS`).
    pub heap_slots: u32,
    pub sampler_slots: u32,
    /// Compile pool threads (low priority).
    pub compile_threads: usize,
    /// The translation cache directory: under victory's own cache directory
    /// (the frontend passes it; never `%TEMP%`).
    pub cache_dir: std::path::PathBuf,
    /// Staging ring: bytes per slab, slabs per direction.
    pub staging_slab: u64,
    pub staging_slabs: u32,
    /// Title-fence slab slots.
    pub fence_slots: u32,
    /// Extensions, features and queues the device gets beyond the fixed set
    /// (`device::extra`; empty but with `VICTORY_DLSS=1`).
    pub device_extra: crate::device::extra::Extra,
    /// Wave B: HDR10 output is wanted (`VICTORY_HDR`, the frontend's
    /// decision) with the display's levels: the device gets the HDR10
    /// extensions (`device::Options::hdr`) and a PQ scene gets an HDR10
    /// swapchain with this metadata. `None`: SDR, as before.
    pub hdr: Option<crate::hdr::HdrLevels>,
}

pub struct Backend {
    /// The demotion watch (`mem::wddm`): first, so that its thread has
    /// stopped before anything it uses goes.
    _spill_watch: Option<crate::mem::wddm::Watch>,
    /// Shared with the submitter's watcher thread (`submit::DevRef`).
    pub dev: Arc<Device>,
    /// The memory engine (S1): ranges, pages, write log, ownership,
    /// textures, guards, in one object with `&self` entry points and the
    /// submission order (victory-mem `engine.rs`).
    pub engine: Arc<victory_mem::Engine>,
    /// The address snapshot recorders read without a lock; rebuilt from
    /// `engine.ranges()` when its snapshot changes (review G1).
    pub addr: std::sync::RwLock<Arc<AddrTable>>,
    /// Every card-handed address goes through it: the arena glue's
    /// unbound hook (lazy class A) and the miss counters (Q5).
    pub resolver: crate::addr::Resolver,
    pub heap: Heap,
    pub samplers: SamplerHeap,
    pub strides: StridesTable,
    pub views: ViewCache,
    pub layouts: Arc<Layouts>,
    pub compile: CompilePool,
    pub cache: Arc<Cache>,
    /// Shared with the retire closures of textures (`tex::retire`).
    pub images: Arc<std::sync::Mutex<ImageArena>>,
    pub policy: victory_mem::ResidencyPolicy,
    pub residency: Residency,
    pub sparse: Arc<std::sync::Mutex<SparsePool>>,
    pub staging: Arc<StagingRing>,
    pub mips_slabs: Arc<crate::mem::mips_slab::MipsSlabPool>,
    pub fences: Arc<FenceSlab>,
    pub prelude: Arc<Prelude>,
    pub arenas: Arc<crate::list::CmdArenaPool>,
    pub writer: Arc<crate::list::ValueWriter>,
    pub submit: Submitter,
    /// The title's window and its flips (`attach_window`, `present`).
    pub flip: std::sync::Mutex<Option<Flip>>,
    /// Wave B: [`Config::hdr`] (HDR10 output wanted, the display's levels).
    pub hdr: Option<crate::hdr::HdrLevels>,
    /// Live VSync override (0 = keep attach_window's choice, 1 = off, 2 = on).
    /// The present mode the in-game menu chose: its place in [`Mode::ALL`]
    /// plus one, 0 for none.
    mode_override: std::sync::atomic::AtomicU8,
    /// Fast check for whether the in-game menu overlay is currently active.
    menu_active: std::sync::atomic::AtomicBool,
    /// Active alpha-blended in-game menu plane (composited on every flip,
    /// including Frame Generation frames).
    menu: std::sync::Mutex<Option<FlipMenu>>,
    _sim_ballast: Option<crate::mem::VramBallast>,
}

/// How long `present` waits for frame N-2 (pacing) or for every flip (a
/// re-make) before it skips the flip.
const FLIP_WAIT_NS: u64 = 5_000_000_000;
/// How long `present` waits for a swapchain image.
const ACQUIRE_NS: u64 = 2_000_000_000;
/// `VICTORY_VK_PRESENT_SKIP`: how long a flip waits for the previous
/// present to leave the driver before it is skipped.
const PRESENT_SKIP_NS: u64 = 2_000_000;

/// The swapchain on the title's window and its flips in flight.
pub struct Flip {
    sc: crate::device::present::Swapchain,
    /// The epochs of the last flips (at most 2: R13's frames in flight).
    frames: std::collections::VecDeque<crate::submit::GpuEpoch>,
    /// A re-make is due (a present found the swapchain out of date, or one
    /// that was due could not wait for the flips in flight).
    stale: bool,
    /// The window's surface is gone (run 1116: at the run's exit the window
    /// went; every later re-make failed). No more flips on this window.
    lost: bool,
    /// Per source format: (blit source, linear filter).
    formats: std::collections::HashMap<i32, (bool, bool)>,
    /// The magenta watch (`VICTORY_VK_MAGENTA_WATCH=1`), made at the first
    /// flip that can be watched; `Err(())` once making it failed.
    watch: Option<std::result::Result<crate::magenta::Watch, ()>>,
    /// The interface plane's lay-over (`device::composite`), made at the
    /// first two-plane flip; `Err(())` once making it failed.
    composite: Option<std::result::Result<crate::device::composite::Composite, ()>>,
}

impl Flip {
    /// The swapchain's images' size and format.
    pub fn extent(&self) -> vk::Extent2D {
        self.sc.extent
    }

    pub fn format(&self) -> vk::Format {
        self.sc.format
    }

    /// How many acquire semaphores the swapchain has.
    #[cfg(all(test, windows))]
    pub(crate) fn acquire_semaphores(&self) -> usize {
        self.sc.acquired.len()
    }

    /// H26: the flip's run-ahead this swapchain allows
    /// (`Swapchain::present_ahead`).
    pub fn present_ahead(&self) -> u64 {
        self.sc.present_ahead()
    }
}

pub use crate::device::composite::FlipPlane;
pub use crate::device::present::Mode;

/// The title's back buffer for a flip: an image in `GENERAL` (its first
/// mip and layer is shown), and what keeps it alive until the flip has run.
pub struct FlipSource {
    pub image: vk::Image,
    pub extent: vk::Extent2D,
    pub format: vk::Format,
    pub keep: Option<Box<dyn std::any::Any + Send + Sync>>,
    /// The stats overlay, copied onto the frame after the blit (`None`: no
    /// overlay). Dropped by `Backend::present` if it does not fit the
    /// swapchain image.
    pub overlay: Option<FlipOverlay>,
    /// The image was made with `SAMPLED` usage, so the magenta watch
    /// (`VICTORY_VK_MAGENTA_WATCH=1`) may read it; else it is not watched.
    pub sampled: bool,
    /// Wave B: the scene plane's `DXGI_COLOR_SPACE_TYPE`
    /// (`crate::hdr::COLOR_SPACE_SDR`, or `COLOR_SPACE_HDR10` for a PQ
    /// scene: the swapchain follows it to HDR10 where the surface has it).
    pub color_space: u32,
}

/// A box of B8G8R8A8 bytes for a flip to copy onto the frame after its blit
/// (the stats overlay): `width` by `height` pixels at (`x`, `y`), read from
/// `buffer` at `offset`, `pitch` bytes a row. The flip keeps `buffer` until
/// it has run, so the caller may write it again once [`OverlayBuf::with_bytes`]
/// finds no other holder.
#[derive(Clone)]
pub struct FlipOverlay {
    pub buffer: Arc<OverlayBuf>,
    pub offset: u64,
    pub pitch: u32,
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    /// The box's cut corners: pixels left out at each end of its first rows
    /// and, mirrored, its last (all 0: a plain rectangle). What is left out
    /// is not copied, so the picture shows there.
    pub inset: [u8; crate::device::present::CORNER_ROWS],
    /// The texels' format: `B8G8R8A8_UNORM` (sRGB bytes, for an SDR
    /// swapchain of either B8G8R8A8 format), or an HDR10 swapchain's own
    /// 10-bit format (PQ at paper white, `crate::hdr::OverlayPq`).
    pub format: vk::Format,
}

/// A device-local `R8G8B8A8_UNORM` image holding our rendered in-game menu
/// (`SAMPLED | TRANSFER_DST`), kept alive until the last flip naming it retires.
pub struct MenuImage {
    dev: Arc<Device>,
    pub image: vk::Image,
    memory: vk::DeviceMemory,
    pub extent: vk::Extent2D,
    /// True until the first `MenuUpload` transitions `image` from `UNDEFINED`.
    pub first_use: std::sync::atomic::AtomicBool,
}

impl Drop for MenuImage {
    fn drop(&mut self) {
        // SAFETY: owned by us; only dropped after every flip holding an Arc
        // to it has retired.
        unsafe {
            self.dev.device.destroy_image(self.image, None);
            self.dev.device.free_memory(self.memory, None);
        }
    }
}

/// Active in-game menu plane composited on top of every swapchain flip.
/// `pending_upload` is consumed by the next flip so steady frames upload 0 bytes.
pub struct FlipMenu {
    pub image: Arc<MenuImage>,
    /// Normalized destination `[left, top, right, bottom]` in `0..=1` of the swapchain.
    pub dest: Option<[f32; 4]>,
    /// Optional staging buffer to copy into `image` on the next flip.
    pub pending_upload: Option<Arc<OverlayBuf>>,
}

/// A host-visible buffer for flip overlays ([`Backend::overlay_buffer`]).
/// The CPU writes it through [`OverlayBuf::with_bytes`] when no other holder
/// (no flip in the air) exists; the card reads it in a flip. Freed when the
/// last holder goes.
pub struct OverlayBuf {
    dev: Arc<Device>,
    buf: crate::device::Buf,
}

// SAFETY: the mapping is host memory of ours; its bytes are written only by
// `with_bytes`, and only with no other holder of the `Arc` (so no flip reads
// them); the device is shared across threads as `Backend` already shares it.
unsafe impl Send for OverlayBuf {}
// SAFETY: as above; shared references never write.
unsafe impl Sync for OverlayBuf {}

impl OverlayBuf {
    /// The Vulkan buffer (`TRANSFER_SRC`).
    pub fn buffer(&self) -> vk::Buffer {
        self.buf.buffer
    }

    /// Bytes the buffer holds.
    pub fn size(&self) -> u64 {
        self.buf.size
    }

    /// Runs `f` on the buffer's bytes if this is the only holder: `None`
    /// (and `f` does not run) while a flip keeps it.
    pub fn with_bytes<R>(self: &Arc<Self>, f: impl FnOnce(&mut [u8]) -> R) -> Option<R> {
        if Arc::strong_count(self) != 1 {
            return None;
        }
        // SAFETY: the mapped bytes of ours, `size` long; the only holder is
        // `self`, so no flip reads them, and the caller holds the one `Arc`
        // that can write (the holder's owner calls this under its own lock).
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(self.buf.mapped, self.buf.size as usize) };
        Some(f(bytes))
    }
}

impl Drop for OverlayBuf {
    fn drop(&mut self) {
        // The last holder is gone, so no flip reads the buffer.
        self.dev.free(&self.buf);
    }
}

/// Whether `ov` fits the flip's destination: an image of `extent` and
/// `format` (B8G8R8A8, the overlay's bytes) with the box inside it, and the
/// box's bytes inside its buffer.
fn overlay_fits(ov: &FlipOverlay, extent: vk::Extent2D, format: vk::Format) -> bool {
    // BGRA bytes on either B8G8R8A8 swapchain; a 10-bit box only on its own
    // format (a swapchain re-made between the box and the flip drops it).
    let bgra = match ov.format {
        vk::Format::B8G8R8A8_UNORM => matches!(
            format,
            vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB
        ),
        texels => texels == format,
    };
    let inside = u64::from(ov.x) + u64::from(ov.width) <= u64::from(extent.width)
        && u64::from(ov.y) + u64::from(ov.height) <= u64::from(extent.height);
    let row_ok = ov.width > 0
        && ov.height > 0
        && ov.pitch % 4 == 0
        && u64::from(ov.pitch) >= u64::from(ov.width) * 4;
    let bytes = u64::from(ov.pitch) * u64::from(ov.height);
    let in_buffer = ov
        .offset
        .checked_add(bytes)
        .is_some_and(|end| end <= ov.buffer.size());
    bgra && inside && row_ok && in_buffer
}

/// Says once per case what a PQ flip's lay-over did (`HDR_FS`): drawn on
/// an HDR10 or SDR swapchain, with or without a plane, or why not.
fn hdr_said(
    out: crate::device::composite::HdrOut,
    plane: Option<&FlipPlane>,
    scene_sampled: bool,
    drawn: bool,
) {
    use crate::device::composite::HdrOut;
    static SAID: std::sync::Mutex<Vec<(bool, bool, bool)>> = std::sync::Mutex::new(Vec::new());
    let key = (out == HdrOut::Pq, plane.is_some(), drawn);
    // A PQ target with no plane draws nothing, as it should.
    if key == (true, false, false) {
        return;
    }
    {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if said.contains(&key) {
            return;
        }
        said.push(key);
    }
    let target = match out {
        HdrOut::Pq => "HDR10 swapchain",
        HdrOut::Sdr => "SDR swapchain (tone-mapped)",
    };
    if drawn {
        tracing::info!(
            target,
            plane = plane.is_some(),
            plane_format = ?plane.map(|p| p.format),
            plane_color_space = plane.map(|p| p.color_space),
            scene_sampled,
            "vk: a PQ scene's lay-over (HDR_FS) is drawn (said once per case)"
        );
    } else {
        tracing::warn!(
            target,
            plane = plane.is_some(),
            plane_format = ?plane.map(|p| p.format),
            plane_sampled = plane.map(|p| p.sampled),
            scene_sampled,
            "vk: a PQ scene's lay-over could not be drawn: the blit is shown as it is (said once per case)"
        );
    }
}

/// How [`Backend::present_inner`] treats one flip.
#[derive(Clone, Copy, Debug)]
struct FlipOpts {
    /// DLSS Frame Generation's pacing of this present (`None`: a plain flip).
    pace: Option<crate::fg::Pace>,
    /// The title's frame (counted by the N-2 pacing); `false` for a
    /// generated image.
    title: bool,
}

impl FlipOpts {
    const TITLE: FlipOpts = FlipOpts {
        pace: None,
        title: true,
    };
}

/// What `present` did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Presented {
    /// The flip is queued (held behind held title work, if any); it passes
    /// at this epoch.
    Queued(crate::submit::GpuEpoch),
    /// Not shown, and why (nothing was acquired or submitted).
    Skipped(&'static str),
}

// SAFETY: the raw pointers inside (mapped heaps, slabs) point at memory that
// lives as long as the backend; every mutation goes through the pieces' own
// locks or atomics.
unsafe impl Send for Backend {}
// SAFETY: as above.
unsafe impl Sync for Backend {}

/// A value wait's bytes at title address `at` (`false`: not readable, which
/// counts as met, as in the D3D12 path): `Engine::read_bytes` (class B
/// through xmem's section views, A and C where the title keeps them; no
/// allocation, never faults).
fn read_title(engine: &victory_mem::Engine, at: u64, out: &mut [u8]) -> bool {
    engine.read_bytes(at, out)
}

/// The sparse pool's arena (class B): reserved, so xmem's arena numbers
/// never take it (`ArenaId(u32::MAX)` is `bar`'s probe arena).
pub const SPARSE_ARENA: victory_mem::ArenaId = victory_mem::ArenaId(u32::MAX - 1);

/// Bytes per block of the image arena: 32 MiB (`VICTORY_VK_IMAGE_BLOCK_MB`;
/// was 256). Main 12-04 (Neon review, runs 1315/1316): 256 MiB blocks held
/// 1.4-2.2 GB of free space the residency step could not hand back, and the
/// device heap sat ~1-2 GB over budget, so WDDM demoted card memory (card
/// programs 15-40x slower). Smaller blocks empty and go back sooner;
/// requests over a block get their own memory.
fn image_block() -> u64 {
    let default_mb = if crate::mem::tight_vram() { 16 } else { 32 };
    let mb = std::env::var("VICTORY_VK_IMAGE_BLOCK_MB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&m| m > 0)
        .unwrap_or(default_mb);
    mb << 20
}

/// Runs 1120-1124: an arena's card address range, said when it is bound and
/// when it is forgotten (the first 4096 of each), so a fault's address can be
/// matched to an arena and to whether it was already gone.
fn say_arena(what: &str, id: victory_mem::ArenaId, vk: &crate::addr::ArenaVk) {
    use std::sync::atomic::{AtomicU32, Ordering};
    static SAID: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];
    static SINCE: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let i = usize::from(what == "forgotten");
    if SAID[i].fetch_add(1, Ordering::Relaxed) < 4096 {
        eprintln!(
            "victory-vk: arena {} {what}: card {:#x}..{:#x} ({} KiB, buffer {:#x}, {:.3} s after the backend)",
            id.0,
            vk.address,
            vk.address.saturating_add(vk.size),
            vk.size >> 10,
            ash::vk::Handle::as_raw(vk.buffer),
            SINCE
                .get_or_init(std::time::Instant::now)
                .elapsed()
                .as_secs_f64()
        );
    }
}

impl Backend {
    /// Makes the device and every per-device piece (the sparse pool
    /// pre-touched: 1.47 s once, probe Q2). Homes (the range table) start
    /// empty: xmem registers its arenas and placeholders through the
    /// engine hooks (`on_vk_engine`), and the arena glue adds their Vulkan
    /// objects to the address table.
    pub fn new(cfg: &Config) -> Result<Backend> {
        use crate::error::Error;
        if cfg.vvl {
            // Device::new reads it; the frontend's config and the env agree.
            debug_assert!(std::env::var_os("VICTORY_VK_VVL").is_some_and(|v| v == "1"));
        }
        let log_vram = |dev: &Device, step: &'static str| {
            let b = crate::mem::budget(dev);
            tracing::info!(
                step,
                usage_mb = b.device_usage >> 20,
                budget_mb = b.device_budget >> 20,
                ours = %crate::vram::report(),
                "vk startup vram waterfall"
            );
        };
        let dev = Arc::new(
            Device::new(crate::device::Options {
                heap: false,
                extra: cfg.device_extra.clone(),
                hdr: cfg.hdr.is_some(),
            })
            .map_err(Error::Other)?,
        );
        let sim_ballast = crate::mem::allocate_sim_vram_ballast(&dev);
        crate::mem::init_vram_profile(&dev);
        log_vram(&dev, "after Device::new");
        let sparse = SparsePool::new(&dev, SPARSE_ARENA)?;
        log_vram(&dev, "after SparsePool::new");
        let engine = Arc::new(victory_mem::Engine::new(victory_mem::Range::new(
            crate::mem::sparse::POOL_BASE,
            crate::mem::sparse::POOL_SIZE,
        )));
        let mut addr = AddrTable::new(engine.ranges());
        let pool = crate::addr::ArenaVk {
            buffer: sparse.buffer,
            address: sparse.address,
            size: crate::mem::sparse::POOL_SIZE,
        };
        say_arena("bound (the sparse pool)", SPARSE_ARENA, &pool);
        addr.add_arena(SPARSE_ARENA, pool);
        let sparse = Arc::new(std::sync::Mutex::new(sparse));
        let heap = Heap::new(&dev, cfg.heap_slots)?;
        let samplers = SamplerHeap::new(&dev, cfg.sampler_slots, &cfg.cache_dir)?;
        let strides = StridesTable::new(&dev)?;
        let layouts = Arc::new(Layouts::new(
            &dev,
            heap.set_layout,
            samplers.set_layout,
            heap.root_views.set_layout,
        ));
        log_vram(&dev, "after Heap/Samplers/Strides");
        let cache = Arc::new(Cache::open(&cfg.cache_dir)?);
        let compile = CompilePool::new(&dev, layouts.clone(), cache.clone(), cfg.compile_threads)?;
        log_vram(&dev, "after CompilePool::new");
        let staging = Arc::new(StagingRing::new(&dev, cfg.staging_slab, cfg.staging_slabs)?);
        let mips_slabs = Arc::new(crate::mem::mips_slab::MipsSlabPool::new(&dev));
        let fences = Arc::new(FenceSlab::new(&dev, cfg.fence_slots)?);
        let prelude = Arc::new(Prelude::default());
        let arenas = Arc::new(crate::list::CmdArenaPool::new(&dev));
        let writer = Arc::new(crate::list::ValueWriter::new(&dev)?);
        let residency = Residency::new(&dev)?;
        let reader = engine.clone();
        let submit = Submitter::new(
            crate::submit::DevRef::Shared(dev.clone()),
            crate::submit::SubmitDeps {
                mem: Some(crate::mem::release::MemRelease::new(
                    engine.clone(),
                    staging.clone(),
                    sparse.clone(),
                )),
                prelude: prelude.clone(),
                arenas: arenas.clone(),
                writer: writer.clone(),
                slab: fences.clone(),
                // Value waits read title bytes through the engine (class B
                // through xmem's section views, never the title's).
                read: Box::new(move |at, out| read_title(&reader, at, out)),
                // The texture re-uploads: the tex glue (integration).
                on_release: None,
            },
        )?;
        // Copy-back (S9): registered once the submitter exists, so a touch of
        // a card-owned page reaches the card instead of failing.
        engine.set_copy_back(Box::new(crate::mem::copyback::CopyBack::new(
            submit.handle(),
            staging.clone(),
            engine.clone(),
            sparse.clone(),
        )));
        // The ring recycles as the timelines advance; lists' upload tickets
        // commit at their epochs (core review L18 / M1).
        submit.set_staging(staging.clone());
        // Value waits held on a card-owned class B page fetch it, off the
        // submitter's lock (core review L6d).
        let waiter = engine.clone();
        submit.set_wait_read(Box::new(move |at, out| waiter.read_for_wait(at, out)));
        // B4 (`VICTORY_VK_GPU_DESC=1`): plain buffer descriptors written on
        // the card, in each release's prelude. True Architecture A
        // (`VICTORY_VK_GPU_DESC_XLAT`, the default unless `=0`): decoded from
        // the title's records there too (`crate::desc::xlat`).
        let mut heap = heap;
        if crate::desc::gpu::requested() || crate::desc::xlat::requested() {
            match heap.enable_gpu_desc(&dev, submit.timeline_semaphores(), Some(&strides)) {
                Ok(true) => {
                    if let Some(g) = heap.gpu_desc_shared() {
                        submit.set_gpu_desc(g);
                    }
                }
                Ok(false) => {}
                Err(e) => {
                    tracing::warn!(error = %e, "vk: the card's descriptor writer could not start");
                    eprintln!("victory-vk: the card's descriptor writer could not start: {e}");
                }
            }
        }
        // vk-w24a (`VICTORY_VK_W24A_TIC_HOLD`): image memory waits for its
        // views' texture headers to be reused (NVIDIA 4-byte descriptors).
        crate::desc::tic_hold::enable(
            dev.props.vendor_id,
            heap.image_array_words().map_or(0, |(s, _)| s as usize),
        );
        // vk-w24a (`VICTORY_VK_W24A_FIX`): every release's prelude ends with
        // a bind of the heaps and a no-op dispatch (the texture-header flush
        // for its lists). Only where the header flush is wanted (NVIDIA).
        if crate::desc::tic_flush::carrier_on() && dev.dbuf.is_some() {
            match layouts.for_push_bytes(&dev.device, 0) {
                Ok(layout) => {
                    let addrs = heap.addrs(&samplers);
                    let noop =
                        crate::desc::tic_flush::carrier_pipeline(&dev, addrs.resource, layout);
                    if noop.is_some() {
                        submit.set_header_carrier(addrs, layout, noop);
                    }
                }
                Err(e) => tracing::warn!(error = %e, "vk w24a: no layout for the prelude flush"),
            }
        }
        let images = Arc::new(std::sync::Mutex::new(ImageArena::new(image_block())));
        // W35 (`VICTORY_VK_W35_VRAM_FIX`): the arena's quarantine is judged
        // at finished flips too, not only at its allocs and frees.
        crate::mem::image_arena::register_idle(&dev, &images);
        tracing::info!(
            w35 = %crate::desc::tic_hold::w35_report(),
            "vk w35: idle quarantine tick and budget-aware texture-header hold (VICTORY_VK_W35_VRAM_FIX)"
        );
        let spill_watch = crate::mem::wddm::Watch::start(
            crate::submit::DevRef::Shared(dev.clone()),
            submit.handle(),
        );
        Ok(Backend {
            _spill_watch: spill_watch,
            dev,
            engine,
            addr: std::sync::RwLock::new(Arc::new(addr)),
            resolver: crate::addr::Resolver::default(),
            heap,
            samplers,
            strides,
            views: ViewCache::new(),
            layouts,
            compile,
            cache,
            images,
            policy: victory_mem::ResidencyPolicy::new(),
            residency,
            sparse,
            staging,
            mips_slabs,
            fences,
            prelude,
            arenas,
            writer,
            submit,
            flip: std::sync::Mutex::new(None),
            hdr: cfg.hdr,
            mode_override: std::sync::atomic::AtomicU8::new(0),
            menu_active: std::sync::atomic::AtomicBool::new(false),
            menu: std::sync::Mutex::new(None),
            _sim_ballast: sim_ballast,
        })
    }

    /// The current address snapshot. A recorder takes it once at `begin`
    /// and keeps it for the recording (an arena made mid-recording isn't
    /// named by that recording), so no lock or shared counter is touched
    /// per lookup. When the engine's range snapshot has moved, the table is
    /// rebuilt first (`AddrTable::set_ranges`; arena or placeholder changes
    /// only, so rare).
    /// An arena's Vulkan object (vk-mem's arena glue: a host import or BAR
    /// arena made for an xmem arena). Recorders that began before this keep
    /// their snapshot.
    pub fn add_arena(&self, id: victory_mem::ArenaId, vk: crate::addr::ArenaVk) {
        say_arena("bound", id, &vk);
        let mut w = self.addr.write().unwrap_or_else(|e| e.into_inner());
        let mut t = AddrTable::clone(&w);
        t.add_arena(id, vk);
        let t = Arc::new(t);
        *w = t.clone();
        drop(w);
        drop(t);
    }

    /// Forgets an arena's Vulkan object. The glue takes its homes out of the
    /// range table in the same step and retires the object itself.
    pub fn remove_arena(&self, id: victory_mem::ArenaId) -> Result<()> {
        let mut w = self.addr.write().unwrap_or_else(|e| e.into_inner());
        let gone = w.arena_vk(id);
        let mut t = AddrTable::clone(&w);
        t.remove_arena(id)?;
        *w = Arc::new(t);
        drop(w);
        if let Some(vk) = gone {
            // B4: the card's page table forgets the object's pages at once.
            if let Some(g) = self.heap.gpu_desc() {
                g.pages
                    .arena_removed(vk.address, vk.address.saturating_add(vk.size));
            }
            say_arena("forgotten", id, &vk);
            self.say_stale_slots(id);
        }
        Ok(())
    }

    /// Runs 1120-1124 (device lost at frames ~1200-1350, card addresses
    /// that fail to translate): heap buffer descriptors hold the card address
    /// their arena had when they were written, and nothing re-points them
    /// when the arena's object goes. Counts the view heap's buffer slots whose
    /// title range is now homeless or still in arena `id` (whose object was
    /// just forgotten): what the card would read or write through a freed
    /// buffer's address once the object is destroyed. The first 256 removals
    /// are said, with up to 4 slots each.
    fn say_stale_slots(&self, id: victory_mem::ArenaId) {
        use std::sync::atomic::{AtomicU32, Ordering};
        static SAID: AtomicU32 = AtomicU32::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) >= 256 {
            return;
        }
        let started = std::time::Instant::now();
        let ranges = self.engine.ranges();
        let (mut stale, mut homeless, mut named) = (0u64, 0u64, 0u64);
        let mut first = Vec::new();
        for slot in 0..self.heap.slots {
            let Some(r) = self.heap.title_of(slot) else {
                continue;
            };
            named += 1;
            match ranges.lookup(r.start) {
                Some((_, h)) if h.arena != id => continue,
                Some(_) => stale += 1,
                None => homeless += 1,
            }
            if first.len() < 4 {
                first.push(format!("{slot}: {:#x}..{:#x}", r.start, r.end));
            }
        }
        eprintln!(
            "victory-vk: arena {} forgotten: {stale} heap slots still in it, {homeless} homeless, \
             of {named} naming title memory ({:.1} ms){}{}",
            id.0,
            started.elapsed().as_secs_f64() * 1e3,
            if first.is_empty() { "" } else { "; e.g. " },
            first.join(", ")
        );
    }

    /// A card-handed address (descriptor, root view, indirect argument) in
    /// the caller's snapshot `snap` (from [`Backend::addr`]); `len` `None`
    /// for a root view (open). See [`crate::addr::Resolver::resolve`].
    pub fn resolve(
        &self,
        snap: &mut Arc<AddrTable>,
        addr: u64,
        len: Option<u64>,
    ) -> std::result::Result<crate::addr::Resolved, crate::addr::Miss> {
        self.resolver.resolve(snap, addr, len)
    }

    pub fn addr(&self) -> Arc<AddrTable> {
        let now = self.engine.ranges();
        {
            let t = self.addr.read().unwrap_or_else(|e| e.into_inner());
            if std::ptr::eq(t.ranges(), &*now) {
                return t.clone();
            }
        }
        let mut w = self.addr.write().unwrap_or_else(|e| e.into_inner());
        if !std::ptr::eq(w.ranges(), &*now) {
            let mut t = AddrTable::clone(&w);
            t.set_ranges(now);
            *w = Arc::new(t);
        }
        w.clone()
    }

    /// The glue's release hook (P2b: dirty textures' re-uploads). Once
    /// (`false` if already set); see `Submitter::set_release_hook` for the
    /// locks it may take.
    pub fn set_release_hook(&self, hook: crate::submit::ReleaseHook) -> bool {
        self.submit.set_release_hook(hook)
    }

    /// The swapchain on the title's window (`extent` when the surface leaves
    /// the size to it). A swapchain already attached is dropped first, once
    /// its flips have passed (the device idled under the submitter's lock).
    pub fn attach_window(
        &self,
        window: crate::platform::Window,
        extent: vk::Extent2D,
        mode: Mode,
    ) -> Result<()> {
        let mut g = self.flip.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(old) = g.take() {
            let dev = &self.dev;
            self.submit
                .handle()
                .with_idle(|| old.sc.destroy_idle(dev))?;
        }
        let mut sc = crate::device::present::Swapchain::new(&self.dev, window, extent, mode)?;
        // Wave B: the display's levels for an HDR10 swapchain's metadata
        // (the first swapchain is SDR; a PQ scene re-makes it).
        sc.levels = self.hdr;
        *g = Some(Flip {
            sc,
            frames: std::collections::VecDeque::new(),
            stale: false,
            lost: false,
            formats: std::collections::HashMap::new(),
            watch: None,
            composite: None,
        });
        Ok(())
    }

    /// Drops the swapchain (the title's window goes), once its flips have
    /// passed (the device idled under the submitter's lock).
    pub fn detach_window(&self) -> Result<()> {
        let mut g = self.flip.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(old) = g.take() {
            let dev = &self.dev;
            self.submit
                .handle()
                .with_idle(|| old.sc.destroy_idle(dev))?;
        }
        Ok(())
    }

    /// The title's flip of `src` (frame `frame`), in the graphics queue's
    /// order: the pacing (R13: frame N-2's flip has passed before N
    /// acquires, which also frees the acquire semaphore N reuses), a re-make
    /// if a present found the swapchain out of date, the acquire, then the
    /// blit and present as one submitter item (held behind held title work
    /// like any item; `Submitter::present`). The bench's `presented()` hook
    /// is the caller's (re-review 2 E2f: pacing lives here, not in the
    /// swapchain). Never blocks without a limit: a wait that runs out skips
    /// the flip.
    pub fn present(&self, frame: u32, src: FlipSource) -> Result<Presented> {
        self.present_planes(frame, src, None)
    }

    /// [`Backend::present`] of a present with an interface plane (`ui`:
    /// plane 1 of a two-plane `PresentX`, premultiplied alpha), laid over
    /// the picture after the blit (`device::composite`). `None`: exactly
    /// [`Backend::present`]. A plane that cannot be laid over (its format,
    /// no `VK_KHR_push_descriptor`) is left out: the picture is shown alone.
    pub fn present_planes(
        &self,
        frame: u32,
        src: FlipSource,
        ui: Option<FlipPlane>,
    ) -> Result<Presented> {
        let t0 = std::time::Instant::now();
        let r = self.present_inner(frame, src, ui, FlipOpts::TITLE);
        crate::pace::add_since(crate::pace::P::FlipNs, t0);
        crate::pace::add(crate::pace::P::Flips, 1);
        r
    }

    /// DLSS Frame Generation (victory-gpu `streamline::fg`): the title's
    /// flip of frame `frame` as `gens` (generated images, each with its own
    /// interface plane laid over, in order) and then `real` (the title's own
    /// picture), each a flip of its own on the graphics queue and presented
    /// in that order by the `vk-present` thread, paced by `pace` ([`crate::fg`]:
    /// CPU spacing of `interval_ns`, or present metering of `batch`). The
    /// title's pacing (frame N-2) counts title frames: only `real` is one.
    /// A generated flip that cannot go (no image in time) is dropped, the
    /// real one is still tried. Returns the real flip's outcome and how many
    /// generated ones were queued.
    pub fn present_fg(
        &self,
        frame: u32,
        gens: Vec<(FlipSource, Option<FlipPlane>)>,
        real: FlipSource,
        real_ui: Option<FlipPlane>,
        pace: crate::fg::Pace,
    ) -> Result<(Presented, u32)> {
        let t0 = std::time::Instant::now();
        let mut queued = 0u32;
        let group = gens.len() as u32 + 1;
        for (i, (src, ui)) in gens.into_iter().enumerate() {
            let opts = FlipOpts {
                pace: Some(crate::fg::Pace {
                    generated: true,
                    left: group - i as u32,
                    group,
                    ..pace
                }),
                title: false,
            };
            match self.present_inner(frame, src, ui, opts)? {
                Presented::Queued(_) => queued += 1,
                Presented::Skipped(why) => {
                    crate::pace::add(crate::pace::P::FlipsSkipped, 1);
                    static SAID: std::sync::atomic::AtomicU64 =
                        std::sync::atomic::AtomicU64::new(0);
                    let n = SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if n < 4 || n.is_power_of_two() {
                        tracing::info!(
                            frame,
                            times = n + 1,
                            "vk: a generated flip was dropped: {why}"
                        );
                    }
                }
            }
        }
        let opts = FlipOpts {
            pace: Some(crate::fg::Pace {
                generated: false,
                left: 1,
                group,
                ..pace
            }),
            title: true,
        };
        let r = self.present_inner(frame, real, real_ui, opts);
        crate::pace::add_since(crate::pace::P::FlipNs, t0);
        crate::pace::add(crate::pace::P::Flips, 1);
        r.map(|p| (p, queued))
    }

    fn present_inner(
        &self,
        frame: u32,
        src: FlipSource,
        ui: Option<FlipPlane>,
        opts: FlipOpts,
    ) -> Result<Presented> {
        use crate::device::present::{Acquired, OverlayCopy, PresentOp, next};
        let flip_ns = crate::pace::clock_ns();
        let mut g = self.flip.lock().unwrap_or_else(|e| e.into_inner());
        let Some(f) = g.as_mut() else {
            return Ok(Presented::Skipped("no window"));
        };
        if f.lost {
            return Ok(Presented::Skipped("the window's surface is gone"));
        }
        let lost = |e: &crate::error::Error| {
            matches!(
                e,
                crate::error::Error::Vk(_, vk::Result::ERROR_SURFACE_LOST_KHR)
            )
        };
        let h = self.submit.handle();
        while f.frames.len() >= 2 {
            let tw = std::time::Instant::now();
            let passed = h.wait_epoch(f.frames[0], FLIP_WAIT_NS)?;
            crate::submit::add_present_wait_ns(tw.elapsed().as_nanos() as u64);
            crate::pace::add_since(crate::pace::P::FlipN2WaitNs, tw);
            if !passed {
                return Ok(Presented::Skipped("frame N-2 did not pass"));
            }
            f.frames.pop_front();
        }
        // T1.4 (`VICTORY_VK_PRESENT_THREAD=1`): the previous flip's present
        // has returned before this acquire (swapchain sync) and before
        // `take_stale` reads its result. A no-op with the thread off.
        //
        // H26 (`VICTORY_VK_PRESENT_WAIT_BEFORE_KHR`, on; `=0` off): the
        // `vk-present` thread holds each flip until the card has run its
        // blit, so waiting here for the previous one held the title (and
        // the next frame's lists, and the card) for the rest of the card's
        // frame. Instead up to `present_ahead` flips (1 with 5 images) may
        // still be un-issued: the acquire takes the `swapchain` lock against
        // the thread's `vkQueuePresentKHR`, and the images the title holds
        // stay within what the spec lets it hold (`present_ahead_for`).
        //
        // Frame pacing (12-09, `VICTORY_VK_PRESENT_SKIP`, on; `=0` off): the
        // driver's `vkQueuePresentKHR` blocks for 13-60 ms on many frames
        // (windowed, IMMEDIATE and MAILBOX alike; worse as video memory
        // fills: runs 1857/1860/1863), and this wait held the submit worker
        // (and so the title's next lists, and the card) for all of it. With
        // the skip, a flip that finds the previous present still in the
        // driver after a moment is not shown: the frame goes on, the
        // present thread shows a newer one once the driver lets it.
        // DLSS Frame Generation: `M + 1` flips of one title frame in a row,
        // so the run-ahead is the swapchain's spare images, uncapped, and no
        // flip is skipped (the generated ones are paced on the thread).
        //
        // A flip held for its turn (`present_pace`: a cap) needs the run-ahead
        // too, or the hold would hold the title; so does one that is not held
        // itself but comes behind one that is.
        //
        // And one whose image is here already (`present::next`): it needs
        // nothing of the present before it.
        let fg = opts.pace.is_some();
        let paced =
            !fg && self.dev.queues.present.is_some() && crate::present_pace::wanted(flip_ns);
        let skip = crate::submit::present_skip() && !fg;
        let limit = if skip { PRESENT_SKIP_NS } else { FLIP_WAIT_NS };
        let ahead = if fg {
            f.sc.present_ahead_fg()
        } else if paced
            || crate::present_pace::holding()
            || crate::submit::present_wait_before_khr()
            || f.sc.has_spare()
        {
            f.sc.present_ahead()
        } else {
            0
        };
        let th = std::time::Instant::now();
        let issued = self
            .submit
            .wait_presents_issued(std::time::Duration::from_nanos(limit), ahead);
        crate::pace::add_since(crate::pace::P::FlipHandoffNs, th);
        if !issued {
            if skip {
                crate::pace::add(crate::pace::P::FlipsSkipped, 1);
                return Ok(Presented::Skipped(
                    "the previous present is still in the driver (VICTORY_VK_PRESENT_SKIP)",
                ));
            }
            return Ok(Presented::Skipped("the previous present did not return"));
        }
        if self.submit.take_stale() {
            f.stale = true;
        }
        // Frame generation went on live, or to a higher multiple, and this
        // title frame has more flips than the swapchain has semaphores for
        // (the switch is seen here before the re-make it asks for).
        let group = opts.pace.map_or(1, |p| p.left);
        if !f.sc.has_sems_for(group) {
            crate::fg::set_extra_presents(group.saturating_sub(1));
            f.stale = true;
        }
        // The in-game menu's present mode.
        if let Some(want) = self.mode_override()
            && f.sc.want_mode(want)
        {
            tracing::info!(
                frame,
                mode = want.name(),
                "vk: live present mode change: remaking swapchain"
            );
            f.stale = true;
        }
        // Wave B: the swapchain follows the scene plane, HDR10 while it is
        // PQ (and the surface has HDR10), SDR otherwise: a change re-makes
        // it as out-of-date does (every flip in flight passes first).
        let pq = crate::hdr::is_hdr10(src.color_space);
        if f.sc.want_hdr10(pq) {
            tracing::info!(
                frame,
                scene_color_space = src.color_space,
                scene_format = ?src.format,
                from = if f.sc.hdr10 { "HDR10" } else { "SDR" },
                to = if pq { "HDR10" } else { "SDR" },
                "vk: the scene's colour space changed: the swapchain is re-made"
            );
            f.stale = true;
        }
        let (blit_src, linear) = *f.formats.entry(src.format.as_raw()).or_insert_with(|| {
            // SAFETY: a plain query of the physical device.
            let p = unsafe {
                self.dev
                    .instance
                    .get_physical_device_format_properties(self.dev.pdev, src.format)
            };
            let o = p.optimal_tiling_features;
            (
                o.contains(vk::FormatFeatureFlags::BLIT_SRC),
                o.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR),
            )
        });
        if !blit_src {
            return Ok(Presented::Skipped(
                "the back buffer's format cannot be blitted",
            ));
        }
        let mut tries = 0;
        let (index, acquired) = loop {
            if f.stale {
                // Nothing may still name the old images: every flip passes
                // first.
                if let Some(&last) = f.frames.back()
                    && !h.wait_epoch(last, FLIP_WAIT_NS)?
                {
                    return Ok(Presented::Skipped("the flips in flight did not pass"));
                }
                let (dev, sc) = (&self.dev, &mut f.sc);
                match self
                    .submit
                    .handle()
                    .with_idle(|| sc.remake_idle(dev, Some(src.extent)))?
                {
                    Ok(()) => {}
                    Err(e) if lost(&e) => {
                        f.lost = true;
                        return Ok(Presented::Skipped("the window's surface is gone"));
                    }
                    Err(e) => return Err(e),
                }
                f.frames.clear();
                f.stale = false;
            }
            if let Some(got) = f.sc.take_spare() {
                crate::pace::add(crate::pace::P::FlipSpares, 1);
                break got;
            }
            let ta = std::time::Instant::now();
            // H26: the swapchain's external synchronisation against the
            // `vk-present` thread's `vkQueuePresentKHR` (a flip may still
            // be in its hand: the run-ahead, or one released behind title
            // work). Around the driver call only.
            let mut look = |timeout_ns| {
                let _sc = self.submit.lock_swapchain();
                f.sc.acquire_within(&self.dev, timeout_ns)
            };
            let got = if next::sliced() {
                next::acquire_sliced(
                    std::time::Duration::from_nanos(ACQUIRE_NS),
                    look,
                    || self.submit.presents_unissued() > 0,
                    |d| self.submit.wait_present_returned(d),
                )
            } else {
                look(ACQUIRE_NS)
            };
            crate::pace::add_since(crate::pace::P::FlipAcquireNs, ta);
            let got = match got {
                Err(e) if lost(&e) => {
                    f.lost = true;
                    return Ok(Presented::Skipped("the window's surface is gone"));
                }
                other => other?,
            };
            match got {
                Acquired::Image(i, s) => break (i, s),
                Acquired::OutOfDate if tries == 0 => {
                    tries += 1;
                    f.stale = true;
                }
                Acquired::OutOfDate => {
                    return Ok(Presented::Skipped("the swapchain stays out of date"));
                }
                Acquired::Timeout => return Ok(Presented::Skipped("no swapchain image in time")),
            }
        };
        // The next flip's image too, while no present is on its way or has
        // the lock.
        if !fg
            && next::spare_on()
            && self.submit.presents_unissued() == 0
            && let Some(_sc) = self.submit.try_lock_swapchain()
        {
            f.stale |= f.sc.fill_spare(&self.dev);
        }
        let dst_extent = f.sc.extent;
        // The picture keeps its shape in a window of another one, black bars
        // round it (`VICTORY_FIT_BARS=0`: stretched).
        let fit = if crate::device::present::bars_wanted() {
            crate::device::present::fit_rect(src.extent, dst_extent)
        } else {
            None
        };
        let same = src.extent == dst_extent && fit.is_none();
        // The overlay goes on only where it fits the image (else the frame
        // is shown without it).
        let overlay = src
            .overlay
            .filter(|ov| overlay_fits(ov, dst_extent, f.sc.format));
        // The magenta watch's dispatch (`VICTORY_VK_MAGENTA_WATCH=1`): read
        // back what has passed, then take the next slot if it is free.
        let watch = if crate::magenta::on() && src.sampled {
            match f
                .watch
                .get_or_insert_with(|| {
                    crate::magenta::Watch::new(&self.dev).map_err(|e| {
                        tracing::warn!(error = %e, "vk: the magenta watch could not start");
                    })
                })
                .as_mut()
            {
                Ok(w) => {
                    w.collect(&h);
                    w.prepare(src.image, src.format, src.extent)
                }
                Err(()) => None,
            }
        } else {
            None
        };
        // Wave B: a PQ scene's lay-over (`HDR_FS`): the interface plane
        // composited in linear light on an HDR10 swapchain, or the whole
        // picture tone-mapped on an SDR one. An SDR scene: as before.
        let picture = crate::device::present::picture_rect(fit, dst_extent);
        let hdr_out = pq.then_some(if f.sc.hdr10 {
            crate::device::composite::HdrOut::Pq
        } else {
            crate::device::composite::HdrOut::Sdr
        });
        let (ui, hdr_draw) = match hdr_out {
            None => (ui, None),
            Some(out) => {
                let drawn = f
                    .composite
                    .get_or_insert_with(|| {
                        crate::device::composite::Composite::new(&self.dev).map_err(|e| {
                            tracing::warn!(error = %e, "vk: the HDR lay-over cannot be made");
                        })
                    })
                    .as_mut()
                    .ok()
                    .and_then(|c| {
                        let scene = crate::device::composite::HdrScene {
                            image: src.image,
                            extent: src.extent,
                            format: src.format,
                            sampled: src.sampled,
                        };
                        c.prepare_hdr(
                            &scene,
                            ui.as_ref(),
                            f.sc.images[index as usize],
                            f.sc.format,
                            dst_extent,
                            picture,
                            out,
                            crate::hdr::paper_white(),
                        )
                    });
                hdr_said(out, ui.as_ref(), src.sampled, drawn.is_some());
                let keep = ui.and_then(|p| p.keep);
                (None, drawn.map(|(draw, views)| (draw, views, keep)))
            }
        };
        // The interface plane (a two-plane present): drawn over the
        // picture's rectangle (inside the bars, if any).
        let ui = ui.and_then(|plane| {
            let c = f
                .composite
                .get_or_insert_with(|| {
                    crate::device::composite::Composite::new(&self.dev).map_err(|e| {
                        tracing::warn!(
                            error = %e,
                            "vk: the interface plane cannot be laid over (plane 0 is shown alone)"
                        );
                    })
                })
                .as_mut()
                .ok()?;
            let drawn = c.prepare(
                &plane,
                f.sc.images[index as usize],
                f.sc.format,
                dst_extent,
                picture,
            );
            if drawn.is_none() {
                static SAID: std::sync::atomic::AtomicBool =
                    std::sync::atomic::AtomicBool::new(false);
                if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    tracing::warn!(
                        format = ?plane.format,
                        sampled = plane.sampled,
                        extent = ?plane.extent,
                        "vk: an interface plane was not laid over (said once)"
                    );
                }
            }
            drawn.map(|(draw, views)| (draw, views, plane.keep))
        });
        // A PQ flip's lay-over takes the plane's place (it draws the plane
        // too); the two are never both there.
        let ui = ui.or(hdr_draw);
        // Alpha-blended in-game menu plane (composited after `ui`, in both SDR
        // and HDR10, and on every Frame Generation flip). Zero cost when closed.
        let (menu_upload, menu_draw, menu_keep): (
            Option<crate::device::present::MenuUpload>,
            Option<crate::device::composite::CompositeDraw>,
            Option<Box<dyn std::any::Any + Send + Sync>>,
        ) = if self.menu_active.load(std::sync::atomic::Ordering::Relaxed) {
            let taken = {
                let mut mg = self.menu.lock().unwrap_or_else(|e| e.into_inner());
                mg.as_mut()
                    .map(|m| (m.image.clone(), m.dest, m.pending_upload.take()))
            };
            if let Some((img, dest, pending)) = taken {
                let c = f
                    .composite
                    .get_or_insert_with(|| {
                        crate::device::composite::Composite::new(&self.dev).map_err(|e| {
                            tracing::warn!(error = %e, "vk: menu composite could not be made");
                        })
                    })
                    .as_mut()
                    .ok();
                let plane = FlipPlane {
                    image: img.image,
                    extent: img.extent,
                    format: vk::Format::R8G8B8A8_UNORM,
                    src: None,
                    dest,
                    sampled: true,
                    color_space: crate::hdr::COLOR_SPACE_SDR,
                    keep: None,
                };
                if let Some((draw, views)) = c.and_then(|c| {
                    c.prepare_overlay_plane(
                        &plane,
                        f.sc.images[index as usize],
                        f.sc.format,
                        dst_extent,
                        f.sc.hdr10,
                        crate::hdr::paper_white(),
                    )
                }) {
                    static MENU_DRAWN: std::sync::atomic::AtomicBool =
                        std::sync::atomic::AtomicBool::new(false);
                    if !MENU_DRAWN.swap(true, std::sync::atomic::Ordering::Relaxed) {
                        tracing::info!(
                            width = img.extent.width,
                            height = img.extent.height,
                            dst_w = dst_extent.width,
                            dst_h = dst_extent.height,
                            hdr10 = f.sc.hdr10,
                            format = ?f.sc.format,
                            "vk: in-game menu overlay composited"
                        );
                    }
                    let (upload, upload_buf) = match pending {
                        Some(buf) => {
                            let first_use = img
                                .first_use
                                .swap(false, std::sync::atomic::Ordering::Relaxed);
                            (
                                Some(crate::device::present::MenuUpload {
                                    buffer: buf.buffer(),
                                    image: img.image,
                                    extent: img.extent,
                                    first_use,
                                }),
                                Some(buf),
                            )
                        }
                        None => (None, None),
                    };
                    let keep: Box<dyn std::any::Any + Send + Sync> =
                        Box::new((views, img, upload_buf));
                    (upload, Some(draw), Some(keep))
                } else {
                    static MENU_SKIP: std::sync::atomic::AtomicBool =
                        std::sync::atomic::AtomicBool::new(false);
                    if !MENU_SKIP.swap(true, std::sync::atomic::Ordering::Relaxed) {
                        tracing::warn!(
                            hdr10 = f.sc.hdr10,
                            format = ?f.sc.format,
                            extent = ?dst_extent,
                            "vk: in-game menu overlay could not be prepared"
                        );
                    }
                    (None, None, None)
                }
            } else {
                (None, None, None)
            }
        } else {
            (None, None, None)
        };
        let op = PresentOp {
            src: src.image,
            src_extent: src.extent,
            dst: f.sc.images[index as usize],
            dst_extent,
            fit,
            filter: if !same && linear {
                vk::Filter::LINEAR
            } else {
                vk::Filter::NEAREST
            },
            swapchain: f.sc.swapchain,
            index,
            acquired,
            done: f.sc.render_done[index as usize],
            value: 0,
            color_space: src.color_space,
            pace: opts.pace,
            flip_ns,
            paced,
            ui: ui.as_ref().map(|(draw, _, _)| *draw),
            menu_upload,
            menu: menu_draw,
            overlay: overlay.as_ref().map(|ov| OverlayCopy {
                buffer: ov.buffer.buffer(),
                offset: ov.offset,
                pitch: ov.pitch,
                x: ov.x,
                y: ov.y,
                width: ov.width,
                height: ov.height,
                inset: ov.inset,
            }),
            watch: watch.as_ref().map(|(_, w, _)| *w),
        };
        // The flip holds the overlay's buffer with the source, until it has
        // passed.
        let keep: Option<Box<dyn std::any::Any + Send + Sync>> = match overlay {
            Some(ov) => Some(Box::new((src.keep, ov.buffer))),
            None => src.keep,
        };
        // Hold the menu views, image, and staging buffer until this flip retires.
        let keep: Option<Box<dyn std::any::Any + Send + Sync>> = match menu_keep {
            Some(mk) => Some(Box::new((mk, keep))),
            None => keep,
        };
        // And the interface plane's views, then its image (the tuple's
        // fields drop in order).
        let keep: Option<Box<dyn std::any::Any + Send + Sync>> = match ui {
            Some((_, views, plane)) => Some(Box::new((views, plane, keep))),
            None => keep,
        };
        // And the watch's view of the source (dropped first: the tuple's
        // fields drop in order).
        let (keep, slot) = match watch {
            Some((slot, _, view)) => {
                let keep: Box<dyn std::any::Any + Send + Sync> = Box::new((view, keep));
                (Some(keep), Some(slot))
            }
            None => (keep, None),
        };
        let e = self.submit.present(QueueKind::Graphics, op, keep)?;
        // `VICTORY_VK_FRAME_TRACE=1`: when the card finished each flip.
        if crate::pace::flip_times() {
            self.submit
                .retire()
                .after(e, Box::new(crate::pace::flip_done));
        }
        if let (Some(slot), Some(Ok(w))) = (slot, f.watch.as_mut()) {
            w.queued(slot, e, u64::from(frame));
        }
        // The title's pacing counts title frames: a generated flip passes
        // before its real one (the same queue, in order).
        if !opts.title {
            return Ok(Presented::Queued(e));
        }
        f.frames.push_back(e);
        self.compile.on_frame(frame as u64);
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!(
                "victory-vk: first flip queued (frame {frame}, {}x{}, {:?})",
                dst_extent.width, dst_extent.height, f.sc.format
            );
        }
        Ok(Presented::Queued(e))
    }

    /// The magenta watch's counts (`VICTORY_VK_MAGENTA_WATCH=1`) of every
    /// flip that has passed since the last call, oldest first, into `f`.
    /// Never waits: a flip still on the card is given at a later call.
    pub fn magenta_take(&self, f: impl FnMut(crate::magenta::Sample)) {
        let mut g = self.flip.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(Some(Ok(w))) = g.as_mut().map(|fl| fl.watch.as_mut()) {
            w.collect(&self.submit.handle());
            w.take(f);
        }
    }

    /// A host-visible buffer of `size` bytes for a flip's overlay (see
    /// [`OverlayBuf`]). Made per call: the caller keeps a ring of them.
    pub fn overlay_buffer(&self, size: u64) -> Result<Arc<OverlayBuf>> {
        let buf = self
            .dev
            .buffer(
                size,
                vk::BufferUsageFlags::TRANSFER_SRC,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .map_err(crate::error::Error::Other)?;
        Ok(Arc::new(OverlayBuf {
            dev: self.dev.clone(),
            buf,
        }))
    }

    /// Allocates a device-local `R8G8B8A8_UNORM` image (`SAMPLED | TRANSFER_DST`)
    /// for the alpha-blended in-game menu overlay.
    pub fn menu_image(&self, width: u32, height: u32) -> Result<Arc<MenuImage>> {
        let extent = vk::Extent2D {
            width: width.max(1),
            height: height.max(1),
        };
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D {
                width: extent.width,
                height: extent.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: valid image create info and dedicated device-local allocation.
        unsafe {
            let image = self
                .dev
                .device
                .create_image(&info, None)
                .map_err(|r| crate::error::Error::vk("vkCreateImage (menu)", r))?;
            let req = self.dev.device.get_image_memory_requirements(image);
            let Some(ty) = self
                .dev
                .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            else {
                self.dev.device.destroy_image(image, None);
                return Err(crate::error::Error::Other(
                    "no device-local memory type for menu image".into(),
                ));
            };
            let mut prio = vk::MemoryPriorityAllocateInfoEXT::default();
            let alloc = crate::vram::with_priority(
                &self.dev,
                vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(ty),
                &mut prio,
                crate::vram::Site::Scratch,
            );
            let memory = match self.dev.device.allocate_memory(&alloc, None) {
                Ok(m) => m,
                Err(r) => {
                    self.dev.device.destroy_image(image, None);
                    return Err(crate::error::Error::vk("vkAllocateMemory (menu)", r));
                }
            };
            if let Err(r) = self.dev.device.bind_image_memory(image, memory, 0) {
                self.dev.device.destroy_image(image, None);
                self.dev.device.free_memory(memory, None);
                return Err(crate::error::Error::vk("vkBindImageMemory (menu)", r));
            }
            Ok(Arc::new(MenuImage {
                dev: self.dev.clone(),
                image,
                memory,
                extent,
                first_use: std::sync::atomic::AtomicBool::new(true),
            }))
        }
    }

    /// Sets or clears the alpha-blended in-game menu overlay composited onto
    /// every flip (including Frame Generation frames).
    pub fn set_menu(&self, menu: Option<FlipMenu>) {
        let on = menu.is_some();
        *self.menu.lock().unwrap_or_else(|e| e.into_inner()) = menu;
        self.menu_active
            .store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// Asks for a present mode live; the next flip re-makes the swapchain
    /// for it.
    pub fn set_present_mode(&self, mode: Mode) {
        let at = Mode::ALL.iter().position(|m| *m == mode).unwrap_or(0);
        self.mode_override
            .store(at as u8 + 1, std::sync::atomic::Ordering::Relaxed);
    }

    fn mode_override(&self) -> Option<Mode> {
        let v = self
            .mode_override
            .load(std::sync::atomic::Ordering::Relaxed);
        Mode::ALL.get(usize::from(v).checked_sub(1)?).copied()
    }

    /// Forces a swapchain remake on the next flip (used when live Frame
    /// Generation changes the required extra swapchain image count).
    pub fn request_swapchain_remake(&self) {
        if let Some(f) = self.flip.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            f.stale = true;
        }
    }

    /// The present mode in use (or asked for live).
    pub fn present_mode(&self) -> Mode {
        self.mode_override().unwrap_or_else(|| {
            self.flip
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .map_or_else(Mode::from_env, |f| f.sc.mode())
        })
    }

    /// Whether the swapchain is currently presenting in HDR10 (PQ).
    pub fn is_hdr10(&self) -> bool {
        self.flip
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|f| f.sc.hdr10)
    }

    /// The swapchain's format, once a window is attached (read-only).
    pub fn swapchain_format(&self) -> Option<vk::Format> {
        let g = self.flip.lock().unwrap_or_else(|e| e.into_inner());
        g.as_ref().map(|f| f.sc.format)
    }

    /// The swapchain's size in pixels, once a window is attached (read-only).
    pub fn swapchain_extent(&self) -> Option<vk::Extent2D> {
        let g = self.flip.lock().unwrap_or_else(|e| e.into_inner());
        g.as_ref().map(|f| f.sc.extent)
    }

    /// The card's memory as the stats overlay shows it, in MB, from one
    /// `VK_EXT_memory_budget` look: `(device-local usage, device-local
    /// budget, usage of the other heaps)`. The last is D3D12's non-local
    /// segment: the PC's memory the card uses (`SHARED`). Card memory WDDM
    /// moved there (`mem::wddm`) counts there, as in the Task Manager:
    /// Vulkan's own figures never show it.
    pub fn vram_mb(&self) -> (u64, u64, u64) {
        let b = crate::mem::budget(&self.dev);
        let spilled = crate::mem::wddm::figures().map_or(0, |f| f.demoted);
        (
            b.device_usage.saturating_sub(spilled) >> 20,
            b.device_budget >> 20,
            (b.host_usage + spilled) >> 20,
        )
    }

    /// The card's video memory in use, MB (device-local heaps; usage from
    /// Vulkan). Read-only; the budget is [`Backend::vram_budget_mb`].
    pub fn vram_usage_mb(&self) -> u64 {
        crate::mem::budget(&self.dev).device_usage >> 20
    }

    /// The card's video memory budget, MB (the smaller of the Vulkan figure
    /// and the WDDM one on Windows; 0 if there is none).
    pub fn vram_budget_mb(&self) -> u64 {
        crate::mem::budget(&self.dev).device_budget >> 20
    }

    /// The first mip and layer of `image` (colour, `GENERAL`, `texel` bytes
    /// per texel) as tight rows, copied once `after` has passed: a capture
    /// of the presented picture (B07) passes the flip's epoch. Waits at most
    /// 10 s for the copy; the read-back buffer goes once the copy has
    /// passed, also when the wait ran out.
    pub fn read_back(
        &self,
        image: vk::Image,
        extent: vk::Extent2D,
        texel: u32,
        after: crate::submit::GpuEpoch,
    ) -> Result<Vec<u8>> {
        self.read_back_aspect(image, extent, texel, after, vk::ImageAspectFlags::COLOR)
    }

    /// [`Self::read_back`] of one aspect (`DEPTH` of a depth image: main
    /// 12-04, run 1272, TemporalResolve reads the depth as 0).
    pub fn read_back_aspect(
        &self,
        image: vk::Image,
        extent: vk::Extent2D,
        texel: u32,
        after: crate::submit::GpuEpoch,
        aspect: vk::ImageAspectFlags,
    ) -> Result<Vec<u8>> {
        use crate::error::Error;
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        let len = u64::from(extent.width) * u64::from(extent.height) * u64::from(texel);
        if len == 0 {
            return Ok(Vec::new());
        }
        let buf = self
            .dev
            .buffer(
                len,
                vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .map_err(Error::Other)?;
        let h = self.submit.handle();
        let ran = h.run_item(QueueKind::Graphics, after, &mut |d, cb| {
            let before = [vk::MemoryBarrier2::default()
                .src_stage_mask(S::ALL_COMMANDS)
                .src_access_mask(A::MEMORY_WRITE)
                .dst_stage_mask(S::COPY)
                .dst_access_mask(A::TRANSFER_READ)];
            let done = [vk::MemoryBarrier2::default()
                .src_stage_mask(S::COPY)
                .src_access_mask(A::TRANSFER_WRITE)
                .dst_stage_mask(S::HOST)
                .dst_access_mask(A::HOST_READ)];
            let region = [vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(aspect)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D {
                    width: extent.width,
                    height: extent.height,
                    depth: 1,
                })];
            // SAFETY: recording the item's buffer; the image is the caller's
            // and live until the item passes, the buffer ours.
            unsafe {
                d.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().memory_barriers(&before),
                );
                d.cmd_copy_image_to_buffer(
                    cb,
                    image,
                    vk::ImageLayout::GENERAL,
                    buf.buffer,
                    &region,
                );
                d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&done));
            }
        });
        let e = match ran {
            Ok(e) => e,
            Err(err) => {
                // Never recorded or never submitted: nothing uses the buffer.
                self.dev.free(&buf);
                return Err(err);
            }
        };
        let passed = h.wait_epoch(e, 10_000_000_000);
        let copied = matches!(passed, Ok(true));
        let out = match passed {
            // SAFETY: the copy has passed and the mapping is host-coherent,
            // `len` bytes.
            Ok(true) => {
                Ok(unsafe { std::slice::from_raw_parts(buf.mapped, len as usize) }.to_vec())
            }
            Ok(false) => Err(Error::Other(
                "read_back: the copy did not pass in 10 s".into(),
            )),
            Err(err) => Err(err),
        };
        if copied {
            self.dev.free(&buf);
        } else {
            let dev = self.dev.clone();
            self.submit
                .retire()
                .after(e, Box::new(move || dev.free(&buf)));
        }
        out
    }
}
