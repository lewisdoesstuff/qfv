//! The backend object victory-gpu holds when `VICTORY_BACKEND=vk`: every
//! per-device piece, made once at the title's device creation.
//!
//! The frontend seam (victory-gpu `backend.rs`) picks D3D12 or this once;
//! with `d3d12` nothing here is touched. Wiring the frontend's calls to
//! these pieces is the integration step (vk-lead + main), after the
//! packages land.

use std::sync::Arc;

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
use crate::submit::{FenceSlab, Submitter};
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
}

pub struct Backend {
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
    pub residency: std::sync::Mutex<Residency>,
    pub sparse: Arc<std::sync::Mutex<SparsePool>>,
    pub staging: Arc<StagingRing>,
    pub fences: Arc<FenceSlab>,
    pub prelude: Arc<Prelude>,
    pub arenas: Arc<crate::list::CmdArenaPool>,
    pub writer: Arc<crate::list::ValueWriter>,
    pub submit: Submitter,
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

/// Bytes per block of the image arena.
const IMAGE_BLOCK: u64 = 256 << 20;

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
        let dev =
            Arc::new(Device::new(crate::device::Options { heap: false }).map_err(Error::Other)?);
        let sparse = SparsePool::new(&dev, SPARSE_ARENA)?;
        let engine = Arc::new(victory_mem::Engine::new(victory_mem::Range::new(
            crate::mem::sparse::POOL_BASE,
            crate::mem::sparse::POOL_SIZE,
        )));
        let mut addr = AddrTable::new(engine.ranges());
        addr.add_arena(
            SPARSE_ARENA,
            crate::addr::ArenaVk {
                buffer: sparse.buffer,
                address: sparse.address,
                size: crate::mem::sparse::POOL_SIZE,
            },
        );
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
        let cache = Arc::new(Cache::open(&cfg.cache_dir)?);
        let compile = CompilePool::new(&dev, layouts.clone(), cache.clone(), cfg.compile_threads)?;
        let staging = Arc::new(StagingRing::new(&dev, cfg.staging_slab, cfg.staging_slabs)?);
        let fences = Arc::new(FenceSlab::new(&dev, cfg.fence_slots)?);
        let prelude = Arc::new(Prelude::default());
        let arenas = Arc::new(crate::list::CmdArenaPool::new(&dev));
        let writer = Arc::new(crate::list::ValueWriter::new(&dev)?);
        let residency = std::sync::Mutex::new(Residency::new(&dev)?);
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
        Ok(Backend {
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
            images: Arc::new(std::sync::Mutex::new(ImageArena::new(IMAGE_BLOCK))),
            policy: victory_mem::ResidencyPolicy::new(),
            residency,
            sparse,
            staging,
            fences,
            prelude,
            arenas,
            writer,
            submit,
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
        let mut w = self.addr.write().unwrap_or_else(|e| e.into_inner());
        let mut t = AddrTable::clone(&w);
        t.add_arena(id, vk);
        *w = Arc::new(t);
    }

    /// Forgets an arena's Vulkan object. The glue takes its homes out of the
    /// range table in the same step and retires the object itself.
    pub fn remove_arena(&self, id: victory_mem::ArenaId) -> Result<()> {
        let mut w = self.addr.write().unwrap_or_else(|e| e.into_inner());
        let mut t = AddrTable::clone(&w);
        t.remove_arena(id)?;
        *w = Arc::new(t);
        Ok(())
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

    /// The title's flip: acquire, blit, present (`device::present`), then
    /// the pacing (R13: wait for frame N−2's epoch) and the bench's
    /// `presented()` hook (re-review 2 E2f: pacing lives here, not in the
    /// swapchain).
    pub fn present(&self, frame: u32) -> Result<()> {
        todo!("vk-lead: integration")
    }
}
