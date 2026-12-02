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
    pub heap: Heap,
    pub samplers: SamplerHeap,
    pub strides: StridesTable,
    pub views: ViewCache,
    pub layouts: Arc<Layouts>,
    pub compile: CompilePool,
    pub cache: Arc<Cache>,
    pub images: std::sync::Mutex<ImageArena>,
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

impl Backend {
    /// Makes the device and every per-device piece (the sparse pool
    /// pre-touched: 1.47 s once, probe Q2).
    pub fn new(cfg: &Config) -> Result<Backend> {
        todo!("vk-lead: integration")
    }

    /// The current address snapshot. A recorder takes it once at `begin`
    /// and keeps it for the recording (an arena made mid-recording isn't
    /// named by that recording), so no lock or shared counter is touched
    /// per lookup. When the engine's range snapshot has moved, the table is
    /// rebuilt first (`AddrTable::set_ranges`; arena or placeholder changes
    /// only, so rare).
    pub fn addr(&self) -> Arc<AddrTable> {
        todo!("vk-lead: integration")
    }

    /// The title's flip: acquire, blit, present (`device::present`), then
    /// the pacing (R13: wait for frame N−2's epoch) and the bench's
    /// `presented()` hook (re-review 2 E2f: pacing lives here, not in the
    /// swapchain).
    pub fn present(&self, frame: u32) -> Result<()> {
        todo!("vk-lead: integration")
    }
}
