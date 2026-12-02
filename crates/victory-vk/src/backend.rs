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
    pub dev: Device,
    /// The virtual address map, as a snapshot recording threads read without
    /// a lock (republished on arena or placeholder changes; review G1).
    pub addr: std::sync::RwLock<Arc<AddrTable>>,
    pub pages: std::sync::Mutex<victory_mem::PageTable>,
    pub owners: std::sync::Mutex<victory_mem::OwnershipTable>,
    pub log: victory_mem::WriteLog,
    pub heap: Heap,
    pub samplers: SamplerHeap,
    pub strides: StridesTable,
    pub views: ViewCache,
    pub layouts: Layouts,
    pub compile: CompilePool,
    pub cache: Cache,
    pub images: std::sync::Mutex<ImageArena>,
    pub residency: std::sync::Mutex<Residency>,
    pub sparse: std::sync::Mutex<SparsePool>,
    pub staging: StagingRing,
    pub fences: FenceSlab,
    pub prelude: Prelude,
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
    /// per lookup.
    pub fn addr(&self) -> Arc<AddrTable> {
        self.addr.read().unwrap_or_else(|e| e.into_inner()).clone()
    }
}
