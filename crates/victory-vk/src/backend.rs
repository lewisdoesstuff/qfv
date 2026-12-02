//! The backend object victory-gpu holds when `VICTORY_BACKEND=vk`: every
//! per-device piece, made once at the title's device creation.
//!
//! The frontend seam (victory-gpu `backend.rs`) picks D3D12 or this once;
//! with `d3d12` nothing here is touched. Wiring the frontend's calls to
//! these pieces is the integration step (vk-lead + main), after the
//! packages land.

use crate::addr::AddrTable;
use crate::desc::{Heap, SamplerHeap, ViewCache};
use crate::device::Device;
use crate::error::Result;
use crate::mem::ImageArena;
use crate::shader::cache::Cache;
use crate::shader::pipeline::{CompilePool, Layouts};
use crate::submit::Submitter;

/// Start-up settings (from the frontend's env and config).
#[derive(Clone, Debug)]
pub struct Config {
    /// Validation layer (`VICTORY_VK_VVL=1`).
    pub vvl: bool,
    /// Heap slots (the title's descriptor heap size).
    pub heap_slots: u32,
    pub sampler_slots: u32,
    /// Compile pool threads.
    pub compile_threads: usize,
    /// The translation cache directory.
    pub cache_dir: std::path::PathBuf,
    /// Sparse pool size and pre-touched bytes (M0 condition 1).
    pub sparse_size: u64,
    pub sparse_pretouch: u64,
}

pub struct Backend {
    pub dev: Device,
    pub addr: std::sync::RwLock<AddrTable>,
    pub heap: Heap,
    pub samplers: SamplerHeap,
    pub views: ViewCache,
    pub layouts: Layouts,
    pub compile: CompilePool,
    pub cache: Cache,
    pub images: std::sync::Mutex<ImageArena>,
    pub submit: Submitter,
    pub log: victory_mem::WriteLog,
}

// SAFETY: the raw pointers inside (mapped heaps, arenas) point at memory
// that lives as long as the backend; every mutation goes through the
// pieces' own locks or atomics.
unsafe impl Send for Backend {}
// SAFETY: as above.
unsafe impl Sync for Backend {}

impl Backend {
    /// Makes the device and every per-device piece.
    pub fn new(cfg: &Config) -> Result<Backend> {
        todo!("vk-lead: integration, after WP-02/04/05/07/08/14")
    }
}
