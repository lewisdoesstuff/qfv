//! The card's side of the builder: the manager that keys every host structure
//! by its console address, and its parts.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use ash::vk;
use victory_mem::{GpuEpoch, Range};
use victory_vk::addr::AddrTable;
use victory_vk::backend::Backend;
use victory_vk::list::Recorder;
use victory_vk::rt::decoded::DecodedBlock;
use victory_vk::rt::remap::{RemapPass, RemapTable};
use victory_vk::rt::{self, Accel, BlasJob, BlasOut, BuildScratch, Geometry, ScratchStock};
use victory_vk::submit::QueueKind;

use super::*;

mod blas;
mod compact;
#[cfg(test)]
mod compact_tests;
mod entries;
mod evict;
mod geometry;
mod keep;
mod keys;
mod moves;
mod ops;
mod remap;
mod report;
mod slots;
mod structures;
mod switches;
mod tlas;

use geometry::*;
#[cfg(test)]
pub(in crate::vkrt) use geometry::{resolve_geometry, resolve_geometry_token};
pub(crate) use keep::*;
pub(in crate::vkrt) use keys::*;
pub(crate) use ops::*;
use remap::*;
use slots::*;
pub(in crate::vkrt) use structures::*;
pub(crate) use switches::*;

pub(super) struct VkRtManager {
    b: &'static Backend,
    /// Console structure address -> host structure (`BTreeMap` for O(log N)
    /// range eviction in `title_memory_freed`).
    as_map: RwLock<BTreeMap<u64, Entry>>,
    /// A built TLAS of no instances: what a view of a structure not yet
    /// built names (every ray misses).
    empty_tlas: Arc<Owned>,
    remap: RemapPass,
    /// Currently live heap slots that name a console TLAS.
    slots: Mutex<SlotTrack>,
    /// Replaced or evicted acceleration structures kept alive for a few
    /// frames so in-flight or concurrently recording command lists that
    /// read their address from the descriptor heap or push block never hit
    /// use-after-free before being submitted and retired.
    grace: Mutex<std::collections::VecDeque<(u64, Arc<Owned>)>>,
    /// Reusable completed `BuildScratch` buffers (capped in count and byte
    /// size so large spike allocations are freed instead of pinned), with
    /// `VICTORY_VK_RT_STOCK=0`.
    scratch_pool: Mutex<Vec<BuildScratch>>,
    /// The scratch chunks of finished recordings (`stock_on`).
    stock: Arc<ScratchStock>,
    /// Bumped (under the map's write lock) whenever a BLAS is added,
    /// replaced or removed: the key of `remap_cache`.
    blas_gen: AtomicU64,
    remap_cache: Mutex<RemapState>,
    /// `victory_vk::rt::CHUNK_STATS` at the last 10 s line.
    chunk_last: Mutex<[u64; 8]>,
    /// Frame index of the last periodic VRAM summary log.
    last_log_frame: AtomicU64,
    /// Frame index of the last TLAS liveness harvest (only evict idle
    /// BLASes once harvests are actively running).
    last_harvest_frame: AtomicU64,
    /// Frame index of the last idle-BLAS LRU sweep.
    last_sweep_frame: AtomicU64,
    /// Total BLASes evicted by TLAS liveness LRU.
    lru_evicted: AtomicU64,
    /// LRU-evicted BLASes kept (masked) with their recipes, and those
    /// named since, to build again (`recipes`). Lock order: `as_map`
    /// before this; never with `remap_cache` held.
    evicted: Mutex<super::recipes::Evicted>,
    /// Decoded title geometry by source (`VICTORY_VK_RT_DECODE_CACHE`).
    decode_cache: super::decode::DecodeCache,
    /// `victory_vk::rt::SIZES_STATS` at the last 10 s line.
    sizes_last: Mutex<[u64; 2]>,
    /// Reusable query pools for static BLAS compacted-size queries.
    compact_pools: Mutex<Vec<rt::CompactQueryPool>>,
    /// Completed static BLASes queued for asynchronous `COMPACT` copy:
    /// each with its compacted size.
    compact_queue: Mutex<std::collections::VecDeque<(Candidate, u64)>>,
    /// Frame index of the last `drain_compact_batch` execution (used to
    /// coalesce small trickle compactions into batches so `blas_gen` and
    /// `remap_cache` are not churned every frame).
    last_compact_frame: AtomicU64,
    /// Frame index of the last `drain_defrag_batch` pass.
    last_defrag_frame: AtomicU64,
    /// Frame index of the last `unpin_replaced`.
    last_unpin_frame: AtomicU64,
}

static MGR: OnceLock<VkRtManager> = OnceLock::new();

/// Returns the RT manager only if it has already been initialized.
/// Eviction, slot-cleanup, and diagnostic hooks use this so they never
/// lazily boot the Vulkan backend when no acceleration structures exist.
pub(super) fn manager_if_made() -> Option<&'static VkRtManager> {
    MGR.get()
}

/// The manager, made at first use; `None` when hardware RT is not
/// requested, the backend or the card cannot, or it could not be made
/// (a few tries: the card's queue may be busy at the first).
pub(super) fn manager() -> Option<&'static VkRtManager> {
    static INIT: Mutex<()> = Mutex::new(());
    static TRIES: AtomicU32 = AtomicU32::new(0);
    if !requested() {
        return None;
    }
    if let Some(m) = MGR.get() {
        return Some(m);
    }
    let _g = INIT.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(m) = MGR.get() {
        return Some(m);
    }
    if TRIES.load(Ordering::Relaxed) >= 8 {
        return None;
    }
    let b = crate::backend::vk()?;
    match VkRtManager::new(b) {
        Ok(m) => {
            tracing::info!("vk RT: structure builder on the card's RT cores (VICTORY_VK_HW_RT=1)");
            Some(MGR.get_or_init(|| m))
        }
        Err(e) => {
            let n = TRIES.fetch_add(1, Ordering::Relaxed) + 1;
            tracing::warn!(error = %e, try_ = n, "vk RT: VICTORY_VK_HW_RT=1 requested, the manager could not be made");
            None
        }
    }
}

impl VkRtManager {
    fn new(b: &'static Backend) -> Result<VkRtManager, String> {
        if !rt::supported(&b.dev) {
            return Err("the card has no acceleration structures and ray queries".into());
        }
        let h = b.submit.handle();
        if h.held(QueueKind::Graphics) {
            return Err("the graphics queue holds title work; trying again later".into());
        }
        let remap = RemapPass::new(&b.dev).map_err(|e| e.to_string())?;
        // The empty structure is built outside the title's order, once.
        let mut scratch = BuildScratch::new(&b.dev);
        let mut made = None;
        let ran = h.run_item_ex(QueueKind::Graphics, GpuEpoch::default(), &mut |_, cb| {
            made = Some(rt::build_tlas(&b.dev, cb, &mut scratch, &[]));
            rt::barrier(&b.dev, cb);
        });
        let done = match ran {
            Ok((_, _, e)) => h.wait_epoch(e, 10_000_000_000).map_err(|e| e.to_string()),
            Err(e) => Err(e.to_string()),
        };
        scratch.destroy(&b.dev);
        let tlas = match made {
            Some(Ok(t)) => t,
            Some(Err(e)) => return Err(format!("the empty structure: {e}")),
            None => return Err("the empty structure was not recorded".into()),
        };
        if !done? {
            // Leaked on purpose: the card may still use it.
            let _ = tlas;
            return Err("the empty structure's build timed out".into());
        }
        Ok(VkRtManager {
            b,
            as_map: RwLock::new(BTreeMap::new()),
            empty_tlas: Owned::new(b, tlas),
            remap,
            slots: Mutex::new(SlotTrack::default()),
            grace: Mutex::new(std::collections::VecDeque::new()),
            scratch_pool: Mutex::new(Vec::new()),
            stock: Arc::new(ScratchStock::new(&b.dev, stock_cap(), stock_cap() / 2)),
            blas_gen: AtomicU64::new(0),
            remap_cache: Mutex::new(RemapState::default()),
            chunk_last: Mutex::new([0; 8]),
            last_log_frame: AtomicU64::new(0),
            last_harvest_frame: AtomicU64::new(0),
            last_sweep_frame: AtomicU64::new(0),
            lru_evicted: AtomicU64::new(0),
            evicted: Mutex::new(super::recipes::Evicted::default()),
            decode_cache: super::decode::DecodeCache::new(),
            sizes_last: Mutex::new([0; 2]),
            compact_pools: Mutex::new(Vec::new()),
            compact_queue: Mutex::new(std::collections::VecDeque::new()),
            last_compact_frame: AtomicU64::new(0),
            last_defrag_frame: AtomicU64::new(0),
            last_unpin_frame: AtomicU64::new(0),
        })
    }
}
