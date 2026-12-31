//! Host-visible, device-addressable Vulkan slab pool for streamed `mips` read
//! regions (`VICTORY_VK_MIPS_GPU_DETILE`, default on).
//!
//! Streamed `.rpf` mip tiles land directly from DirectStorage into sub-blocks
//! of `16 MiB` Vulkan buffers (`STORAGE_BUFFER | TRANSFER_SRC |
//! SHADER_DEVICE_ADDRESS`, preferring `HOST_VISIBLE | HOST_CACHED |
//! HOST_COHERENT` system memory so CPU inflates, `retile`, and `cpu_read` stay
//! at full cached RAM speed). The `vk-mips` upload item then dispatches the
//! GPU detile compute shader directly against each block's buffer device
//! address (`Tiled::Arena(bda)`) into `Direction::Card` VRAM scratch — zero
//! CPU detile and zero `StagingRing::Up` copy.
//!
//! **Address placement (run #3224):** WDDM's `vkMapMemory` allocates bottom-up
//! inside `[0, 2^37)` (`POOL_BASE..POOL_BASE+POOL_SIZE`, `victory-mem`'s
//! page-table window) once DLSS releases that range. When
//! `VK_EXT_external_memory_host` is enabled (`Device::host_mem`), each slab is
//! allocated explicitly above `POOL_BASE + POOL_SIZE` (`VirtualAlloc2` on
//! Windows via [`crate::platform::host_alloc_above`]) and imported as a
//! coherent cached Vulkan buffer with a device address. Otherwise (or on
//! non-Windows if the host pointer lands inside the window), the pool falls
//! back to `vkAllocateMemory` + `vkMapMemory` with an explicit
//! `outside_page_window` guard.
//!
//! Blocks larger than a slab (`> 16 MiB`), allocations before the Vulkan card
//! attaches, allocations past the RAM-aware cap (`VICTORY_VK_MIPS_SLAB_MAX_MB`),
//! failures during cooldown backoff, or runs with `VICTORY_VK_MIPS_GPU_DETILE=0`
//! fall back cleanly to `os_alloc` and CPU detile.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use ash::vk;

use crate::device::{Buf, Device};
use crate::error::{Error, Result};
use crate::platform::HostAlloc;

/// Bytes per Vulkan slab (16 MiB).
pub const MIPS_SLAB_SIZE: usize = 16 << 20;

/// Minimum alignment for every sub-allocated block (4 KiB — satisfies page
/// alignment, `gpu_detile` 4-byte word BDA loads, and 256-byte buffer alignment).
pub const MIPS_BLOCK_ALIGN: usize = 4096;

/// Empty slabs retained when host RAM is not under pressure (64 MiB).
const IDLE_SLAB_FLOOR: usize = 4;

/// Minimum idle duration before an empty slab above [`IDLE_SLAB_FLOOR`] is
/// freed back to Vulkan under normal memory conditions.
const IDLE_SLAB_AGE: Duration = Duration::from_secs(15);

/// Empty slabs retained even under host memory pressure (32 MiB) so active
/// streaming never thrashes `VirtualAlloc2` + `vkImportMemoryHostPointerInfoEXT`.
const PRESSED_SLAB_FLOOR: usize = 2;

/// Minimum idle duration before freeing excess slabs under host memory pressure.
const PRESSED_SLAB_AGE: Duration = Duration::from_secs(5);

/// Minimum interval between `trim()` scans from `pool_service()`.
const TRIM_INTERVAL: Duration = Duration::from_secs(1);

/// Backoff schedule after a `make_slab` failure so repeated `alloc()` calls
/// never hammer Vulkan synchronously on title/streaming threads.
fn failure_backoff(consecutive_failures: u32) -> Duration {
    match consecutive_failures {
        0 | 1 => Duration::from_secs(5),
        2 => Duration::from_secs(30),
        _ => Duration::from_secs(60),
    }
}

/// A sub-allocation inside a host-visible, BDA-enabled Vulkan slab buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MipsBlock {
    /// Host CPU pointer, aligned to [`MIPS_BLOCK_ALIGN`] and outside
    /// `victory-mem`'s page-table window.
    pub ptr: usize,
    /// GPU buffer device address (`VkDeviceAddress`), aligned to at least 256
    /// bytes (typically [`MIPS_BLOCK_ALIGN`]).
    pub bda: u64,
    /// Allocated capacity in bytes (multiple of [`MIPS_BLOCK_ALIGN`]).
    pub cap: usize,
    /// Owning slab identifier.
    pub slab_id: u32,
    /// Byte offset inside the owning slab's usable range.
    pub offset: u32,
}

/// Snapshot of [`MipsSlabPool`] state and counters for diagnostics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MipsSlabStats {
    pub slabs: usize,
    pub slab_bytes: u64,
    pub in_use_bytes: u64,
    pub max_bytes: u64,
    pub alloc_hits: u64,
    pub alloc_fallbacks: u64,
    pub slabs_freed: u64,
    pub host_cached: bool,
}

/// Vulkan buffer + optional owned OS host allocation imported via
/// `VK_EXT_external_memory_host`. Always destroyed in order:
/// `vkDestroyBuffer` -> `vkFreeMemory` -> `platform::host_free`.
struct SlabBacking {
    buf: Buf,
    host: Option<HostAlloc>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FreeSpan {
    offset: usize,
    len: usize,
}

struct SlabEntry<B> {
    id: u32,
    backing: B,
    base_ptr: usize,
    base_bda: u64,
    size: usize,
    /// Disjoint, offset-sorted, coalesced free spans in `[0, size)`.
    free: Vec<FreeSpan>,
    live: u32,
    live_bytes: usize,
    last_used: Instant,
}

impl<B> SlabEntry<B> {
    fn new(id: u32, backing: B, base_ptr: usize, base_bda: u64, size: usize, now: Instant) -> Self {
        Self {
            id,
            backing,
            base_ptr,
            base_bda,
            size,
            free: if size > 0 {
                vec![FreeSpan {
                    offset: 0,
                    len: size,
                }]
            } else {
                Vec::new()
            },
            live: 0,
            live_bytes: 0,
            last_used: now,
        }
    }

    /// Best-fit free span index in this slab for `cap` bytes, returning
    /// `(span_idx, span_len)`.
    fn best_fit(&self, cap: usize) -> Option<(usize, usize)> {
        self.free
            .iter()
            .enumerate()
            .filter(|(_, s)| s.len >= cap)
            .min_by_key(|(_, s)| s.len)
            .map(|(i, s)| (i, s.len))
    }

    fn take_from(&mut self, span_idx: usize, cap: usize, now: Instant) -> MipsBlock {
        let span = &mut self.free[span_idx];
        let offset = span.offset;
        span.offset += cap;
        span.len -= cap;
        if span.len == 0 {
            self.free.remove(span_idx);
        }
        self.live += 1;
        self.live_bytes += cap;
        self.last_used = now;
        MipsBlock {
            ptr: self.base_ptr + offset,
            bda: self.base_bda + offset as u64,
            cap,
            slab_id: self.id,
            offset: offset as u32,
        }
    }

    fn give_back(&mut self, offset: usize, cap: usize, now: Instant) -> bool {
        if self.live == 0 || offset + cap > self.size {
            return false;
        }
        let pos = self.free.partition_point(|s| s.offset < offset);
        // Debug-check against double-free / overlap.
        if pos > 0 {
            let prev = self.free[pos - 1];
            debug_assert!(
                prev.offset + prev.len <= offset,
                "mips slab double-free/overlap before offset {offset}"
            );
        }
        if pos < self.free.len() {
            let next = self.free[pos];
            debug_assert!(
                offset + cap <= next.offset,
                "mips slab double-free/overlap after offset {offset}"
            );
        }
        let merge_prev = pos > 0 && self.free[pos - 1].offset + self.free[pos - 1].len == offset;
        let merge_next = pos < self.free.len() && offset + cap == self.free[pos].offset;
        match (merge_prev, merge_next) {
            (true, true) => {
                let next_len = self.free[pos].len;
                self.free[pos - 1].len += cap + next_len;
                self.free.remove(pos);
            }
            (true, false) => {
                self.free[pos - 1].len += cap;
            }
            (false, true) => {
                self.free[pos].offset = offset;
                self.free[pos].len += cap;
            }
            (false, false) => {
                self.free.insert(pos, FreeSpan { offset, len: cap });
            }
        }
        self.live -= 1;
        self.live_bytes = self.live_bytes.saturating_sub(cap);
        self.last_used = now;
        true
    }
}

/// Pure-CPU slab bookkeeping core (tested directly without a GPU).
struct SlabCore<B> {
    slab_size: usize,
    max_bytes: u64,
    slabs: Vec<SlabEntry<B>>,
    next_id: u32,
    /// Slabs currently being allocated from Vulkan outside the lock.
    making: usize,
    in_use_bytes: u64,
    total_slab_bytes: u64,
    /// Circuit-breaker: permanently disables new slab creation after an
    /// `Error::Unsupported` failure.
    disabled: bool,
    /// Consecutive `make_slab` failures (reset on first successful insert).
    consecutive_failures: u32,
    /// Cooldown deadline after a transient `make_slab` failure.
    backoff_until: Option<Instant>,
    /// Last time `MipsSlabPool::trim` scanned for idle slabs.
    last_trim: Option<Instant>,
}

impl<B> SlabCore<B> {
    fn new(slab_size: usize, max_bytes: u64) -> Self {
        Self {
            slab_size,
            max_bytes,
            slabs: Vec::new(),
            next_id: 1,
            making: 0,
            in_use_bytes: 0,
            total_slab_bytes: 0,
            disabled: false,
            consecutive_failures: 0,
            backoff_until: None,
            last_trim: None,
        }
    }

    /// Rounds `cap` up to [`MIPS_BLOCK_ALIGN`], returning `None` if zero or
    /// larger than one slab.
    fn align_cap(&self, cap: usize) -> Option<usize> {
        let cap = cap.max(1).checked_next_multiple_of(MIPS_BLOCK_ALIGN)?;
        (cap <= self.slab_size).then_some(cap)
    }

    /// Allocates from an existing slab using best-fit, preferring already-active
    /// slabs (`live > 0`) so empty slabs stay empty and trimmable.
    fn alloc_existing(&mut self, cap: usize, now: Instant) -> Option<MipsBlock> {
        let mut best: Option<(bool, usize, usize, usize)> = None;
        for (si, slab) in self.slabs.iter().enumerate() {
            let Some((span_idx, span_len)) = slab.best_fit(cap) else {
                continue;
            };
            let key = (slab.live == 0, span_len);
            if best.is_none_or(|b| key < (b.0, b.1)) {
                best = Some((key.0, key.1, si, span_idx));
            }
        }
        let (_, _, si, span_idx) = best?;
        let block = self.slabs[si].take_from(span_idx, cap, now);
        self.in_use_bytes += cap as u64;
        Some(block)
    }

    /// Reserves room under `max_bytes` for one new slab to be created outside
    /// the lock. Returns `false` immediately if permanently disabled, in
    /// failure cooldown backoff, or at cap.
    fn reserve_new_slab(&mut self, now: Instant) -> bool {
        if self.disabled {
            return false;
        }
        if self.backoff_until.is_some_and(|until| now < until) {
            return false;
        }
        let projected = self.total_slab_bytes + (self.making as u64 + 1) * self.slab_size as u64;
        if projected > self.max_bytes {
            return false;
        }
        self.making += 1;
        true
    }

    /// Records a failed `make_slab`, releasing the `making` reservation and
    /// arming either permanent disable (`permanent == true`) or exponential
    /// cooldown backoff (`5s`, `30s`, `60s`). Returns `(should_log, backoff)`.
    fn record_make_failure(&mut self, now: Instant, permanent: bool) -> (bool, Duration) {
        self.making = self.making.saturating_sub(1);
        if permanent {
            let was = self.disabled;
            self.disabled = true;
            return (!was, Duration::ZERO);
        }
        self.consecutive_failures = self.consecutive_failures.saturating_add(1);
        let backoff = failure_backoff(self.consecutive_failures);
        let should_log = self.backoff_until.is_none_or(|until| now >= until);
        self.backoff_until = Some(now + backoff);
        (should_log, backoff)
    }

    /// Commits a newly created slab and immediately carves `cap` bytes from it.
    /// Returns `Err(backing)` if `cap` exceeds the slab's aligned usable size.
    fn insert_and_alloc(
        &mut self,
        backing: B,
        base_ptr: usize,
        base_bda: u64,
        usable_size: usize,
        cap: usize,
        now: Instant,
    ) -> std::result::Result<MipsBlock, B> {
        self.making = self.making.saturating_sub(1);
        if cap > usable_size {
            return Err(backing);
        }
        self.consecutive_failures = 0;
        self.backoff_until = None;
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        let mut entry = SlabEntry::new(id, backing, base_ptr, base_bda, usable_size, now);
        let block = entry.take_from(0, cap, now);
        self.total_slab_bytes += self.slab_size as u64;
        self.in_use_bytes += cap as u64;
        self.slabs.push(entry);
        Ok(block)
    }

    /// Returns `block` to its slab's free list, coalescing adjacent free spans.
    fn free(&mut self, block: MipsBlock, now: Instant) -> bool {
        let Some(slab) = self.slabs.iter_mut().find(|s| s.id == block.slab_id) else {
            return false;
        };
        if slab.give_back(block.offset as usize, block.cap, now) {
            self.in_use_bytes = self.in_use_bytes.saturating_sub(block.cap as u64);
            true
        } else {
            false
        }
    }

    /// Removes completely empty slabs above `idle_floor` whose `last_used` is
    /// at least `min_idle` old (oldest first), returning their backings for the
    /// caller to destroy outside the lock.
    fn take_trimmable(&mut self, idle_floor: usize, min_idle: Duration, now: Instant) -> Vec<B> {
        let empty_count = self.slabs.iter().filter(|s| s.live == 0).count();
        if empty_count <= idle_floor {
            return Vec::new();
        }
        let mut candidates: Vec<(Instant, u32)> = self
            .slabs
            .iter()
            .filter(|s| s.live == 0 && now.saturating_duration_since(s.last_used) >= min_idle)
            .map(|s| (s.last_used, s.id))
            .collect();
        candidates.sort_by_key(|&(t, id)| (t, id));
        let drop_n = (empty_count - idle_floor).min(candidates.len());
        let drop_ids: Vec<u32> = candidates
            .into_iter()
            .take(drop_n)
            .map(|(_, id)| id)
            .collect();
        let mut out = Vec::with_capacity(drop_ids.len());
        for id in drop_ids {
            if let Some(pos) = self.slabs.iter().position(|s| s.id == id && s.live == 0) {
                let removed = self.slabs.swap_remove(pos);
                self.total_slab_bytes = self.total_slab_bytes.saturating_sub(self.slab_size as u64);
                out.push(removed.backing);
            }
        }
        out
    }
}

/// Computes the total slab cap in bytes from the device's host-memory heap size
/// and environment overrides:
/// - `VICTORY_VK_MIPS_SLAB_MAX_MB` (if set): exact cap in MiB (`0` disables slabs).
/// - Otherwise: `min(pool_mb, 256 MiB)` on >16 GB RAM systems (host heap > 10 GiB),
///   `min(pool_mb, 128 MiB)` on <=16 GB RAM systems (WDDM host heap is ~RAM/2).
pub(crate) fn compute_max_bytes(
    host_heap_bytes: u64,
    slab_max_mb_env: Option<&str>,
    pool_mb_env: Option<&str>,
) -> u64 {
    let parse_mb = |v: Option<&str>| v.and_then(|s| s.trim().parse::<u64>().ok());
    if let Some(mb) = parse_mb(slab_max_mb_env) {
        return mb << 20;
    }
    let ram_default_mb = if host_heap_bytes > 0 && host_heap_bytes <= (10u64 << 30) {
        128
    } else {
        256
    };
    let pool_mb = parse_mb(pool_mb_env).unwrap_or(512);
    pool_mb.min(ram_default_mb) << 20
}

fn find_mips_memory_type(
    mem: &vk::PhysicalDeviceMemoryProperties,
    bits: u32,
) -> Option<(u32, bool)> {
    use vk::MemoryPropertyFlags as M;
    let cached = M::HOST_VISIBLE | M::HOST_CACHED | M::HOST_COHERENT;
    let coherent = M::HOST_VISIBLE | M::HOST_COHERENT;
    let fits = |i: u32, want: M| {
        bits & (1 << i) != 0 && mem.memory_types[i as usize].property_flags.contains(want)
    };
    let sys_only = |i: u32| {
        !mem.memory_types[i as usize]
            .property_flags
            .contains(M::DEVICE_LOCAL)
    };
    // Prefer host-cached system memory (never spend ReBAR).
    if let Some(i) = (0..mem.memory_type_count).find(|&i| fits(i, cached) && sys_only(i)) {
        return Some((i, true));
    }
    if let Some(i) = (0..mem.memory_type_count).find(|&i| fits(i, coherent) && sys_only(i)) {
        return Some((i, false));
    }
    // UMA / iGPU fallback where all host-visible types are DEVICE_LOCAL.
    if let Some(i) = (0..mem.memory_type_count).find(|&i| fits(i, cached)) {
        return Some((i, true));
    }
    if let Some(i) = (0..mem.memory_type_count).find(|&i| fits(i, coherent)) {
        return Some((i, false));
    }
    None
}

/// Checks that `[start, start + len)` does not overlap `victory-mem`'s
/// page-table window (`[POOL_BASE, POOL_BASE + POOL_SIZE)`).
pub(crate) fn outside_page_window(start: u64, len: u64) -> bool {
    let end = start.saturating_add(len);
    let win_start = super::sparse::POOL_BASE;
    let win_end = win_start + super::sparse::POOL_SIZE;
    end <= win_start || start >= win_end
}

/// Vulkan-mapped BDA slab pool for `mips::worker` zero-copy GPU detiling.
pub struct MipsSlabPool {
    device: ash::Device,
    mem: vk::PhysicalDeviceMemoryProperties,
    share: Option<crate::device::queues::Families>,
    host_mem: Option<ash::ext::external_memory_host::Device>,
    host_import_align: u64,
    core: Mutex<SlabCore<SlabBacking>>,
    alloc_hits: AtomicU64,
    alloc_fallbacks: AtomicU64,
    slabs_freed: AtomicU64,
    host_cached: std::sync::atomic::AtomicBool,
    logged_first: std::sync::atomic::AtomicBool,
}

// SAFETY: `SlabBacking.buf.mapped` points into Vulkan host-visible or imported
// OS slabs owned by this pool; non-overlapping sub-allocations are handed out
// under `self.core` and never destroyed while any block in the slab is live.
unsafe impl Send for MipsSlabPool {}
// SAFETY: all state transitions are serialized by `self.core` or atomics.
unsafe impl Sync for MipsSlabPool {}

impl MipsSlabPool {
    pub fn new(dev: &Device) -> Self {
        let host_heap_bytes: u64 = (0..dev.mem.memory_heap_count as usize)
            .filter(|&i| {
                !dev.mem.memory_heaps[i]
                    .flags
                    .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
            })
            .map(|i| dev.mem.memory_heaps[i].size)
            .sum();
        let slab_env = std::env::var("VICTORY_VK_MIPS_SLAB_MAX_MB").ok();
        let pool_env = std::env::var("VICTORY_VK_MIPS_POOL_MB").ok();
        let max_bytes =
            compute_max_bytes(host_heap_bytes, slab_env.as_deref(), pool_env.as_deref());
        Self::with_limits(dev, MIPS_SLAB_SIZE, max_bytes)
    }

    pub fn with_limits(dev: &Device, slab_size: usize, max_bytes: u64) -> Self {
        let slab_size = slab_size
            .max(MIPS_BLOCK_ALIGN)
            .next_multiple_of(MIPS_BLOCK_ALIGN);
        let host_import_align = if dev.host_mem.is_some() {
            let mut ext = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut ext);
            // SAFETY: plain query on our physical device; `ext` outlives the call.
            unsafe {
                dev.instance
                    .get_physical_device_properties2(dev.pdev, &mut p2)
            };
            ext.min_imported_host_pointer_alignment
        } else {
            0
        };
        Self {
            device: dev.device.clone(),
            mem: dev.mem,
            share: dev.queues.share(),
            host_mem: dev.host_mem.clone(),
            host_import_align,
            core: Mutex::new(SlabCore::new(slab_size, max_bytes)),
            alloc_hits: AtomicU64::new(0),
            alloc_fallbacks: AtomicU64::new(0),
            slabs_freed: AtomicU64::new(0),
            host_cached: std::sync::atomic::AtomicBool::new(false),
            logged_first: std::sync::atomic::AtomicBool::new(false),
        }
    }

    fn lock(&self) -> MutexGuard<'_, SlabCore<SlabBacking>> {
        self.core.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Allocates a [`MipsBlock`] of at least `cap` bytes (rounded up to
    /// [`MIPS_BLOCK_ALIGN`]). Returns `None` when disabled, larger than a slab,
    /// in failure cooldown, at the slab cap, or if Vulkan allocation fails
    /// (caller falls back to `os_alloc`).
    pub fn alloc(&self, cap: usize) -> Option<MipsBlock> {
        if !crate::tex::mips_gpu_detile_on() {
            return None;
        }
        let now = Instant::now();
        let (aligned, slab_size, max_bytes) = {
            let mut g = self.lock();
            let Some(aligned) = g.align_cap(cap) else {
                self.alloc_fallbacks.fetch_add(1, Ordering::Relaxed);
                return None;
            };
            if let Some(block) = g.alloc_existing(aligned, now) {
                self.alloc_hits.fetch_add(1, Ordering::Relaxed);
                return Some(block);
            }
            if !g.reserve_new_slab(now) {
                self.alloc_fallbacks.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            (aligned, g.slab_size, g.max_bytes)
        };
        // Allocate the new Vulkan slab outside the mutex.
        let made = self.make_slab(slab_size as u64);
        let (backing, base_ptr, base_bda, usable_size, cached, mode) = match made {
            Ok(v) => v,
            Err(e) => {
                let permanent = matches!(e, Error::Unsupported(_));
                let fail_now = Instant::now();
                let (should_log, backoff) = self.lock().record_make_failure(fail_now, permanent);
                self.alloc_fallbacks.fetch_add(1, Ordering::Relaxed);
                if should_log {
                    tracing::warn!(
                        error = %e,
                        slab_mb = slab_size >> 20,
                        permanent,
                        backoff_s = backoff.as_secs(),
                        "vk mips slab alloc failed; backing off and falling back to os_alloc"
                    );
                }
                return None;
            }
        };
        if cached {
            self.host_cached.store(true, Ordering::Relaxed);
        }
        if !self.logged_first.swap(true, Ordering::Relaxed) {
            tracing::info!(
                mode,
                cached,
                slab_mb = slab_size >> 20,
                max_mb = max_bytes >> 20,
                base_ptr = format_args!("{base_ptr:#x}"),
                base_bda = format_args!("{base_bda:#x}"),
                "vk mips slab active (VICTORY_VK_MIPS_GPU_DETILE)"
            );
        }
        let res =
            self.lock()
                .insert_and_alloc(backing, base_ptr, base_bda, usable_size, aligned, now);
        match res {
            Ok(block) => {
                self.alloc_hits.fetch_add(1, Ordering::Relaxed);
                Some(block)
            }
            Err(backing) => {
                self.free_slab(backing);
                self.alloc_fallbacks.fetch_add(1, Ordering::Relaxed);
                None
            }
        }
    }

    /// Returns a block to its slab's free list. Never calls Vulkan `vkFreeMemory`
    /// inline so title/dstorage drop paths stay fast (~50 ns).
    pub fn free(&self, block: MipsBlock) {
        let now = Instant::now();
        let ok = self.lock().free(block, now);
        debug_assert!(ok, "mips slab free of unknown block {block:?}");
    }

    /// Frees completely empty slabs above the idle floor back to Vulkan,
    /// rate-limited to [`TRIM_INTERVAL`] and always keeping a warm floor with
    /// a non-zero idle age so active streaming never thrashes host-imported
    /// slabs under `host_pressure()`.
    pub fn trim(&self) {
        let now = Instant::now();
        let pressed = super::staging::host_pressure();
        let (floor, age) = if pressed {
            (PRESSED_SLAB_FLOOR, PRESSED_SLAB_AGE)
        } else {
            (IDLE_SLAB_FLOOR, IDLE_SLAB_AGE)
        };
        let to_free = {
            let mut g = self.lock();
            if g.last_trim
                .is_some_and(|t| now.saturating_duration_since(t) < TRIM_INTERVAL)
            {
                return;
            }
            g.last_trim = Some(now);
            g.take_trimmable(floor, age, now)
        };
        for backing in to_free {
            self.free_slab(backing);
            self.slabs_freed.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Snapshot of current slab usage and lifetime counters.
    pub fn stats(&self) -> MipsSlabStats {
        let g = self.lock();
        MipsSlabStats {
            slabs: g.slabs.len(),
            slab_bytes: g.total_slab_bytes,
            in_use_bytes: g.in_use_bytes,
            max_bytes: g.max_bytes,
            alloc_hits: self.alloc_hits.load(Ordering::Relaxed),
            alloc_fallbacks: self.alloc_fallbacks.load(Ordering::Relaxed),
            slabs_freed: self.slabs_freed.load(Ordering::Relaxed),
            host_cached: self.host_cached.load(Ordering::Relaxed),
        }
    }

    fn make_slab(&self, size: u64) -> Result<(SlabBacking, usize, u64, usize, bool, &'static str)> {
        if let Some(host_mem) = &self.host_mem
            && self.host_import_align > 0
        {
            match self.make_slab_host_import(host_mem, size) {
                Ok(v) => return Ok(v),
                Err(HostImportAttempt::InsideWindow) => {
                    // Non-Windows fallback if OS allocator placed memory inside
                    // the page-table window; try plain vkAllocateMemory + map.
                }
                Err(HostImportAttempt::Error(e)) => return Err(e),
            }
        }
        self.make_slab_mapped(size)
    }

    /// Allocates OS memory explicitly above `POOL_BASE + POOL_SIZE` and imports
    /// it into Vulkan via `VK_EXT_external_memory_host`.
    fn make_slab_host_import(
        &self,
        host_mem: &ash::ext::external_memory_host::Device,
        size: u64,
    ) -> std::result::Result<(SlabBacking, usize, u64, usize, bool, &'static str), HostImportAttempt>
    {
        let min_addr = super::sparse::POOL_BASE + super::sparse::POOL_SIZE;
        let host = crate::platform::host_alloc_above(size as usize, min_addr)
            .map_err(HostImportAttempt::Error)?;
        let raw_ptr = host.ptr as usize;
        let alloc_size = host.len as u64;
        if !outside_page_window(raw_ptr as u64, alloc_size) {
            crate::platform::host_free(host);
            return Err(HostImportAttempt::InsideWindow);
        }
        let align = self.host_import_align;
        if align == 0 || (raw_ptr as u64) % align != 0 || alloc_size % align != 0 {
            crate::platform::host_free(host);
            return Err(HostImportAttempt::Error(Error::Unsupported(
                "mips slab host allocation alignment",
            )));
        }
        let mut hp = vk::MemoryHostPointerPropertiesEXT::default();
        // SAFETY: device, handle type, and pointer are valid for this query;
        // `hp` is a live out-struct and `host` stays alive across the call.
        let r = unsafe {
            (host_mem.fp().get_memory_host_pointer_properties_ext)(
                self.device.handle(),
                vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
                host.ptr as *const c_void,
                &mut hp,
            )
        };
        if r != vk::Result::SUCCESS {
            crate::platform::host_free(host);
            return Err(HostImportAttempt::Error(Error::vk(
                "get_memory_host_pointer_properties_ext (mips_slab)",
                r,
            )));
        }
        let d = &self.device;
        let mut ext_buf = vk::ExternalMemoryBufferCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
        let bci = vk::BufferCreateInfo::default()
            .size(alloc_size)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            )
            .push_next(&mut ext_buf);
        let bci = match &self.share {
            Some(f) => bci
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(f.as_slice()),
            None => bci,
        };
        // SAFETY: valid create info; `ext_buf` outlives the call.
        let buffer = match unsafe { d.create_buffer(&bci, None) } {
            Ok(b) => b,
            Err(r) => {
                crate::platform::host_free(host);
                return Err(HostImportAttempt::Error(Error::vk(
                    "create_buffer (mips_slab host_import)",
                    r,
                )));
            }
        };
        // SAFETY: our buffer.
        let req = unsafe { d.get_buffer_memory_requirements(buffer) };
        if req.size > alloc_size {
            // SAFETY: unused buffer.
            unsafe { d.destroy_buffer(buffer, None) };
            crate::platform::host_free(host);
            return Err(HostImportAttempt::Error(Error::Unsupported(
                "mips slab buffer requirements exceed host allocation",
            )));
        }
        let bits = req.memory_type_bits & hp.memory_type_bits;
        let Some((ty, cached)) = find_mips_memory_type(&self.mem, bits) else {
            // SAFETY: unused buffer.
            unsafe { d.destroy_buffer(buffer, None) };
            crate::platform::host_free(host);
            return Err(HostImportAttempt::Error(Error::Unsupported(
                "host-visible coherent mips slab import memory",
            )));
        };
        let mut import = vk::ImportMemoryHostPointerInfoEXT::default()
            .handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT)
            .host_pointer(host.ptr as *mut c_void);
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let ai = vk::MemoryAllocateInfo::default()
            .allocation_size(alloc_size)
            .memory_type_index(ty)
            .push_next(&mut import)
            .push_next(&mut flags);
        // SAFETY: valid allocate info; `host` stays alive until after
        // `vkFreeMemory` in `free_slab`.
        let memory = match unsafe { d.allocate_memory(&ai, None) } {
            Ok(m) => m,
            Err(r) => {
                // SAFETY: unused buffer.
                unsafe { d.destroy_buffer(buffer, None) };
                crate::platform::host_free(host);
                return Err(HostImportAttempt::Error(Error::vk(
                    "allocate_memory (mips_slab host_import)",
                    r,
                )));
            }
        };
        // SAFETY: fresh buffer and imported memory of matching requirements.
        if let Err(r) = unsafe { d.bind_buffer_memory(buffer, memory, 0) } {
            // SAFETY: unused buffer and memory; destroy before `host_free`.
            unsafe {
                d.destroy_buffer(buffer, None);
                d.free_memory(memory, None);
            }
            crate::platform::host_free(host);
            return Err(HostImportAttempt::Error(Error::vk(
                "bind_buffer_memory (mips_slab host_import)",
                r,
            )));
        }
        // SAFETY: buffer was created with SHADER_DEVICE_ADDRESS and bound.
        let address = unsafe {
            d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
        };
        let aligned_ptr = raw_ptr.next_multiple_of(MIPS_BLOCK_ALIGN);
        let pad = aligned_ptr - raw_ptr;
        let aligned_bda = address.wrapping_add(pad as u64);
        let usable = (size as usize).min(alloc_size as usize).saturating_sub(pad)
            / MIPS_BLOCK_ALIGN
            * MIPS_BLOCK_ALIGN;
        if usable == 0 || aligned_bda == 0 || aligned_bda % 256 != 0 {
            // SAFETY: unused buffer and memory; destroy before `host_free`.
            unsafe {
                d.destroy_buffer(buffer, None);
                d.free_memory(memory, None);
            }
            crate::platform::host_free(host);
            return Err(HostImportAttempt::Error(Error::Other(
                "mips slab host_import alignment/BDA invariant violated".into(),
            )));
        }
        super::hostmem::host_buf(alloc_size, true);
        crate::vram::sys_made(
            &self.mem,
            ty,
            memory,
            alloc_size,
            crate::vram::SysSite::Named("mips_slab"),
        );
        let mapped = host.ptr;
        Ok((
            SlabBacking {
                buf: Buf {
                    buffer,
                    memory,
                    mapped,
                    address,
                    size: alloc_size,
                },
                host: Some(host),
            },
            aligned_ptr,
            aligned_bda,
            usable,
            cached,
            "host_import",
        ))
    }

    /// Fallback when `VK_EXT_external_memory_host` is unavailable: plain
    /// `vkAllocateMemory` + `vkMapMemory` with page-table window check.
    fn make_slab_mapped(
        &self,
        size: u64,
    ) -> Result<(SlabBacking, usize, u64, usize, bool, &'static str)> {
        let d = &self.device;
        let bci = vk::BufferCreateInfo::default().size(size).usage(
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        );
        let bci = match &self.share {
            Some(f) => bci
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(f.as_slice()),
            None => bci,
        };
        // SAFETY: valid create info on the device this pool was made on.
        let buffer = unsafe { d.create_buffer(&bci, None) }
            .map_err(|r| Error::vk("create_buffer (mips_slab)", r))?;
        // SAFETY: our buffer.
        let req = unsafe { d.get_buffer_memory_requirements(buffer) };
        let Some((ty, cached)) = find_mips_memory_type(&self.mem, req.memory_type_bits) else {
            // SAFETY: unused buffer.
            unsafe { d.destroy_buffer(buffer, None) };
            return Err(Error::Unsupported("host-visible coherent mips slab memory"));
        };
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let ai = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(ty)
            .push_next(&mut flags);
        // SAFETY: valid allocate info.
        let memory = match unsafe { d.allocate_memory(&ai, None) } {
            Ok(m) => m,
            Err(r) => {
                // SAFETY: unused buffer.
                unsafe { d.destroy_buffer(buffer, None) };
                return Err(Error::vk("allocate_memory (mips_slab)", r));
            }
        };
        // SAFETY: fresh buffer and memory of matching requirements; host-visible.
        let mapped = unsafe { d.bind_buffer_memory(buffer, memory, 0) }.and_then(|()| unsafe {
            d.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        });
        let mapped = match mapped {
            Ok(p) => p as *mut u8,
            Err(r) => {
                // SAFETY: unused buffer and memory.
                unsafe {
                    d.destroy_buffer(buffer, None);
                    d.free_memory(memory, None);
                }
                return Err(Error::vk("bind or map (mips_slab)", r));
            }
        };
        if !outside_page_window(mapped as u64, size) {
            // SAFETY: unused buffer and memory; mapped inside page window.
            unsafe {
                d.destroy_buffer(buffer, None);
                d.free_memory(memory, None);
            }
            return Err(Error::Other(
                "mips slab mapped inside victory-mem page-table window".into(),
            ));
        }
        // SAFETY: buffer was created with SHADER_DEVICE_ADDRESS and bound.
        let address = unsafe {
            d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
        };
        let raw_ptr = mapped as usize;
        let aligned_ptr = raw_ptr.next_multiple_of(MIPS_BLOCK_ALIGN);
        let pad = aligned_ptr - raw_ptr;
        let aligned_bda = address.wrapping_add(pad as u64);
        let usable = (size as usize).saturating_sub(pad) / MIPS_BLOCK_ALIGN * MIPS_BLOCK_ALIGN;
        if usable == 0 || aligned_bda == 0 || aligned_bda % 256 != 0 {
            // SAFETY: unused buffer and memory.
            unsafe {
                d.destroy_buffer(buffer, None);
                d.free_memory(memory, None);
            }
            return Err(Error::Other(
                "mips slab alignment/BDA invariant violated".into(),
            ));
        }
        super::hostmem::host_buf(size, true);
        crate::vram::sys_made(
            &self.mem,
            ty,
            memory,
            req.size,
            crate::vram::SysSite::Named("mips_slab"),
        );
        Ok((
            SlabBacking {
                buf: Buf {
                    buffer,
                    memory,
                    mapped,
                    address,
                    size,
                },
                host: None,
            },
            aligned_ptr,
            aligned_bda,
            usable,
            cached,
            "vk_map",
        ))
    }

    fn free_slab(&self, backing: SlabBacking) {
        crate::vram::sys_freed(backing.buf.memory);
        super::hostmem::host_buf(backing.buf.size, false);
        // SAFETY: slab has zero live sub-allocations and no GPU work references
        // it. Destroy buffer and free VkDeviceMemory BEFORE releasing any
        // imported OS host allocation.
        unsafe {
            self.device.destroy_buffer(backing.buf.buffer, None);
            self.device.free_memory(backing.buf.memory, None);
        }
        if let Some(host) = backing.host {
            crate::platform::host_free(host);
        }
    }

    /// Destroys all slabs when the device is idle.
    pub fn destroy(self, _dev: &Device) {
        let slabs = {
            let mut core = self.lock();
            std::mem::take(&mut core.slabs)
        };
        for slab in slabs {
            self.free_slab(slab.backing);
        }
    }
}

enum HostImportAttempt {
    InsideWindow,
    Error(Error),
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: usize = 1 << 20;

    #[derive(Debug, PartialEq, Eq)]
    struct FakeSlab(u32);

    fn make_core(slab_size: usize, max_bytes: u64) -> SlabCore<FakeSlab> {
        SlabCore::new(slab_size, max_bytes)
    }

    fn alloc_fake(
        core: &mut SlabCore<FakeSlab>,
        cap: usize,
        now: Instant,
        next_tag: &mut u32,
    ) -> Option<MipsBlock> {
        let aligned = core.align_cap(cap)?;
        if let Some(b) = core.alloc_existing(aligned, now) {
            return Some(b);
        }
        if !core.reserve_new_slab(now) {
            return None;
        }
        let tag = *next_tag;
        *next_tag += 1;
        let base_ptr = 0x40_0000_0000usize + (tag as usize) * core.slab_size;
        let base_bda = 0x8_0000_0000u64 + (tag as u64) * core.slab_size as u64;
        core.insert_and_alloc(
            FakeSlab(tag),
            base_ptr,
            base_bda,
            core.slab_size,
            aligned,
            now,
        )
        .ok()
    }

    #[test]
    fn vk_cpu_mips_slab_alignment_reuse_and_coalescing() {
        let mut core = make_core(16 * MIB, 32 * MIB as u64);
        let now = Instant::now();
        let mut tag = 1;

        // Odd sizes round up to 4 KiB and align both ptr and bda.
        let a = alloc_fake(&mut core, 100, now, &mut tag).unwrap();
        assert_eq!(a.cap, 4096);
        assert_eq!(a.ptr % MIPS_BLOCK_ALIGN, 0);
        assert_eq!(a.bda % MIPS_BLOCK_ALIGN as u64, 0);
        assert_eq!(a.offset, 0);

        let b = alloc_fake(&mut core, 8192, now, &mut tag).unwrap();
        assert_eq!(b.slab_id, a.slab_id);
        assert_eq!(b.offset, 4096);

        let c = alloc_fake(&mut core, 4096, now, &mut tag).unwrap();
        assert_eq!(c.slab_id, a.slab_id);
        assert_eq!(c.offset, 12288);

        // Free middle (b), then left (a) -> right-merge then left-merge, then right (c) -> full coalesce!
        assert!(core.free(b, now));
        assert!(core.free(a, now));
        assert_eq!(core.slabs[0].free.len(), 2); // [0..12288] and [16384..16MiB]
        assert_eq!(
            core.slabs[0].free[0],
            FreeSpan {
                offset: 0,
                len: 12288
            }
        );

        // Allocate 12 KiB -> fits exactly in the coalesced [0..12288] hole!
        let d = alloc_fake(&mut core, 12288, now, &mut tag).unwrap();
        assert_eq!(d.offset, 0);
        assert_eq!(d.cap, 12288);

        // Free both d and c -> whole 16 MiB slab coalesced into one single span.
        assert!(core.free(d, now));
        assert!(core.free(c, now));
        assert_eq!(core.slabs[0].live, 0);
        assert_eq!(core.in_use_bytes, 0);
        assert_eq!(
            core.slabs[0].free,
            vec![FreeSpan {
                offset: 0,
                len: 16 * MIB
            }]
        );

        // A full 16 MiB allocation now succeeds inside the coalesced slab!
        let whole = alloc_fake(&mut core, 16 * MIB, now, &mut tag).unwrap();
        assert_eq!(whole.slab_id, a.slab_id);
        assert_eq!(whole.offset, 0);
        assert_eq!(whole.cap, 16 * MIB);
        assert!(core.free(whole, now));
    }

    #[test]
    fn vk_cpu_mips_slab_cap_and_oversized_fallback() {
        let mut core = make_core(16 * MIB, 32 * MIB as u64);
        let now = Instant::now();
        let mut tag = 1;

        // > 16 MiB always falls back (returns None).
        assert!(alloc_fake(&mut core, 16 * MIB + 4096, now, &mut tag).is_none());
        assert_eq!(core.slabs.len(), 0);

        // Fill 2 slabs (32 MiB cap).
        let s1 = alloc_fake(&mut core, 16 * MIB, now, &mut tag).unwrap();
        let s2 = alloc_fake(&mut core, 16 * MIB, now, &mut tag).unwrap();
        assert_eq!(core.slabs.len(), 2);

        // 3rd slab hits cap -> None.
        assert!(alloc_fake(&mut core, 4096, now, &mut tag).is_none());
        assert_eq!(core.slabs.len(), 2);

        // Free s1 -> space becomes available again without growing slabs.
        assert!(core.free(s1, now));
        let s3 = alloc_fake(&mut core, 8 * MIB, now, &mut tag).unwrap();
        assert_eq!(s3.slab_id, s1.slab_id);
        assert!(core.free(s2, now));
        assert!(core.free(s3, now));
    }

    #[test]
    fn vk_cpu_mips_slab_trim_releases_empty_slabs_above_floor() {
        let mut core = make_core(16 * MIB, 64 * MIB as u64);
        let t0 = Instant::now();
        let mut tag = 1;

        // Allocate 4 slabs.
        let b1 = alloc_fake(&mut core, 12 * MIB, t0, &mut tag).unwrap();
        let b2 = alloc_fake(&mut core, 12 * MIB, t0, &mut tag).unwrap();
        let b3 = alloc_fake(&mut core, 12 * MIB, t0, &mut tag).unwrap();
        let b4 = alloc_fake(&mut core, 12 * MIB, t0, &mut tag).unwrap();
        assert_eq!(core.slabs.len(), 4);

        // Free b1 at t0+1s, b2 at t0+2s, b3 at t0+3s; keep b4 live.
        assert!(core.free(b1, t0 + Duration::from_secs(1)));
        assert!(core.free(b2, t0 + Duration::from_secs(2)));
        assert!(core.free(b3, t0 + Duration::from_secs(3)));

        // Too young (< 10s) -> nothing trimmed under normal floor=2.
        let trimmed = core.take_trimmable(2, Duration::from_secs(10), t0 + Duration::from_secs(5));
        assert!(trimmed.is_empty());
        assert_eq!(core.slabs.len(), 4);

        // At t0+15s, 3 empty slabs are eligible, floor=2 -> oldest 1 (FakeSlab(1)) freed.
        let trimmed = core.take_trimmable(2, Duration::from_secs(10), t0 + Duration::from_secs(15));
        assert_eq!(trimmed, vec![FakeSlab(1)]);
        assert_eq!(core.slabs.len(), 3);

        // Under host pressure (floor=0, min_idle=0): remaining 2 empty slabs freed, live slab kept.
        let trimmed = core.take_trimmable(0, Duration::ZERO, t0 + Duration::from_secs(15));
        assert_eq!(trimmed, vec![FakeSlab(2), FakeSlab(3)]);
        assert_eq!(core.slabs.len(), 1);
        assert_eq!(core.slabs[0].id, b4.slab_id);
        assert!(core.free(b4, t0 + Duration::from_secs(16)));
    }

    #[test]
    fn vk_cpu_mips_slab_prefers_active_slab_over_empty_slab() {
        let mut core = make_core(16 * MIB, 64 * MIB as u64);
        let now = Instant::now();
        let mut tag = 1;

        let a = alloc_fake(&mut core, 10 * MIB, now, &mut tag).unwrap();
        let b = alloc_fake(&mut core, 10 * MIB, now, &mut tag).unwrap();
        assert_ne!(a.slab_id, b.slab_id);
        // Free b so slab 2 is empty while slab 1 still has 6 MiB free.
        assert!(core.free(b, now));

        // Next 4 MiB allocation packs into active slab 1 rather than waking empty slab 2.
        let c = alloc_fake(&mut core, 4 * MIB, now, &mut tag).unwrap();
        assert_eq!(c.slab_id, a.slab_id);
        assert_eq!(core.slabs.iter().filter(|s| s.live == 0).count(), 1);
        assert!(core.free(a, now));
        assert!(core.free(c, now));
    }

    #[test]
    fn vk_cpu_mips_slab_failure_cooldown_and_permanent_circuit_breaker() {
        let mut core = make_core(16 * MIB, 64 * MIB as u64);
        let t0 = Instant::now();
        let mut tag = 1;

        // First slab succeeds with 8 MiB free remaining.
        let existing = alloc_fake(&mut core, 8 * MIB, t0, &mut tag).unwrap();
        assert_eq!(core.slabs.len(), 1);

        // Simulate transient failure when attempting to grow a second slab.
        assert!(core.reserve_new_slab(t0));
        let (log1, b1) = core.record_make_failure(t0, false);
        assert!(log1);
        assert_eq!(b1, Duration::from_secs(5));
        assert_eq!(core.making, 0);

        // During the 5s cooldown, new slab growth is refused immediately...
        assert!(!core.reserve_new_slab(t0 + Duration::from_secs(2)));
        assert!(!core.reserve_new_slab(t0 + Duration::from_secs(4)));
        // ...while existing slabs STILL serve hits!
        let reused = core
            .alloc_existing(4 * MIB, t0 + Duration::from_secs(2))
            .expect("existing slab serves hits during cooldown");
        assert_eq!(reused.slab_id, existing.slab_id);
        assert!(core.free(reused, t0 + Duration::from_secs(2)));

        // After 5s, retry is allowed; second failure backs off 30s.
        let t1 = t0 + Duration::from_secs(5);
        assert!(core.reserve_new_slab(t1));
        let (log2, b2) = core.record_make_failure(t1, false);
        assert!(log2);
        assert_eq!(b2, Duration::from_secs(30));
        assert!(!core.reserve_new_slab(t1 + Duration::from_secs(29)));

        // Third failure backs off 60s.
        let t2 = t1 + Duration::from_secs(30);
        assert!(core.reserve_new_slab(t2));
        let (log3, b3) = core.record_make_failure(t2, false);
        assert!(log3);
        assert_eq!(b3, Duration::from_secs(60));
        assert!(!core.reserve_new_slab(t2 + Duration::from_secs(59)));

        // A subsequent successful slab resets the backoff counter back to 0.
        let t3 = t2 + Duration::from_secs(60);
        let grown = alloc_fake(&mut core, 12 * MIB, t3, &mut tag).unwrap();
        assert_eq!(core.consecutive_failures, 0);
        assert!(core.backoff_until.is_none());
        assert!(core.free(grown, t3));

        // Permanent Unsupported failure disables future slab growth forever,
        // while existing slabs still serve hits.
        assert!(core.reserve_new_slab(t3));
        let (log_perm, _) = core.record_make_failure(t3, true);
        assert!(log_perm);
        assert!(!core.reserve_new_slab(t3 + Duration::from_secs(3600)));
        let still_ok = core
            .alloc_existing(4 * MIB, t3 + Duration::from_secs(10))
            .expect("existing slab still serves hits when growth is permanently disabled");
        assert!(core.free(still_ok, t3 + Duration::from_secs(10)));
        assert!(core.free(existing, t3 + Duration::from_secs(10)));
    }

    #[test]
    fn vk_cpu_mips_slab_max_bytes_scales_with_ram_and_env() {
        // <= 16 GB Windows PC (WDDM host heap ~8 GiB) -> 128 MiB.
        assert_eq!(compute_max_bytes(8u64 << 30, None, None), 128 << 20);
        // 32 GB Windows PC (WDDM host heap ~16 GiB) -> 256 MiB.
        assert_eq!(compute_max_bytes(16u64 << 30, None, None), 256 << 20);
        // Clamped by VICTORY_VK_MIPS_POOL_MB if smaller.
        assert_eq!(compute_max_bytes(16u64 << 30, None, Some("192")), 192 << 20);
        // Explicit VICTORY_VK_MIPS_SLAB_MAX_MB wins (including 0 = disabled).
        assert_eq!(
            compute_max_bytes(8u64 << 30, Some("320"), Some("128")),
            320 << 20
        );
        assert_eq!(compute_max_bytes(16u64 << 30, Some("0"), None), 0);
    }

    #[test]
    fn vk_cpu_mips_slab_page_window_check() {
        let win_start = super::super::sparse::POOL_BASE;
        let win_end = win_start + super::super::sparse::POOL_SIZE;
        assert!(outside_page_window(win_end, 16 << 20));
        assert!(!outside_page_window(win_start, 16 << 20));
        assert!(!outside_page_window(win_end - 4096, 8192));
        if win_start >= (16 << 20) {
            assert!(outside_page_window(win_start - (16 << 20), 16 << 20));
        }
    }
}
