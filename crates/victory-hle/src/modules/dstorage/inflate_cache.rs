//! Bounded in-memory cache of inflated zlib DirectStorage blocks
//! (`VICTORY_DSTORAGE_INFLATE_CACHE`, on unless `0`; `VICTORY_DSTORAGE_INFLATE_CACHE_MB`,
//! default RAM-aware: 192 MiB on <=16 GiB, 768 MiB on 24 GiB, 2048 MiB on 32 GiB,
//! 3072 MiB on 48 GiB, 4096 MiB on 64 GiB+; `VICTORY_DSTORAGE_INFLATE_ADMIT2`,
//! default ON, `=0` off for 2-hit ghost admission filtering).
//!
//! **Why.** `io_batch` opens game archives with `FILE_FLAG_NO_BUFFERING` so
//! overlapped NVMe reads actually queue asynchronously instead of blocking
//! inside the Windows cache manager, which bypasses the OS file cache
//! completely. Meanwhile `dstorage: reuse` logs show 20–66% of streamed bytes
//! are re-read within a short window (up to 32.7% within 4 GiB in `city-dense-drive`)
//! as the camera moves or the title re-requests chunks, and >95% of requests are
//! zlib-only. Caching the inflated output in RAM skips both the unbuffered NVMe
//! read (in `prefetch_want`) and `libdeflate` decompression (in `execute_in`).
//!
//! Under low free physical RAM (<4 GiB), the cache dynamically trims itself down
//! toward 192 MiB to avoid paging/OOM, and scales back up once free RAM recovers
//! above 5 GiB.
//!
//! Inspired by `DKSus17/Suspect`'s `dstorage/inflate_cache.rs` (GPL-3.0-or-later):
//! 16 sharded CLOCK (second-chance) tables keyed by file generation, offset,
//! source size and destination size, purged automatically when a file closes.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

const SHARDS: usize = 16;
const MIB: usize = 1 << 20;
const GIB: u64 = 1 << 30;
const DEFAULT_MB: usize = 192;
const MAX_MB: usize = 8192;
/// Largest single inflated block admitted (keeps one huge blob from wiping a shard).
const MAX_ENTRY_BYTES: usize = 2 << 20;
/// Bounds on per-shard entry cap scaled with shard budget.
const MIN_ENTRIES_PER_SHARD: usize = 4096;
const MAX_ENTRIES_PER_SHARD: usize = 65_536;
/// Dynamic free-RAM guardrails (hysteresis prevents thrashing around the floor).
const LOW_FREE_BYTES: u64 = 4 * GIB;
const RECOVER_FREE_BYTES: u64 = 5 * GIB;
const MIN_TRIM_MB: usize = 192;
const TRIM_STEP_BYTES: usize = 256 * MIB;
const MEM_CHECK_INTERVAL_INSERTS: u64 = 512;
/// 4-way set-associative per-shard ghost fingerprint table (`1024 * 4 = 4096`
/// entries/shard = `65,536` total, ~528 KiB across all 16 shards, zero SipHash).
const GHOST_SETS: usize = 1024;
const GHOST_WAYS: usize = 4;
/// Per-shard recycled `Arc<Vec<u8>>` buffer pool caps (avoids cross-thread
/// `mimalloc` alloc/free churn on CLOCK evictions; drained immediately on trim).
const POOL_MAX_BUFS_PER_SHARD: usize = 16;
const POOL_MAX_BYTES_PER_SHARD: usize = 2 * MIB;

/// Chooses the default cache size (in MiB) from total physical RAM.
/// With Hybrid no-UMA freeing 3-4.4 GiB of working set on 32 GB+ systems,
/// larger caches capture the 30-59% <=4 GiB archive reuse window while
/// `maybe_adjust_for_memory()` trims dynamically if free RAM drops below 4 GiB.
fn default_cache_mb(total_phys_bytes: u64) -> usize {
    if total_phys_bytes >= 60 * GIB {
        4096
    } else if total_phys_bytes >= 44 * GIB {
        3072
    } else if total_phys_bytes >= 30 * GIB {
        2048
    } else if total_phys_bytes >= 22 * GIB {
        768
    } else {
        DEFAULT_MB
    }
}

/// Scales the per-shard entry cap with the shard budget so many small blocks
/// can still fill larger caches without hitting the entry ceiling early.
fn entries_per_shard(budget_per_shard: usize) -> usize {
    (budget_per_shard / 4096).clamp(MIN_ENTRIES_PER_SHARD, MAX_ENTRIES_PER_SHARD)
}

/// `(avail_phys_bytes, total_phys_bytes)` via `GlobalMemoryStatusEx`.
#[cfg(windows)]
fn phys_memory() -> Option<(u64, u64)> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: `m` is properly sized and writable.
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
    ok.then_some((m.ullAvailPhys, m.ullTotalPhys))
}

#[cfg(not(windows))]
fn phys_memory() -> Option<(u64, u64)> {
    None
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Key {
    pub(super) generation: u64,
    pub(super) offset: u64,
    pub(super) source_size: u32,
    pub(super) dest_size: u32,
    /// Domain tag: `0` for zlib-only requests; `(bc << 1) | u8::from(zlib)` for
    /// decoded BCPack requests (keeps `generation` intact for file-close purge
    /// while preventing any collision between zlib and BCPack entries).
    pub(super) tag: u8,
}

impl Key {
    #[inline]
    fn fingerprint(&self) -> u64 {
        // Fast non-cryptographic mixer (avoids SipHash overhead on every lookup).
        let mut h = self.generation.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h ^= self.offset.rotate_left(17);
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= u64::from(self.source_size) | (u64::from(self.dest_size) << 32);
        h ^= u64::from(self.tag).wrapping_mul(0x517c_c1b7_2722_0a95);
        h ^= h >> 30;
        h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^= h >> 31;
        h
    }

    #[inline]
    fn shard(&self) -> usize {
        (self.fingerprint() as usize) & (SHARDS - 1)
    }
}

/// Fixed-size 4-way set-associative FIFO ghost set per shard (`4096` fingerprints).
/// Each lookup touches a single 32-byte half-cacheline with zero heap churn.
struct GhostSet {
    slots: Box<[[u64; GHOST_WAYS]]>,
    cursor: Box<[u8]>,
}

impl Default for GhostSet {
    fn default() -> Self {
        Self {
            slots: vec![[0u64; GHOST_WAYS]; GHOST_SETS].into_boxed_slice(),
            cursor: vec![0u8; GHOST_SETS].into_boxed_slice(),
        }
    }
}

impl GhostSet {
    #[inline]
    fn index_and_tag(fp: u64) -> (usize, u64) {
        // Bits 0..4 select the shard, so index the ghost set from bits 4..14.
        let set = ((fp >> 4) as usize) & (GHOST_SETS - 1);
        let tag = if fp == 0 { 1 } else { fp };
        (set, tag)
    }

    /// Returns `true` if `fp` was already present in the ghost set; otherwise
    /// inserts it (evicting the oldest way in its set) and returns `false`.
    #[inline]
    fn see_and_record(&mut self, fp: u64) -> bool {
        let (set, tag) = Self::index_and_tag(fp);
        let ways = &mut self.slots[set];
        if ways.contains(&tag) {
            return true;
        }
        let c = (self.cursor[set] as usize) & (GHOST_WAYS - 1);
        ways[c] = tag;
        self.cursor[set] = ((c + 1) & (GHOST_WAYS - 1)) as u8;
        false
    }

    /// Records `fp` in the ghost set without caring whether it was already seen.
    #[inline]
    fn record(&mut self, fp: u64) {
        let _ = self.see_and_record(fp);
    }
}

enum AdmitDecision {
    AlreadyCached,
    SkipOneShot,
    Admit(Option<Arc<Vec<u8>>>),
}

struct Entry {
    data: Arc<Vec<u8>>,
    referenced: bool,
}

#[derive(Default)]
struct Shard {
    used: usize,
    order: VecDeque<Key>,
    entries: HashMap<Key, Entry>,
    by_gen: HashMap<u64, usize>,
    ghost: GhostSet,
    pool: Vec<Arc<Vec<u8>>>,
    pool_bytes: usize,
}

impl Shard {
    fn contains(&self, key: &Key) -> bool {
        self.entries.contains_key(key)
    }

    fn get(&mut self, key: &Key) -> Option<Arc<Vec<u8>>> {
        let entry = self.entries.get_mut(key)?;
        entry.referenced = true;
        Some(Arc::clone(&entry.data))
    }

    /// Recycles an exclusively-owned evicted `Arc<Vec<u8>>` into the shard pool
    /// (avoiding cross-thread `mimalloc` frees) when within pool bounds, or
    /// pushes it onto `retired` to drop outside the shard lock.
    fn recycle_or_retire(&mut self, mut buf: Arc<Vec<u8>>, retired: &mut Vec<Arc<Vec<u8>>>) {
        let cap = buf.capacity();
        if cap > 0
            && self.pool.len() < POOL_MAX_BUFS_PER_SHARD
            && self.pool_bytes.saturating_add(cap) <= POOL_MAX_BYTES_PER_SHARD
            && Arc::get_mut(&mut buf).is_some()
        {
            self.pool_bytes += cap;
            self.pool.push(buf);
        } else {
            retired.push(buf);
        }
    }

    /// Pops the tightest-fitting recycled buffer with `len <= cap <= max_cap`
    /// so reused buffers never inflate cache memory footprint.
    fn take_pooled_buf(&mut self, len: usize, budget: usize) -> Option<Arc<Vec<u8>>> {
        let max_cap = len.saturating_add((len / 4).max(4096)).min(budget);
        let mut best_idx: Option<usize> = None;
        let mut best_cap = usize::MAX;
        for (idx, buf) in self.pool.iter().enumerate() {
            let cap = buf.capacity();
            if cap >= len && cap <= max_cap && cap < best_cap {
                best_idx = Some(idx);
                best_cap = cap;
            }
        }
        let idx = best_idx?;
        let buf = self.pool.swap_remove(idx);
        self.pool_bytes = self.pool_bytes.saturating_sub(buf.capacity());
        Some(buf)
    }

    fn drain_pool(&mut self, retired: &mut Vec<Arc<Vec<u8>>>) {
        retired.append(&mut self.pool);
        self.pool_bytes = 0;
    }

    /// Fast admission pre-check run BEFORE allocating or copying `bytes`.
    /// - Warm-up (`used < 75%` of budget and `order.len() < 75%` of entry cap):
    ///   admits immediately while recording fingerprints into the ghost table so
    ///   the transition to 2-hit filtering at 75% full is seamless.
    /// - Steady state (`>= 75%` full, when `admit2` is enabled): rejects 1-hit
    ///   one-shot streaming blocks with 0 allocations and 0 `memcpy`s, admitting
    ///   them on their 2nd occurrence.
    fn check_admit(
        &mut self,
        key: &Key,
        cost: usize,
        budget: usize,
        max_entries: usize,
        admit2: bool,
    ) -> AdmitDecision {
        if cost == 0 || cost > budget || self.entries.contains_key(key) {
            return AdmitDecision::AlreadyCached;
        }
        let fp = key.fingerprint();
        if admit2 {
            let warmup_bytes = (budget / 4) * 3;
            let warmup_entries = (max_entries / 4) * 3;
            if self.used < warmup_bytes && self.order.len() < warmup_entries {
                self.ghost.record(fp);
            } else if !self.ghost.see_and_record(fp) {
                return AdmitDecision::SkipOneShot;
            }
        }
        AdmitDecision::Admit(self.take_pooled_buf(cost, budget))
    }

    fn evict_one(&mut self, recycle: bool, retired: &mut Vec<Arc<Vec<u8>>>) -> bool {
        while let Some(old) = self.order.pop_front() {
            if let Some(entry) = self.entries.get_mut(&old)
                && std::mem::take(&mut entry.referenced)
            {
                self.order.push_back(old);
                continue;
            }
            if let Some(entry) = self.entries.remove(&old) {
                self.used = self.used.saturating_sub(entry.data.capacity());
                if let Some(cnt) = self.by_gen.get_mut(&old.generation) {
                    *cnt = cnt.saturating_sub(1);
                    if *cnt == 0 {
                        self.by_gen.remove(&old.generation);
                    }
                }
                // Remember recently-evicted keys in the ghost table so a hot key
                // re-requested soon after eviction is re-admitted on its next miss.
                self.ghost.record(old.fingerprint());
                if recycle {
                    self.recycle_or_retire(entry.data, retired);
                } else {
                    retired.push(entry.data);
                }
                return true;
            }
        }
        false
    }

    fn trim_to(&mut self, budget: usize, retired: &mut Vec<Arc<Vec<u8>>>) -> usize {
        self.drain_pool(retired);
        let before = self.used;
        while self.used > budget {
            if !self.evict_one(false, retired) {
                break;
            }
        }
        before.saturating_sub(self.used)
    }

    fn insert(
        &mut self,
        key: Key,
        data: Arc<Vec<u8>>,
        budget: usize,
        max_entries: usize,
        retired: &mut Vec<Arc<Vec<u8>>>,
    ) -> isize {
        let cost = data.capacity();
        if data.is_empty() || cost == 0 || cost > budget || self.entries.contains_key(&key) {
            self.recycle_or_retire(data, retired);
            return 0;
        }
        let before = self.used;
        while self.used + cost > budget || self.order.len() >= max_entries {
            if !self.evict_one(true, retired) {
                break;
            }
        }
        if self.used + cost > budget {
            self.recycle_or_retire(data, retired);
            return self.used as isize - before as isize;
        }
        self.used += cost;
        self.order.push_back(key);
        self.entries.insert(
            key,
            Entry {
                data,
                referenced: false,
            },
        );
        *self.by_gen.entry(key.generation).or_insert(0) += 1;
        self.used as isize - before as isize
    }

    fn purge_generation(&mut self, generation: u64, retired: &mut Vec<Arc<Vec<u8>>>) -> usize {
        if !self.by_gen.contains_key(&generation) {
            return 0;
        }
        self.by_gen.remove(&generation);
        let before = self.used;
        self.order.retain(|k| k.generation != generation);
        self.entries.retain(|k, v| {
            if k.generation == generation {
                self.used = self.used.saturating_sub(v.data.capacity());
                retired.push(Arc::clone(&v.data));
                false
            } else {
                true
            }
        });
        before.saturating_sub(self.used)
    }
}

struct Cache {
    max_budget_per_shard: usize,
    min_budget_per_shard: usize,
    effective_budget_per_shard: AtomicUsize,
    max_entries_per_shard: usize,
    admit2: bool,
    shards: [Mutex<Shard>; SHARDS],
    used_bytes: AtomicUsize,
    inserts_since_check: AtomicU64,
    trims: AtomicU64,
    hits: AtomicU64,
    misses: AtomicU64,
    hit_bytes: AtomicU64,
    prefetch_skipped: AtomicU64,
    admit_skipped: AtomicU64,
    pool_reused: AtomicU64,
}

impl Cache {
    fn new(total_bytes: usize, admit2: bool) -> Self {
        let max_budget_per_shard = (total_bytes / SHARDS).max(MAX_ENTRY_BYTES);
        let min_budget_per_shard =
            ((MIN_TRIM_MB * MIB) / SHARDS).clamp(MAX_ENTRY_BYTES, max_budget_per_shard);
        Self {
            max_budget_per_shard,
            min_budget_per_shard,
            effective_budget_per_shard: AtomicUsize::new(max_budget_per_shard),
            max_entries_per_shard: entries_per_shard(max_budget_per_shard),
            admit2,
            shards: std::array::from_fn(|_| Mutex::new(Shard::default())),
            used_bytes: AtomicUsize::new(0),
            inserts_since_check: AtomicU64::new(0),
            trims: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            hit_bytes: AtomicU64::new(0),
            prefetch_skipped: AtomicU64::new(0),
            admit_skipped: AtomicU64::new(0),
            pool_reused: AtomicU64::new(0),
        }
    }

    #[cfg(test)]
    fn new_for_test(budget_per_shard: usize, max_entries_per_shard: usize, admit2: bool) -> Self {
        Self {
            max_budget_per_shard: budget_per_shard,
            min_budget_per_shard: budget_per_shard,
            effective_budget_per_shard: AtomicUsize::new(budget_per_shard),
            max_entries_per_shard,
            admit2,
            shards: std::array::from_fn(|_| Mutex::new(Shard::default())),
            used_bytes: AtomicUsize::new(0),
            inserts_since_check: AtomicU64::new(0),
            trims: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            hit_bytes: AtomicU64::new(0),
            prefetch_skipped: AtomicU64::new(0),
            admit_skipped: AtomicU64::new(0),
            pool_reused: AtomicU64::new(0),
        }
    }

    fn contains(&self, key: &Key) -> bool {
        let hit = self.shards[key.shard()]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(key);
        if hit {
            self.prefetch_skipped.fetch_add(1, Relaxed);
        }
        hit
    }

    fn get(&self, key: &Key) -> Option<Arc<Vec<u8>>> {
        let hit = self.shards[key.shard()]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(key);
        match &hit {
            Some(data) => {
                self.hits.fetch_add(1, Relaxed);
                self.hit_bytes.fetch_add(data.len() as u64, Relaxed);
            }
            None => {
                self.misses.fetch_add(1, Relaxed);
            }
        }
        hit
    }

    fn maybe_adjust_for_memory(&self) {
        if self.max_budget_per_shard <= self.min_budget_per_shard {
            return;
        }
        let n = self.inserts_since_check.fetch_add(1, Relaxed);
        if !n.is_multiple_of(MEM_CHECK_INTERVAL_INSERTS) {
            return;
        }
        let Some((avail, _total)) = phys_memory() else {
            return;
        };
        let cur_shard = self.effective_budget_per_shard.load(Relaxed);
        if avail < LOW_FREE_BYTES && cur_shard > self.min_budget_per_shard {
            let deficit = (LOW_FREE_BYTES - avail) as usize;
            let drop_total = deficit.max(TRIM_STEP_BYTES);
            let drop_shard = drop_total.div_ceil(SHARDS);
            let next_shard = cur_shard
                .saturating_sub(drop_shard)
                .max(self.min_budget_per_shard);
            if self
                .effective_budget_per_shard
                .compare_exchange(cur_shard, next_shard, Relaxed, Relaxed)
                .is_ok()
            {
                let mut retired = Vec::new();
                let mut freed = 0usize;
                for shard in &self.shards {
                    let mut s = shard.lock().unwrap_or_else(|e| e.into_inner());
                    freed += s.trim_to(next_shard, &mut retired);
                }
                if freed > 0 {
                    self.used_bytes.fetch_sub(freed, Relaxed);
                }
                self.trims.fetch_add(1, Relaxed);
                tracing::info!(
                    avail_mb = avail / (MIB as u64),
                    new_cap_mb = (next_shard * SHARDS) / MIB,
                    freed_mb = freed / MIB,
                    "dstorage: inflate_cache trimmed for low free physical RAM"
                );
                drop(retired);
            }
        } else if avail >= RECOVER_FREE_BYTES && cur_shard < self.max_budget_per_shard {
            let grow_shard = TRIM_STEP_BYTES / SHARDS;
            let next_shard = cur_shard
                .saturating_add(grow_shard)
                .min(self.max_budget_per_shard);
            let _ = self
                .effective_budget_per_shard
                .compare_exchange(cur_shard, next_shard, Relaxed, Relaxed);
        }
    }

    fn insert(&self, key: Key, bytes: &[u8]) {
        if bytes.is_empty() || bytes.len() > MAX_ENTRY_BYTES {
            return;
        }
        self.maybe_adjust_for_memory();
        let budget = self.effective_budget_per_shard.load(Relaxed);
        let shard_idx = key.shard();
        let pooled = {
            let mut shard = self.shards[shard_idx]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            match shard.check_admit(
                &key,
                bytes.len(),
                budget,
                self.max_entries_per_shard,
                self.admit2,
            ) {
                AdmitDecision::AlreadyCached => return,
                AdmitDecision::SkipOneShot => {
                    self.admit_skipped.fetch_add(1, Relaxed);
                    return;
                }
                AdmitDecision::Admit(buf) => buf,
            }
        };
        // Copy outside the shard lock so concurrent lookups never stall on memcpy.
        let data = match pooled {
            Some(mut buf) => {
                if let Some(v) = Arc::get_mut(&mut buf) {
                    v.clear();
                    v.extend_from_slice(bytes);
                    self.pool_reused.fetch_add(1, Relaxed);
                    buf
                } else {
                    let mut v = Vec::with_capacity(bytes.len());
                    v.extend_from_slice(bytes);
                    Arc::new(v)
                }
            }
            None => {
                let mut v = Vec::with_capacity(bytes.len());
                v.extend_from_slice(bytes);
                Arc::new(v)
            }
        };
        let mut retired = Vec::new();
        let delta = {
            let mut shard = self.shards[shard_idx]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            shard.insert(key, data, budget, self.max_entries_per_shard, &mut retired)
        };
        if delta > 0 {
            self.used_bytes.fetch_add(delta as usize, Relaxed);
        } else if delta < 0 {
            self.used_bytes.fetch_sub((-delta) as usize, Relaxed);
        }
        drop(retired);
    }

    fn purge_generation(&self, generation: u64) {
        let mut retired = Vec::new();
        let mut freed = 0usize;
        for shard in &self.shards {
            let mut s = shard.lock().unwrap_or_else(|e| e.into_inner());
            freed += s.purge_generation(generation, &mut retired);
        }
        if freed > 0 {
            self.used_bytes.fetch_sub(freed, Relaxed);
        }
        drop(retired);
    }

    fn line(&self) -> String {
        let hits = self.hits.swap(0, Relaxed);
        let misses = self.misses.swap(0, Relaxed);
        let hit_mb = self.hit_bytes.swap(0, Relaxed) as f64 / 1e6;
        let skip = self.prefetch_skipped.swap(0, Relaxed);
        let admit_skip = self.admit_skipped.swap(0, Relaxed);
        let pool_reuse = self.pool_reused.swap(0, Relaxed);
        let used_mb = self.used_bytes.load(Relaxed) as f64 / (MIB as f64);
        let cap_mb = (self.effective_budget_per_shard.load(Relaxed) * SHARDS) / MIB;
        let trims = self.trims.swap(0, Relaxed);
        let total = hits + misses;
        let pct = if total > 0 {
            100.0 * hits as f64 / total as f64
        } else {
            0.0
        };
        if trims > 0 {
            format!(
                " inflate_cache=[hits={hits} ({pct:.1}%) misses={misses} hit_mb={hit_mb:.1} skip_io={skip} admit_skip={admit_skip} pool_reuse={pool_reuse} used_mb={used_mb:.1} cap_mb={cap_mb} trims={trims}]"
            )
        } else {
            format!(
                " inflate_cache=[hits={hits} ({pct:.1}%) misses={misses} hit_mb={hit_mb:.1} skip_io={skip} admit_skip={admit_skip} pool_reuse={pool_reuse} used_mb={used_mb:.1} cap_mb={cap_mb}]"
            )
        }
    }
}

fn cache() -> Option<&'static Cache> {
    static CACHE: OnceLock<Option<Cache>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            let on =
                std::env::var("VICTORY_DSTORAGE_INFLATE_CACHE").map_or(true, |v| v.trim() != "0");
            if !on {
                return None;
            }
            let total_phys = phys_memory().map_or(0, |(_, total)| total);
            let default_mb = default_cache_mb(total_phys);
            let mb = std::env::var("VICTORY_DSTORAGE_INFLATE_CACHE_MB")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .map_or(default_mb, |n| n.min(MAX_MB));
            if mb == 0 {
                return None;
            }
            let admit2 = std::env::var("VICTORY_DSTORAGE_INFLATE_ADMIT2").map_or(true, |v| {
                let t = v.trim();
                !["0", "off", "false", "no"]
                    .iter()
                    .any(|o| t.eq_ignore_ascii_case(o))
            });
            tracing::info!(
                mb,
                admit2,
                total_phys_gb = total_phys / GIB,
                max_entries_per_shard = entries_per_shard((mb * MIB / SHARDS).max(MAX_ENTRY_BYTES)),
                "dstorage: inflated zlib RAM cache active (VICTORY_DSTORAGE_INFLATE_CACHE=0: off, VICTORY_DSTORAGE_INFLATE_ADMIT2=0: 2-hit off)"
            );
            Some(Cache::new(mb * MIB, admit2))
        })
        .as_ref()
}

pub(super) fn qualifies(source_size: u32, dest_size: u32) -> bool {
    source_size > 0 && dest_size > 0 && (dest_size as usize) <= MAX_ENTRY_BYTES
}

pub(super) fn contains(key: &Key) -> bool {
    cache().is_some_and(|c| c.contains(key))
}

pub(super) fn get(key: &Key) -> Option<Arc<Vec<u8>>> {
    cache()?.get(key)
}

pub(super) fn insert(key: Key, bytes: &[u8]) {
    if let Some(c) = cache() {
        c.insert(key, bytes);
    }
}

pub(super) fn purge_generation(generation: u64) {
    if let Some(c) = cache() {
        c.purge_generation(generation);
    }
}

pub(super) fn line() -> String {
    cache().map_or_else(String::new, Cache::line)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(generation: u64, offset: u64, dest_size: u32) -> Key {
        Key {
            generation,
            offset,
            source_size: 16,
            dest_size,
            tag: 0,
        }
    }

    #[test]
    fn default_cache_mb_scales_with_physical_ram() {
        assert_eq!(default_cache_mb(0), 192);
        assert_eq!(default_cache_mb(8 * GIB), 192);
        assert_eq!(default_cache_mb(16 * GIB), 192);
        assert_eq!(default_cache_mb(24 * GIB), 768);
        assert_eq!(default_cache_mb(31 * GIB), 2048);
        assert_eq!(default_cache_mb(32 * GIB), 2048);
        assert_eq!(default_cache_mb(48 * GIB), 3072);
        assert_eq!(default_cache_mb(64 * GIB), 4096);
        assert_eq!(entries_per_shard(12 * MIB), MIN_ENTRIES_PER_SHARD);
        assert_eq!(entries_per_shard(96 * MIB), 24_576);
        assert_eq!(entries_per_shard(128 * MIB), 32_768);
        assert_eq!(entries_per_shard(256 * MIB), MAX_ENTRIES_PER_SHARD);
    }

    #[test]
    fn clock_evicts_cold_before_hot_and_purges_generation() {
        let mut shard = Shard::default();
        let mut retired = Vec::new();
        let budget = 256;
        let k1 = key(1, 0, 100);
        let k2 = key(1, 100, 100);
        let k3 = key(2, 200, 100);

        shard.insert(
            k1,
            Arc::new(vec![1u8; 100]),
            budget,
            MIN_ENTRIES_PER_SHARD,
            &mut retired,
        );
        shard.insert(
            k2,
            Arc::new(vec![2u8; 100]),
            budget,
            MIN_ENTRIES_PER_SHARD,
            &mut retired,
        );
        // Touch k1 so it gets a second chance; k2 stays cold.
        assert_eq!(shard.get(&k1).unwrap()[0], 1);

        // Inserting k3 needs room: k1 gets second chance, k2 is evicted.
        shard.insert(
            k3,
            Arc::new(vec![3u8; 100]),
            budget,
            MIN_ENTRIES_PER_SHARD,
            &mut retired,
        );
        assert!(shard.contains(&k1));
        assert!(!shard.contains(&k2));
        assert!(shard.contains(&k3));
        assert_eq!(shard.used, 200);

        // Trimming down to 100 evicts the cold entry (k1 or k3) accurately.
        let trimmed = shard.trim_to(100, &mut retired);
        assert_eq!(trimmed, 100);
        assert_eq!(shard.used, 100);

        // Closing generation 2 removes k3 if still present.
        let freed = shard.purge_generation(2, &mut retired);
        assert_eq!(shard.used + freed, 100);
    }

    #[test]
    fn cache_round_trip_and_stats() {
        let c = Cache::new(SHARDS * MAX_ENTRY_BYTES, true);
        let k = key(7, 4096, 64);
        assert!(!c.contains(&k));
        assert!(c.get(&k).is_none());
        c.insert(k, &[0x5a; 64]);
        assert!(c.contains(&k));
        let got = c.get(&k).unwrap();
        assert_eq!(got.as_slice(), &[0x5a; 64]);
        // Repeated insert of an already-cached key is a no-op.
        let used_before = c.used_bytes.load(Relaxed);
        c.insert(k, &[0x99; 64]);
        assert_eq!(c.used_bytes.load(Relaxed), used_before);
        assert_eq!(c.get(&k).unwrap().as_slice(), &[0x5a; 64]);
        c.purge_generation(7);
        assert!(!c.contains(&k));
        assert_eq!(c.used_bytes.load(Relaxed), 0);
    }

    /// Generates `n` distinct keys that all hash into `target_shard`.
    fn keys_in_shard(generation: u64, target_shard: usize, dest_size: u32, n: usize) -> Vec<Key> {
        let mut out = Vec::with_capacity(n);
        let mut off = 0u64;
        while out.len() < n {
            let k = key(generation, off, dest_size);
            if k.shard() == target_shard {
                out.push(k);
            }
            off += 4096;
        }
        out
    }

    #[test]
    fn admit2_warms_freely_then_filters_one_shots_and_admits_second_hit() {
        // 400-byte shard budget -> warmup threshold is 300 bytes (75%).
        let c = Cache::new_for_test(400, 64, true);
        let ks = keys_in_shard(1, 0, 100, 6);

        // Warm-up phase (used = 0, 100, 200 < 300): first 3 keys admit freely.
        for (i, &k) in ks[..3].iter().enumerate() {
            c.insert(k, &[i as u8 + 1; 100]);
            assert!(c.contains(&k), "warmup key {i} should admit immediately");
        }
        assert_eq!(c.used_bytes.load(Relaxed), 300);
        assert_eq!(c.admit_skipped.load(Relaxed), 0);

        // Past 75% threshold (used == 300 >= 300): 1-hit key ks[3] is rejected
        // (recorded in ghost set, 0 cache entry, no eviction).
        c.insert(ks[3], &[0x33; 100]);
        assert!(!c.contains(&ks[3]), "1-hit key must be filtered by admit2");
        assert_eq!(c.admit_skipped.load(Relaxed), 1);
        assert_eq!(c.used_bytes.load(Relaxed), 300);

        // Second occurrence of ks[3] hits ghost set -> admitted!
        c.insert(ks[3], &[0x33; 100]);
        assert!(c.contains(&ks[3]), "2nd occurrence must be admitted");
        assert_eq!(c.admit_skipped.load(Relaxed), 1);
        assert_eq!(c.used_bytes.load(Relaxed), 400);

        // Third access hits the cache cleanly.
        assert_eq!(c.get(&ks[3]).unwrap().as_slice(), &[0x33; 100]);

        // Another 1-hit key ks[4] is skipped, then admitted on 2nd occurrence,
        // triggering CLOCK eviction + recycled buffer pool reuse on the next promotion.
        c.insert(ks[4], &[0x44; 100]);
        assert!(!c.contains(&ks[4]));
        assert_eq!(c.admit_skipped.load(Relaxed), 2);
        c.insert(ks[4], &[0x44; 100]);
        assert!(c.contains(&ks[4]));
        assert_eq!(c.used_bytes.load(Relaxed), 400);

        // Promote ks[5] (after 1st skip) -> reuses recycled buffer from ks[4]'s eviction!
        c.insert(ks[5], &[0x55; 100]);
        assert!(!c.contains(&ks[5]));
        c.insert(ks[5], &[0x55; 100]);
        assert!(c.contains(&ks[5]));
        assert_eq!(c.get(&ks[5]).unwrap().as_slice(), &[0x55; 100]);
        assert!(
            c.pool_reused.load(Relaxed) >= 1,
            "expected recycled pooled buffer reuse after eviction"
        );

        // Repeated insert of already-cached ks[5] is a no-op (does not bump admit_skipped).
        let skips_before = c.admit_skipped.load(Relaxed);
        c.insert(ks[5], &[0xEE; 100]);
        assert_eq!(c.admit_skipped.load(Relaxed), skips_before);
        assert_eq!(c.get(&ks[5]).unwrap().as_slice(), &[0x55; 100]);

        // `purge_generation` clears all entries and resets used_bytes cleanly.
        c.purge_generation(1);
        assert_eq!(c.used_bytes.load(Relaxed), 0);
        for &k in &ks {
            assert!(!c.contains(&k));
        }
    }

    #[test]
    fn admit2_disabled_admits_one_shots_immediately() {
        let c = Cache::new_for_test(400, 64, false);
        let ks = keys_in_shard(2, 0, 100, 5);
        for (i, &k) in ks.iter().enumerate() {
            c.insert(k, &[i as u8; 100]);
            assert!(c.contains(&k));
        }
        assert_eq!(c.admit_skipped.load(Relaxed), 0);
        assert_eq!(c.used_bytes.load(Relaxed), 400);
    }

    #[test]
    fn domain_tag_separates_zlib_and_bcpack_and_purges_together() {
        let c = Cache::new(SHARDS * MAX_ENTRY_BYTES, false);
        let k_zlib = Key {
            generation: 9,
            offset: 8192,
            source_size: 1024,
            dest_size: 64,
            tag: 0,
        };
        let k_bc7 = Key {
            generation: 9,
            offset: 8192,
            source_size: 1024,
            dest_size: 64,
            tag: (7 << 1) | 1,
        };
        c.insert(k_zlib, &[0x11; 64]);
        c.insert(k_bc7, &[0x77; 64]);
        assert_eq!(c.get(&k_zlib).unwrap().as_slice(), &[0x11; 64]);
        assert_eq!(c.get(&k_bc7).unwrap().as_slice(), &[0x77; 64]);
        c.purge_generation(9);
        assert!(!c.contains(&k_zlib));
        assert!(!c.contains(&k_bc7));
        assert_eq!(c.used_bytes.load(Relaxed), 0);
    }
}
