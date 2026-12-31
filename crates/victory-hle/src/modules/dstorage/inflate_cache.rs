//! Bounded in-memory cache of inflated zlib DirectStorage blocks
//! (`VICTORY_DSTORAGE_INFLATE_CACHE`, on unless `0`; `VICTORY_DSTORAGE_INFLATE_CACHE_MB`,
//! default RAM-aware: 192 MiB on <=16 GiB, 768 MiB on 24 GiB, 2048 MiB on 32 GiB,
//! 3072 MiB on 48 GiB, 4096 MiB on 64 GiB+).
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
}

impl Key {
    #[inline]
    fn shard(&self) -> usize {
        // Fast non-cryptographic mixer (avoids SipHash overhead on every lookup).
        let mut h = self.generation.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h ^= self.offset.rotate_left(17);
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= u64::from(self.source_size) | (u64::from(self.dest_size) << 32);
        h ^= h >> 30;
        h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^= h >> 31;
        (h as usize) & (SHARDS - 1)
    }
}

struct Entry {
    data: Arc<[u8]>,
    referenced: bool,
}

#[derive(Default)]
struct Shard {
    used: usize,
    order: VecDeque<Key>,
    entries: HashMap<Key, Entry>,
    by_gen: HashMap<u64, usize>,
}

impl Shard {
    fn contains(&self, key: &Key) -> bool {
        self.entries.contains_key(key)
    }

    fn get(&mut self, key: &Key) -> Option<Arc<[u8]>> {
        let entry = self.entries.get_mut(key)?;
        entry.referenced = true;
        Some(Arc::clone(&entry.data))
    }

    fn evict_one(&mut self, retired: &mut Vec<Arc<[u8]>>) -> bool {
        while let Some(old) = self.order.pop_front() {
            if let Some(entry) = self.entries.get_mut(&old)
                && std::mem::take(&mut entry.referenced)
            {
                self.order.push_back(old);
                continue;
            }
            if let Some(entry) = self.entries.remove(&old) {
                self.used = self.used.saturating_sub(entry.data.len());
                if let Some(cnt) = self.by_gen.get_mut(&old.generation) {
                    *cnt = cnt.saturating_sub(1);
                    if *cnt == 0 {
                        self.by_gen.remove(&old.generation);
                    }
                }
                retired.push(entry.data);
                return true;
            }
        }
        false
    }

    fn trim_to(&mut self, budget: usize, retired: &mut Vec<Arc<[u8]>>) -> usize {
        let before = self.used;
        while self.used > budget {
            if !self.evict_one(retired) {
                break;
            }
        }
        before.saturating_sub(self.used)
    }

    fn insert(
        &mut self,
        key: Key,
        data: Arc<[u8]>,
        budget: usize,
        max_entries: usize,
        retired: &mut Vec<Arc<[u8]>>,
    ) -> isize {
        let cost = data.len();
        if cost == 0 || cost > budget || self.entries.contains_key(&key) {
            return 0;
        }
        let before = self.used;
        while self.used + cost > budget || self.order.len() >= max_entries {
            if !self.evict_one(retired) {
                break;
            }
        }
        if self.used + cost > budget {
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

    fn purge_generation(&mut self, generation: u64, retired: &mut Vec<Arc<[u8]>>) -> usize {
        if !self.by_gen.contains_key(&generation) {
            return 0;
        }
        self.by_gen.remove(&generation);
        let before = self.used;
        self.order.retain(|k| k.generation != generation);
        self.entries.retain(|k, v| {
            if k.generation == generation {
                self.used = self.used.saturating_sub(v.data.len());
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
    shards: [Mutex<Shard>; SHARDS],
    used_bytes: AtomicUsize,
    inserts_since_check: AtomicU64,
    trims: AtomicU64,
    hits: AtomicU64,
    misses: AtomicU64,
    hit_bytes: AtomicU64,
    prefetch_skipped: AtomicU64,
}

impl Cache {
    fn new(total_bytes: usize) -> Self {
        let max_budget_per_shard = (total_bytes / SHARDS).max(MAX_ENTRY_BYTES);
        let min_budget_per_shard =
            ((MIN_TRIM_MB * MIB) / SHARDS).clamp(MAX_ENTRY_BYTES, max_budget_per_shard);
        Self {
            max_budget_per_shard,
            min_budget_per_shard,
            effective_budget_per_shard: AtomicUsize::new(max_budget_per_shard),
            max_entries_per_shard: entries_per_shard(max_budget_per_shard),
            shards: std::array::from_fn(|_| Mutex::new(Shard::default())),
            used_bytes: AtomicUsize::new(0),
            inserts_since_check: AtomicU64::new(0),
            trims: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            hit_bytes: AtomicU64::new(0),
            prefetch_skipped: AtomicU64::new(0),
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

    fn get(&self, key: &Key) -> Option<Arc<[u8]>> {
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
        let data: Arc<[u8]> = Arc::from(bytes);
        let mut retired = Vec::new();
        let delta = {
            let mut shard = self.shards[key.shard()]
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
                " inflate_cache=[hits={hits} ({pct:.1}%) misses={misses} hit_mb={hit_mb:.1} skip_io={skip} used_mb={used_mb:.1} cap_mb={cap_mb} trims={trims}]"
            )
        } else {
            format!(
                " inflate_cache=[hits={hits} ({pct:.1}%) misses={misses} hit_mb={hit_mb:.1} skip_io={skip} used_mb={used_mb:.1} cap_mb={cap_mb}]"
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
            tracing::info!(
                mb,
                total_phys_gb = total_phys / GIB,
                max_entries_per_shard = entries_per_shard((mb * MIB / SHARDS).max(MAX_ENTRY_BYTES)),
                "dstorage: inflated zlib RAM cache active (VICTORY_DSTORAGE_INFLATE_CACHE=0: off)"
            );
            Some(Cache::new(mb * MIB))
        })
        .as_ref()
}

pub(super) fn qualifies(source_size: u32, dest_size: u32) -> bool {
    source_size > 0 && dest_size > 0 && (dest_size as usize) <= MAX_ENTRY_BYTES
}

pub(super) fn contains(key: &Key) -> bool {
    cache().is_some_and(|c| c.contains(key))
}

pub(super) fn get(key: &Key) -> Option<Arc<[u8]>> {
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
            Arc::from(vec![1u8; 100]),
            budget,
            MIN_ENTRIES_PER_SHARD,
            &mut retired,
        );
        shard.insert(
            k2,
            Arc::from(vec![2u8; 100]),
            budget,
            MIN_ENTRIES_PER_SHARD,
            &mut retired,
        );
        // Touch k1 so it gets a second chance; k2 stays cold.
        assert_eq!(shard.get(&k1).unwrap()[0], 1);

        // Inserting k3 needs room: k1 gets second chance, k2 is evicted.
        shard.insert(
            k3,
            Arc::from(vec![3u8; 100]),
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
        let c = Cache::new(SHARDS * MAX_ENTRY_BYTES);
        let k = key(7, 4096, 64);
        assert!(!c.contains(&k));
        assert!(c.get(&k).is_none());
        c.insert(k, &[0x5a; 64]);
        assert!(c.contains(&k));
        let got = c.get(&k).unwrap();
        assert_eq!(&*got, &[0x5a; 64]);
        c.purge_generation(7);
        assert!(!c.contains(&k));
        assert_eq!(c.used_bytes.load(Relaxed), 0);
    }
}
