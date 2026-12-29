//! Bounded in-memory cache of inflated zlib DirectStorage blocks
//! (`VICTORY_DSTORAGE_INFLATE_CACHE`, on unless `0`; `VICTORY_DSTORAGE_INFLATE_CACHE_MB`,
//! default 192 MiB).
//!
//! **Why.** `io_batch` opens game archives with `FILE_FLAG_NO_BUFFERING` so
//! overlapped NVMe reads actually queue asynchronously instead of blocking
//! inside the Windows cache manager, which bypasses the OS file cache
//! completely. Meanwhile `dstorage: reuse` logs show 20–66% of streamed bytes
//! are re-read within a short window (up to 36% within 128 MB) as the camera
//! moves or the title re-requests chunks, and >95% of requests are zlib-only.
//! Caching the inflated output in RAM skips both the unbuffered NVMe read (in
//! `prefetch_want`) and `libdeflate` decompression (in `execute_in`).
//!
//! Inspired by `DKSus17/Suspect`'s `dstorage/inflate_cache.rs` (GPL-3.0-or-later):
//! 16 sharded CLOCK (second-chance) tables keyed by file generation, offset,
//! source size and destination size, purged automatically when a file closes.

use std::collections::{HashMap, VecDeque};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

const SHARDS: usize = 16;
const MIB: usize = 1 << 20;
const DEFAULT_MB: usize = 192;
const MAX_MB: usize = 1024;
/// Largest single inflated block admitted (keeps one huge blob from wiping a shard).
const MAX_ENTRY_BYTES: usize = 2 << 20;
/// Cap entries per shard so tiny reads cannot bloat map metadata.
const MAX_ENTRIES_PER_SHARD: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Key {
    pub(super) generation: u64,
    pub(super) offset: u64,
    pub(super) source_size: u32,
    pub(super) dest_size: u32,
}

impl Key {
    fn shard(&self) -> usize {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.hash(&mut h);
        (h.finish() as usize) & (SHARDS - 1)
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

    fn insert(
        &mut self,
        key: Key,
        data: Arc<[u8]>,
        budget: usize,
        retired: &mut Vec<Arc<[u8]>>,
    ) -> isize {
        let cost = data.len();
        if cost == 0 || cost > budget || self.entries.contains_key(&key) {
            return 0;
        }
        let before = self.used;
        while self.used + cost > budget || self.order.len() >= MAX_ENTRIES_PER_SHARD {
            let Some(old) = self.order.pop_front() else {
                break;
            };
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
    budget_per_shard: usize,
    shards: [Mutex<Shard>; SHARDS],
    used_bytes: AtomicUsize,
    hits: AtomicU64,
    misses: AtomicU64,
    hit_bytes: AtomicU64,
    prefetch_skipped: AtomicU64,
}

impl Cache {
    fn new(total_bytes: usize) -> Self {
        Self {
            budget_per_shard: (total_bytes / SHARDS).max(MAX_ENTRY_BYTES),
            shards: std::array::from_fn(|_| Mutex::new(Shard::default())),
            used_bytes: AtomicUsize::new(0),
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

    fn insert(&self, key: Key, bytes: &[u8]) {
        if bytes.is_empty() || bytes.len() > MAX_ENTRY_BYTES {
            return;
        }
        let data: Arc<[u8]> = Arc::from(bytes);
        let mut retired = Vec::new();
        let delta = {
            let mut shard = self.shards[key.shard()]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            shard.insert(key, data, self.budget_per_shard, &mut retired)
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
        let total = hits + misses;
        let pct = if total > 0 {
            100.0 * hits as f64 / total as f64
        } else {
            0.0
        };
        format!(
            " inflate_cache=[hits={hits} ({pct:.1}%) misses={misses} hit_mb={hit_mb:.1} skip_io={skip} used_mb={used_mb:.1}]"
        )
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
            let mb = std::env::var("VICTORY_DSTORAGE_INFLATE_CACHE_MB")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .map_or(DEFAULT_MB, |n| n.min(MAX_MB));
            if mb == 0 {
                return None;
            }
            tracing::info!(
                mb,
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
    fn clock_evicts_cold_before_hot_and_purges_generation() {
        let mut shard = Shard::default();
        let mut retired = Vec::new();
        let budget = 256;
        let k1 = key(1, 0, 100);
        let k2 = key(1, 100, 100);
        let k3 = key(2, 200, 100);

        shard.insert(k1, Arc::from(vec![1u8; 100]), budget, &mut retired);
        shard.insert(k2, Arc::from(vec![2u8; 100]), budget, &mut retired);
        // Touch k1 so it gets a second chance; k2 stays cold.
        assert_eq!(shard.get(&k1).unwrap()[0], 1);

        // Inserting k3 needs room: k1 gets second chance, k2 is evicted.
        shard.insert(k3, Arc::from(vec![3u8; 100]), budget, &mut retired);
        assert!(shard.contains(&k1));
        assert!(!shard.contains(&k2));
        assert!(shard.contains(&k3));
        assert_eq!(shard.used, 200);

        // Closing generation 1 removes k1 but leaves generation 2 intact.
        let freed = shard.purge_generation(1, &mut retired);
        assert_eq!(freed, 100);
        assert!(!shard.contains(&k1));
        assert!(shard.contains(&k3));
        assert_eq!(shard.used, 100);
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
