//! Finished builds read back: liveness, and compaction of static BLASes.

use super::*;

/// [`rt::Writes::stamp`] of a structure written by its first build alone: the
/// one whose compacted size was asked. A build in place since may need more
/// room than that size says, and is not compacted.
const BUILT_ONCE: u64 = 1;

impl VkRtManager {
    /// Reads back GPU-stamped bit-63 hits from completed remap tables and
    /// refreshes `Entry::last_used` under a shared read lock (zero stall).
    pub(super) fn harvest_liveness(&self, tables: &[(usize, usize)]) {
        let now = crate::frame::current();
        let mut hits = Vec::new();
        for &(ptr_usize, word_len) in tables {
            if ptr_usize == 0 || word_len < 2 {
                continue;
            }
            // SAFETY: `tables` points into `RtKeep`'s host-visible coherent
            // `BuildScratch::instances` chunk, which is still alive and
            // whose GPU command buffer has completed before `RtKeep::drop`.
            let words = unsafe { std::slice::from_raw_parts(ptr_usize as *const u64, word_len) };
            for pair in words.chunks_exact(2) {
                let console_va = pair[0];
                if console_va != 0 && (pair[1] >> 63) != 0 {
                    hits.push(console_va);
                }
            }
        }
        if !hits.is_empty() {
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            // Hits on keys not in the map: evicted BLASes (masked, host
            // address 0) an instance named, queued to be built again.
            let mut absent = Vec::new();
            for va in hits {
                if let Some(e) = map.get(&va) {
                    e.last_used.store(now, Ordering::Relaxed);
                } else {
                    absent.push(va);
                }
            }
            if !absent.is_empty() && super::super::recipes::rebuild_on() {
                let mut ev = self.evicted.lock().unwrap_or_else(|e| e.into_inner());
                let mut queued = 0u64;
                for va in absent {
                    queued += u64::from(ev.named(va));
                }
                if queued > 0 {
                    rt10(R_NAMED_AFTER_EVICT, queued);
                }
            }
            self.last_harvest_frame.store(now, Ordering::Relaxed);
        }
    }

    pub(super) fn take_compact_pool(&self) -> Option<rt::CompactQueryPool> {
        const POOL_CAP: u32 = 256;
        if let Some(p) = self
            .compact_pools
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop()
        {
            return Some(p);
        }
        rt::CompactQueryPool::new(&self.b.dev, POOL_CAP).ok()
    }

    pub(super) fn return_compact_pool(&self, pool: rt::CompactQueryPool) {
        const MAX_POOLS: usize = 16;
        let mut g = self.compact_pools.lock().unwrap_or_else(|e| e.into_inner());
        if g.len() < MAX_POOLS {
            g.push(pool);
        } else {
            drop(g);
            pool.destroy(&self.b.dev);
        }
    }

    /// Reads compacted BLAS sizes written into `RtKeep`'s completed
    /// `BuildScratch` and queues worthwhile candidates for async
    /// compaction in subsequent `execute_op` calls.
    pub(super) fn harvest_compact_queries(
        &self,
        queries: Vec<(rt::CompactQueryPool, usize, Vec<(u64, Arc<Owned>)>)>,
    ) {
        const MAX_PENDING: usize = 4096;
        const MIN_SAVED_BYTES: u64 = 4096;
        let mut ready = Vec::new();
        for (pool, ptr_usize, items) in queries {
            if ptr_usize != 0 && !items.is_empty() {
                // SAFETY: `ptr_usize` points to `items.len()` u64s inside
                // `RtKeep`'s host-cached coherent scratch chunk, zeroed at
                // record time and completed before `RtKeep::drop`.
                let sizes =
                    unsafe { std::slice::from_raw_parts(ptr_usize as *const u64, items.len()) };
                for ((va, owned), &compacted) in items.into_iter().zip(sizes) {
                    let raw = owned.size();
                    if compacted > 0
                        && compacted < raw.saturating_sub(MIN_SAVED_BYTES)
                        && compacted * 8 < raw * 7
                    {
                        ready.push((va, owned, compacted));
                    } else {
                        owned.writes.release();
                    }
                }
            }
            self.return_compact_pool(pool);
        }
        if ready.is_empty() {
            return;
        }
        let mut q = self.compact_queue.lock().unwrap_or_else(|e| e.into_inner());
        for item in ready {
            if q.len() >= MAX_PENDING {
                item.1.writes.release();
                continue;
            }
            q.push_back(item);
        }
    }

    /// Drains a coalesced batch of queued static BLAS compaction candidates
    /// into `cb` via `vkCmdCopyAccelerationStructureKHR(COMPACT)`. The map
    /// takes the copies once the card has made them (`finish_moves`).
    pub(super) fn drain_compact_batch(&self, cb: vk::CommandBuffer, keep: &RtKeep) {
        const MIN_BATCH: usize = 24;
        const COMPACT_PER_OP: usize = 128;
        const MAX_DELAY_FRAMES: u64 = 15;
        if !rt::compact_on() {
            return;
        }
        let now = crate::frame::current();
        let mut cands = Vec::new();
        {
            let mut q = self.compact_queue.lock().unwrap_or_else(|e| e.into_inner());
            if q.is_empty() {
                return;
            }
            let last = self.last_compact_frame.load(Ordering::Relaxed);
            if q.len() < MIN_BATCH && now.saturating_sub(last) < MAX_DELAY_FRAMES {
                return;
            }
            self.last_compact_frame.store(now, Ordering::Relaxed);
            while cands.len() < COMPACT_PER_OP {
                let Some(c) = q.pop_front() else { break };
                cands.push(c);
            }
        }
        if cands.is_empty() {
            return;
        }
        let mut live: Vec<(u64, Arc<Owned>, u64)> = Vec::with_capacity(cands.len());
        {
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            for (va, src, compacted_size) in cands {
                if let Some(e) = map.get(&va)
                    && e.kind == AsKind::Blas
                    && !e.updatable
                    && !e.aliased
                    && Arc::ptr_eq(&e.accel, &src)
                    && src.accel().is_some()
                    && src.writes.begin_copy() == Some(BUILT_ONCE)
                {
                    live.push((va, src, compacted_size));
                } else {
                    src.writes.release();
                }
            }
        }
        if live.is_empty() {
            return;
        }
        let pairs: Vec<(&rt::Accel, u64)> = live
            .iter()
            .filter_map(|(_, src, sz)| src.accel().map(|a| (a, *sz)))
            .collect();
        // Every one of `live` has storage.
        debug_assert_eq!(pairs.len(), live.len());
        let dests = match rt::compact_blas_batch(&self.b.dev, cb, &pairs) {
            Ok(d) if d.len() == live.len() => d,
            _ => {
                for (_, src, _) in live {
                    src.writes.release();
                }
                return;
            }
        };
        let mut moves = keep.moves.lock().unwrap_or_else(|e| e.into_inner());
        for ((va, src, _), dst) in live.into_iter().zip(dests) {
            moves.push(moves::Move {
                va,
                src,
                dst: Owned::new(self.b, dst),
                stamp: BUILT_ONCE,
                compaction: true,
            });
        }
    }
}
