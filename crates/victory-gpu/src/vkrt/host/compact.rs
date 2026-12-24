//! Finished builds read back: liveness, compaction of static BLASes, and
//! defragmentation.

use super::*;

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
                break;
            }
            q.push_back(item);
        }
    }

    /// Drains a coalesced batch of queued static BLAS compaction candidates
    /// into `cb` via `vkCmdCopyAccelerationStructureKHR(COMPACT)`,
    /// atomically updates `as_map` + incremental `remap_cache` deltas, and
    /// defers the large uncompacted BLASes for reclamation.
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
                if live.iter().any(|(v, _, _)| *v == va) {
                    continue;
                }
                if let Some(e) = map.get(&va)
                    && e.kind == AsKind::Blas
                    && !e.updatable
                    && !e.aliased
                    && Arc::ptr_eq(&e.accel, &src)
                    && src.accel().is_some()
                {
                    live.push((va, src, compacted_size));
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
        if pairs.len() != live.len() {
            return;
        }
        let dests = match rt::compact_blas_batch(&self.b.dev, cb, &pairs) {
            Ok(d) => d,
            Err(_) => return,
        };
        let new_owned: Vec<Arc<Owned>> = dests.into_iter().map(|a| Owned::new(self.b, a)).collect();
        {
            let mut held = keep.held.lock().unwrap_or_else(|e| e.into_inner());
            for ((_, src, _), dst) in live.iter().zip(&new_owned) {
                held.push(src.clone());
                held.push(dst.clone());
            }
        }
        let mut olds = Vec::new();
        let mut done_n = 0u64;
        let mut saved_b = 0u64;
        {
            let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
            let mut deltas = Vec::with_capacity(live.len());
            for ((va, src, _), dst) in live.into_iter().zip(new_owned) {
                if let Some(e) = map.get_mut(&va)
                    && e.kind == AsKind::Blas
                    && !e.updatable
                    && !e.aliased
                    && Arc::ptr_eq(&e.accel, &src)
                {
                    let saved = src.size().saturating_sub(dst.size());
                    let old = std::mem::replace(&mut e.accel, dst.clone());
                    deltas.push((va, dst.address(), dst));
                    olds.push(old);
                    done_n += 1;
                    saved_b += saved;
                }
            }
            if !deltas.is_empty() {
                let new_gen = self.blas_gen.fetch_add(1, Ordering::Release) + 1;
                let mut st = self.remap_cache.lock().unwrap_or_else(|e| e.into_inner());
                st.record_blas_deltas(new_gen, deltas.into_iter());
            }
        }
        for old in olds {
            self.defer_accel(Some(old));
        }
        if done_n > 0 {
            rt10(R_COMPACT_DONE, done_n);
            rt10(R_COMPACT_SAVED_B, saved_b);
            COMPACT_SAVED_TOTAL.fetch_add(saved_b, Ordering::Relaxed);
        }
    }

    /// Wave D (`VICTORY_VK_RT_DEFRAG`, off; `rt::defrag_on`): every
    /// `VICTORY_VK_RT_DEFRAG_FRAMES` frames (default 60), the static
    /// BLASes of the slabs `rt::defrag_plan` names are cloned into fuller
    /// slabs (`rt::clone_blas_batch`, at most `VICTORY_VK_RT_DEFRAG_MB`,
    /// default 32, a pass) and the map swapped to the clones as
    /// [`Self::drain_compact_batch`] does: same filters (a static,
    /// non-aliased BLAS still in the map), same remap deltas, the
    /// originals retired after the card is done. BLASes waiting for
    /// compaction are left (that copy moves them anyway).
    pub(super) fn drain_defrag_batch(&self, cb: vk::CommandBuffer, keep: &RtKeep) {
        const MOVE_PER_OP: usize = 256;
        if !rt::defrag_on() {
            return;
        }
        static CFG: OnceLock<(u64, u64)> = OnceLock::new();
        let &(every, cap) = CFG.get_or_init(|| {
            let num = |k: &str, d: u64| {
                std::env::var(k)
                    .ok()
                    .and_then(|v| v.trim().parse::<u64>().ok())
                    .unwrap_or(d)
            };
            (
                num("VICTORY_VK_RT_DEFRAG_FRAMES", 60).max(1),
                num("VICTORY_VK_RT_DEFRAG_MB", 32).max(1) << 20,
            )
        });
        let now = crate::frame::current();
        let last = self.last_defrag_frame.load(Ordering::Relaxed);
        if now.saturating_sub(last) < every
            || self
                .last_defrag_frame
                .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
                .is_err()
        {
            return;
        }
        let fills = rt::slab_fills(&self.b.dev);
        let victims = rt::defrag_plan(&fills, rt::defrag_fill_pm(), rt::DEFRAG_MAX_VICTIMS);
        if victims.is_empty() {
            return;
        }
        let queued: std::collections::HashSet<*const Owned> = self
            .compact_queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .map(|(_, o, _)| Arc::as_ptr(o))
            .collect();
        let mut live: Vec<(u64, Arc<Owned>)> = Vec::new();
        {
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            let mut bytes = 0u64;
            for (&va, e) in map.iter() {
                if live.len() >= MOVE_PER_OP || bytes >= cap {
                    break;
                }
                if e.kind != AsKind::Blas || e.updatable || e.aliased {
                    continue;
                }
                let Some(a) = e.accel.accel() else { continue };
                if !a.slab_id().is_some_and(|id| victims.contains(&id))
                    || queued.contains(&Arc::as_ptr(&e.accel))
                {
                    continue;
                }
                bytes += a.size;
                live.push((va, e.accel.clone()));
            }
        }
        if live.is_empty() {
            return;
        }
        let srcs: Vec<&rt::Accel> = live.iter().filter_map(|(_, o)| o.accel()).collect();
        if srcs.len() != live.len() {
            return;
        }
        let Ok(dests) = rt::clone_blas_batch(&self.b.dev, cb, &srcs, &victims) else {
            return;
        };
        let mut moved: Vec<(u64, Arc<Owned>, Arc<Owned>)> = Vec::new();
        for ((va, src), dst) in live.into_iter().zip(dests) {
            if let Some(dst) = dst {
                moved.push((va, src, Owned::new(self.b, dst)));
            }
        }
        if moved.is_empty() {
            return;
        }
        {
            let mut held = keep.held.lock().unwrap_or_else(|e| e.into_inner());
            for (_, src, dst) in &moved {
                held.push(src.clone());
                held.push(dst.clone());
            }
        }
        let mut olds = Vec::new();
        {
            let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
            let mut deltas = Vec::with_capacity(moved.len());
            for (va, src, dst) in moved {
                if let Some(e) = map.get_mut(&va)
                    && e.kind == AsKind::Blas
                    && !e.updatable
                    && !e.aliased
                    && Arc::ptr_eq(&e.accel, &src)
                {
                    let old = std::mem::replace(&mut e.accel, dst.clone());
                    deltas.push((va, dst.address(), dst));
                    olds.push(old);
                }
                // Else the entry changed since the read: the clone is
                // only `keep`'s and goes with it.
            }
            if !deltas.is_empty() {
                let new_gen = self.blas_gen.fetch_add(1, Ordering::Release) + 1;
                let mut st = self.remap_cache.lock().unwrap_or_else(|e| e.into_inner());
                st.record_blas_deltas(new_gen, deltas.into_iter());
            }
        }
        let n = olds.len() as u64;
        for old in olds {
            self.defer_accel(Some(old));
        }
        if n > 0 {
            DEFRAG_SWAPPED.fetch_add(n, Ordering::Relaxed);
        }
    }
}
