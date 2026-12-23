//! The map's entries: put in, touched, replaced, and dropped when the title
//! frees or overwrites their memory.

use super::*;

impl VkRtManager {
    /// Inserts `accel` at `dest_va`, deferring any previous structure at
    /// the exact same console address. (We intentionally do NOT evict
    /// neighbouring VAs using host `accel.size()`, because console RDNA2
    /// BVHs can be packed tighter than host Vulkan BVHs.)
    pub(super) fn insert_entry(&self, dest_va: u64, entry: Entry) {
        let old = {
            let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
            let blas = entry.kind == AsKind::Blas;
            let delta = blas.then(|| (dest_va, entry.accel.address(), entry.accel.clone()));
            if blas {
                self.evicted
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .built_by_title(dest_va);
            }
            let old = map.insert(dest_va, entry);
            let old_blas = old.as_ref().is_some_and(|o| o.kind == AsKind::Blas);
            if blas || old_blas {
                let new_gen = self.blas_gen.fetch_add(1, Ordering::Release) + 1;
                let mut st = self.remap_cache.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(d) = delta {
                    st.record_blas_deltas(new_gen, std::iter::once(d));
                } else {
                    st.clear_pending();
                }
            }
            old
        };
        self.defer_old(old);
    }

    /// Batch-inserts BLAS entries under a single `as_map.write()` lock and
    /// single `blas_gen` bump so `remap_for_tlas` can apply them
    /// incrementally. `rebuilt`: the entries are evicted BLASes built
    /// again from their recipes (`recipes::Evicted::take_wanted`); one
    /// the title freed meanwhile is not inserted.
    pub(super) fn insert_blas_entries(&self, items: Vec<(u64, Entry)>, rebuilt: bool) {
        if items.is_empty() {
            return;
        }
        let mut olds = Vec::new();
        let (mut range_n, mut range_b) = (0u64, 0u64);
        {
            let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
            let mut ev = self.evicted.lock().unwrap_or_else(|e| e.into_inner());
            let mut changes = Vec::with_capacity(items.len());
            for (va, entry) in items {
                debug_assert!(entry.kind == AsKind::Blas);
                if rebuilt {
                    if !ev.rebuilt(va, true) {
                        // Freed while it was built: not kept.
                        olds.push(entry);
                        continue;
                    }
                    rt10(R_REBUILT_AFTER_EVICT, 1);
                } else {
                    ev.built_by_title(va);
                }
                // Wave H16b (`VICTORY_VK_RT_RANGE_EVICT`): the BLASes
                // whose arena range this one's live range proves freed
                // (`stale_overlaps`), in this batch's order.
                if entry.span > 0 {
                    for k in super::super::stale_overlaps(&map, va, entry.span, Entry::known_span) {
                        if let Some(e) = map.remove(&k) {
                            range_n += 1;
                            range_b += e.accel.size();
                            changes.push((k, 0, None));
                            olds.push(e);
                        }
                    }
                    // Evicted ones whose range it proves freed too.
                    let stale = ev.stale_overlaps(va, entry.span);
                    if !stale.is_empty() {
                        ev.forget(&stale);
                    }
                }
                changes.push((va, entry.accel.address(), Some(entry.accel.clone())));
                if let Some(old) = map.insert(va, entry) {
                    olds.push(old);
                }
            }
            drop(ev);
            if changes.is_empty() {
                // Every rebuilt one was freed meanwhile: the map is as it was.
                drop(map);
                for old in olds {
                    self.defer_old(Some(old));
                }
                return;
            }
            let new_gen = self.blas_gen.fetch_add(1, Ordering::Release) + 1;
            let mut st = self.remap_cache.lock().unwrap_or_else(|e| e.into_inner());
            st.record_blas_changes(new_gen, changes.into_iter());
        }
        if range_n > 0 {
            H16B[H_RANGE_N].fetch_add(range_n, Ordering::Relaxed);
            H16B[H_RANGE_B].fetch_add(range_b, Ordering::Relaxed);
        }
        for old in olds {
            self.defer_old(Some(old));
        }
    }

    /// Keeps a replaced/evicted acceleration structure alive for 6 frames
    /// before allowing `Owned::drop` to schedule GPU-epoch destruction.
    pub(super) fn defer_old(&self, old: Option<Entry>) {
        self.defer_accel(old.map(|e| e.accel));
    }

    pub(super) fn defer_accel(&self, accel: Option<Arc<Owned>>) {
        const GRACE_FRAMES: u64 = 6;
        let now = crate::frame::current();
        let mut expired = Vec::new();
        {
            let mut g = self.grace.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(a) = accel {
                g.push_back((now, a));
            }
            while let Some(&(f, _)) = g.front() {
                if now.saturating_sub(f) >= GRACE_FRAMES {
                    if let Some((_, a)) = g.pop_front() {
                        expired.push(a);
                    }
                } else {
                    break;
                }
            }
        }
        drop(expired);
    }

    pub(in crate::vkrt) fn title_memory_freed(&self, start: u64, len: u64) {
        if len == 0 {
            return;
        }
        let (n, tlas, _) = self.evict_span(start, len);
        if n > 0 {
            STATS[S_EVICT].fetch_add(n as u64, Ordering::Relaxed);
            tracing::debug!(
                n,
                tlas,
                start,
                len,
                "vk RT: structures evicted (title memory freed)"
            );
        }
    }

    /// Wave H16b: the title's `xmem_free_bvh` of `[start, start + len)`
    /// (an arena range, a block, or the address alone: `bvh_mem`).
    pub(in crate::vkrt) fn title_bvh_freed(&self, start: u64, len: u64) {
        if len == 0 {
            return;
        }
        let (n, _, bytes) = self.evict_span(start, len);
        if n > 0 {
            H16B[H_FREED_N].fetch_add(n as u64, Ordering::Relaxed);
            H16B[H_FREED_B].fetch_add(bytes, Ordering::Relaxed);
        }
    }

    /// Evicts every structure keyed in `[start, start + len)` (deferred,
    /// then retired after the submissions in flight: a TLAS built over a
    /// BLAS evicted here still holds it, `Owned::refs`), and the TLAS
    /// heap slots naming one there. Returns the structures evicted, the
    /// TLASes among them and their host bytes.
    fn evict_span(&self, start: u64, len: u64) -> (usize, usize, u64) {
        let end = start.saturating_add(len);
        // LRU-evicted BLASes kept there: their recipes and keys go (the
        // remap table's masked key is a plain miss from now on).
        {
            let mut ev = self.evicted.lock().unwrap_or_else(|e| e.into_inner());
            if ev.len() > 0 {
                ev.forget_range(start, end);
            }
        }
        // O(log N) shared read-lock fast path: most unmaps/remaps do not
        // overlap any acceleration structure.
        {
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            if map.range(start..end).next().is_none() {
                return (0, 0, 0);
            }
        }
        let gone: Vec<Entry> = {
            let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
            let keys: Vec<u64> = map.range(start..end).map(|(&k, _)| k).collect();
            let mut removed_blas = Vec::new();
            let gone: Vec<Entry> = keys
                .into_iter()
                .filter_map(|k| {
                    let e = map.remove(&k)?;
                    if e.kind == AsKind::Blas {
                        removed_blas.push(k);
                    }
                    Some(e)
                })
                .collect();
            if !removed_blas.is_empty() {
                let new_gen = self.blas_gen.fetch_add(1, Ordering::Release) + 1;
                self.remap_cache
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .record_blas_removals(new_gen, removed_blas.into_iter());
            }
            gone
        };
        let (n, tlas, bytes) = (
            gone.len(),
            gone.iter().filter(|e| e.kind == AsKind::Tlas).count(),
            gone.iter().map(|e| e.accel.size()).sum::<u64>(),
        );
        for e in gone {
            self.defer_old(Some(e));
        }
        self.slots
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .evict_range(start, end);
        (n, tlas, bytes)
    }

    /// A build wrote `owned` in place at `dest_va`: its entry (if still
    /// `owned`'s) is used now and remembers the descriptors.
    /// `request`: the title's request just built in place here; its
    /// recipe replaces the entry's when its descriptors changed.
    pub(super) fn touch_entry(
        &self,
        dest_va: u64,
        owned: &Arc<Owned>,
        desc: u64,
        content: u64,
        request: Option<&OwnedBuild>,
    ) {
        let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
        if let Some(e) = map.get(&dest_va)
            && Arc::ptr_eq(&e.accel, owned)
        {
            e.last_used
                .store(crate::frame::current(), Ordering::Relaxed);
            if let Some(b) = request
                && e.desc.load(Ordering::Relaxed) != desc
            {
                *e.recipe.lock().unwrap_or_else(|e| e.into_inner()) =
                    super::super::recipes::recipe_of(b);
            }
            e.desc.store(desc, Ordering::Relaxed);
            e.content.store(content, Ordering::Relaxed);
        }
    }
}
