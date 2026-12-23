//! The table that takes the title's BLAS addresses to the host's, kept
//! between TLAS builds and changed by what was built or evicted since.

use super::*;

/// Persistent BLAS-pin chain: incremental remap updates append only the
/// newly built BLASes onto the prior snapshot instead of cloning ~11k
/// `Arc<Owned>` every frame; compacted back to depth 0 on full rebuilds
/// (every 64 delta steps or on any BLAS removal).
pub(super) struct RefSnap {
    _prev: Option<Arc<RefSnap>>,
    _added: Vec<Arc<Owned>>,
    depth: u32,
}

/// The BLAS remap table made for one BLAS set (`VkRtManager::blas_gen`)
/// and the BLASes it names, which every TLAS built over it pins.
pub(super) struct RemapCache {
    generation: u64,
    pub(super) table: Arc<RemapTable>,
    pub(super) refs: Arc<RefSnap>,
}

/// Cached remap table plus incremental additive/overwrite deltas recorded
/// under `as_map.write()` since `cache.generation`. Lock order is always
/// `as_map` -> `remap_cache`.
#[derive(Default)]
pub(super) struct RemapState {
    pub(super) cache: Option<RemapCache>,
    /// Generation of `cache` that `pending_*` starts from (`None` if any
    /// deletion/overflow invalidated incremental patching).
    pending_from: Option<u64>,
    pending_to: u64,
    pending_pairs: Vec<(u64, u64)>,
    pending_refs: Vec<Arc<Owned>>,
}

impl RemapState {
    pub(super) fn clear_pending(&mut self) {
        self.pending_from = None;
        self.pending_pairs.clear();
        self.pending_refs.clear();
    }

    pub(super) fn record_blas_deltas(
        &mut self,
        new_gen: u64,
        pairs: impl Iterator<Item = (u64, u64, Arc<Owned>)>,
    ) {
        const MAX_PENDING: usize = 512;
        if self.pending_from.is_some()
            && self.pending_to + 1 == new_gen
            && self.pending_pairs.len() < MAX_PENDING
        {
            for (va, addr, owned) in pairs {
                if self.pending_pairs.len() >= MAX_PENDING {
                    self.clear_pending();
                    return;
                }
                self.pending_pairs.push((va, addr));
                self.pending_refs.push(owned);
            }
            self.pending_to = new_gen;
        } else {
            self.clear_pending();
        }
    }

    /// Wave H3a: record tombstone removals (`(va, 0)`) so LRU evictions and
    /// title frees incrementally patch `remap_cache` instead of walking all
    /// 9k `BTreeMap` entries and cloning/dropping 9k `Arc<Owned>` per frame.
    pub(super) fn record_blas_removals(&mut self, new_gen: u64, vas: impl Iterator<Item = u64>) {
        const MAX_PENDING: usize = 512;
        if self.pending_from.is_some()
            && self.pending_to + 1 == new_gen
            && self.pending_pairs.len() < MAX_PENDING
        {
            for va in vas {
                if self.pending_pairs.len() >= MAX_PENDING {
                    self.clear_pending();
                    return;
                }
                self.pending_pairs.push((va, 0));
            }
            self.pending_to = new_gen;
        } else {
            self.clear_pending();
        }
    }

    /// Wave H16b: additions and removals of one change, in the order
    /// they were made to the map (`(va, address, Some(structure))` an
    /// insert, `(va, 0, None)` a removal), so a key removed and then
    /// inserted again (or the reverse) in one batch ends as the map does.
    pub(super) fn record_blas_changes(
        &mut self,
        new_gen: u64,
        changes: impl Iterator<Item = (u64, u64, Option<Arc<Owned>>)>,
    ) {
        const MAX_PENDING: usize = 512;
        if self.pending_from.is_some()
            && self.pending_to + 1 == new_gen
            && self.pending_pairs.len() < MAX_PENDING
        {
            for (va, addr, owned) in changes {
                if self.pending_pairs.len() >= MAX_PENDING {
                    self.clear_pending();
                    return;
                }
                self.pending_pairs.push((va, addr));
                if let Some(o) = owned {
                    self.pending_refs.push(o);
                }
            }
            self.pending_to = new_gen;
        } else {
            self.clear_pending();
        }
    }
}

/// `RemapTable::build` panics when entries cannot be placed (more than 64
/// of one hash); a title thread must not.
/// Entries with host address 0 are evicted BLASes' masked keys
/// (`RemapTable::build_with_masked`).
fn remap_table(entries: &[(u64, u64)]) -> Option<RemapTable> {
    std::panic::catch_unwind(|| RemapTable::build_with_masked(entries)).ok()
}
impl VkRtManager {
    /// The BLAS remap table of the current BLAS set and the BLASes it
    /// names: the cached one while no BLAS was added, replaced or removed
    /// since it was made (`remap_cache_on`), incrementally patched on
    /// additive/overwrite BLAS batches, else rebuilt from the map.
    /// `None`: the table cannot be placed.
    pub(super) fn remap_for_tlas(&self) -> Option<(Arc<RemapTable>, Arc<RefSnap>)> {
        const MAX_REF_CHAIN_DEPTH: u32 = 64;
        let t0 = std::time::Instant::now();
        let cache = remap_cache_on();
        if !cache {
            // Switched off (an in-run A/B): pin nothing for it.
            let mut st = self.remap_cache.lock().unwrap_or_else(|e| e.into_inner());
            st.cache = None;
            st.clear_pending();
        }
        let (generation, entries, refs) = {
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            // Read under the map's lock: every change bumps it under the
            // write lock, so the map is this generation's.
            let generation = self.blas_gen.load(Ordering::Acquire);
            if cache {
                let mut st = self.remap_cache.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(c) = st.cache.as_ref().filter(|c| c.generation == generation) {
                    rt10(R_REMAP_REUSED, 1);
                    rt10(R_REMAP_NS, t0.elapsed().as_nanos() as u64);
                    return Some((c.table.clone(), c.refs.clone()));
                }
                // Fast path: incrementally patch the cached table with the
                // few BLASes added/updated since `c.generation`, skipping
                // the 11k-entry BTreeMap walk and full rehash.
                let patched = st
                    .cache
                    .as_ref()
                    .filter(|c| {
                        st.pending_from == Some(c.generation)
                            && st.pending_to == generation
                            && c.refs.depth < MAX_REF_CHAIN_DEPTH
                    })
                    .and_then(|c| {
                        c.table
                            .clone_with_updates(&st.pending_pairs)
                            .map(|t| (t, c.refs.clone(), c.refs.depth))
                    });
                if let Some((patched, prev_refs, prev_depth)) = patched {
                    let table = Arc::new(patched);
                    let added = std::mem::take(&mut st.pending_refs);
                    st.pending_pairs.clear();
                    let refs = Arc::new(RefSnap {
                        _prev: Some(prev_refs),
                        _added: added,
                        depth: prev_depth + 1,
                    });
                    st.cache = Some(RemapCache {
                        generation,
                        table: table.clone(),
                        refs: refs.clone(),
                    });
                    st.pending_from = Some(generation);
                    st.pending_to = generation;
                    rt10(R_REMAP_MADE, 1);
                    rt10(R_REMAP_NS, t0.elapsed().as_nanos() as u64);
                    return Some((table, refs));
                }
            }
            let (mut entries, refs): (Vec<(u64, u64)>, Vec<Arc<Owned>>) = map
                .iter()
                .filter(|(_, e)| e.kind == AsKind::Blas)
                .map(|(&va, e)| ((va, e.accel.address()), e.accel.clone()))
                .unzip();
            // Evicted BLASes keep their key with host address 0: masked,
            // and stamped when named, so they are built again.
            {
                let ev = self.evicted.lock().unwrap_or_else(|e| e.into_inner());
                entries.extend(
                    ev.masked_keys()
                        .filter(|k| !map.contains_key(k))
                        .map(|k| (k, 0)),
                );
            }
            (generation, entries, refs)
        };
        let Some(table) = remap_table(&entries) else {
            tracing::warn!(
                entries = entries.len(),
                "vk RT: the BLAS remap table cannot be placed"
            );
            return None;
        };
        let table = Arc::new(table);
        let refs = Arc::new(RefSnap {
            _prev: None,
            _added: refs,
            depth: 0,
        });
        if cache {
            let mut st = self.remap_cache.lock().unwrap_or_else(|e| e.into_inner());
            // Generations only grow: keep the newest.
            if st.cache.as_ref().is_none_or(|c| c.generation < generation) {
                st.cache = Some(RemapCache {
                    generation,
                    table: table.clone(),
                    refs: refs.clone(),
                });
                if self.blas_gen.load(Ordering::Acquire) == generation {
                    st.pending_from = Some(generation);
                    st.pending_to = generation;
                    st.pending_pairs.clear();
                    st.pending_refs.clear();
                } else {
                    st.clear_pending();
                }
            }
        }
        rt10(R_REMAP_MADE, 1);
        rt10(R_REMAP_NS, t0.elapsed().as_nanos() as u64);
        Some((table, refs))
    }
}
