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

impl RefSnap {
    /// Whether it still pins what an older set named.
    pub(super) fn chained(&self) -> bool {
        self.depth > 0
    }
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

/// [`RemapState::serve`]'s answer: the table and the pins of its BLASes.
struct Served {
    table: Arc<RemapTable>,
    refs: Arc<RefSnap>,
    /// Patched for this call, not the cached table as it was.
    patched: bool,
}

impl RemapState {
    /// The table of `generation` without a walk of the map: the cached one
    /// if it is that generation's, else the cached one with the recorded
    /// changes put in (and kept), if they lead from it to `generation`.
    /// `None`: it must be built from the map.
    fn serve(&mut self, generation: u64) -> Option<Served> {
        const MAX_REF_CHAIN_DEPTH: u32 = 64;
        let c = self.cache.as_ref()?;
        if c.generation == generation {
            return Some(Served {
                table: c.table.clone(),
                refs: c.refs.clone(),
                patched: false,
            });
        }
        if self.pending_from != Some(c.generation)
            || self.pending_to != generation
            || c.refs.depth >= MAX_REF_CHAIN_DEPTH
        {
            return None;
        }
        // Patches the cached table with the few BLASes added or updated
        // since, skipping the 11k-entry BTreeMap walk and full rehash.
        let table = Arc::new(c.table.clone_with_updates(&self.pending_pairs)?);
        let refs = Arc::new(RefSnap {
            _prev: Some(c.refs.clone()),
            _added: std::mem::take(&mut self.pending_refs),
            depth: c.refs.depth + 1,
        });
        self.keep(generation, &table, &refs, true);
        Some(Served {
            table,
            refs,
            patched: true,
        })
    }

    /// Keeps the table made for `generation`, unless a newer one is kept
    /// (generations only grow). `current`: the BLAS set is still that
    /// generation's, so what is recorded from here on starts from this
    /// table; else a change was missed and the next one is built whole.
    fn keep(
        &mut self,
        generation: u64,
        table: &Arc<RemapTable>,
        refs: &Arc<RefSnap>,
        current: bool,
    ) {
        if self
            .cache
            .as_ref()
            .is_some_and(|c| c.generation >= generation)
        {
            return;
        }
        self.cache = Some(RemapCache {
            generation,
            table: table.clone(),
            refs: refs.clone(),
        });
        self.clear_pending();
        if current {
            self.pending_from = Some(generation);
            self.pending_to = generation;
        }
    }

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
                if let Some(s) = st.serve(generation) {
                    let counted = if s.patched {
                        R_REMAP_MADE
                    } else {
                        R_REMAP_REUSED
                    };
                    rt10(counted, 1);
                    rt10(R_REMAP_NS, t0.elapsed().as_nanos() as u64);
                    return Some((s.table, s.refs));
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
            let current = self.blas_gen.load(Ordering::Acquire) == generation;
            st.keep(generation, &table, &refs, current);
        }
        rt10(R_REMAP_MADE, 1);
        rt10(R_REMAP_NS, t0.elapsed().as_nanos() as u64);
        Some((table, refs))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The BLAS set as the manager has it: its generation, and a host
    /// address for each console address (0: evicted, a masked key).
    #[derive(Default)]
    struct Set {
        generation: u64,
        map: BTreeMap<u64, u64>,
    }

    impl Set {
        fn built(&self) -> (Arc<RemapTable>, Arc<RefSnap>) {
            let entries: Vec<(u64, u64)> = self.map.iter().map(|(&c, &h)| (c, h)).collect();
            let refs = RefSnap {
                _prev: None,
                _added: Vec::new(),
                depth: 0,
            };
            (Arc::new(remap_table(&entries).unwrap()), Arc::new(refs))
        }

        /// `changes` made to the map as one generation, and recorded.
        fn change(&mut self, st: &mut RemapState, changes: &[(u64, u64)]) {
            self.generation += 1;
            self.map.extend(changes.iter().copied());
            st.record_blas_changes(
                self.generation,
                changes.iter().map(|&(va, addr)| (va, addr, None)),
            );
        }

        /// `table` answers for every address of `keys` as the map does.
        fn assert_same(&self, table: &RemapTable, keys: impl Iterator<Item = u64>) {
            for k in keys {
                let want = self.map.get(&k).copied().filter(|&h| h != 0);
                assert_eq!(table.lookup(k), want, "{k:#x} at {}", self.generation);
            }
        }
    }

    fn key(n: u64) -> u64 {
        0x2_0000_0000 + n * 0x100
    }

    /// What is served without a walk of the map is what a walk gives:
    /// through random changes, generations nobody recorded, tables kept
    /// late (a change came between the walk and the keeping) and tables
    /// kept after a newer one.
    #[test]
    fn a_served_remap_table_says_what_a_built_one_says() {
        const KEYS: u64 = 400;
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 20) % n
        };
        let mut st = RemapState::default();
        let mut set = Set::default();
        let (mut reused, mut patched, mut built) = (0, 0, 0);
        // Tables made for a generation and not kept yet.
        let mut late: Vec<(u64, Arc<RemapTable>, Arc<RefSnap>)> = Vec::new();
        for step in 0..6000u64 {
            match rnd(16) {
                0..=6 => {
                    let batch: Vec<(u64, u64)> = (0..rnd(6))
                        .map(|_| {
                            let k = key(rnd(KEYS));
                            // One key twice in a batch: the later counts.
                            (k, if rnd(4) == 0 { 0 } else { (step + 1) << 8 })
                        })
                        .collect();
                    set.change(&mut st, &batch);
                }
                7 | 8 => {
                    let vas: Vec<u64> = (0..rnd(4)).map(|_| key(rnd(KEYS))).collect();
                    set.generation += 1;
                    for &va in &vas {
                        set.map.insert(va, 0);
                    }
                    st.record_blas_removals(set.generation, vas.into_iter());
                }
                9 if rnd(4) == 0 => {
                    // A change that is not recorded.
                    set.generation += 1;
                    set.map.insert(key(rnd(KEYS)), (step + 1) << 8);
                }
                10 if rnd(4) == 0 => {
                    let (t, r) = set.built();
                    late.push((set.generation, t, r));
                }
                11 => {
                    if let Some((generation, t, r)) = late.pop() {
                        st.keep(generation, &t, &r, generation == set.generation);
                    }
                }
                _ => {
                    let before = st.cache.as_ref().map(|c| c.generation);
                    let table = match st.serve(set.generation) {
                        Some(s) => {
                            assert_eq!(s.patched, before != Some(set.generation));
                            if s.patched {
                                patched += 1;
                            } else {
                                reused += 1;
                            }
                            s.table
                        }
                        None => {
                            built += 1;
                            let (t, r) = set.built();
                            st.keep(set.generation, &t, &r, true);
                            t
                        }
                    };
                    set.assert_same(&table, (0..KEYS).map(key));
                    let c = st.cache.as_ref().unwrap();
                    assert_eq!(c.generation, set.generation);
                    assert!(Arc::ptr_eq(&c.table, &table));
                }
            }
        }
        // Each way was taken often enough for the above to mean something.
        assert!(
            reused > 100 && patched > 500 && built > 50,
            "{reused} reused, {patched} patched, {built} built"
        );
    }

    /// The limits of patching: a missed generation, more changes than are
    /// recorded, and a chain of pins as long as it may be.
    #[test]
    fn a_remap_table_is_built_again_where_patching_ends() {
        let kept = || {
            let mut st = RemapState::default();
            let mut set = Set::default();
            set.map.extend((0..1000).map(|n| (key(n), 0x100)));
            let (t, r) = set.built();
            st.keep(0, &t, &r, true);
            (st, set)
        };
        // As many changes as are recorded are patched in, in any batches.
        let (mut st, mut set) = kept();
        let c: Vec<_> = (0..512).map(|n| (key(n), 0x200)).collect();
        set.change(&mut st, &c[..500]);
        set.change(&mut st, &c[500..]);
        let s = st.serve(set.generation).unwrap();
        assert!(s.patched);
        set.assert_same(&s.table, (0..1000).map(key));
        // One more is not, nor is what comes after it.
        let (mut st, mut set) = kept();
        let c: Vec<_> = (0..513).map(|n| (key(n), 0x200)).collect();
        set.change(&mut st, &c);
        assert!(st.serve(set.generation).is_none());
        set.change(&mut st, &c[..1]);
        assert!(st.serve(set.generation).is_none());
        // Nor what follows a generation nobody recorded.
        let (mut st, mut set) = kept();
        set.generation += 1;
        set.change(&mut st, &c[..1]);
        assert!(st.serve(set.generation).is_none());
        // Each patch pins one snapshot more; after 64 the pins are taken
        // anew, so structures replaced long ago are let go.
        let (mut st, mut set) = kept();
        for depth in 1..=64 {
            set.change(&mut st, &c[..1]);
            assert_eq!(st.serve(set.generation).unwrap().refs.depth, depth);
        }
        set.change(&mut st, &c[..1]);
        assert!(st.serve(set.generation).is_none());
    }
}
