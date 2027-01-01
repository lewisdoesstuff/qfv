//! Copies of BLASes into better places (compaction, defragmentation): recorded
//! with one list, taken over by the map once that list has run.
//!
//! The map changes when a list is recorded, and lists are recorded in another
//! order than they are submitted. A copy the map named at once could be read
//! by a list that runs before the copy does, and a copy of a structure whose
//! build is only recorded reads one the card has not built. So a copy is made
//! only of a structure all of whose writes have run ([`rt::Writes::stamp`]),
//! and [`VkRtManager::finish_moves`] switches the map to it only when the
//! card has made it and nothing was recorded to write the original since.

use super::*;

/// A structure left alone this many frames may be moved by the defrag: one
/// the title refits every frame is never caught between two refits.
const MOVE_IDLE_FRAMES: u64 = 60;
/// Frames between the times the pins of replaced BLASes are taken anew.
const UNPIN_FRAMES: u64 = 120;

/// One recorded copy of the BLAS at `va`.
pub(super) struct Move {
    pub va: u64,
    pub src: Arc<Owned>,
    pub dst: Arc<Owned>,
    /// [`rt::Writes::stamp`] of `src` when the copy was recorded.
    pub stamp: u64,
    /// A compaction (else the defrag's clone).
    pub compaction: bool,
}

impl VkRtManager {
    /// After an op that wrote structures or copied some: the mark that says
    /// the card has run the recording (one a recording).
    pub(super) fn mark_ran(
        &self,
        cb: vk::CommandBuffer,
        scratch: &mut BuildScratch,
        keep: &RtKeep,
    ) {
        let lock =
            |m: &Mutex<Vec<Arc<Owned>>>| !m.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
        let mut mark = keep.ran_mark.lock().unwrap_or_else(|e| e.into_inner());
        if *mark != 0
            || !(lock(&keep.wrote)
                || !keep
                    .moves
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .is_empty())
        {
            return;
        }
        // Without one, what it wrote never moves and its copies are dropped.
        if let Ok(p) = rt::record_ran_mark(&self.b.dev, cb, scratch) {
            *mark = p;
        }
    }

    /// `moves` of a recording that is done with (`ran`: the card ran it).
    /// The map takes each copy whose original is still there and unwritten
    /// since; the original goes after the grace. The other copies are
    /// dropped.
    pub(super) fn finish_moves(&self, moves: Vec<Move>, ran: bool) {
        if moves.is_empty() {
            return;
        }
        let mut olds = Vec::new();
        let (mut compacted, mut saved, mut defragged) = (0u64, 0u64, 0u64);
        if ran {
            let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
            let mut deltas = Vec::with_capacity(moves.len());
            for m in &moves {
                let Some(e) = map.get_mut(&m.va).filter(|e| {
                    e.kind == AsKind::Blas
                        && !e.aliased
                        && Arc::ptr_eq(&e.accel, &m.src)
                        && m.src.writes.stamp() == Some(m.stamp)
                }) else {
                    MOVES_DROPPED.fetch_add(1, Ordering::Relaxed);
                    continue;
                };
                // The copy is a structure all of whose writes have run.
                m.dst.writes.note_recorded(crate::frame::current());
                m.dst.writes.note_ran();
                olds.push(std::mem::replace(&mut e.accel, m.dst.clone()));
                deltas.push((m.va, m.dst.address(), m.dst.clone()));
                if m.compaction {
                    compacted += 1;
                    saved += m.src.size().saturating_sub(m.dst.size());
                } else {
                    defragged += 1;
                }
            }
            if !deltas.is_empty() {
                let new_gen = self.blas_gen.fetch_add(1, Ordering::Release) + 1;
                let mut st = self.remap_cache.lock().unwrap_or_else(|e| e.into_inner());
                st.record_blas_deltas(new_gen, deltas.into_iter());
            }
        }
        for m in moves {
            m.src.writes.release();
        }
        for old in olds {
            self.defer_accel(Some(old));
        }
        if compacted > 0 {
            rt10(R_COMPACT_DONE, compacted);
            rt10(R_COMPACT_SAVED_B, saved);
            COMPACT_SAVED_TOTAL.fetch_add(saved, Ordering::Relaxed);
        }
        DEFRAG_SWAPPED.fetch_add(defragged, Ordering::Relaxed);
    }

    /// The defrag (`VICTORY_VK_RT_DEFRAG`, on; `rt::defrag_on`): at the pace
    /// [`rt::defrag_pace`] sets, the BLASes of the slabs [`rt::defrag_plan`]
    /// names are cloned into fuller slabs. The map takes the clones once the
    /// card has made them ([`Self::finish_moves`]). `share`: at most so much.
    /// Whether it recorded any.
    pub(super) fn drain_defrag_batch(
        &self,
        cb: vk::CommandBuffer,
        keep: &RtKeep,
        share: Option<upkeep::Share>,
    ) -> bool {
        let base = rt::defrag_base();
        let now = crate::frame::current();
        if !self.defrag_due(now) {
            return false;
        }
        let last = self.last_defrag_frame.load(Ordering::Relaxed);
        let fills = rt::slab_fills(&self.b.dev);
        let (held, used) = fills
            .iter()
            .fold((0, 0), |(c, u), s| (c + s.cap, u + s.used));
        let pressure = victory_vk::mem::vram_pressure();
        let Some(mut pace) = rt::defrag_pace(held, used, pressure, base) else {
            return false;
        };
        if now.saturating_sub(last) < pace.every
            || self
                .last_defrag_frame
                .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
                .is_err()
        {
            return false;
        }
        if let Some(share) = share {
            pace.moves = pace.moves.min(share.copies);
            pace.bytes = pace.bytes.min(share.bytes);
        }
        self.unpin_replaced(now);
        // What can move now, and how much of each slab that is.
        let mut movable: HashMap<u64, u64> = HashMap::new();
        let mut found: Vec<(u64, u64, u64)> = Vec::new();
        {
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            for (&va, e) in map.iter() {
                if e.movable(now)
                    && let Some((slab, len)) = e.accel.accel().and_then(rt::Accel::slab_use)
                {
                    *movable.entry(slab).or_default() += len;
                    found.push((va, slab, len));
                }
            }
        }
        let victims = rt::defrag_plan(&fills, &movable, pace.fill_pm, pace.victims);
        rt::slabs_mark(&self.b.dev, &victims, pressure);
        if victims.is_empty() {
            // Nothing to gain now: look again at the trickle's pace.
            self.last_defrag_frame
                .store(now + base.every - pace.every, Ordering::Relaxed);
            return false;
        }
        // Slab by slab, so that a pass cut short empties whole ones.
        found.retain(|(_, slab, _)| victims.contains(slab));
        found.sort_by_key(|(_, slab, _)| victims.iter().position(|v| v == slab));
        let mut live: Vec<(u64, Arc<Owned>, u64)> = Vec::new();
        {
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            let mut bytes = 0u64;
            for (va, _, len) in found {
                if live.len() >= pace.moves || bytes >= pace.bytes {
                    break;
                }
                if let Some(e) = map.get(&va)
                    && e.movable(now)
                    && e.accel.writes.take()
                {
                    match e.accel.writes.begin_copy() {
                        Some(stamp) => {
                            bytes += len;
                            live.push((va, e.accel.clone(), stamp));
                        }
                        None => e.accel.writes.release(),
                    }
                }
            }
        }
        let srcs: Vec<&rt::Accel> = live.iter().filter_map(|(_, o, _)| o.accel()).collect();
        // `movable` takes only what has storage.
        debug_assert_eq!(srcs.len(), live.len());
        let dests = rt::clone_blas_batch(&self.b.dev, cb, &srcs, &victims);
        drop(srcs);
        let dests = match dests {
            Ok(d) if d.len() == live.len() => d,
            _ => {
                for (_, src, _) in live {
                    src.writes.release();
                }
                return false;
            }
        };
        let any = dests.iter().any(Option::is_some);
        let mut moves = keep.moves.lock().unwrap_or_else(|e| e.into_inner());
        for ((va, src, stamp), dst) in live.into_iter().zip(dests) {
            match dst {
                Some(dst) => moves.push(Move {
                    va,
                    src,
                    dst: Owned::new(self.b, dst),
                    stamp,
                    compaction: false,
                }),
                None => src.writes.release(),
            }
        }
        any
    }

    /// Whether a defrag pass could run in frame `now` by its fastest pace.
    pub(super) fn defrag_due(&self, now: u64) -> bool {
        let last = self.last_defrag_frame.load(Ordering::Relaxed);
        let least = (rt::defrag_base().every / rt::BURST).max(1);
        upkeep::allow_defrag(&self.b.dev) && now.saturating_sub(last) >= least
    }

    /// The kept remap table pins every BLAS it ever named since it was last
    /// made whole (`RefSnap`'s chain): now and then it is let go, so that
    /// replaced and evicted BLASes leave their slabs even while the title
    /// builds little. The next TLAS build makes it from the map.
    fn unpin_replaced(&self, now: u64) {
        let last = self.last_unpin_frame.load(Ordering::Relaxed);
        if now.saturating_sub(last) < UNPIN_FRAMES
            || self
                .last_unpin_frame
                .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
                .is_err()
        {
            return;
        }
        let old = {
            let mut st = self.remap_cache.lock().unwrap_or_else(|e| e.into_inner());
            if !st.cache.as_ref().is_some_and(|c| c.refs.chained()) {
                return;
            }
            st.clear_pending();
            st.cache.take()
        };
        // Thousands of `Arc`s: not on the recording thread.
        victory_vk::w36::drop_later(old);
    }
}

impl Entry {
    /// Whether the defrag may copy this structure in frame `now`: a BLAS of
    /// one address, every recorded write of it run, left alone for a while,
    /// and no other copy or compacted-size query under way.
    fn movable(&self, now: u64) -> bool {
        let w = &self.accel.writes;
        self.kind == AsKind::Blas
            && !self.aliased
            && !w.taken()
            && w.stamp().is_some()
            && w.idle(now) >= MOVE_IDLE_FRAMES
    }
}

#[cfg(test)]
mod tests;
