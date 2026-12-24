//! What a recording keeps for its builds until it has run, and the stock its
//! scratch goes back to.

use super::*;

/// What one recording keeps for its builds: their scratch and the
/// structures they write or name, until the list has run its last
/// execution (it goes with the `Executable`).
pub(crate) struct RtKeep {
    pub(super) b: &'static Backend,
    pub(super) scratch: Mutex<Option<BuildScratch>>,
    pub(super) held: Mutex<Vec<Arc<Owned>>>,
    /// The BLAS sets the TLASes this recording rebuilds in place named
    /// before (`Owned::swap_refs`).
    pub(super) held_refs: Mutex<Vec<Arc<RefSnap>>>,
    /// `(mapped_u64_ptr, u64_word_len)` of host-visible remap tables inside
    /// `self.scratch` to scan for GPU-stamped bit-63 BLAS liveness hits
    /// once the command buffer finishes (in `Drop`, before `scratch` is
    /// reset/returned).
    pub(super) liveness_tables: Mutex<Vec<(usize, usize)>>,
    /// `mapped_u32_ptr` of 16-byte host-visible coherent GPU remap stats
    /// blocks (`[u32; 4]`) inside `self.scratch`, harvested in `Drop`.
    pub(super) remap_stats: Mutex<Vec<usize>>,
    /// Pending compacted-size query results written into `self.scratch`
    /// by `rt::record_compact_size_queries`, harvested in `Drop`.
    pub(super) compact_queries: Mutex<Vec<(rt::CompactQueryPool, usize, Vec<(u64, Arc<Owned>)>)>>,
    /// The BLASes this recording builds ([`rt::Writes`]).
    pub(super) wrote: Mutex<Vec<Arc<Owned>>>,
    /// The copies it makes, for the map once it has run (`moves`).
    pub(super) moves: Mutex<Vec<moves::Move>>,
    /// `rt::record_ran_mark`'s word inside `self.scratch` (0: none): whether
    /// the card ran the recording.
    pub(super) ran_mark: Mutex<usize>,
    /// The kept decoded blocks this recording's builds read
    /// (`decode::DecodeCache`).
    pub(super) decoded: Mutex<Vec<Arc<DecodedBlock>>>,
    /// Wave 16A (audit): the recorder's `work_mark` after the last op
    /// recorded ([`R_OPS_ADJ`]).
    pub(super) last_mark: Mutex<Option<(usize, u32)>>,
}

impl RtKeep {
    pub(crate) fn new(b: &'static Backend) -> RtKeep {
        rt10(R_CBS, 1);
        let scratch = manager()
            .map(|m| m.take_scratch())
            .unwrap_or_else(|| BuildScratch::new(&b.dev));
        RtKeep {
            b,
            scratch: Mutex::new(Some(scratch)),
            held: Mutex::new(Vec::new()),
            held_refs: Mutex::new(Vec::new()),
            liveness_tables: Mutex::new(Vec::new()),
            remap_stats: Mutex::new(Vec::new()),
            compact_queries: Mutex::new(Vec::new()),
            wrote: Mutex::new(Vec::new()),
            moves: Mutex::new(Vec::new()),
            ran_mark: Mutex::new(0),
            decoded: Mutex::new(Vec::new()),
            last_mark: Mutex::new(None),
        }
    }
}

impl Drop for RtKeep {
    fn drop(&mut self) {
        let t0 = std::time::Instant::now();
        self.release();
        // The structures it held go with it (most stay in the map).
        // Wave 36 (W36-4): on the drop thread (`w36::drop_later`): the
        // BLAS sets of rebuilt TLASes are thousands of `Arc`s each, and
        // the last holder of a structure only queues its retirement
        // after what is submitted by then (later is as safe). Off, or
        // when the thread cannot take them: here, in this order.
        let held = std::mem::take(self.held.get_mut().unwrap_or_else(|e| e.into_inner()));
        let held_refs = std::mem::take(self.held_refs.get_mut().unwrap_or_else(|e| e.into_inner()));
        if !held.is_empty() || !held_refs.is_empty() {
            victory_vk::w36::drop_later((held, held_refs));
        }
        // The card is done with them (as with the scratch above).
        self.decoded
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        rt10(R_KEEP_DROP, 1);
        rt10(R_KEEP_DROP_NS, t0.elapsed().as_nanos() as u64);
    }
}

impl RtKeep {
    fn release(&mut self) {
        let tables = std::mem::take(
            self.liveness_tables
                .get_mut()
                .unwrap_or_else(|e| e.into_inner()),
        );
        let stats = std::mem::take(
            self.remap_stats
                .get_mut()
                .unwrap_or_else(|e| e.into_inner()),
        );
        let compact_q = std::mem::take(
            self.compact_queries
                .get_mut()
                .unwrap_or_else(|e| e.into_inner()),
        );
        let wrote = std::mem::take(self.wrote.get_mut().unwrap_or_else(|e| e.into_inner()));
        let moves = std::mem::take(self.moves.get_mut().unwrap_or_else(|e| e.into_inner()));
        let mark = std::mem::take(self.ran_mark.get_mut().unwrap_or_else(|e| e.into_inner()));
        let s = self
            .scratch
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(s) = s {
            // The last holder of the recording: the card is done with it
            // (or never saw it). Harvest GPU-stamped BLAS liveness and
            // remap-miss stats while the scratch mapping is still intact,
            // then return to pool.
            // SAFETY: a mapped, aligned word of `s`, 0 until the card wrote it;
            // the recording is over.
            let ran = mark != 0 && unsafe { (mark as *const u32).read_volatile() } != 0;
            if ran {
                // Before the compacted sizes below are queued: a queued one
                // is of a structure known to be built.
                for o in &wrote {
                    o.writes.note_ran();
                }
            }
            for ptr_usize in stats {
                if ptr_usize == 0 {
                    continue;
                }
                // SAFETY: `ptr_usize` points into `s`'s host-visible
                // coherent memory (16 bytes, 16-aligned), zeroed at record
                // time and complete before `RtKeep::drop`.
                let words = unsafe {
                    std::slice::from_raw_parts(ptr_usize as *const u32, rt::remap::STATS_WORDS)
                };
                let (miss, cleared, null, active) = (
                    u64::from(words[rt::remap::STAT_REMAP_MISS]),
                    u64::from(words[rt::remap::STAT_MASK_CLEARED]),
                    u64::from(words[rt::remap::STAT_REMAP_NULL]),
                    u64::from(words[rt::remap::STAT_ACTIVE_MISS]),
                );
                if miss != 0 {
                    REMAP_STATS[rt::remap::STAT_REMAP_MISS].fetch_add(miss, Ordering::Relaxed);
                    rt10(R_REMAP_MISS, miss);
                }
                if cleared != 0 {
                    REMAP_STATS[rt::remap::STAT_MASK_CLEARED].fetch_add(cleared, Ordering::Relaxed);
                    rt10(R_MASK_CLEARED, cleared);
                }
                if null != 0 {
                    REMAP_STATS[rt::remap::STAT_REMAP_NULL].fetch_add(null, Ordering::Relaxed);
                    rt10(R_REMAP_NULL, null);
                }
                if active != 0 {
                    REMAP_STATS[rt::remap::STAT_ACTIVE_MISS].fetch_add(active, Ordering::Relaxed);
                    rt10(R_ACTIVE_MISS, active);
                }
            }
            if let Some(m) = manager() {
                m.finish_moves(moves, ran);
                if !compact_q.is_empty() {
                    m.harvest_compact_queries(compact_q);
                }
                if !tables.is_empty() {
                    m.harvest_liveness(&tables);
                }
                m.return_scratch(s);
            } else {
                for (pool, _, _) in compact_q {
                    pool.destroy(&self.b.dev);
                }
                s.destroy(&self.b.dev);
            }
        } else {
            for (pool, _, _) in compact_q {
                pool.destroy(&self.b.dev);
            }
        }
    }
}

/// What the card work of one op leaves for the list's recorder.
#[derive(Default)]
pub(crate) struct Executed {
    /// Title ranges the builds read.
    pub named: Vec<Range>,
    /// `(title address, size)` of the postbuild sizes to store.
    pub postbuild: Vec<(u64, u64)>,
}
impl VkRtManager {
    /// Pops a recycled `BuildScratch` from the pool or creates a fresh one.
    fn take_scratch(&self) -> BuildScratch {
        if stock_on() {
            return BuildScratch::with_stock(self.stock.clone());
        }
        let mut pool = self.scratch_pool.lock().unwrap_or_else(|e| e.into_inner());
        pool.pop().unwrap_or_else(|| BuildScratch::new(&self.b.dev))
    }

    /// Returns a completed `BuildScratch` to the pool if within count and
    /// byte caps; oversized spike scratches are freed immediately. One
    /// made with the stock gives its chunks back to it.
    fn return_scratch(&self, mut s: BuildScratch) {
        if s.stocked() {
            s.recycle(&self.b.dev);
            return;
        }
        const MAX_POOLED: usize = 4;
        const MAX_POOLED_BYTES: u64 = 16 << 20;
        let (dev_b, host_b) = s.bytes();
        if dev_b + host_b <= MAX_POOLED_BYTES {
            s.reset();
            let mut pool = self.scratch_pool.lock().unwrap_or_else(|e| e.into_inner());
            if pool.len() < MAX_POOLED {
                pool.push(s);
                return;
            }
        }
        s.destroy(&self.b.dev);
    }
}
