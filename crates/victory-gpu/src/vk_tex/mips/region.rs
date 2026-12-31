//! A region that reads land in, and which of its bytes have landed.

use super::*;

impl Memory {
    pub(super) fn new(len: usize) -> Option<Arc<Memory>> {
        let len = len.max(1).next_multiple_of(4096);
        if tex::mips_gpu_detile_on()
            && let Some(card) = super::super::global().card.get()
            && let Some(block) = card.alloc_mips_block(len)
        {
            REGION_BYTES.fetch_add(block.cap as u64, Relaxed);
            return Some(Arc::new(Memory {
                at: block.ptr,
                len,
                cap: block.cap,
                bda: block.bda,
                slab: Some(block),
            }));
        }
        let cap = class_size(len);
        if let Some((at, real, fitted)) = pool_take(cap) {
            POOL_HITS.fetch_add(1, Relaxed);
            if fitted {
                POOL_FIT_HITS.fetch_add(1, Relaxed);
            }
            REGION_BYTES.fetch_add(real as u64, Relaxed);
            return Some(Arc::new(Memory {
                at,
                len,
                cap: real,
                bda: 0,
                slab: None,
            }));
        }
        POOL_MISSES.fetch_add(1, Relaxed);
        let t = Instant::now();
        let at = os_alloc(cap);
        let ns = t.elapsed().as_nanos() as u64;
        POOL_WINDOW[PW_MISS].fetch_add(1, Relaxed);
        POOL_WINDOW[PW_MISS_NS].fetch_add(ns, Relaxed);
        POOL_WINDOW[PW_MISS_MAX].fetch_max(ns, Relaxed);
        let at = at?;
        REGION_BYTES.fetch_add(cap as u64, Relaxed);
        Some(Arc::new(Memory {
            at,
            len,
            cap,
            bda: 0,
            slab: None,
        }))
    }

    /// The bytes.
    ///
    /// # Safety
    /// No request writes the bytes read meanwhile.
    pub(super) unsafe fn bytes(&self) -> &[u8] {
        // SAFETY: ours, `len` bytes, live while `self` is.
        unsafe { std::slice::from_raw_parts(self.at as *const u8, self.len) }
    }

    /// The bytes, to write.
    ///
    /// # Safety
    /// Nothing else reads or writes them meanwhile.
    #[allow(clippy::mut_from_ref)]
    pub(super) unsafe fn bytes_mut(&self) -> &mut [u8] {
        // SAFETY: the caller's.
        unsafe { std::slice::from_raw_parts_mut(self.at as *mut u8, self.len) }
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        REGION_BYTES.fetch_sub(self.cap as u64, Relaxed);
        if let Some(block) = self.slab.take() {
            if let Some(card) = super::super::global().card.get() {
                card.free_mips_block(block);
            }
            return;
        }
        if pool_give(self.at, self.cap) {
            return;
        }
        let t = Instant::now();
        os_free(self.at, self.cap);
        POOL_WINDOW[PW_FREE].fetch_add(1, Relaxed);
        POOL_WINDOW[PW_FREE_NS].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
    }
}

/// A region in the index: its reads and what of it has landed.
pub(super) struct Landing {
    pub(super) memory: Arc<Memory>,
    pub(super) handle: u64,
    pub(super) change: u64,
    /// Its reads, `[offset, end)` from its start, and whether each has
    /// landed whole.
    pub(super) reads: Vec<(usize, usize, bool)>,
    /// What has landed: disjoint ranges, start to end, those that touch
    /// joined.
    pub(super) landed: BTreeMap<usize, usize>,
    pub(super) failed: bool,
}

/// Adds `[from, to)` to `landed` (disjoint, start to end), joined with those
/// it meets or touches; whether it met bytes landed already.
pub(super) fn cover(landed: &mut BTreeMap<usize, usize>, from: usize, to: usize) -> bool {
    let joined: Vec<(usize, usize)> = landed
        .range(..=to)
        .rev()
        .take_while(|&(_, &end)| end >= from)
        .map(|(&s, &e)| (s, e))
        .collect();
    let (mut start, mut end, mut twice) = (from, to, false);
    for (s, e) in joined {
        landed.remove(&s);
        twice |= s < to && e > from;
        start = start.min(s);
        end = end.max(e);
    }
    landed.insert(start, end);
    twice
}

/// Whether `landed` covers `[from, to)` whole.
pub(super) fn covers(landed: &BTreeMap<usize, usize>, from: usize, to: usize) -> bool {
    from >= to
        || landed
            .range(..=from)
            .next_back()
            .is_some_and(|(_, &end)| end >= to)
}
