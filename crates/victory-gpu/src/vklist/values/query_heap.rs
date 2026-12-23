//! The card's side of a title query heap: a pool per kind, made when first
//! used, and which queries have ended.

use super::*;

/// Timestamp ticks per second of a card whose timestamps are `period_ns`
/// nanoseconds apart; `None` for a period that is not a positive number.
pub(crate) fn ticks_per_second(period_ns: f64) -> Option<u64> {
    (period_ns.is_finite() && period_ns > 0.0).then(|| (1e9 / period_ns).round() as u64)
}

/// The kind of pool a query type uses: occlusion and binary occlusion share
/// one, timestamps have their own; pipeline statistics and other types have
/// none (zeros).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Family {
    Occlusion,
    Timestamp,
}

pub(crate) fn family(query_type: u32) -> Option<Family> {
    match query_type {
        0 | 1 => Some(Family::Occlusion),
        TIMESTAMP => Some(Family::Timestamp),
        _ => None,
    }
}

/// `[first, first + count)` as maximal runs `(first, count, ended)` of queries
/// that are all ended or all not.
pub(crate) fn runs(ended: impl Fn(u32) -> bool, first: u32, count: u32) -> Vec<(u32, u32, bool)> {
    let mut out: Vec<(u32, u32, bool)> = Vec::new();
    for i in first..first.saturating_add(count) {
        let e = ended(i);
        match out.last_mut() {
            Some((_, n, was)) if *was == e => *n += 1,
            _ => out.push((i, 1, e)),
        }
    }
    out
}

// ---- query heaps ---------------------------------------------------------

/// The vk side of a title's query heap.
pub(crate) struct Heap {
    pub(super) b: &'static Backend,
    pub(super) count: u32,
    /// The pool, made at the first use by query type (`None` inside: the card
    /// refused it).
    pub(super) pool: OnceLock<Option<(Family, QueryHeap)>>,
    /// Queries a recording has ended, a bit each: only these have a result to
    /// copy (a copy waits for availability, and an unwritten query never gets
    /// one).
    pub(super) ended: Mutex<Vec<u64>>,
}

/// The vk side of a query heap of `count` queries, when the title's calls go
/// to the vk backend.
pub(crate) fn new_heap(count: u32) -> Option<Heap> {
    let b = active()?;
    Some(Heap {
        b,
        count,
        pool: OnceLock::new(),
        ended: Mutex::new(vec![0; (count as usize).div_ceil(64)]),
    })
}

impl Heap {
    /// The pool of query type `query_type`; `None` for a type without one, for
    /// a heap already used as another family, or for a pool the card refused.
    pub(super) fn pool(&self, query_type: u32) -> Option<&QueryHeap> {
        let fam = family(query_type)?;
        let built = self.pool.get_or_init(|| {
            let kind = match fam {
                Family::Occlusion => QueryKind::Occlusion,
                Family::Timestamp => QueryKind::Timestamp,
            };
            match QueryHeap::new(&self.b.dev, kind, self.count) {
                Ok(h) => {
                    // Every query available before any list uses the pool
                    // (`QueryHeap::record_prime`: a resolve of a query the
                    // card never ran reads 0 instead of hanging the card).
                    let primed = self.b.submit.handle().run_item(
                        QueueKind::Graphics,
                        GpuEpoch::default(),
                        &mut |_, cb| h.record_prime(&self.b.dev, cb),
                    );
                    if let Err(e) = primed {
                        bad(C::HeapRefused, &e.to_string());
                    }
                    Some((fam, h))
                }
                Err(e) => {
                    bad(C::HeapRefused, &e.to_string());
                    None
                }
            }
        });
        built
            .as_ref()
            .filter(|(f, _)| *f == fam)
            .map(|(_, heap)| heap)
    }

    pub(super) fn mark_ended(&self, index: u32) {
        let mut bits = self.ended.lock().unwrap_or_else(|e| e.into_inner());
        set_bit(&mut bits, index, true);
    }

    /// A query a recording skipped (begun inside another): an end of an
    /// earlier frame no longer counts, or its stale pool result would resolve.
    pub(super) fn clear_ended(&self, index: u32) {
        let mut bits = self.ended.lock().unwrap_or_else(|e| e.into_inner());
        set_bit(&mut bits, index, false);
    }

    pub(super) fn is_ended(&self, index: u32) -> bool {
        let bits = self.ended.lock().unwrap_or_else(|e| e.into_inner());
        get_bit(&bits, index)
    }

    /// Whether the heap's pool was made for a family other than `fam` (a
    /// heap of another kind); no pool is made here.
    pub(super) fn other_family(&self, fam: Family) -> bool {
        matches!(self.pool.get(), Some(Some((f, _))) if *f != fam)
    }
}

pub(super) fn set_bit(bits: &mut [u64], index: u32, on: bool) {
    if let Some(word) = bits.get_mut(index as usize / 64) {
        let mask = 1 << (index % 64);
        if on {
            *word |= mask;
        } else {
            *word &= !mask;
        }
    }
}

pub(super) fn get_bit(bits: &[u64], index: u32) -> bool {
    bits.get(index as usize / 64)
        .is_some_and(|w| w & 1 << (index % 64) != 0)
}

impl Drop for Heap {
    /// The title's last reference: the pool goes once every queue has passed
    /// what was submitted so far.
    fn drop(&mut self) {
        if let Some(Some((_, heap))) = self.pool.take() {
            let dev = self.b.dev.clone();
            let after = self.b.submit.handle().submitted();
            self.b
                .submit
                .retire()
                .after(after, Box::new(move || heap.destroy(&dev)));
        }
    }
}
