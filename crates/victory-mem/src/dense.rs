//! A lock-free table of atomics indexed directly by a dense id
//! (vk-note-use-lockfree, uProf 1737).
//!
//! Texture ids start at 1, grow by one per texture and are never reused, so
//! a per-id word needs no hash: the id is the index. The table is split into
//! fixed chunks of [`CHUNK`] entries. A chunk is allocated (zeroed) on the
//! first write into it and lives as long as the table, so a reader never
//! sees one freed. Up to [`MAX_CHUNKS`] chunks: ids at or past [`CAP`] have
//! no entry ([`DenseAtomic::entry`] returns `None`) and callers keep a
//! fallback for them.
//!
//! Cost: one pointer load (8 KiB of chunk pointers, read-mostly) and the
//! entry's own line. No lock, no hash, no thread-local cache to thrash.

use std::marker::PhantomData;
use std::ptr;
use std::sync::atomic::{AtomicPtr, Ordering};

/// Bits of an id that index within a chunk.
pub const CHUNK_BITS: u32 = 12;
/// Entries per chunk.
pub const CHUNK: usize = 1 << CHUNK_BITS;
/// Chunk pointers (8 KiB).
pub const MAX_CHUNKS: usize = 1024;
/// Ids below this have an entry: 4,194,304.
pub const CAP: u64 = (CHUNK * MAX_CHUNKS) as u64;

/// A per-id atomic, zero until first written. `A` is an atomic integer type
/// (zero is its `Default`).
pub struct DenseAtomic<A: Default + 'static> {
    chunks: [AtomicPtr<A>; MAX_CHUNKS],
    _own: PhantomData<Box<[A]>>,
}

// SAFETY: the chunks hold atomics only (`A: Sync`), are written through
// shared references, and are freed only in `Drop` (exclusive access).
unsafe impl<A: Default + Sync + Send + 'static> Sync for DenseAtomic<A> {}
unsafe impl<A: Default + Sync + Send + 'static> Send for DenseAtomic<A> {}

impl<A: Default + 'static> DenseAtomic<A> {
    /// An empty table (no chunk allocated). `const`, so it can be a static.
    pub const fn new() -> Self {
        DenseAtomic {
            chunks: [const { AtomicPtr::new(ptr::null_mut()) }; MAX_CHUNKS],
            _own: PhantomData,
        }
    }

    #[inline]
    fn split(id: u64) -> Option<(usize, usize)> {
        if id >= CAP {
            return None;
        }
        Some(((id >> CHUNK_BITS) as usize, (id as usize) & (CHUNK - 1)))
    }

    /// `id`'s entry if its chunk exists (never allocates): `None` for an id
    /// never written (it reads as zero) or at or past [`CAP`].
    #[inline]
    pub fn get(&self, id: u64) -> Option<&A> {
        let (c, i) = Self::split(id)?;
        let p = self.chunks[c].load(Ordering::Acquire);
        if p.is_null() {
            return None;
        }
        // SAFETY: a published chunk holds `CHUNK` initialised entries and is
        // never freed while `self` lives; `i < CHUNK`.
        Some(unsafe { &*p.add(i) })
    }

    /// `id`'s entry, allocating its chunk on first use. `None` only at or
    /// past [`CAP`].
    #[inline]
    pub fn entry(&self, id: u64) -> Option<&A> {
        let (c, i) = Self::split(id)?;
        let mut p = self.chunks[c].load(Ordering::Acquire);
        if p.is_null() {
            p = self.alloc(c);
        }
        // SAFETY: as in `get`.
        Some(unsafe { &*p.add(i) })
    }

    #[cold]
    #[inline(never)]
    fn alloc(&self, c: usize) -> *mut A {
        let fresh: Box<[A]> = (0..CHUNK).map(|_| A::default()).collect();
        let fresh = Box::into_raw(fresh) as *mut A;
        match self.chunks[c].compare_exchange(
            ptr::null_mut(),
            fresh,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => fresh,
            Err(won) => {
                // Another thread published first: ours was never seen.
                // SAFETY: `fresh` came from `Box::into_raw` of a CHUNK slice
                // just above and was never shared.
                drop(unsafe { Box::from_raw(ptr::slice_from_raw_parts_mut(fresh, CHUNK)) });
                won
            }
        }
    }

    /// Chunks allocated (for tests and the counters).
    pub fn chunks_allocated(&self) -> usize {
        self.chunks
            .iter()
            .filter(|c| !c.load(Ordering::Relaxed).is_null())
            .count()
    }
}

impl<A: Default + 'static> Default for DenseAtomic<A> {
    fn default() -> Self {
        Self::new()
    }
}

impl<A: Default + 'static> Drop for DenseAtomic<A> {
    fn drop(&mut self) {
        for c in &mut self.chunks {
            let p = *c.get_mut();
            if !p.is_null() {
                // SAFETY: published by `alloc` from a CHUNK-long boxed slice;
                // `&mut self`: no reader is left.
                drop(unsafe { Box::from_raw(ptr::slice_from_raw_parts_mut(p, CHUNK)) });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU16, AtomicU32};

    #[test]
    fn entries_start_at_zero_and_chunks_come_on_demand() {
        let t: DenseAtomic<AtomicU32> = DenseAtomic::new();
        assert_eq!(t.chunks_allocated(), 0);
        assert!(t.get(5).is_none(), "never written: no chunk");
        t.entry(5).unwrap().store(7, Ordering::Relaxed);
        assert_eq!(t.get(5).unwrap().load(Ordering::Relaxed), 7);
        assert_eq!(t.get(6).unwrap().load(Ordering::Relaxed), 0);
        assert_eq!(t.chunks_allocated(), 1);
        // A high id: its own chunk, the low one untouched.
        let hi = 262_143u64 + 12_345;
        t.entry(hi).unwrap().store(9, Ordering::Relaxed);
        assert_eq!(t.get(hi).unwrap().load(Ordering::Relaxed), 9);
        assert_eq!(t.get(5).unwrap().load(Ordering::Relaxed), 7);
        assert_eq!(t.chunks_allocated(), 2);
        // The last id of the table, and past it.
        t.entry(CAP - 1).unwrap().store(1, Ordering::Relaxed);
        assert!(t.entry(CAP).is_none());
        assert!(t.get(CAP).is_none());
        assert!(t.entry(u64::MAX).is_none());
    }

    #[test]
    fn a_static_table_and_racing_first_writes_into_one_chunk() {
        static T: DenseAtomic<AtomicU16> = DenseAtomic::new();
        let threads: Vec<_> = (0..8u64)
            .map(|k| {
                std::thread::spawn(move || {
                    for i in 0..CHUNK as u64 / 8 {
                        let id = 3 * CHUNK as u64 + i * 8 + k;
                        T.entry(id).unwrap().store(k as u16 + 1, Ordering::Relaxed);
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        // Every write landed in the one chunk that won.
        for i in 0..CHUNK as u64 {
            let id = 3 * CHUNK as u64 + i;
            assert_eq!(
                T.get(id).unwrap().load(Ordering::Relaxed),
                (i % 8) as u16 + 1
            );
        }
    }
}
