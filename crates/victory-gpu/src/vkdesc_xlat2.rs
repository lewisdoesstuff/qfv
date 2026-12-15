//! XLAT-2 (T2.1, `VICTORY_VK_XLAT2=1`): the translated-record cache, one
//! for the process, read without a lock.
//!
//! A view record is `[tag, i, generation]`; what the sync writes for it
//! depends only on that and on the address mapping of the view's title span.
//! So a translation is kept by the record's key (in a dense array indexed by
//! the view table's entry `i` for table entries, in a direct-mapped table for
//! constant and placed views, which are whole in their words) together with
//! the address table's sequence number it was made in. It holds while the
//! key matches and no region of its span changed since
//! (`victory_vk::addr::epoch`), across every thread and every new address
//! snapshot that leaves the span alone (the per-thread `XLAT` dropped all on
//! each).
//!
//! Each entry is a seqlock: readers take no lock and retry nothing (a torn
//! or busy entry is a miss); a writer that finds the entry busy skips it.
//! The dense array grows by chunks that are never moved or freed while the
//! cache lives, so readers never see memory go.

use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering, fence};

/// Payload words per entry (beside the key, sequence number and span).
pub(crate) const WORDS: usize = 3;

/// A value the cache keeps: its title span `(start, len)` and [`WORDS`]
/// words. `pack` refuses a value it can't keep whole.
pub(crate) trait Pack: Copy {
    fn pack(&self) -> Option<(u64, u64, [u64; WORDS])>;
    fn unpack(start: u64, len: u64, words: [u64; WORDS]) -> Option<Self>;
}

/// One entry: 64 bytes, one cache line.
#[repr(C, align(64))]
pub(crate) struct Slot {
    /// Seqlock: odd while a writer is in; 0 never written.
    seq: AtomicU64,
    key: AtomicU64,
    /// The address table's sequence number the value was made in.
    ver: AtomicU64,
    start: AtomicU64,
    len: AtomicU64,
    w: [AtomicU64; WORDS],
}

impl Slot {
    const EMPTY: Slot = Slot {
        seq: AtomicU64::new(0),
        key: AtomicU64::new(0),
        ver: AtomicU64::new(0),
        start: AtomicU64::new(0),
        len: AtomicU64::new(0),
        w: [const { AtomicU64::new(0) }; WORDS],
    };

    /// Raw seqlock read for `key`: returns `(ver, start, len, words)` without
    /// validating or unpacking, so a caller can check multiple payload types
    /// (e.g. `w35::NullXlat` and `Xlat`) in a single seqlock probe.
    #[inline]
    fn read_raw(&self, key: u64) -> Result<(u64, u64, u64, [u64; WORDS]), Why> {
        let s1 = self.seq.load(Ordering::Acquire);
        if s1 == 0 {
            return Err(Why::Absent);
        }
        if s1 & 1 != 0 {
            return Err(Why::Busy);
        }
        let k = self.key.load(Ordering::Relaxed);
        let ver = self.ver.load(Ordering::Relaxed);
        let start = self.start.load(Ordering::Relaxed);
        let len = self.len.load(Ordering::Relaxed);
        let w: [u64; WORDS] = std::array::from_fn(|i| self.w[i].load(Ordering::Relaxed));
        fence(Ordering::Acquire);
        if self.seq.load(Ordering::Relaxed) != s1 {
            return Err(Why::Busy);
        }
        if k != key {
            return Err(Why::Absent);
        }
        Ok((ver, start, len, w))
    }

    /// The value kept for `key`, if one is whole and `valid(start, len, ver)`;
    /// else why not.
    #[inline]
    fn read<V: Pack>(&self, key: u64, valid: impl Fn(u64, u64, u64) -> bool) -> Result<V, Why> {
        let (ver, start, len, w) = self.read_raw(key)?;
        if !valid(start, len, ver) {
            return Err(Why::Stale);
        }
        V::unpack(start, len, w).ok_or(Why::Absent)
    }

    /// Keeps `(start, len, w)` for `key` made at `ver`; false if another
    /// writer is in (nothing waits).
    #[inline]
    fn write(&self, key: u64, ver: u64, start: u64, len: u64, w: [u64; WORDS]) -> bool {
        let s = self.seq.load(Ordering::Relaxed);
        if s & 1 != 0
            || self
                .seq
                .compare_exchange(s, s + 1, Ordering::Acquire, Ordering::Relaxed)
                .is_err()
        {
            return false;
        }
        fence(Ordering::Release);
        self.key.store(key, Ordering::Relaxed);
        self.ver.store(ver, Ordering::Relaxed);
        self.start.store(start, Ordering::Relaxed);
        self.len.store(len, Ordering::Relaxed);
        for (d, v) in self.w.iter().zip(w) {
            d.store(v, Ordering::Relaxed);
        }
        self.seq.store(s + 2, Ordering::Release);
        true
    }
}

/// Entries per chunk of the dense array (256 KiB).
pub(crate) const CHUNK_BITS: u32 = 12;
const CHUNK: usize = 1 << CHUNK_BITS;
/// Chunks at most: entries `0..4M` of the view table.
pub(crate) const MAX_CHUNKS: usize = 1024;
/// Entries of the direct-mapped table (constant and placed views; 8 MiB,
/// Wave H2b: halved collision rate vs 16 bits while fitting cleanly in L3).
pub(crate) const HASHED_BITS: u32 = 17;

/// Why a lookup found nothing to use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Why {
    /// Nothing kept for this key (never filled, or another key's value).
    Absent,
    /// Kept for this key, but its span's address mapping changed since.
    Stale,
    /// A writer was in (or came in during the read).
    Busy,
}

/// Where a record's translation is kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum At {
    /// A view table entry: index `i` of the dense array.
    Dense(u32),
    /// A record whole in its words: the direct-mapped table.
    Hashed,
}

pub(crate) struct DenseXlat {
    chunks: [AtomicPtr<Slot>; MAX_CHUNKS],
    hashed: AtomicPtr<Slot>,
}

impl Default for DenseXlat {
    fn default() -> Self {
        Self::new()
    }
}

/// A chunk of `n` empty entries, leaked (freed by [`DenseXlat`]'s drop).
fn alloc_slots(n: usize) -> *mut Slot {
    let v: Box<[Slot]> = (0..n).map(|_| Slot::EMPTY).collect();
    Box::into_raw(v).cast::<Slot>()
}

/// # Safety
/// `p` came from `alloc_slots(n)` and no one reads it any more.
unsafe fn free_slots(p: *mut Slot, n: usize) {
    // SAFETY: as the caller promises.
    drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, n)) });
}

/// The chunk in `cell`, made (once: a loser of the race frees its own).
fn chunk(cell: &AtomicPtr<Slot>, n: usize, make: bool) -> Option<*mut Slot> {
    let p = cell.load(Ordering::Acquire);
    if !p.is_null() {
        return Some(p);
    }
    if !make {
        return None;
    }
    let mine = alloc_slots(n);
    match cell.compare_exchange(
        std::ptr::null_mut(),
        mine,
        Ordering::AcqRel,
        Ordering::Acquire,
    ) {
        Ok(_) => Some(mine),
        Err(theirs) => {
            // SAFETY: `mine` was never published.
            unsafe { free_slots(mine, n) };
            Some(theirs)
        }
    }
}

#[inline]
fn hashed_at(key: u64) -> usize {
    (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - HASHED_BITS)) as usize
}

impl DenseXlat {
    pub(crate) const fn new() -> Self {
        Self {
            chunks: [const { AtomicPtr::new(std::ptr::null_mut()) }; MAX_CHUNKS],
            hashed: AtomicPtr::new(std::ptr::null_mut()),
        }
    }

    fn slot(&self, at: At, key: u64, make: bool) -> Option<&Slot> {
        let (p, i) = match at {
            At::Dense(i) => {
                let c = (i >> CHUNK_BITS) as usize;
                let p = chunk(self.chunks.get(c)?, CHUNK, make)?;
                (p, i as usize & (CHUNK - 1))
            }
            At::Hashed => (chunk(&self.hashed, 1 << HASHED_BITS, make)?, hashed_at(key)),
        };
        // SAFETY: `p` is a live chunk of at least `i + 1` entries (the dense
        // ones hold CHUNK, the hashed one 1 << HASHED_BITS), never freed
        // while `self` lives.
        Some(unsafe { &*p.add(i) })
    }

    /// vk-desc-micro-opt: a hint that the entry of `key` at `at` is read
    /// soon (the sync, a few records ahead): its line is prefetched. Never
    /// makes a chunk, never faults.
    #[inline(always)]
    pub(crate) fn prefetch(&self, at: At, key: u64) {
        #[cfg(target_arch = "x86_64")]
        if let Some(s) = self.slot(at, key, false) {
            // SAFETY: `prefetcht0` only hints the cache.
            #[allow(unused_unsafe)]
            unsafe {
                std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                    (s as *const Slot).cast::<i8>(),
                );
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = (at, key);
    }

    /// The translation kept for the record of key `key` at `at`, if one is
    /// and `valid(start, len, ver)` holds for it.
    #[cfg(test)]
    pub(crate) fn get<V: Pack>(
        &self,
        at: At,
        key: u64,
        valid: impl Fn(u64, u64, u64) -> bool,
    ) -> Option<V> {
        self.lookup(at, key, valid).ok()
    }

    /// [`get`](Self::get), with why nothing came back.
    #[inline]
    pub(crate) fn lookup<V: Pack>(
        &self,
        at: At,
        key: u64,
        valid: impl Fn(u64, u64, u64) -> bool,
    ) -> Result<V, Why> {
        self.slot(at, key, false)
            .ok_or(Why::Absent)?
            .read(key, valid)
    }

    /// Raw seqlock read of `key` at `at` (`(ver, start, len, words)`): lets the
    /// sync check both `w35::NullXlat` and `Xlat` with one slot lookup and one
    /// seqlock sequence.
    #[inline]
    pub(crate) fn read_raw(&self, at: At, key: u64) -> Result<(u64, u64, u64, [u64; WORDS]), Why> {
        self.slot(at, key, false).ok_or(Why::Absent)?.read_raw(key)
    }

    /// Keeps `v` for the record of key `key` at `at`, made in a table of
    /// sequence `ver`. False: not kept (no room, a writer in, or `v` can't
    /// be packed).
    pub(crate) fn put<V: Pack>(&self, at: At, key: u64, ver: u64, v: &V) -> bool {
        let Some((start, len, w)) = v.pack() else {
            return false;
        };
        let Some(s) = self.slot(at, key, true) else {
            return false;
        };
        s.write(key, ver, start, len, w)
    }
}

impl Drop for DenseXlat {
    fn drop(&mut self) {
        for c in &self.chunks {
            let p = c.swap(std::ptr::null_mut(), Ordering::AcqRel);
            if !p.is_null() {
                // SAFETY: made by `chunk` with CHUNK entries; `&mut self`.
                unsafe { free_slots(p, CHUNK) };
            }
        }
        let p = self.hashed.swap(std::ptr::null_mut(), Ordering::AcqRel);
        if !p.is_null() {
            // SAFETY: as above, with the hashed table's size.
            unsafe { free_slots(p, 1 << HASHED_BITS) };
        }
    }
}

// SAFETY: every field is atomic; the chunks are only freed with `&mut self`.
unsafe impl Sync for DenseXlat {}
// SAFETY: as above.
unsafe impl Send for DenseXlat {}

/// Counters of the 10 s line: `[hits, fills, misses, check_ok, check_bad,
/// bad_cbv, bad_storage, bad_texel, bad_other, miss_absent, miss_stale,
/// miss_busy, miss_gone, unkept_none, unkept_other]`, then the texture
/// cache's (T2.1b) `[hits, fills, stale, gone, busy, refused, unkept,
/// check_ok, check_bad]`.
pub(crate) const N_COUNTS: usize = 24;
pub(crate) static COUNTS: [AtomicU64; N_COUNTS] = [const { AtomicU64::new(0) }; N_COUNTS];
pub(crate) const HITS: usize = 0;
pub(crate) const FILLS: usize = 1;
pub(crate) const MISSES: usize = 2;
pub(crate) const CHECK_OK: usize = 3;
pub(crate) const CHECK_BAD: usize = 4;
/// `CHECK_BAD + 1 + n`: mismatches by the cached descriptor's kind
/// (0 constant, 1 storage, 2 texel, 3 none from the full path).
pub(crate) const BAD_BY_KIND: usize = 5;
/// `MISS_BY_WHY + n`: misses by [`Why`] (0 absent, 1 stale, 2 busy), and
/// (3) a kept value for a record that no longer names its view.
pub(crate) const MISS_BY_WHY: usize = 9;
pub(crate) const MISS_GONE: usize = MISS_BY_WHY + 3;
/// A full-path outcome that wasn't kept: no buffer descriptor (an image,
/// a null, a refusal), or not keepable (span too wide, the table moved
/// during the resolve, record gone, entry busy, past the array).
pub(crate) const UNKEPT_NONE: usize = 13;
pub(crate) const UNKEPT_OTHER: usize = 14;
/// T2.1b, texture views (their own cache, entries only): written from what
/// was kept. Not in `hits`; `misses` counts the records that took the full
/// path after both caches were asked.
pub(crate) const TEX_HITS: usize = 15;
/// Texture outcomes kept (not in `unkept`).
pub(crate) const TEX_FILLS: usize = 16;
/// A kept texture whose key now has another texture (or none), or whose
/// texture was swapped or is on another image: the full path writes it.
pub(crate) const TEX_STALE: usize = 17;
/// A kept texture whose record no longer names its view.
pub(crate) const TEX_GONE: usize = 18;
/// The texture entry had a writer in.
pub(crate) const TEX_BUSY: usize = 19;
/// The heap refused the kept descriptor.
pub(crate) const TEX_REFUSED: usize = 20;
/// A texture view's full-path outcome that wasn't kept (a placed view, a
/// twin, the texture swapped during the write, a null; also in
/// `unkept_none`).
pub(crate) const TEX_UNKEPT: usize = 21;
/// Texture hits the checker took: equal to the full path's (descriptor
/// bytes, image, texture id and swaps, resource, kind byte, slot's texture),
/// and not (also in `check_bad`).
pub(crate) const TEX_CHECK_OK: usize = 22;
pub(crate) const TEX_CHECK_BAD: usize = 23;

impl Why {
    /// Its counter in [`COUNTS`].
    pub(crate) fn counter(self) -> usize {
        MISS_BY_WHY
            + match self {
                Why::Absent => 0,
                Why::Stale => 1,
                Why::Busy => 2,
            }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct V {
        start: u64,
        len: u64,
        a: u64,
        b: u64,
        c: u64,
    }

    impl Pack for V {
        fn pack(&self) -> Option<(u64, u64, [u64; WORDS])> {
            // The torn-read check below: `b` and `c` are always `!a`, `a+1`.
            Some((self.start, self.len, [self.a, self.b, self.c]))
        }
        fn unpack(start: u64, len: u64, w: [u64; WORDS]) -> Option<Self> {
            Some(V {
                start,
                len,
                a: w[0],
                b: w[1],
                c: w[2],
            })
        }
    }

    fn v(n: u64) -> V {
        V {
            start: 0x1_0000_0000 + n * 0x100,
            len: 0x100,
            a: n,
            b: !n,
            c: n.wrapping_add(1),
        }
    }

    const ANY: fn(u64, u64, u64) -> bool = |_, _, _| true;

    // A kept value comes back for its key (generation) only: another
    // generation of the entry, or another entry, misses.
    #[test]
    fn vk_cpu_xlat2_keeps_by_entry_and_generation() {
        let c = DenseXlat::new();
        let key = |i: u32, generation: u32| u64::from(generation) << 32 | u64::from(i);
        assert_eq!(c.get::<V>(At::Dense(5), key(5, 1), ANY), None, "empty");
        assert!(c.put(At::Dense(5), key(5, 1), 10, &v(1)));
        assert_eq!(c.get(At::Dense(5), key(5, 1), ANY), Some(v(1)));
        assert_eq!(
            c.get::<V>(At::Dense(5), key(5, 2), ANY),
            None,
            "new generation"
        );
        assert_eq!(
            c.get::<V>(At::Dense(6), key(6, 1), ANY),
            None,
            "other entry"
        );
        // The entry's next generation takes its place.
        assert!(c.put(At::Dense(5), key(5, 2), 10, &v(2)));
        assert_eq!(c.get::<V>(At::Dense(5), key(5, 1), ANY), None);
        assert_eq!(c.get(At::Dense(5), key(5, 2), ANY), Some(v(2)));
        // Far entries grow the array by chunks; past its end nothing is kept.
        let far = (MAX_CHUNKS as u32 - 1) << CHUNK_BITS | 7;
        assert!(c.put(At::Dense(far), key(far, 1), 10, &v(3)));
        assert_eq!(c.get(At::Dense(far), key(far, 1), ANY), Some(v(3)));
        let past = (MAX_CHUNKS as u32) << CHUNK_BITS;
        assert!(!c.put(At::Dense(past), key(past, 1), 10, &v(3)));
        assert_eq!(c.get::<V>(At::Dense(past), key(past, 1), ANY), None);
        // Hashed records: the whole key must match.
        assert!(c.put(At::Hashed, 0xC0FF_EE00_1234, 10, &v(4)));
        assert_eq!(c.get(At::Hashed, 0xC0FF_EE00_1234, ANY), Some(v(4)));
        assert_eq!(c.get::<V>(At::Hashed, 0xC0FF_EE00_1235, ANY), None);
    }

    // Validity sees the span and sequence number the value was made with;
    // with the address epochs, a change of the span's regions after the
    // value was made drops it, and one elsewhere doesn't.
    #[test]
    fn vk_cpu_xlat2_region_epochs_drop_only_changed_spans() {
        use victory_vk::addr::epoch::Epochs;
        let e = Box::new(Epochs::new());
        let c = DenseXlat::new();
        let valid = |s, l, ver| e.unchanged(s, l, ver);
        let a = v(1); // 0x1_0000_0100..
        let far = V {
            start: 0x2_0000_0000,
            ..v(2)
        };
        assert!(c.put(At::Dense(1), 1, 10, &a));
        assert!(c.put(At::Dense(2), 2, 10, &far));
        assert_eq!(c.get(At::Dense(1), 1, valid), Some(a));
        // A change elsewhere at 11 (another 64 KiB region).
        e.bump(0x3_0000_0000, 0x3_0001_0000, 11);
        assert_eq!(c.get(At::Dense(1), 1, valid), Some(a));
        assert_eq!(c.get(At::Dense(2), 2, valid), Some(far));
        // A change of `a`'s region at 12: `a` goes, `far` stays.
        e.bump(0x1_0000_0000, 0x1_0000_0010, 12);
        assert_eq!(c.get::<V>(At::Dense(1), 1, valid), None);
        assert_eq!(c.get(At::Dense(2), 2, valid), Some(far));
        // Made again in the newer table (12), it holds.
        assert!(c.put(At::Dense(1), 1, 12, &a));
        assert_eq!(c.get(At::Dense(1), 1, valid), Some(a));
        // Made in an older table than the change: never holds.
        assert!(c.put(At::Dense(1), 1, 11, &a));
        assert_eq!(c.get::<V>(At::Dense(1), 1, valid), None);
        // A floor drops everything made before it.
        assert!(c.put(At::Dense(1), 1, 12, &a));
        e.raise_floor(13);
        assert_eq!(c.get::<V>(At::Dense(1), 1, valid), None);
        assert_eq!(c.get::<V>(At::Dense(2), 2, valid), None);
    }

    // Many readers and writers on few entries: a read is whole (never a
    // mix of two writes) and for its own key.
    #[test]
    fn vk_cpu_xlat2_concurrent_readers_see_whole_values() {
        let c = std::sync::Arc::new(DenseXlat::new());
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut writers = Vec::new();
        for t in 0..3u64 {
            let (c, stop) = (c.clone(), stop.clone());
            writers.push(std::thread::spawn(move || {
                let mut n = t;
                while !stop.load(Ordering::Relaxed) {
                    let i = (n % 4) as u32;
                    // The key carries the value: a read must match it.
                    c.put(At::Dense(i), n << 8 | u64::from(i), 1, &v(n));
                    c.put(At::Hashed, n << 8 | 0xFF, 1, &v(n));
                    n += 3;
                }
            }));
        }
        let mut readers = Vec::new();
        for _ in 0..3 {
            let (c, stop) = (c.clone(), stop.clone());
            readers.push(std::thread::spawn(move || {
                let mut seen = 0u64;
                for round in 0..400_000u64 {
                    let i = (round % 4) as u32;
                    for n in [round, round + 1, round + 2] {
                        if let Some(x) = c.get::<V>(At::Dense(i), n << 8 | u64::from(i), ANY) {
                            assert_eq!(x, v(n), "whole and own");
                            seen += 1;
                        }
                        if let Some(x) = c.get::<V>(At::Hashed, n << 8 | 0xFF, ANY) {
                            assert_eq!(x, v(n), "whole and own (hashed)");
                            seen += 1;
                        }
                    }
                }
                stop.store(true, Ordering::Relaxed);
                seen
            }));
        }
        let seen: u64 = readers.into_iter().map(|r| r.join().unwrap()).sum();
        for w in writers {
            w.join().unwrap();
        }
        // Not asserted > 0 (scheduling), but the check above ran on each.
        let _ = seen;
    }

    // The miss meter's reasons: nothing kept (or another key's value), a
    // kept value whose span changed, a writer in.
    #[test]
    fn vk_cpu_xlat2_lookup_says_why_it_missed() {
        let c = DenseXlat::new();
        assert_eq!(c.lookup::<V>(At::Dense(3), 3, ANY), Err(Why::Absent));
        assert_eq!(c.lookup::<V>(At::Hashed, 3, ANY), Err(Why::Absent));
        assert!(c.put(At::Dense(3), 3, 7, &v(1)));
        assert_eq!(c.lookup(At::Dense(3), 3, ANY), Ok(v(1)));
        assert_eq!(c.lookup::<V>(At::Dense(3), 4, ANY), Err(Why::Absent));
        let newer = |_, _, ver: u64| ver >= 8;
        assert_eq!(c.lookup::<V>(At::Dense(3), 3, newer), Err(Why::Stale));
        let s = c.slot(At::Dense(3), 3, false).unwrap();
        let seq = s.seq.load(Ordering::Relaxed);
        s.seq.store(seq + 1, Ordering::Relaxed);
        assert_eq!(c.lookup::<V>(At::Dense(3), 3, ANY), Err(Why::Busy));
        s.seq.store(seq, Ordering::Relaxed);
        assert_eq!(Why::Absent.counter(), MISS_BY_WHY);
        assert_eq!(Why::Busy.counter(), MISS_GONE - 1);
        assert!(UNKEPT_OTHER < N_COUNTS);
    }

    // A writer that finds an entry busy skips it rather than wait.
    #[test]
    fn vk_cpu_xlat2_busy_entry_is_skipped_and_reads_miss() {
        let c = DenseXlat::new();
        assert!(c.put(At::Dense(0), 1, 1, &v(1)));
        let s = c.slot(At::Dense(0), 1, false).unwrap();
        let seq = s.seq.load(Ordering::Relaxed);
        s.seq.store(seq + 1, Ordering::Relaxed); // a writer "in"
        assert!(!c.put(At::Dense(0), 1, 1, &v(2)));
        assert_eq!(c.get::<V>(At::Dense(0), 1, ANY), None, "busy reads miss");
        s.seq.store(seq, Ordering::Relaxed);
        assert_eq!(c.get(At::Dense(0), 1, ANY), Some(v(1)));
    }
}
