//! XLAT-2 (T2.1): the translated-record cache, one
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
//! snapshot that leaves the span alone (the per-thread cache before it
//! dropped all on each).
//!
//! Each entry is a seqlock: readers take no lock and retry nothing (a torn
//! or busy entry is a miss); a writer that finds the entry busy skips it.
//! The dense array grows by chunks that are never moved or freed while the
//! cache lives, so readers never see memory go.

use std::sync::atomic::{AtomicPtr, AtomicU8, AtomicU64, Ordering, fence};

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
    #[allow(clippy::declare_interior_mutable_const)]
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
/// Entries of the hashed table (constant and placed views; 8 MiB,
/// Wave H2b: halved collision rate vs 16 bits while fitting cleanly in L3).
pub(crate) const HASHED_BITS: u32 = 17;
/// H18b-A ([`xlat2_opt_on`]): the hashed table's ways per set; its sets.
pub(crate) const WAYS: usize = 4;
pub(crate) const SET_BITS: u32 = HASHED_BITS - WAYS.trailing_zeros();

/// H18b-A (`VICTORY_VK_XLAT2_OPT`, default on; `=0`/`off` off): the hashed
/// table is [`WAYS`]-way set-associative in the same 2^17 entries (a key
/// is looked for in its set's ways, filled into its own way, an empty one,
/// or the one made in the oldest address table), and placed buffer views
/// in the transient upload ring are neither looked up nor kept there
/// (`vkdesc`: they take the inline placed path, and evicted world buffers'
/// entries). Off: direct-mapped, every placed view kept, as before.
///
/// Run 2408: 2.3-5.1 M absent misses / 10 s (hit rate 74-80%), mostly in
/// the direct-mapped table.
pub(crate) fn xlat2_opt_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_XLAT2_OPT").map_or(true, |v| !matches!(v.trim(), "0" | "off"))
    })
}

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
    /// H18b-A: the hashed table's ways (1 or [`WAYS`]); 0 until first
    /// read ([`xlat2_opt_on`] decides). Fixed once read.
    ways: AtomicU8,
}

/// What [`DenseXlat::put_at`] did with a value it kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kept {
    /// Into the key's own entry, or an empty one.
    Placed,
    /// Over another key's value (a hashed set's way, or the direct-mapped
    /// entry).
    Evicted,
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

/// H18b-A: the first entry of `key`'s set ([`WAYS`] entries from it).
#[inline]
fn hashed_set_at(key: u64) -> usize {
    ((key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - SET_BITS)) as usize) * WAYS
}

/// A probe of a set: the value for `key` if one way holds it whole; else
/// `Busy` if a way had a writer in, else `Absent`.
#[inline]
fn read_set(set: &[Slot], key: u64) -> Result<(u64, u64, u64, [u64; WORDS]), Why> {
    let mut busy = false;
    for s in set {
        match s.read_raw(key) {
            Ok(r) => return Ok(r),
            Err(Why::Busy) => busy = true,
            Err(_) => {}
        }
    }
    Err(if busy { Why::Busy } else { Why::Absent })
}

/// The way of `set` to keep `key` in: one holding `key` already, else an
/// empty one, else the one made in the oldest address table (the first of
/// those). Whether that way held another key. A heuristic read (no
/// seqlock): the write itself is whole or refused.
#[inline]
fn pick_way(set: &[Slot], key: u64) -> (usize, bool) {
    let mut empty = None;
    let mut oldest = (u64::MAX, 0usize);
    for (i, s) in set.iter().enumerate() {
        let seq = s.seq.load(Ordering::Relaxed);
        if seq == 0 {
            empty.get_or_insert(i);
            continue;
        }
        if s.key.load(Ordering::Relaxed) == key {
            return (i, false);
        }
        let ver = s.ver.load(Ordering::Relaxed);
        if ver < oldest.0 {
            oldest = (ver, i);
        }
    }
    match empty {
        Some(i) => (i, false),
        None => (oldest.1, true),
    }
}

impl DenseXlat {
    pub(crate) const fn new() -> Self {
        Self {
            chunks: [const { AtomicPtr::new(std::ptr::null_mut()) }; MAX_CHUNKS],
            hashed: AtomicPtr::new(std::ptr::null_mut()),
            ways: AtomicU8::new(0),
        }
    }

    /// H18b-A tests: a cache whose hashed table has `ways` ways (1: the
    /// direct-mapped table; [`WAYS`]), whatever the switch says.
    #[cfg(test)]
    pub(crate) fn with_ways(ways: usize) -> Self {
        assert!(ways == 1 || ways == WAYS);
        let c = Self::new();
        c.ways.store(ways as u8, Ordering::Relaxed);
        c
    }

    /// The hashed table's ways (read once, then fixed).
    #[inline]
    pub(crate) fn ways(&self) -> usize {
        match self.ways.load(Ordering::Relaxed) {
            0 => {
                let w = if xlat2_opt_on() { WAYS as u8 } else { 1 };
                // A racing first read stores the same.
                self.ways.store(w, Ordering::Relaxed);
                usize::from(w)
            }
            w => usize::from(w),
        }
    }

    /// `key`'s entries of the hashed table: its set's ways, or its one
    /// direct-mapped entry.
    #[inline]
    fn hashed_set(&self, key: u64, make: bool) -> Option<&[Slot]> {
        let p = chunk(&self.hashed, 1 << HASHED_BITS, make)?;
        let ways = self.ways();
        let i = if ways == 1 {
            hashed_at(key)
        } else {
            hashed_set_at(key)
        };
        // SAFETY: `p` is a live chunk of 1 << HASHED_BITS entries, never
        // freed while `self` lives; `i + ways <= 1 << HASHED_BITS` (a set
        // starts at a multiple of `WAYS` below `2^SET_BITS * WAYS`).
        Some(unsafe { std::slice::from_raw_parts(p.add(i), ways) })
    }

    fn slot(&self, at: At, key: u64, make: bool) -> Option<&Slot> {
        let (p, i) = match at {
            At::Dense(i) => {
                let c = (i >> CHUNK_BITS) as usize;
                let p = chunk(self.chunks.get(c)?, CHUNK, make)?;
                (p, i as usize & (CHUNK - 1))
            }
            // The set's first way.
            At::Hashed => return self.hashed_set(key, make).map(|s| &s[0]),
        };
        // SAFETY: `p` is a live chunk of at least `i + 1` entries (the dense
        // ones hold CHUNK), never freed while `self` lives.
        Some(unsafe { &*p.add(i) })
    }

    /// H18b-A: for a hashed key nothing was found for, whether its set has
    /// a way never filled (a cold miss) rather than every way holding other
    /// keys (a conflict).
    pub(crate) fn hashed_has_empty(&self, key: u64) -> bool {
        self.hashed_set(key, false)
            .is_none_or(|set| set.iter().any(|s| s.seq.load(Ordering::Relaxed) == 0))
    }

    /// vk-desc-micro-opt: a hint that the entry of `key` at `at` is read
    /// soon (the sync, a few records ahead): its line is prefetched. Never
    /// makes a chunk, never faults.
    #[inline(always)]
    pub(crate) fn prefetch(&self, at: At, key: u64) {
        #[cfg(target_arch = "x86_64")]
        {
            // A hashed key's whole set (one line a way).
            let lines: &[Slot] = match at {
                At::Dense(_) => match self.slot(at, key, false) {
                    Some(s) => std::slice::from_ref(s),
                    None => &[],
                },
                At::Hashed => self.hashed_set(key, false).unwrap_or(&[]),
            };
            for s in lines {
                // SAFETY: `prefetcht0` only hints the cache.
                #[allow(unused_unsafe)]
                unsafe {
                    std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                        (s as *const Slot).cast::<i8>(),
                    );
                }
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

    /// The entry of `key`, if `valid` takes it, or why nothing came back.
    #[inline]
    pub(crate) fn lookup<V: Pack>(
        &self,
        at: At,
        key: u64,
        valid: impl Fn(u64, u64, u64) -> bool,
    ) -> Result<V, Why> {
        let (ver, start, len, w) = self.read_raw(at, key)?;
        if !valid(start, len, ver) {
            return Err(Why::Stale);
        }
        V::unpack(start, len, w).ok_or(Why::Absent)
    }

    /// Raw seqlock read of `key` at `at` (`(ver, start, len, words)`): lets the
    /// sync check both `w35::NullXlat` and `Xlat` with one slot lookup and one
    /// seqlock sequence (H18b-A: hashed, each way of the key's set).
    #[inline]
    pub(crate) fn read_raw(&self, at: At, key: u64) -> Result<(u64, u64, u64, [u64; WORDS]), Why> {
        match at {
            At::Dense(_) => self.slot(at, key, false).ok_or(Why::Absent)?.read_raw(key),
            At::Hashed => read_set(self.hashed_set(key, false).ok_or(Why::Absent)?, key),
        }
    }

    /// Keeps `v` for the record of key `key` at `at`, made in a table of
    /// sequence `ver`. False: not kept (no room, a writer in, or `v` can't
    /// be packed).
    pub(crate) fn put<V: Pack>(&self, at: At, key: u64, ver: u64, v: &V) -> bool {
        self.put_at(at, key, ver, v).is_some()
    }

    /// [`put`](Self::put), with where it went: `None` not kept.
    pub(crate) fn put_at<V: Pack>(&self, at: At, key: u64, ver: u64, v: &V) -> Option<Kept> {
        let (start, len, w) = v.pack()?;
        let (s, evicted) = match at {
            At::Dense(_) => (self.slot(at, key, true)?, false),
            At::Hashed => {
                let set = self.hashed_set(key, true)?;
                let (i, evicted) = pick_way(set, key);
                (&set[i], evicted)
            }
        };
        s.write(key, ver, start, len, w).then_some(if evicted {
            Kept::Evicted
        } else {
            Kept::Placed
        })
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
pub(crate) const N_COUNTS: usize = 30;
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
/// H18b-A: the buffer cache's absent misses split by where (also in
/// `miss_absent`): a view table entry's; a hashed key whose set had a way
/// never filled; one whose every way held other keys.
pub(crate) const DENSE_MISS: usize = 24;
pub(crate) const HASHED_EMPTY: usize = 25;
pub(crate) const HASHED_CONFLICT: usize = 26;
/// H18b-A: hashed fills over another key's value (also in `fills`).
pub(crate) const EVICT: usize = 27;
/// H18b-A: placed buffer views in the upload ring written by the inline
/// placed path, and ring views not looked up or kept in the hashed table
/// (every one of them).
pub(crate) const RING_FAST: usize = 28;
pub(crate) const RING_SKIP: usize = 29;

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
        const {
            assert!(UNKEPT_OTHER < N_COUNTS);
        }
    }

    /// Hashed keys that share `key(0)`'s set (4-way) and its direct-mapped
    /// entry (1-way): found by search.
    fn same_set_keys(n: usize, ways: usize) -> Vec<u64> {
        let at = |k: u64| {
            if ways == 1 {
                hashed_at(k)
            } else {
                hashed_set_at(k)
            }
        };
        let first = 0x5EED_0000_0001u64;
        let mut keys = vec![first];
        let mut k = first;
        while keys.len() < n {
            k += 1;
            if at(k) == at(first) {
                keys.push(k);
            }
        }
        keys
    }

    // H18b-A: four keys of one set are all kept and found (direct-mapped,
    // each one evicts the last); a fifth evicts the way made in the oldest
    // table, and only that one; a key's refill stays in its own way.
    #[test]
    fn vk_cpu_xlat2_h18b_four_ways_keep_a_set_and_evict_the_oldest() {
        let c = DenseXlat::with_ways(WAYS);
        let keys = same_set_keys(5, WAYS);
        for (i, &k) in keys[..4].iter().enumerate() {
            let ver = 10 + i as u64;
            assert_eq!(
                c.put_at(At::Hashed, k, ver, &v(i as u64)),
                Some(Kept::Placed)
            );
        }
        for (i, &k) in keys[..4].iter().enumerate() {
            assert_eq!(c.get(At::Hashed, k, ANY), Some(v(i as u64)), "way {i}");
        }
        assert!(!c.hashed_has_empty(keys[4]), "the set is full");
        assert_eq!(c.lookup::<V>(At::Hashed, keys[4], ANY), Err(Why::Absent));
        // Refill of key 2 (newer table): its own way, nothing evicted.
        assert_eq!(
            c.put_at(At::Hashed, keys[2], 20, &v(22)),
            Some(Kept::Placed)
        );
        assert_eq!(c.get(At::Hashed, keys[2], ANY), Some(v(22)));
        // A fifth key: the oldest (key 0, made at 10) goes.
        assert_eq!(
            c.put_at(At::Hashed, keys[4], 21, &v(4)),
            Some(Kept::Evicted)
        );
        assert_eq!(c.get::<V>(At::Hashed, keys[0], ANY), None);
        for (i, k) in [(1, keys[1]), (2, keys[2]), (3, keys[3]), (4, keys[4])] {
            assert!(c.get::<V>(At::Hashed, k, ANY).is_some(), "key {i} kept");
        }
        // Direct-mapped: the second key of an entry evicts the first.
        let d = DenseXlat::with_ways(1);
        let keys = same_set_keys(2, 1);
        assert!(d.hashed_has_empty(keys[0]));
        assert_eq!(d.put_at(At::Hashed, keys[0], 1, &v(1)), Some(Kept::Placed));
        assert!(!d.hashed_has_empty(keys[1]));
        assert_eq!(d.put_at(At::Hashed, keys[1], 1, &v(2)), Some(Kept::Evicted));
        assert_eq!(d.get::<V>(At::Hashed, keys[0], ANY), None);
        assert_eq!(d.get(At::Hashed, keys[1], ANY), Some(v(2)));
    }

    // H18b-A: in a set, a key's stale value is a stale miss (never another
    // key's value), its refill replaces it in place, a busy way of another
    // key hides nothing of this one, and a busy way of this key is a busy
    // miss; a dense entry is as before.
    #[test]
    fn vk_cpu_xlat2_h18b_set_lookups_keep_seqlock_and_validity() {
        let c = DenseXlat::with_ways(WAYS);
        let keys = same_set_keys(3, WAYS);
        assert!(c.put(At::Hashed, keys[0], 5, &v(0)));
        assert!(c.put(At::Hashed, keys[1], 7, &v(1)));
        let newer = |_, _, ver: u64| ver >= 6;
        assert_eq!(c.lookup::<V>(At::Hashed, keys[0], newer), Err(Why::Stale));
        assert_eq!(c.lookup(At::Hashed, keys[1], newer), Ok(v(1)));
        assert!(c.put(At::Hashed, keys[0], 8, &v(9)));
        assert_eq!(c.lookup(At::Hashed, keys[0], newer), Ok(v(9)));
        assert!(c.hashed_has_empty(keys[2]), "two ways left");
        // The ways' order: keys 0 and 1 in ways 0 and 1.
        let set = c.hashed_set(keys[0], false).unwrap();
        let (k0, k1) = (
            set[0].key.load(Ordering::Relaxed),
            set[1].key.load(Ordering::Relaxed),
        );
        assert_eq!((k0, k1), (keys[0], keys[1]), "refilled in place");
        // Way 0 busy: key 1 is still found; key 0 is a busy miss and a
        // writer of it skips (nothing waits).
        let seq = set[0].seq.load(Ordering::Relaxed);
        set[0].seq.store(seq + 1, Ordering::Relaxed);
        assert_eq!(c.lookup(At::Hashed, keys[1], ANY), Ok(v(1)));
        assert_eq!(c.lookup::<V>(At::Hashed, keys[0], ANY), Err(Why::Busy));
        assert_eq!(c.lookup::<V>(At::Hashed, keys[2], ANY), Err(Why::Busy));
        set[0].seq.store(seq, Ordering::Relaxed);
        assert_eq!(c.lookup(At::Hashed, keys[0], ANY), Ok(v(9)));
        assert_eq!(c.lookup::<V>(At::Hashed, keys[2], ANY), Err(Why::Absent));
        // Every set lies inside the table.
        assert!(hashed_set_at(u64::MAX) + WAYS <= 1 << HASHED_BITS);
        assert_eq!((1usize << SET_BITS) * WAYS, 1 << HASHED_BITS);
    }

    // H18b-A: many readers and writers on one full set (more keys than
    // ways): every read is whole and its own key's, never another's.
    #[test]
    fn vk_cpu_xlat2_h18b_concurrent_set_reads_are_whole_and_own() {
        let c = std::sync::Arc::new(DenseXlat::with_ways(WAYS));
        let keys = std::sync::Arc::new(same_set_keys(7, WAYS));
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let n_of = |k: u64, keys: &[u64]| keys.iter().position(|&x| x == k).unwrap() as u64;
        let mut writers = Vec::new();
        for t in 0..3usize {
            let (c, keys, stop) = (c.clone(), keys.clone(), stop.clone());
            writers.push(std::thread::spawn(move || {
                let mut i = t;
                let mut ver = 1u64;
                while !stop.load(Ordering::Relaxed) {
                    let k = keys[i % keys.len()];
                    c.put(At::Hashed, k, ver, &v(n_of(k, &keys)));
                    i += 3;
                    ver += 1;
                }
            }));
        }
        let mut readers = Vec::new();
        for _ in 0..3 {
            let (c, keys, stop) = (c.clone(), keys.clone(), stop.clone());
            readers.push(std::thread::spawn(move || {
                for round in 0..300_000usize {
                    let k = keys[round % keys.len()];
                    if let Some(x) = c.get::<V>(At::Hashed, k, ANY) {
                        assert_eq!(x, v(n_of(k, &keys)), "whole and own");
                    }
                }
                stop.store(true, Ordering::Relaxed);
            }));
        }
        for r in readers {
            r.join().unwrap();
        }
        for w in writers {
            w.join().unwrap();
        }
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
