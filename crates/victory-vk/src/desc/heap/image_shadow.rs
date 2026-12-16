//! vk-wave4: the CPU shadow of the heap's image array (binding 2,
//! [`super::IMAGE_BINDING`]), split from `heap.rs` so the CPU tests can run
//! it without a device.
//!
//! uProf 1753: `Heap::store_image` was #6 in the whole process (24,274
//! cycles, IPC 0.567). The shadow was two `AtomicU64` a slot (16 bytes,
//! ~20 MiB at the bindless slot count) while NVIDIA's image descriptors are
//! 4 bytes: each write touched a cache line of a 20 MiB array at a random
//! slot. With a driver stride of at most 4 bytes the shadow is one
//! `AtomicU32` a slot ([`Words::Narrow`], ~5 MiB, a quarter of the L3
//! footprint) and the unchanged-slot test is one load. A driver with wider
//! image descriptors keeps the two words ([`Words::Wide`]).
//! `VICTORY_VK_IMAGE_SHADOW_NARROW=0` forces the wide form (the A/B).
//!
//! **What the shadow holds is what the heap holds:** the slot's first
//! `stride` bytes (the narrow form masks a write to them, the bytes the heap
//! store takes; the wide form keeps all 16 as before). A write that changes
//! the slot runs the heap store and the shadow store under the slot's shard
//! lock, so two writers of one slot can never leave the shadow naming one
//! descriptor and the write-combined heap the other (the reason the lock
//! exists: a retired image's descriptor left in the heap while the shadow
//! said null). An unchanged slot returns after one `Acquire` load, with no
//! lock and no heap store.
//!
//! **Wide slots** (AMD Blocker 1, `super::wide`): a heap whose image
//! descriptors are wider than 16 bytes (AMD 32/64, lavapipe 64) or one made
//! with `VICTORY_VK_FORCE_WIDE_DESC` keeps the wide form plus `tw` tail words
//! a slot (bytes 16 onwards). Its writes go through [`ImageShadow::store_w`]
//! and [`ImageShadow::settle_w`], which compare, store and publish the head
//! and the tail together under the slot's shard lock.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// 64-way page-aligned lock shards (`image_shadow` + WC `buf.mapped`).
pub(super) const LOCK_SHARDS: usize = 64;

#[repr(align(64))]
struct PaddedLock(Mutex<()>);

#[inline]
fn lock_shard(slot: u32) -> usize {
    ((slot as usize) >> 7) & (LOCK_SHARDS - 1)
}

/// The shadow's words.
enum Words {
    /// One word a slot: the slot's first `stride` (at most 4) bytes.
    Narrow(Box<[AtomicU32]>),
    /// Two words a slot: the slot's 16 bytes.
    Wide(Box<[AtomicU64]>),
}

/// `VICTORY_VK_IMAGE_SHADOW_NARROW` (default on; `0`: always the wide form).
fn narrow_allowed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_IMAGE_SHADOW_NARROW").map_or(true, |v| v.trim() != "0")
    })
}

/// The image array's shadow and its shard locks.
pub(super) struct ImageShadow {
    words: Words,
    /// Narrow only: the bits of the slot's word the heap holds (`stride`
    /// bytes).
    mask: u32,
    locks: Box<[PaddedLock]>,
    /// Wide slots: `tw` words a slot past the wide form's two (bytes 16..);
    /// empty (`tw` 0) on a 16-byte heap.
    tail: Box<[AtomicU64]>,
    tw: usize,
}

impl ImageShadow {
    /// No image array: nothing stored, nothing read.
    pub(super) fn empty() -> ImageShadow {
        ImageShadow::with(0, 16, false)
    }

    /// `slots` zeroed slots of a binding whose descriptors are `stride`
    /// bytes (narrow when `stride <= 4` and the switch allows).
    pub(super) fn new(slots: u32, stride: u64) -> ImageShadow {
        ImageShadow::with(slots, stride, narrow_allowed())
    }

    /// As [`Self::new`], the form chosen by the caller (`narrow` is only
    /// taken when `stride <= 4`).
    pub(super) fn with(slots: u32, stride: u64, narrow: bool) -> ImageShadow {
        let n = slots as usize;
        let (words, mask) = if narrow && stride <= 4 {
            let mask = if stride >= 4 {
                u32::MAX
            } else {
                (1u32 << (stride.max(1) * 8)) - 1
            };
            (Words::Narrow(super::zeroed_atomics32(n)), mask)
        } else {
            (Words::Wide(super::zeroed_atomics(n * 2)), u32::MAX)
        };
        ImageShadow {
            words,
            mask,
            locks: (0..LOCK_SHARDS)
                .map(|_| PaddedLock(Mutex::new(())))
                .collect(),
            tail: Box::new([]),
            tw: 0,
        }
    }

    /// Wide slots (`super::wide`): the wide form plus `tw` tail words a slot,
    /// written only through [`Self::store_w`] / [`Self::settle_w`].
    pub(super) fn with_tail(slots: u32, tw: usize) -> ImageShadow {
        let mut s = ImageShadow::with(slots, 16, false);
        s.tail = super::zeroed_atomics(slots as usize * tw);
        s.tw = tw;
        s
    }

    /// Tail words a slot (0: a 16-byte shadow).
    pub(super) fn tail_words(&self) -> usize {
        self.tw
    }

    /// Wide slots: `slot`'s head and tail into `out` (`2 + tw` words,
    /// `Acquire`); false past the end or on a narrow shadow.
    #[inline]
    pub(super) fn get_w(&self, slot: u32, out: &mut [u64]) -> bool {
        let Words::Wide(w) = &self.words else {
            return false;
        };
        let s = slot as usize;
        let tw = self.tw;
        if s >= w.len() / 2 || out.len() < 2 + tw {
            return false;
        }
        out[0] = w[s * 2].load(Ordering::Acquire);
        out[1] = w[s * 2 + 1].load(Ordering::Acquire);
        for k in 0..tw {
            out[2 + k] = self.tail[s * tw + k].load(Ordering::Acquire);
        }
        true
    }

    /// Wide slots: whether `slot` holds `v` (`2 + tw` words).
    #[inline]
    fn same_w(&self, w: &[AtomicU64], slot: usize, v: &[u64], o: Ordering) -> bool {
        let tw = self.tw;
        w[slot * 2].load(o) == v[0]
            && w[slot * 2 + 1].load(o) == v[1]
            && (0..tw).all(|k| self.tail[slot * tw + k].load(o) == v[2 + k])
    }

    /// Wide slots: [`Self::store`] of a slot's `2 + tw` words `v` (`slot` in
    /// range: the caller checked). When the slot changes, `heap(v)` and then
    /// the head and tail, under the slot's shard lock. Returns whether it
    /// changed.
    #[inline]
    pub(super) fn store_w(&self, slot: u32, v: &[u64], heap: impl FnOnce(&[u64])) -> bool {
        let Words::Wide(w) = &self.words else {
            debug_assert!(false, "a wide store into a narrow image shadow");
            return false;
        };
        let s = slot as usize;
        let tw = self.tw;
        debug_assert!(v.len() >= 2 + tw);
        if self.same_w(w, s, v, Ordering::Acquire) {
            return false;
        }
        let _g = self.locks[lock_shard(slot)]
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if self.same_w(w, s, v, Ordering::Relaxed) {
            return false;
        }
        heap(&v[..2 + tw]);
        for k in 0..tw {
            self.tail[s * tw + k].store(v[2 + k], Ordering::Release);
        }
        w[s * 2].store(v[0], Ordering::Release);
        w[s * 2 + 1].store(v[1], Ordering::Release);
        true
    }

    /// Wide slots: [`Self::settle`], each slot's `2 + tw` words handed to
    /// `heap(slot, words)` under its shard lock.
    pub(super) fn settle_w(&self, slots: &mut Vec<u32>, mut heap: impl FnMut(u32, &[u64])) {
        if slots.is_empty() {
            return;
        }
        slots.sort_unstable_by_key(|&s| (lock_shard(s), s));
        slots.dedup();
        let mut v = [0u64; super::wide::WORDS_MAX];
        let n = 2 + self.tw;
        let mut i = 0;
        while i < slots.len() {
            let shard = lock_shard(slots[i]);
            let _g = self.locks[shard]
                .0
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            while i < slots.len() && lock_shard(slots[i]) == shard {
                let s = slots[i];
                if self.get_w(s, &mut v[..n]) {
                    heap(s, &v[..n]);
                }
                i += 1;
            }
        }
        slots.clear();
    }

    /// Whether the shadow is the one-word form.
    pub(super) fn is_narrow(&self) -> bool {
        matches!(self.words, Words::Narrow(_))
    }

    /// The shadow's bytes (the footprint the writes walk).
    pub(super) fn bytes(&self) -> usize {
        match &self.words {
            Words::Narrow(w) => w.len() * 4,
            Words::Wide(w) => w.len() * 8 + self.tail.len() * 8,
        }
    }

    /// Slots held.
    pub(super) fn slots(&self) -> usize {
        match &self.words {
            Words::Narrow(w) => w.len(),
            Words::Wide(w) => w.len() / 2,
        }
    }

    /// The two words a write of `(lo, hi)` leaves in the shadow (the narrow
    /// form keeps the heap's bytes only).
    #[inline]
    fn canon(&self, lo: u64, hi: u64) -> (u64, u64) {
        match self.words {
            Words::Narrow(_) => (u64::from(lo as u32 & self.mask), 0),
            Words::Wide(_) => (lo, hi),
        }
    }

    /// `slot`'s words (`Acquire`); `None` past the end.
    #[inline]
    pub(super) fn get(&self, slot: u32) -> Option<(u64, u64)> {
        let s = slot as usize;
        match &self.words {
            Words::Narrow(w) => Some((u64::from(w.get(s)?.load(Ordering::Acquire)), 0)),
            Words::Wide(w) => {
                let i = s.checked_mul(2)?;
                let lo = w.get(i)?.load(Ordering::Acquire);
                let hi = w.get(i + 1)?.load(Ordering::Acquire);
                Some((lo, hi))
            }
        }
    }

    /// `slot`'s 16 bytes (zeros past what the shadow keeps); `None` past the
    /// end.
    pub(super) fn slot_bytes(&self, slot: u32) -> Option<[u8; 16]> {
        let (lo, hi) = self.get(slot)?;
        let mut b = [0u8; 16];
        b[..8].copy_from_slice(&lo.to_le_bytes());
        b[8..].copy_from_slice(&hi.to_le_bytes());
        Some(b)
    }

    /// vk-xlat2-1200cyc: [`Self::store`] of the shadow alone (a batched
    /// write: the heap's store is [`Self::settle`]'s), under the slot's shard
    /// lock as there (two writers never tear the wide form's words). True if
    /// the slot changed: the caller lists it for the settle.
    #[inline]
    pub(super) fn store_shadow(&self, slot: u32, lo: u64, hi: u64) -> bool {
        self.store(slot, lo, hi, |_, _| {})
    }

    /// vk-xlat2-1200cyc: the heap stores of the batched slots `slots` (any
    /// order, repeats fine; sorted here): each slot's shadow value *now*,
    /// stored by `heap(slot, lo, hi)` under the slot's shard lock, one lock a
    /// shard. A store under the lock is what [`Self::store`] makes: a writer
    /// that changes the slot after takes the lock after, and stores (or
    /// lists) its own value, so the heap ends with the shadow's last value
    /// with no recheck; each unlock drains the shard's stores (a locked
    /// instruction), once a shard, not once a slot.
    pub(super) fn settle(&self, slots: &mut Vec<u32>, mut heap: impl FnMut(u32, u64, u64)) {
        if slots.is_empty() {
            return;
        }
        slots.sort_unstable_by_key(|&s| (lock_shard(s), s));
        slots.dedup();
        let mut i = 0;
        while i < slots.len() {
            let shard = lock_shard(slots[i]);
            let _g = self.locks[shard]
                .0
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            while i < slots.len() && lock_shard(slots[i]) == shard {
                let s = slots[i];
                if let Some((lo, hi)) = self.get(s) {
                    heap(s, lo, hi);
                }
                i += 1;
            }
        }
        slots.clear();
    }

    /// Stores `(lo, hi)` into `slot` (`slot` in range: the caller checked):
    /// when the slot changes, `heap(lo, hi)` (the write-combined store of the
    /// slot's bytes) then the shadow, both under the slot's shard lock. An
    /// unchanged slot is one `Acquire` load (narrow) and nothing else.
    /// Returns whether the slot changed.
    #[inline]
    pub(super) fn store(&self, slot: u32, lo: u64, hi: u64, heap: impl FnOnce(u64, u64)) -> bool {
        let s = slot as usize;
        match &self.words {
            Words::Narrow(w) => {
                let v = lo as u32 & self.mask;
                let cell = &w[s];
                if cell.load(Ordering::Acquire) == v {
                    return false;
                }
                let _g = self.locks[lock_shard(slot)]
                    .0
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                if cell.load(Ordering::Relaxed) == v {
                    return false;
                }
                heap(u64::from(v), 0);
                cell.store(v, Ordering::Release);
                true
            }
            Words::Wide(w) => {
                let i = s * 2;
                if w[i].load(Ordering::Acquire) == lo && w[i + 1].load(Ordering::Acquire) == hi {
                    return false;
                }
                let _g = self.locks[lock_shard(slot)]
                    .0
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                if w[i].load(Ordering::Relaxed) == lo && w[i + 1].load(Ordering::Relaxed) == hi {
                    return false;
                }
                heap(lo, hi);
                w[i].store(lo, Ordering::Release);
                w[i + 1].store(hi, Ordering::Release);
                true
            }
        }
    }

    /// V4: `heap(lo, hi)` and the shadow, under the slot's shard lock,
    /// whatever the shadow held (a slot whose binding 2 the card wrote: the
    /// shadow says nothing of the heap).
    pub(super) fn force(&self, slot: u32, lo: u64, hi: u64, heap: impl FnOnce(u64, u64)) {
        if (slot as usize) >= self.slots() {
            return;
        }
        let (lo, hi) = self.canon(lo, hi);
        let _g = self.locks[lock_shard(slot)]
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        heap(lo, hi);
        self.put(slot, lo, hi);
    }

    /// V4: the shadow alone (an IMG op of the card's batch writes the heap),
    /// under the slot's shard lock.
    pub(super) fn set_shadow(&self, slot: u32, lo: u64, hi: u64) {
        if (slot as usize) >= self.slots() {
            return;
        }
        let (lo, hi) = self.canon(lo, hi);
        let _g = self.locks[lock_shard(slot)]
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.put(slot, lo, hi);
    }

    #[inline]
    fn put(&self, slot: u32, lo: u64, hi: u64) {
        let s = slot as usize;
        match &self.words {
            Words::Narrow(w) => w[s].store(lo as u32, Ordering::Release),
            Words::Wide(w) => {
                w[s * 2].store(lo, Ordering::Release);
                w[s * 2 + 1].store(hi, Ordering::Release);
            }
        }
    }

    /// The slots whose shadow holds any of `needles` (each a descriptor's
    /// 16 bytes as `(lo, hi)`, reduced to what the shadow keeps: the bytes
    /// the heap holds).
    pub(super) fn find(&self, needles: &[(u64, u64)]) -> Vec<u32> {
        let mut hits = Vec::new();
        match &self.words {
            Words::Narrow(w) => {
                let needles: Vec<u32> = needles
                    .iter()
                    .map(|&(lo, hi)| self.canon(lo, hi).0 as u32)
                    .collect();
                for (slot, cell) in w.iter().enumerate() {
                    let v = cell.load(Ordering::Relaxed);
                    if needles.contains(&v) {
                        hits.push(slot as u32);
                    }
                }
            }
            Words::Wide(w) => {
                for (slot, pair) in w.chunks_exact(2).enumerate() {
                    let lo = pair[0].load(Ordering::Relaxed);
                    let hi = pair[1].load(Ordering::Relaxed);
                    if needles.iter().any(|&(nlo, nhi)| nlo == lo && nhi == hi) {
                        hits.push(slot as u32);
                    }
                }
            }
        }
        hits
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    /// A fake heap binding: `stride` bytes a slot, written as the real
    /// heap's `store_texel_heap` does (the low `stride` bytes of `lo`, or
    /// all 16).
    struct FakeHeap {
        stride: u64,
        mem: Box<[AtomicU64]>,
    }

    impl FakeHeap {
        fn new(slots: u32, stride: u64) -> FakeHeap {
            FakeHeap {
                stride,
                mem: (0..slots as usize * 2).map(|_| AtomicU64::new(0)).collect(),
            }
        }
        /// The words a heap slot of this stride keeps of `(lo, hi)`.
        fn reduce(&self, (lo, hi): (u64, u64)) -> (u64, u64) {
            let keep = if self.stride >= 8 {
                u64::MAX
            } else {
                (1u64 << (self.stride * 8)) - 1
            };
            (lo & keep, if self.stride > 8 { hi } else { 0 })
        }
        fn put(&self, slot: u32, lo: u64, hi: u64) {
            let i = slot as usize * 2;
            let (lo, hi) = self.reduce((lo, hi));
            self.mem[i].store(lo, Ordering::Relaxed);
            self.mem[i + 1].store(hi, Ordering::Relaxed);
        }
        fn get(&self, slot: u32) -> (u64, u64) {
            let i = slot as usize * 2;
            (
                self.mem[i].load(Ordering::Relaxed),
                self.mem[i + 1].load(Ordering::Relaxed),
            )
        }
    }

    #[test]
    fn a_four_byte_stride_is_one_word_a_slot_a_quarter_of_the_bytes() {
        let n = ImageShadow::with(1 << 20, 4, true);
        let w = ImageShadow::with(1 << 20, 16, true);
        let forced = ImageShadow::with(1 << 20, 4, false);
        assert!(n.is_narrow());
        assert!(!w.is_narrow());
        assert!(!forced.is_narrow());
        assert_eq!(n.bytes(), 4 << 20);
        assert_eq!(w.bytes(), 16 << 20);
        assert_eq!(forced.bytes(), 16 << 20);
        assert_eq!(n.slots(), 1 << 20);
        assert_eq!(w.slots(), 1 << 20);
        assert_eq!(ImageShadow::empty().slots(), 0);
    }

    #[test]
    fn narrow_store_keeps_the_heaps_bytes_and_skips_an_unchanged_slot() {
        let s = ImageShadow::with(1024, 4, true);
        let heap = FakeHeap::new(1024, 4);
        let mut writes = 0;
        // Bytes past the stride never reach the heap, so the shadow drops them.
        assert!(s.store(7, 0xdead_beef_1234_5678, 0x55, |lo, hi| {
            writes += 1;
            heap.put(7, lo, hi)
        }));
        assert_eq!(s.get(7), Some((0x1234_5678, 0)));
        assert_eq!(heap.get(7), (0x1234_5678, 0));
        // Same heap bytes: no heap store.
        assert!(!s.store(7, 0x1234_5678, 0, |_, _| writes += 1));
        assert!(!s.store(7, 0xffff_0000_1234_5678, 9, |_, _| writes += 1));
        assert_eq!(writes, 1);
        assert_eq!(
            s.slot_bytes(7).unwrap(),
            [0x78, 0x56, 0x34, 0x12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        );
        assert_eq!(s.get(1024), None);
        assert_eq!(s.slot_bytes(1024), None);
        // The neighbours are untouched.
        assert_eq!(s.get(6), Some((0, 0)));
        assert_eq!(s.get(8), Some((0, 0)));
    }

    #[test]
    fn a_stride_under_four_masks_to_the_stride() {
        let s = ImageShadow::with(16, 2, true);
        assert!(s.is_narrow());
        assert!(s.store(3, 0xaabb_ccdd, 0, |_, _| {}));
        assert_eq!(s.get(3), Some((0xccdd, 0)));
        assert!(!s.store(3, 0x1122_ccdd, 0, |_, _| panic!("unchanged")));
    }

    #[test]
    fn wide_store_keeps_sixteen_bytes() {
        let s = ImageShadow::with(64, 16, true);
        assert!(!s.is_narrow());
        let heap = FakeHeap::new(64, 16);
        assert!(
            s.store(5, 0x0102_0304_0506_0708, 0x1112_1314_1516_1718, |lo, hi| {
                heap.put(5, lo, hi)
            })
        );
        assert_eq!(
            s.get(5),
            Some((0x0102_0304_0506_0708, 0x1112_1314_1516_1718))
        );
        assert_eq!(heap.get(5), s.get(5).unwrap());
        assert!(
            !s.store(5, 0x0102_0304_0506_0708, 0x1112_1314_1516_1718, |_, _| {
                panic!("unchanged")
            })
        );
        // A change in the high word alone is a change.
        assert!(s.store(5, 0x0102_0304_0506_0708, 1, |lo, hi| heap.put(5, lo, hi)));
        assert_eq!(heap.get(5), (0x0102_0304_0506_0708, 1));
    }

    #[test]
    fn find_matches_what_the_heap_holds_in_both_forms() {
        for narrow in [true, false] {
            let s = ImageShadow::with(4096, 4, narrow);
            let a = (0x0000_0000_0000_1001u64, 0u64);
            let b = (0x0000_0000_0000_2002u64, 0u64);
            for slot in [3u32, 100, 4095] {
                s.store(slot, a.0, a.1, |_, _| {});
            }
            s.store(200, b.0, b.1, |_, _| {});
            assert_eq!(s.find(&[a]), vec![3, 100, 4095], "narrow {narrow}");
            assert_eq!(s.find(&[b]), vec![200], "narrow {narrow}");
            assert_eq!(s.find(&[a, b]), vec![3, 100, 200, 4095], "narrow {narrow}");
            assert_eq!(s.find(&[(0x3003, 0)]), Vec::<u32>::new(), "narrow {narrow}");
            // Zero is every slot nothing wrote.
            assert_eq!(s.find(&[(0, 0)]).len(), 4096 - 4, "narrow {narrow}");
        }
        // The narrow form compares the heap's bytes: a needle with bytes past
        // the stride names the descriptor the heap holds.
        let s = ImageShadow::with(16, 4, true);
        s.store(9, 0x77, 0, |_, _| {});
        assert_eq!(s.find(&[(0xffff_0000_0000_0077, 0x1)]), vec![9]);
    }

    /// Many writers on the slots of a few shards, two values each: the
    /// shadow and the fake heap end equal on every slot (the shard lock
    /// orders each slot's heap store with its shadow store), and every
    /// slot holds one of the values written.
    #[test]
    fn concurrent_writers_never_leave_the_shadow_and_the_heap_apart() {
        for (stride, narrow) in [(4u64, true), (16, false), (4, false)] {
            const SLOTS: u32 = 1024;
            let s = Arc::new(ImageShadow::with(SLOTS, stride, narrow));
            let heap = Arc::new(FakeHeap::new(SLOTS, stride));
            let threads: Vec<_> = (0..8u64)
                .map(|t| {
                    let (s, heap) = (s.clone(), heap.clone());
                    std::thread::spawn(move || {
                        let mut x = 0x9e37_79b9_7f4a_7c15u64.wrapping_mul(t + 1);
                        for _ in 0..50_000 {
                            x ^= x << 13;
                            x ^= x >> 7;
                            x ^= x << 17;
                            let slot = (x % u64::from(SLOTS)) as u32;
                            // Two values a slot: the null and an image.
                            let (lo, hi) = if x & 1 == 0 {
                                (0xffff_ffff, 0)
                            } else {
                                (0x100 + u64::from(slot), u64::from(slot))
                            };
                            s.store(slot, lo, hi, |lo, hi| heap.put(slot, lo, hi));
                            if x & 0x3f == 0 {
                                std::thread::yield_now();
                            }
                        }
                    })
                })
                .collect();
            for t in threads {
                t.join().unwrap();
            }
            for slot in 0..SLOTS {
                let shadow = s.get(slot).unwrap();
                // The wide form keeps all 16 bytes (as before), the heap its
                // stride's: compare what the heap keeps of the shadow.
                assert_eq!(
                    heap.get(slot),
                    heap.reduce(shadow),
                    "slot {slot} (stride {stride}, narrow {narrow})"
                );
                if s.is_narrow() {
                    assert_eq!(heap.get(slot), shadow, "narrow slot {slot}: exact");
                }
                let image = if s.is_narrow() {
                    (0x100 + u64::from(slot), 0)
                } else {
                    (0x100 + u64::from(slot), u64::from(slot))
                };
                assert!(
                    shadow == (0, 0) || shadow == (0xffff_ffff, 0) || shadow == image,
                    "slot {slot}: {shadow:x?}"
                );
            }
        }
    }

    /// vk-xlat2-1200cyc: a batched write changes the shadow only; the settle
    /// stores each listed slot's shadow value of that moment (repeats once,
    /// in shard order), and lists nothing for an unchanged slot.
    #[test]
    fn vk_cpu_batched_image_stores_reach_the_heap_at_the_settle() {
        for (stride, narrow) in [(4u64, true), (16, false)] {
            let s = ImageShadow::with(1024, stride, narrow);
            let heap = FakeHeap::new(1024, stride);
            let mut listed = Vec::new();
            for slot in [900u32, 5, 130, 5] {
                if s.store_shadow(slot, 0x100 + u64::from(slot), 7) {
                    listed.push(slot);
                }
            }
            assert_eq!(listed, vec![900, 5, 130], "the repeat is unchanged");
            assert!(!s.store_shadow(900, 0x100 + 900, 7));
            // Nothing in the heap yet.
            for slot in [900u32, 5, 130] {
                assert_eq!(heap.get(slot), (0, 0));
            }
            // A later write of a listed slot before the settle: its value
            // then is what is stored.
            assert!(s.store_shadow(130, 0xffff_ffff, 0));
            listed.push(130);
            let mut order = Vec::new();
            s.settle(&mut listed, |slot, lo, hi| {
                order.push(slot);
                heap.put(slot, lo, hi)
            });
            assert!(listed.is_empty());
            // Shard 0 (slots 0..128 and 8192..) first: 5, then 130 (shard 1),
            // then 900 (shard 7); each once.
            assert_eq!(order, vec![5, 130, 900], "stride {stride}");
            for slot in [900u32, 5, 130] {
                assert_eq!(heap.get(slot), heap.reduce(s.get(slot).unwrap()));
            }
            assert_eq!(heap.get(130), (0xffff_ffff, 0));
        }
    }

    /// AMD Blocker 1: a wide slot (head and `tw` tail words) changes, skips
    /// an unchanged store, counts a tail-only change, and settles head and
    /// tail together.
    #[test]
    fn vk_cpu_wide_slots_store_and_settle_head_and_tail() {
        for tw in [2usize, 6] {
            let s = ImageShadow::with_tail(256, tw);
            assert!(!s.is_narrow());
            assert_eq!(s.tail_words(), tw);
            assert_eq!(s.bytes(), 256 * 16 + 256 * tw * 8);
            let n = 2 + tw;
            let v: Vec<u64> = (0..n as u64).map(|k| 0x1000 + k).collect();
            let mut heap: Vec<u64> = Vec::new();
            assert!(s.store_w(9, &v, |x| heap = x.to_vec()));
            assert_eq!(heap, v);
            let mut got = vec![0u64; n];
            assert!(s.get_w(9, &mut got));
            assert_eq!(got, v);
            // The head reader sees the head.
            assert_eq!(s.get(9), Some((v[0], v[1])));
            // Unchanged: no heap store.
            assert!(!s.store_w(9, &v, |_| panic!("unchanged")));
            // A change in the last tail word alone is a change.
            let mut v2 = v.clone();
            v2[n - 1] ^= 1;
            assert!(s.store_w(9, &v2, |x| heap = x.to_vec()));
            assert_eq!(heap, v2);
            // Batched: the shadow now, the heap at the settle.
            let mut listed = Vec::new();
            for slot in [200u32, 3, 200] {
                let w: Vec<u64> = (0..n as u64).map(|k| u64::from(slot) << 8 | k).collect();
                if s.store_w(slot, &w, |_| {}) {
                    listed.push(slot);
                }
            }
            assert_eq!(listed, vec![200, 3]);
            let mut stored = Vec::new();
            s.settle_w(&mut listed, |slot, x| stored.push((slot, x.to_vec())));
            assert!(listed.is_empty());
            assert_eq!(stored.len(), 2);
            for (slot, x) in stored {
                let mut now = vec![0u64; n];
                assert!(s.get_w(slot, &mut now));
                assert_eq!(x, now, "slot {slot}");
            }
            assert!(!s.get_w(256, &mut got), "past the end");
        }
    }

    /// Wide slots under many writers: the shadow (head and tail) and the
    /// fake heap end equal on every slot, and no slot holds a head of one
    /// write and the tail of another.
    #[test]
    fn vk_cpu_wide_slot_writers_never_tear_head_and_tail() {
        const SLOTS: u32 = 512;
        let tw = 6;
        let n = 2 + tw;
        let s = Arc::new(ImageShadow::with_tail(SLOTS, tw));
        let heap: Arc<Vec<Mutex<Vec<u64>>>> =
            Arc::new((0..SLOTS).map(|_| Mutex::new(vec![0; n])).collect());
        let threads: Vec<_> = (0..6u64)
            .map(|t| {
                let (s, heap) = (s.clone(), heap.clone());
                std::thread::spawn(move || {
                    let mut x = 0x9e37_79b9_7f4a_7c15u64.wrapping_mul(t + 5);
                    for _ in 0..30_000 {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        let slot = (x % u64::from(SLOTS)) as u32;
                        // Every word of a write is the same value: a torn
                        // slot would hold two.
                        let val = 1 + (x >> 40) % 3;
                        let w = vec![val; n];
                        s.store_w(slot, &w, |v| {
                            *heap[slot as usize].lock().unwrap() = v.to_vec()
                        });
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        let mut got = vec![0u64; n];
        for slot in 0..SLOTS {
            assert!(s.get_w(slot, &mut got));
            assert!(got.iter().all(|&g| g == got[0]), "slot {slot}: {got:?}");
            assert_eq!(*heap[slot as usize].lock().unwrap(), got, "slot {slot}");
        }
    }

    /// Batched writers settling now and then beside unbatched writers of the
    /// same slots: after the last settle the heap holds the shadow's value on
    /// every slot (an unbatched store and a settle's store of a slot are both
    /// under its shard lock).
    #[test]
    fn vk_cpu_batched_and_unbatched_image_writers_end_equal() {
        const SLOTS: u32 = 1024;
        let s = Arc::new(ImageShadow::with(SLOTS, 4, true));
        let heap = Arc::new(FakeHeap::new(SLOTS, 4));
        let threads: Vec<_> = (0..6u64)
            .map(|t| {
                let (s, heap) = (s.clone(), heap.clone());
                std::thread::spawn(move || {
                    let mut x = 0x9e37_79b9_7f4a_7c15u64.wrapping_mul(t + 3);
                    let mut listed = Vec::new();
                    for n in 0..40_000 {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        let slot = (x % u64::from(SLOTS)) as u32;
                        let lo = if x & 2 == 0 {
                            0xffff_ffff
                        } else {
                            0x100 + u64::from(slot)
                        };
                        if t % 2 == 0 {
                            if s.store_shadow(slot, lo, 0) {
                                listed.push(slot);
                            }
                            if n % 97 == 0 {
                                s.settle(&mut listed, |sl, lo, hi| heap.put(sl, lo, hi));
                            }
                        } else {
                            s.store(slot, lo, 0, |lo, hi| heap.put(slot, lo, hi));
                        }
                    }
                    s.settle(&mut listed, |sl, lo, hi| heap.put(sl, lo, hi));
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        for slot in 0..SLOTS {
            assert_eq!(heap.get(slot), s.get(slot).unwrap(), "slot {slot}");
        }
    }
}
