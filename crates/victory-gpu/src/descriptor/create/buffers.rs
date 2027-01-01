//! The shape numbers of placed buffers' views, found in one cache line.
//!
//! The title makes a view of a placed buffer at nearly every draw, and nearly
//! every one has a shape seen before (a drive has 80,000 of them: a buffer's
//! length is part of it). [`super::shape_find`] looks at a slot of its table,
//! then at the shape it names (120 bytes, somewhere in 10 MB), one miss after
//! the other. But the shapes of buffers differ in few words. A slot here holds
//! all of those with the number: what is compared and what is found come with
//! the same line.
//!
//! Invariant: two views have one key exactly if they have one shape, so a
//! number found is the one [`super::shape_index_put`] knows for the shape. A
//! slot is written once, before its number, and never changed.

use std::cell::UnsafeCell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::*};

/// What tells a placed buffer's shape from the others: the buffer's length,
/// [`frame_of`] with the kind of view, the view's words 0 and 2 to 8, and the
/// console's four.
pub(super) type Key = [u32; 15];

/// The resource description's words that say little for a buffer (alignment,
/// height, depth and levels, format, samples, layout, flags).
type Frame = [u32; 9];

/// The distinct [`Frame`]s seen. A title has a handful; one that finds no room
/// has no keys, and its views go by their whole shapes.
struct Frames {
    all: [UnsafeCell<Frame>; FRAMES],
    len: AtomicUsize,
    add: Mutex<()>,
}

const FRAMES: usize = 32;

// SAFETY: a place is written once, under `add`, before `len` covers it
// (`Release`); only places below `len` (`Acquire`) are read.
unsafe impl Sync for Frames {}

static SEEN: Frames = Frames {
    all: [const { UnsafeCell::new([0; 9]) }; FRAMES],
    len: AtomicUsize::new(0),
    add: Mutex::new(()),
};

/// Whether two arrays of words are the same (without a call to `memcmp`).
#[inline(always)]
fn same<const N: usize>(a: &[u32; N], b: &[u32; N]) -> bool {
    a.iter().zip(b).fold(0, |d, (a, b)| d | (a ^ b)) == 0
}

/// The number of `frame`.
#[inline]
fn frame_of(frame: &Frame) -> Option<u32> {
    let find = |from: usize| {
        (from..SEEN.len.load(Acquire))
            // SAFETY: below `len` (see `Frames`).
            .find(|&i| same(unsafe { &*SEEN.all[i].get() }, frame))
            .map(|i| i as u32)
    };
    find(0).or_else(|| {
        #[cfg(windows)]
        let _up = crate::descriptor::lock_ceiling();
        let _one = SEEN.add.lock().unwrap_or_else(|e| e.into_inner());
        find(0).or_else(|| {
            let n = SEEN.len.load(Relaxed);
            // SAFETY: at `len`, with `add` held: nobody reads or writes it.
            unsafe { *SEEN.all.get(n)?.get() = *frame };
            SEEN.len.store(n + 1, Release);
            Some(n as u32)
        })
    })
}

/// The [`Key`] of a placed buffer's view as the title describes it, or `None`
/// for a view of something else. The words that a description leaves open are
/// passed over, as [`super::placed_resource_words`] and
/// [`super::placed_view_words`] make them zero.
#[inline]
pub(super) fn key(unordered: bool, resource: &[u32; 14], view: &[u32; 16]) -> Option<Key> {
    const BUFFER: u32 = 1;
    if resource[0] != BUFFER || view[1] != BUFFER {
        return None;
    }
    let r = resource;
    let frame = frame_of(&[r[2], r[3], r[6], r[7], r[8], r[9], r[10], r[11], r[12]])?;
    let v = view;
    Some([
        r[4],
        r[5],
        frame << 1 | u32::from(unordered),
        v[0],
        v[2],
        // (A shader view's padding.)
        if unordered { v[3] } else { 0 },
        v[4],
        v[5],
        v[6],
        v[7],
        v[8],
        v[12],
        v[13],
        v[14],
        v[15],
    ])
}

/// A key and its number + 1 (0: empty, [`BUSY`]: being written).
#[repr(C, align(64))]
struct Slot {
    number: AtomicU32,
    key: UnsafeCell<Key>,
}

const BUSY: u32 = u32::MAX;

// SAFETY: `key` is written by the one thread that made `number` `BUSY` from 0,
// before it stores the number (`Release`), and read only under a number
// (`Acquire`), after which nothing writes it.
unsafe impl Sync for Slot {}

/// Slots (8 MiB; pages never touched are never committed), and how many of
/// them a key may lie in.
const SLOTS: usize = 1 << 17;
const PROBES: usize = 8;

static TABLE: [Slot; SLOTS] = [const {
    Slot {
        number: AtomicU32::new(0),
        key: UnsafeCell::new([0; 15]),
    }
}; SLOTS];

/// Where a key's slots begin.
#[derive(Clone, Copy)]
pub(super) struct Place(usize);

impl Place {
    #[inline]
    pub(super) fn of(key: &Key) -> Place {
        let lane = |i: usize| u64::from(key[i]) | u64::from(*key.get(i + 1).unwrap_or(&0)) << 32;
        let mut h = 0x8ebc_6af0_9c88_c6e3u64;
        for i in 0..4u64 {
            let at = i as usize * 4;
            let k = i.wrapping_mul(0x5899_65cc_7537_4cc3);
            let p = u128::from(lane(at) ^ 0xa076_1d64_78bd_642f ^ k)
                * u128::from(lane((at + 2).min(14)) ^ 0xe703_7ed1_a0b4_28db);
            h = h.rotate_left(23) ^ p as u64 ^ (p >> 64) as u64;
        }
        Place((h.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 47) as usize)
    }

    fn slots(self) -> impl Iterator<Item = &'static Slot> {
        (0..PROBES).map(move |i| &TABLE[(self.0 + i) % SLOTS])
    }

    /// Its first slot will be read soon.
    #[inline]
    pub(super) fn prefetch(self) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: a hint; the address is of a static.
        unsafe {
            use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
            _mm_prefetch::<{ _MM_HINT_T0 }>((&raw const TABLE[self.0 % SLOTS]).cast());
        }
    }

    /// The shape number kept for `key`, whose place this is.
    #[inline]
    pub(super) fn find(self, key: &Key) -> Option<u32> {
        for s in self.slots() {
            match s.number.load(Acquire) {
                0 => return None,
                BUSY => {}
                // SAFETY: under a number (see `Slot`).
                n if same(unsafe { &*s.key.get() }, key) => return Some(n - 1),
                _ => {}
            }
        }
        None
    }

    /// Keeps `number` for `key` (or not, where its slots are taken: its views then
    /// go by the shape). Two threads may keep the same one twice.
    pub(super) fn keep(self, key: &Key, number: u32) {
        for s in self.slots() {
            if s.number.compare_exchange(0, BUSY, Acquire, Relaxed).is_ok() {
                // SAFETY: made `BUSY` from 0 here (see `Slot`).
                unsafe { *s.key.get() = *key };
                s.number.store(number + 1, Release);
                return;
            }
        }
    }
}
