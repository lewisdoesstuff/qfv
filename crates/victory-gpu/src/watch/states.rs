//! Page tracker step 2 (`inplace/PAGE-TRACKER.md`): a state byte per 64 KiB
//! block, read without a lock, kept beside the guards' sets.
//!
//! [`Mirrored`] is a block set (`protected`, `clean` or `absent` of
//! `super::Guards`) whose every change also sets or clears its bit in the
//! block's byte in [`STATES`]. Nothing reads the bytes to decide anything
//! yet: [`verify`] compares them with the sets, under the guards' lock, at
//! one asking in [`VERIFY_EVERY`], and the frame line says how many blocks
//! disagreed. Zero disagreements in m1 and the cell is the gate for step 3,
//! which answers from the bytes without the lock.
//!
//! Order: a bit is set after the set takes the block and cleared before the
//! set lets it go, so a reader without the lock never sees a block as more
//! protected or cleaner than the set says it is.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicPtr, AtomicU8, AtomicU64, Ordering};

/// Bits of a block's byte.
pub(super) const PROTECTED: u8 = 1;
pub(super) const CLEAN: u8 = 2;
pub(super) const ABSENT: u8 = 4;
pub(super) const VIEWED: u8 = 8;

/// Blocks a piece: 4 GiB of address space.
const PIECE_BLOCKS: usize = 1 << 16;
/// Pieces: 128 TiB.
const PIECES: usize = 1 << 15;

type Piece = [AtomicU8; PIECE_BLOCKS];

/// A byte per block, in pieces made when first needed and never let go.
pub(super) struct States([AtomicPtr<Piece>; PIECES]);

pub(super) static STATES: States = States([const { AtomicPtr::new(std::ptr::null_mut()) }; PIECES]);

impl States {
    fn piece(&self, block: usize) -> Option<&Piece> {
        let p = self.0.get(block / PIECE_BLOCKS)?.load(Ordering::Acquire);
        // SAFETY: null, or a piece made by `made`, never freed.
        unsafe { p.as_ref() }
    }

    fn made(&self, block: usize) -> Option<&Piece> {
        let place = self.0.get(block / PIECE_BLOCKS)?;
        if place.load(Ordering::Acquire).is_null() {
            let new: *mut Piece =
                Box::into_raw(Box::new([const { AtomicU8::new(0) }; PIECE_BLOCKS]));
            if place
                .compare_exchange(
                    std::ptr::null_mut(),
                    new,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_err()
            {
                // SAFETY: made above and shown to nobody.
                drop(unsafe { Box::from_raw(new) });
            }
        }
        self.piece(block)
    }

    /// The block's byte (0 if never set).
    pub(super) fn get(&self, block: usize) -> u8 {
        self.piece(block)
            .map_or(0, |p| p[block % PIECE_BLOCKS].load(Ordering::SeqCst))
    }

    fn set(&self, block: usize, bit: u8) {
        if let Some(p) = self.made(block) {
            p[block % PIECE_BLOCKS].fetch_or(bit, Ordering::SeqCst);
        }
    }

    fn clear(&self, block: usize, bit: u8) {
        if let Some(p) = self.piece(block) {
            p[block % PIECE_BLOCKS].fetch_and(!bit, Ordering::SeqCst);
        }
    }

    /// Whether every block of `[first, last)` has all of `bits` (not so of
    /// an empty range).
    pub(super) fn all(&self, first: usize, last: usize, bits: u8) -> bool {
        first < last && (first..last).all(|b| self.get(b) & bits == bits)
    }
}

/// Per 64 KiB page: the asking that last found it written, as the
/// journal's `written` says (`super::note` raises both, under the journal's
/// lock; the journal never lowers or forgets a page). Read by
/// `super::nothing_noted` with `VICTORY_JOURNAL_FLAT`, under the same lock,
/// instead of walking the tree over the range.
pub(super) struct Stamps([AtomicPtr<StampPiece>; PIECES]);
type StampPiece = [AtomicU64; PIECE_BLOCKS];

pub(super) static STAMPS: Stamps = Stamps([const { AtomicPtr::new(std::ptr::null_mut()) }; PIECES]);

impl Stamps {
    fn piece(&self, page: usize) -> Option<&StampPiece> {
        let p = self.0.get(page / PIECE_BLOCKS)?.load(Ordering::Acquire);
        // SAFETY: null, or a piece made by `raise`, never freed.
        unsafe { p.as_ref() }
    }

    /// Page `page` was found written at asking `now`.
    pub(super) fn raise(&self, page: usize, now: u64) {
        let Some(place) = self.0.get(page / PIECE_BLOCKS) else {
            return;
        };
        if place.load(Ordering::Acquire).is_null() {
            let new: *mut StampPiece =
                Box::into_raw(Box::new([const { AtomicU64::new(0) }; PIECE_BLOCKS]));
            if place
                .compare_exchange(
                    std::ptr::null_mut(),
                    new,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_err()
            {
                // SAFETY: made above and shown to nobody.
                drop(unsafe { Box::from_raw(new) });
            }
        }
        if let Some(p) = self.piece(page) {
            p[page % PIECE_BLOCKS].fetch_max(now, Ordering::Release);
        }
    }

    /// The asking that last found `page` written (0: never).
    #[allow(dead_code)]
    pub(super) fn get(&self, page: usize) -> u64 {
        self.piece(page)
            .map_or(0, |p| p[page % PIECE_BLOCKS].load(Ordering::Acquire))
    }

    /// Whether no page of `first..first + taken.len()` was found written
    /// after the asking `taken` holds for it.
    pub(super) fn none_after(&self, first: usize, taken: &[u64]) -> bool {
        let mut page = first;
        let end = first + taken.len();
        while page < end {
            let stop = ((page / PIECE_BLOCKS + 1) * PIECE_BLOCKS).min(end);
            if let Some(p) = self.piece(page) {
                let from = page % PIECE_BLOCKS;
                let stamps = &p[from..from + (stop - page)];
                let mine = &taken[page - first..stop - first];
                if stamps
                    .iter()
                    .zip(mine)
                    .any(|(s, &t)| s.load(Ordering::Acquire) > t)
                {
                    return false;
                }
            }
            page = stop;
        }
        true
    }
}

/// A block set whose changes are mirrored in [`STATES`] (bit `BIT`).
pub(super) struct Mirrored<const BIT: u8>(BTreeSet<usize>);

impl<const BIT: u8> Mirrored<BIT> {
    pub(super) const fn new() -> Self {
        Mirrored(BTreeSet::new())
    }

    pub(super) fn contains(&self, block: &usize) -> bool {
        self.0.contains(block)
    }

    pub(super) fn insert(&mut self, block: usize) -> bool {
        let new = self.0.insert(block);
        STATES.set(block, BIT);
        new
    }

    pub(super) fn remove(&mut self, block: &usize) -> bool {
        STATES.clear(*block, BIT);
        self.0.remove(block)
    }

    pub(super) fn range<R: std::ops::RangeBounds<usize>>(
        &self,
        range: R,
    ) -> std::collections::btree_set::Range<'_, usize> {
        self.0.range(range)
    }

    pub(super) fn extend(&mut self, blocks: impl IntoIterator<Item = usize>) {
        for block in blocks {
            self.insert(block);
        }
    }

    #[allow(dead_code)]
    pub(super) fn len(&self) -> usize {
        self.0.len()
    }
}

/// One asking in this many is verified.
#[cfg(not(test))]
pub(super) const VERIFY_EVERY: u64 = 64;
/// (Every asking in tests, which then fail at a disagreement.)
#[cfg(test)]
pub(super) const VERIFY_EVERY: u64 = 1;

/// Since the last line: askings verified, blocks looked at, blocks whose
/// byte disagreed with the sets.
static VERIFIED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static CALLS: AtomicU64 = AtomicU64::new(0);

/// Under the guards' lock: at one call in [`VERIFY_EVERY`], compares the
/// bytes of `[first, last)` with the sets.
pub(super) fn verify(
    first: usize,
    last: usize,
    protected: &Mirrored<PROTECTED>,
    clean: &Mirrored<CLEAN>,
    absent: &Mirrored<ABSENT>,
    viewed: &Mirrored<VIEWED>,
) {
    use Ordering::Relaxed;
    if !CALLS.fetch_add(1, Relaxed).is_multiple_of(VERIFY_EVERY) {
        return;
    }
    // (A first asking of a big heap covers thousands of blocks: at most
    // 4,096 of them are looked at.)
    let last = last.min(first + 4096);
    let mut wrong = 0u64;
    for b in first..last {
        let want = u8::from(protected.contains(&b)) * PROTECTED
            | u8::from(clean.contains(&b)) * CLEAN
            | u8::from(absent.contains(&b)) * ABSENT
            | u8::from(viewed.contains(&b)) * VIEWED;
        if STATES.get(b) & (PROTECTED | CLEAN | ABSENT | VIEWED) != want {
            if cfg!(test) {
                panic!(
                    "block {b:#x}: state byte {:#x}, the sets say {want:#x}",
                    STATES.get(b)
                );
            }
            wrong += 1;
            if VERIFIED[2].load(Relaxed) + wrong <= 8 {
                tracing::warn!(
                    block = b,
                    byte = STATES.get(b),
                    want,
                    "page tracker: a block's state byte disagrees with the guards' sets"
                );
            }
        }
    }
    VERIFIED[0].fetch_add(1, Relaxed);
    VERIFIED[1].fetch_add((last - first) as u64, Relaxed);
    VERIFIED[2].fetch_add(wrong, Relaxed);
}

/// The frame line.
pub(super) fn line() {
    use Ordering::Relaxed;
    let [askings, blocks, wrong] = [0, 1, 2].map(|i| VERIFIED[i].swap(0, Relaxed));
    if askings > 0 {
        tracing::info!(
            "page tracker: state bytes verified at {askings} askings ({blocks} blocks): {wrong} disagreed with the guards' sets"
        );
    }
}

#[cfg(test)]
mod stamp_tests {
    use super::*;

    #[test]
    fn serial_stamps_answer_as_the_tree_would() {
        // A page near the end of a piece and the next piece's first pages.
        let base = 7 * PIECE_BLOCKS + PIECE_BLOCKS - 2;
        let taken = [5u64, 5, 5, 5];
        assert!(STAMPS.none_after(base, &taken), "never written");
        STAMPS.raise(base + 1, 5);
        assert!(
            STAMPS.none_after(base, &taken),
            "written at the asking taken"
        );
        STAMPS.raise(base + 2, 6);
        assert!(
            !STAMPS.none_after(base, &taken),
            "written after, in the next piece"
        );
        assert!(STAMPS.none_after(base, &taken[..2]), "outside the range");
        STAMPS.raise(base + 2, 3);
        assert_eq!(STAMPS.get(base + 2), 6, "never lowered");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serial_a_mirrored_set_keeps_its_bit() {
        let mut p = Mirrored::<PROTECTED>::new();
        let mut c = Mirrored::<CLEAN>::new();
        let b = 0x7000_1234;
        p.insert(b);
        c.extend([b, b + 1]);
        assert_eq!(STATES.get(b) & (PROTECTED | CLEAN), PROTECTED | CLEAN);
        assert_eq!(STATES.get(b + 1) & (PROTECTED | CLEAN), CLEAN);
        assert!(c.remove(&b));
        assert_eq!(STATES.get(b) & (PROTECTED | CLEAN), PROTECTED);
        assert!(STATES.all(b, b + 1, PROTECTED));
        assert!(!STATES.all(b, b + 2, PROTECTED));
        p.remove(&b);
        c.remove(&(b + 1));
        assert_eq!(STATES.get(b) & (PROTECTED | CLEAN), 0);
    }
}
