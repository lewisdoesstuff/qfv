//! The physical page table (class B): which physical section page shows at
//! each 64 KiB virtual page, its aliases, its card backing, which virtual
//! pages are bound to which backing, and when each backed page was last
//! named. Owner: vk-mem (WP-M1 interface, Haiku body).
//!
//! **Naming-by-bound** (Mythos, `stage3-section-views-2026-11-30.md`
//! ~l.303): a page gets card backing when it is first *named* to the card.
//! Naming sets a bit (no lock, no lookup). The submission backs and fills
//! the pages named for the first time, before the lists that named them run.
//! A page never named is CPU memory: no backing, no push. (The pool is
//! 6.3 GB mapped; the card can't hold it all and never reads most of it.)
//!
//! Two kinds of name (stage3 ~l.331, run 785 notes):
//! - **per-use names** ([`PageTable::name`]): root, vertex, index, copy and
//!   indirect addresses. They come again with every submission that uses
//!   them, so a page not named for a while is cold.
//! - **pins** ([`PageTable::pin`]/[`PageTable::unpin`]): a heap descriptor
//!   names its range once, at its create call, and is then used for minutes
//!   without the CPU seeing it. A pinned virtual page is never cold, and a
//!   physical page mapped later at a pinned address (`CopyPageMappings`) is
//!   named by the map itself.
//!
//! **Concurrency** (review re-2, C-new-1.2). Every method takes `&self`; the
//! backend holds a plain `PageTable`, never a `Mutex<PageTable>`.
//! - **Lock-free, any thread:** [`phys_at`](PageTable::phys_at),
//!   [`resolve`](PageTable::resolve), [`for_each_run`](PageTable::for_each_run),
//!   [`name`](PageTable::name), [`pin`](PageTable::pin),
//!   [`unpin`](PageTable::unpin), [`pinned`](PageTable::pinned). They read
//!   and write only the flat atomic arrays below (no lock, no allocation
//!   except `resolve`'s result, no hashing).
//! - **Cold path, internal mutex:** `map`/`unmap` (xmem, ~560 a second) and
//!   everything about backing, aliases, binds and stamps.
//! - **Submission sequence:** `take_newly_named`, `set_backing`,
//!   `take_binds`, `cold`, `clear_backing` and `drop_section` are called by
//!   one thread at a time, in submission order (the backend's submit path).
//!   They are memory-safe from any thread (internal mutex), but the bind
//!   order they produce is the submission order they are called in.
//!
//! **Flat arrays** (allocated zeroed, so untouched parts cost no memory):
//! for a window of `n = len / PAGE` virtual pages (the sparse pool's
//! 112 GiB from 2^34: 1,835,008 pages):
//! - `map`: `n × AtomicU64`, 14 MiB; 0 = unmapped, else
//!   `(section + 1) << 32 | page` (so `SectionId(u32::MAX)` is refused);
//! - `named`: `n` bits (224 KiB) set by `name`/`pin`, plus a summary word per
//!   64 words, so `take_newly_named` scans only words that have a bit set;
//! - `pins`: `n × AtomicU32`, 7 MiB.
//!
//! **Binds.** There is one path for sparse binds: every change of what a
//! virtual page should be bound to is queued here, in call order, and the
//! backend drains them with [`PageTable::take_binds`] at submission (L25:
//! binds follow the page table in submission order). `map` never binds by
//! itself (review re-2 C-new-1.4: no `Option<Backing>` return). The
//! invariant: a virtual page is bound to the zero page, to the backing of
//! the physical page mapped there, or (after an unmap) to the backing of
//! the physical page last mapped there while that backing lives. So a
//! backing that goes ([`clear_backing`](PageTable::clear_backing),
//! [`drop_section`](PageTable::drop_section)) first queues a zero bind at
//! every virtual page still bound to it, and its memory may be reused only
//! after those binds.
//!
//! **Parking (WP-M13).** A backed page always has a bound address, or the
//! pool has no way to push to, fill or read it. A `map` over a virtual page
//! that was a backing's last bound one (the page shown there, or a ghost an
//! `unmap` left) queues one more bind in the same batch: the backing at a
//! *parking page* ([`PARK_PAGES`] of them, just past the window, recycled
//! when the backing gets a title address again or goes). The engine takes a
//! CPU-owned parked page's backing back at the next submission
//! ([`give_back`](PageTable::give_back)); a card-owned one stays parked.
//! [`set_backing`](PageTable::set_backing) of a page with no alias refuses.
//! A full parking area leaves the old behaviour (counted, logged).

use crate::fxhash::{FxHashMap as HashMap, FxHashSet as HashSet};
#[cfg(not(loom))]
use std::alloc::{Layout, alloc_zeroed, dealloc, handle_alloc_error};
use std::ops::Deref;
#[cfg(not(loom))]
use std::ptr::NonNull;

use crate::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use crate::sync::{Mutex, MutexGuard, PoisonError};
use crate::{PAGE, PhysPage, PhysRange, Range, SectionId};

pub mod compact;
pub mod shrink;

/// Marker: the all-zero bit pattern is a valid value of the type (so a zeroed
/// allocation of it is initialised).
///
/// # Safety
/// Implement only for types whose all-zero bytes are a valid value and which
/// are not zero-sized.
#[cfg(not(loom))]
pub(crate) unsafe trait ZeroValid {}
// SAFETY: an atomic integer has the layout of its integer; 0 is a valid one.
#[cfg(not(loom))]
unsafe impl ZeroValid for AtomicU64 {}
// SAFETY: as above.
#[cfg(not(loom))]
unsafe impl ZeroValid for AtomicU32 {}

/// Under loom the atomics are loom's (zeroed bytes are not one of them):
/// the arrays are built element by element, and the models are tiny.
#[cfg(loom)]
pub(crate) trait ZeroValid {
    fn zero() -> Self;
}
#[cfg(loom)]
impl ZeroValid for AtomicU64 {
    fn zero() -> Self {
        AtomicU64::new(0)
    }
}
#[cfg(loom)]
impl ZeroValid for AtomicU32 {
    fn zero() -> Self {
        AtomicU32::new(0)
    }
}
#[cfg(loom)]
pub(crate) struct ZeroedArray<T: ZeroValid>(Box<[T]>);
#[cfg(loom)]
impl<T: ZeroValid> ZeroedArray<T> {
    pub(crate) fn new(len: usize) -> ZeroedArray<T> {
        ZeroedArray((0..len).map(|_| T::zero()).collect())
    }
}
#[cfg(loom)]
impl<T: ZeroValid> Deref for ZeroedArray<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.0
    }
}

/// A fixed-length array allocated with `alloc_zeroed`: no per-element
/// constructor runs, so the OS maps zero pages lazily and an untouched page
/// of the table costs no memory (the 14 MiB map of a 112 GiB window).
#[cfg(not(loom))]
pub(crate) struct ZeroedArray<T: ZeroValid> {
    ptr: NonNull<T>,
    len: usize,
}

#[cfg(not(loom))]
impl<T: ZeroValid> ZeroedArray<T> {
    pub(crate) fn new(len: usize) -> ZeroedArray<T> {
        assert!(len > 0, "empty page table array");
        let layout = Layout::array::<T>(len).expect("page table array too large");
        // SAFETY: `layout` has a non-zero size (`len > 0`, `T` is not zero-sized).
        let raw = unsafe { alloc_zeroed(layout) }.cast::<T>();
        let Some(ptr) = NonNull::new(raw) else {
            handle_alloc_error(layout)
        };
        ZeroedArray { ptr, len }
    }
}

#[cfg(not(loom))]
impl<T: ZeroValid> Deref for ZeroedArray<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        // SAFETY: `ptr` is an allocation of `len` zeroed `T`s made by `new`
        // and live until `drop`; all-zero is a valid `T` (`ZeroValid`); only
        // shared references are handed out (`T` is an atomic).
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

#[cfg(not(loom))]
impl<T: ZeroValid> Drop for ZeroedArray<T> {
    fn drop(&mut self) {
        let layout = Layout::array::<T>(self.len).expect("layout was valid in new");
        // SAFETY: allocated in `new` with this same layout, freed once.
        unsafe { dealloc(self.ptr.as_ptr().cast::<u8>(), layout) }
    }
}

// SAFETY: the array owns its allocation, like a `Box<[T]>`.
#[cfg(not(loom))]
unsafe impl<T: ZeroValid + Send> Send for ZeroedArray<T> {}
// SAFETY: it hands out only `&[T]`, like a `Box<[T]>`.
#[cfg(not(loom))]
unsafe impl<T: ZeroValid + Sync> Sync for ZeroedArray<T> {}

/// `PhysPage` as one word: `(section + 1) << 32 | page`; 0 = unmapped.
fn encode(p: PhysPage) -> u64 {
    ((u64::from(p.section.0) + 1) << 32) | u64::from(p.page)
}

fn decode(v: u64) -> Option<PhysPage> {
    (v != 0).then(|| PhysPage {
        section: SectionId(((v >> 32) - 1) as u32),
        page: v as u32,
    })
}

/// Bits `lo..=hi` of a word (`lo <= hi <= 63`).
fn bit_mask(lo: usize, hi: usize) -> u64 {
    (u64::MAX >> (63 - (hi - lo))) << lo
}

/// The card backing of a physical page (backend-defined: block + page).
///
/// `Backing { block: u32::MAX, page: u32::MAX }` cannot be bound (it has no
/// encoding in the bound table; `set_backing` with it panics, as a map of
/// `SectionId(u32::MAX)` does). The sparse pool's blocks are indices into
/// its block list, far below that.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Backing {
    pub block: u32,
    pub page: u32,
}

/// Refuses the one backing with no [`encode_backing`] (see [`Backing`]).
/// Every backing enters the table through `set_backing(s_many)`, which call
/// this before they change anything.
#[inline]
fn check_backing(b: Backing) {
    assert!(
        b.block != u32::MAX || b.page != u32::MAX,
        "Backing {{ block: u32::MAX, page: u32::MAX }} cannot be bound"
    );
}

/// `Option<Backing>` as one word: `(block << 32 | page) + 1`; 0 = none.
#[inline]
fn encode_backing(b: Option<Backing>) -> u64 {
    match b {
        None => 0,
        Some(b) => {
            let raw = (u64::from(b.block) << 32) | u64::from(b.page);
            debug_assert!(raw != u64::MAX, "unchecked backing {b:?}");
            raw + 1
        }
    }
}

#[inline]
fn decode_backing(v: u64) -> Option<Backing> {
    (v != 0).then(|| Backing {
        block: ((v - 1) >> 32) as u32,
        page: (v - 1) as u32,
    })
}

/// What each virtual page is bound to as of the queued binds (vk-page-bind-opt,
/// uProf 1737: `Inner::bind` 12.2k cycles at a 46.9% L1 miss rate on the
/// submit thread, three hash-map probes a bind). One word per 64 KiB page of
/// the window and of the parking pages after it, [`encode_backing`]d: a bind
/// reads and writes one slot by index. Zero-allocated (`vec![0; n]`), so the
/// OS maps its pages lazily: the sparse pool's 112 GiB window costs 14 MiB of
/// address space and only the pages of slots ever bound in memory.
#[derive(Default)]
struct BoundTable {
    /// The window's first address (slot 0).
    base: u64,
    slots: Vec<u64>,
}

impl BoundTable {
    fn new(window: Range) -> BoundTable {
        let n = usize::try_from(window.len() / PAGE + PARK_PAGES).expect("window too large");
        BoundTable {
            base: window.start,
            slots: vec![0; n],
        }
    }

    /// The slot of virtual page `va` (in the window or a parking page; every
    /// bind is at one).
    #[inline]
    fn slot(&mut self, va: u64) -> &mut u64 {
        let i = va.wrapping_sub(self.base) / PAGE;
        match usize::try_from(i).ok().and_then(|i| self.slots.get_mut(i)) {
            Some(s) => s,
            None => panic!("bind at {va:#x}: outside the window and the parking pages"),
        }
    }
}

/// What the page table knows about one backing: the inverse of the bound
/// table and the page it belongs to (the old `bound_rev` and `page_of` maps,
/// so a bind or a backing change looks a backing up once).
#[derive(Clone, Default)]
struct RevSlot {
    /// The virtual pages bound to the backing (in bind order; `None` = none).
    vas: Option<VaSet>,
    /// The physical page the live backing belongs to.
    page: Option<PhysPage>,
}

impl RevSlot {
    fn is_empty(&self) -> bool {
        self.vas.is_none() && self.page.is_none()
    }
}

/// Backings with `block < REV_BLOCKS` and `page < REV_PAGES` sit in the dense
/// part of [`RevTable`]; any other in its hash fallback. The sparse pool's
/// blocks are 64 pages (`victory-vk` `BLOCK_PAGES`) and number at most a few
/// thousand, so every backing it hands out is dense.
const REV_BLOCKS: u32 = 1 << 16;
const REV_PAGES: u32 = 1 << 12;

/// Backing → [`RevSlot`]: per block a vector of slots indexed by page
/// (grown on demand, at least 64 at a time), and a map for the rest.
#[derive(Default)]
struct RevTable {
    dense: Vec<Vec<RevSlot>>,
    other: HashMap<Backing, RevSlot>,
}

impl RevTable {
    #[inline]
    fn dense_at(b: Backing) -> Option<(usize, usize)> {
        (b.block < REV_BLOCKS && b.page < REV_PAGES).then_some((b.block as usize, b.page as usize))
    }

    #[inline]
    fn get(&self, b: Backing) -> Option<&RevSlot> {
        match Self::dense_at(b) {
            Some((k, p)) => self.dense.get(k)?.get(p),
            None => self.other.get(&b),
        }
    }

    /// The virtual pages bound to `b`, if any.
    #[inline]
    fn vas(&self, b: Backing) -> Option<&VaSet> {
        self.get(b)?.vas.as_ref()
    }

    /// The page live backing `b` belongs to.
    #[inline]
    fn page(&self, b: Backing) -> Option<PhysPage> {
        self.get(b)?.page
    }

    /// Runs `f` on `b`'s slot (an empty one if it has none); a fallback slot
    /// left empty is removed.
    #[inline]
    fn edit<R>(&mut self, b: Backing, f: impl FnOnce(&mut RevSlot) -> R) -> R {
        use std::collections::hash_map::Entry;
        match Self::dense_at(b) {
            Some((k, p)) => {
                if self.dense.len() <= k {
                    self.dense.resize_with(k + 1, Vec::new);
                }
                let block = &mut self.dense[k];
                if block.len() <= p {
                    block.resize_with((p + 1).max(64), RevSlot::default);
                }
                f(&mut block[p])
            }
            None => match self.other.entry(b) {
                Entry::Occupied(mut e) => {
                    let out = f(e.get_mut());
                    if e.get().is_empty() {
                        e.remove();
                    }
                    out
                }
                Entry::Vacant(e) => {
                    let mut slot = RevSlot::default();
                    let out = f(&mut slot);
                    if !slot.is_empty() {
                        e.insert(slot);
                    }
                    out
                }
            },
        }
    }
}

/// One sparse bind for the backend to make, in [`PageTable::take_binds`]
/// order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bind {
    /// The 64 KiB virtual page (title address).
    pub va: u64,
    /// What to bind there; `None` = the pool's zero page (never "unbound":
    /// pages stay bound, condition 1).
    pub to: Option<Backing>,
}

/// What the submission must do for pages named since the last take.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct NewlyNamed {
    /// Physical pages that need backing, in address order of their first
    /// named alias, each once: allocate, zero or fill from current bytes,
    /// then [`PageTable::set_backing`] (which queues the binds at every
    /// alias).
    pub back: Vec<PhysPage>,
    /// Named virtual pages with no physical page mapped (counted, R11; the
    /// card reads the zero page there).
    pub unmapped: u32,
    /// The title addresses of those pages, in address order. The page table
    /// doesn't know classes: a name inside the window may be class A or C
    /// memory (the window is `[0, 2^37)`), so the engine counts only the
    /// ones whose home is class B (`SubmissionPlan::unmapped_named`).
    pub unmapped_at: Vec<u64>,
    /// Named pages that were already backed (their stamp was refreshed).
    pub stamped: u32,
}

/// Parking pages: pool pages just past the table's window (16384 = 1 GiB of
/// address space). When a remap takes away a backing's last bound address, the
/// backing is bound at one of them instead (WP-M13), so `SparsePool::target`
/// still finds it: pushes, fills and copy-backs keep working, and a card-owned
/// page's bytes stay reachable. No title address resolves there (outside the
/// window, the range table and the address table), and the sparse buffer
/// covers them (`victory-vk`'s `PARK_SIZE`).
pub const PARK_PAGES: u64 = 16384;

/// How many parking-area-full reports are printed.
const PARK_FULL_LOGGED: u64 = 16;

/// Exact counters (for the frame log).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PageCounters {
    /// Backings parked now (no title address bound, one parking address).
    pub parked: u64,
    /// The most backings parked at once.
    pub parked_peak: u64,
    /// Times a backing lost its last address with no free parking page (the
    /// backing is then orphaned, as before WP-M13). Should stay 0.
    pub parking_full: u64,
    /// Virtual pages with a physical page mapped.
    pub mapped: u64,
    /// Physical pages with card backing.
    pub backed: u64,
    /// Virtual pages with a pin count above 0.
    pub pinned: u64,
    /// Names (per-use or pin) that fell outside the window, all time (class A
    /// and C ranges are expected here; they need no backing).
    pub outside: u64,
}

/// Class B's page table. See the module doc for which methods are
/// lock-free.
///
/// **Implementation notes.**
/// - A map entry is written with `Release` (under the mutex) and read with
///   `Acquire`; a named bit and its summary bit are set with `AcqRel`
///   read-modify-writes. `name` sets the word first and the summary second;
///   `take_newly_named` swaps the summary to 0 first and then each word it
///   named: a bit set concurrently is either seen by this take or leaves its
///   summary bit set for the next one. No bit is lost.
/// - `name` skips its read-modify-writes when the word bits *and* the
///   summary bit are already set (a pure read of two shared lines). That is
///   exact for the submit thread, which is the only caller of
///   `take_newly_named` (a name racing with a take on another thread is an
///   early hint at best, as the contract of `take_newly_named` says).
///   **`pin` never skips** (vk-mem review): it runs on title threads with
///   no lock, and a plain load there may still see a bit a concurrent take
///   has already swapped away; the skip would then lose the pin's name, and
///   a pinned descriptor's page would never be backed. Its RMW is ordered
///   against the take's swap, so the bit is seen by that take or left for
///   the next. `map` may skip: it holds the mutex the take holds.
/// - Backing, aliases, binds and stamps live in [`Inner`] behind one mutex;
///   `take_newly_named` holds it for the whole take, so a `map` cannot
///   interleave with the resolution of the pages it names. `name` and `pin`
///   never take it.
/// - `map` names a pinned address *after* its `Release` store of the entry,
///   and `pin` raises the pin count *before* it names: a take that sees a
///   pin's named bit sees the entry of every map that finished before it,
///   and a map that finishes after the take sees the pin (the mutex orders
///   the two), so a pinned page is never named without its entry nor mapped
///   without its name.
/// - `cold` scans every backed page (O(backed pages)): it is called under
///   memory pressure, not per frame.
/// - `unpin` and `pin` over a range do one atomic per virtual page, or (Wave
///   27A, [`crate::pin_tree`]) one per node of its power-of-two tiling.
pub struct PageTable {
    window: Range,
    /// `n` words, [`encode`]d physical pages; 0 = unmapped.
    map: ZeroedArray<AtomicU64>,
    /// `n` words: the low 32 bits of `map_seq` at each slot's last change
    /// (WP-M27); 0 = never changed. Stored before the slot's `map` entry,
    /// so a reader that sees the new entry sees the new stamp.
    stamp: ZeroedArray<AtomicU32>,
    /// Counts every change of a slot's mapping (map, remap, unmap, section
    /// drop). Only moved under the mutex; read lock-free (WP-M27).
    map_seq: Padded<AtomicU64>,
    /// `n` bits: named since the last take.
    named: ZeroedArray<AtomicU64>,
    /// One bit per word of `named`: that word may have a bit set.
    summary: ZeroedArray<AtomicU64>,
    /// `n` bits (main 12-04, WPR run 1320: names and takes were 24% of the
    /// submit thread, every page named again by each of ~28 submissions a
    /// frame): the page was taken this frame (`Inner::done_frame`) and was
    /// backed then. `name` skips a word whose pages are all done; the take
    /// skips done bits. A slot's change clears its bit (and names it again
    /// when it was set); a lost backing clears its aliases' bits.
    done: ZeroedArray<AtomicU64>,
    /// `n` bits: a name of the page was skipped for its done bit this frame
    /// (what a slot change must name again).
    skipped: ZeroedArray<AtomicU64>,
    /// Pin counts per virtual page (with `pin_up`: the level-0 nodes).
    pins: ZeroedArray<AtomicU32>,
    /// Wave 27A: the pin counts of levels 1.. of the node tiling (`None`:
    /// per-page counts only, as before).
    pin_up: Option<crate::pin_tree::PinLevels>,
    /// Virtual pages with a pin count above 0 (kept without `pin_up` only).
    pinned_pages: Padded<AtomicU64>,
    /// Names that fell (partly) outside the window.
    outside: Padded<AtomicU64>,
    /// `inner.parked.len()`, kept for a lock-free check.
    parked_now: Padded<AtomicU64>,
    /// [`PageTable::cold_youngest`].
    cold_youngest: AtomicU64,
    inner: Padded<Mutex<Inner>>,
}

/// Pads its contents to cache lines of their own (128 bytes: the spatial
/// prefetcher pairs lines). vk-page-bind-opt (uProf 1737: `Engine::pin` at
/// IPC 0.61): the table's written words (`map_seq`, the counters, the mutex)
/// shared lines with the array pointers that every lock-free `name`, `pin`
/// and `phys_at` reads, so each count or lock on one thread made the others
/// miss on their next lookup.
#[repr(align(128))]
struct Padded<T>(T);

impl<T> Deref for Padded<T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        &self.0
    }
}

/// A physical page's card backing.
#[derive(Clone, Copy)]
struct BackedInfo {
    backing: Backing,
}

/// The cold-path state, behind the table's mutex. Invariants:
/// - `aliases[p]` is the sorted list of virtual pages whose map entry is `p`
///   (no empty lists);
/// - `bound[va]` and `rev[b].vas` are each other's inverse and hold the
///   backing every virtual page is bound to as of the queued binds (absent =
///   the zero page);
/// - `sections[s]` holds the pages of section `s` that have an alias or a
///   backing (no empty sets).
/// Inline single-VA set so 99%+ of `rev` and `aliases` entries avoid
/// heap-allocating a `Vec<u64>` (eliminates cross-thread alloc/free and an L3
/// pointer-chase miss on every `Inner::bind` / `map` / `unmap`).
#[derive(Clone, Debug)]
enum VaSet {
    One(u64),
    Many(Vec<u64>),
}

impl VaSet {
    #[inline]
    fn as_slice(&self) -> &[u64] {
        match self {
            VaSet::One(va) => std::slice::from_ref(va),
            VaSet::Many(v) => v.as_slice(),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            VaSet::One(_) => 1,
            VaSet::Many(v) => v.len(),
        }
    }

    #[inline]
    fn to_vec(&self) -> Vec<u64> {
        match self {
            VaSet::One(va) => vec![*va],
            VaSet::Many(v) => v.clone(),
        }
    }

    #[inline]
    fn insert_sorted(&mut self, va: u64) {
        match self {
            VaSet::One(cur) => {
                if *cur == va {
                    return;
                }
                let (a, b) = if *cur < va { (*cur, va) } else { (va, *cur) };
                *self = VaSet::Many(vec![a, b]);
            }
            VaSet::Many(v) => {
                if let Err(at) = v.binary_search(&va) {
                    v.insert(at, va);
                }
            }
        }
    }

    /// Removes `va` from a sorted set. Returns `true` if the set is now empty.
    #[inline]
    fn remove_sorted(&mut self, va: u64) -> bool {
        match self {
            VaSet::One(cur) => *cur == va,
            VaSet::Many(v) => {
                if let Ok(at) = v.binary_search(&va) {
                    v.remove(at);
                }
                if v.len() == 1 {
                    let only = v[0];
                    *self = VaSet::One(only);
                    false
                } else {
                    v.is_empty()
                }
            }
        }
    }

    #[inline]
    fn push_unsorted(&mut self, va: u64) {
        match self {
            VaSet::One(cur) => {
                *self = VaSet::Many(vec![*cur, va]);
            }
            VaSet::Many(v) => v.push(va),
        }
    }

    /// Removes `va` from an unsorted set. Returns `true` if the set is now empty.
    #[inline]
    fn swap_remove(&mut self, va: u64) -> bool {
        match self {
            VaSet::One(cur) => *cur == va,
            VaSet::Many(v) => {
                if let Some(at) = v.iter().position(|&x| x == va) {
                    v.swap_remove(at);
                }
                if v.len() == 1 {
                    let only = v[0];
                    *self = VaSet::One(only);
                    false
                } else {
                    v.is_empty()
                }
            }
        }
    }
}

/// H20 (`VICTORY_VK_HOT_FX_MEMO`, the hot pre-judge's kept effects): the
/// alias lists of a set of physical pages, kept current by
/// [`PageTable::refresh_alias_memo`] through the table's log of alias
/// changes. The kept runs' pages are the same few hundred hot pages at
/// every release, and their aliases rarely change, so a refresh is a merge
/// of two sorted lists with a look-up only for the pages new to the memo or
/// changed since it was last refreshed, instead of a probe into the
/// table's alias map (hundreds of thousands of entries, a miss each) for
/// every page under the table's lock.
#[derive(Default)]
pub struct AliasMemo {
    /// The table's `alias_seq` the memo is current at (`None`: empty).
    seq: Option<u64>,
    /// The pages held, ascending, and their lists: page `i`'s are
    /// `vas[ends[i - 1]..ends[i]]` (from 0 for the first).
    pages: Vec<PhysPage>,
    ends: Vec<u32>,
    vas: Vec<u64>,
    /// Scratch of a refresh (kept for its capacity).
    n_pages: Vec<PhysPage>,
    n_ends: Vec<u32>,
    n_vas: Vec<u64>,
    changed: Vec<PhysPage>,
    /// The last refresh's `pages[k]`'s place in `pages`.
    want: Vec<u32>,
    /// `[pages copied from the memo, pages looked up, memos started again]`
    /// since the last [`take_stats`](AliasMemo::take_stats).
    stats: [u64; 3],
}

impl AliasMemo {
    /// The alias list (ascending) of the last refresh's `pages[k]`.
    #[inline]
    pub fn aliases(&self, k: usize) -> &[u64] {
        let i = self.want[k] as usize;
        let lo = if i == 0 { 0 } else { self.ends[i - 1] as usize };
        &self.vas[lo..self.ends[i] as usize]
    }

    /// Takes and zeroes `[from the memo, looked up, started again]`.
    pub fn take_stats(&mut self) -> [u64; 3] {
        std::mem::take(&mut self.stats)
    }

    /// The pages held (tests).
    #[cfg(test)]
    pub(crate) fn held(&self) -> usize {
        self.pages.len()
    }
}

#[cfg(test)]
mod alias_memo_tests;
mod named;
#[cfg(test)]
pub(crate) use named::TAKE_DENSE;

/// How a scan of every backed page holds the table's lock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Walk {
    /// In one hold: every other user of the table waits for the whole scan.
    Whole,
    /// A piece at a time, for a thread beside the submitter's. A page may
    /// change between its listing and its look-up, so what such a scan finds
    /// must be checked again ([`PageTable::still_cold`],
    /// [`PageTable::clear_backing`]).
    Pieces,
}

/// [`PageTable::cold_walk`]'s order: recalled, class, not drainable, the
/// block's live pages, the block, age (the last inverted, as the class).
type ColdKey = (bool, u32, bool, u32, u32, u32);

/// How long a page is idle, in steps: 0 up to 120 frames, then one more each
/// time it doubles, up to 6 (past 3,840).
fn idle_class(age: u32) -> u32 {
    (age.max(1).div_ceil(120).next_power_of_two().ilog2()).min(6)
}

/// Pages a hold of [`Walk::Pieces`] looks at.
const WALK_PIECE: usize = 512;
/// Between two pieces (a scan of 3 GB is some 90).
const WALK_PAUSE: std::time::Duration = std::time::Duration::from_micros(200);

/// Pages mapped or unmapped in one hold of the table's lock
/// ([`PageTable::map_many`]): some ten microseconds.
pub(crate) const MAP_PIECE: usize = 32;

#[derive(Default)]
struct Inner {
    /// The frame of the latest take (stamps `set_backing`).
    frame: u32,
    /// The frame the `done` bits are of (`start_frame` clears them for
    /// another).
    done_frame: Option<u32>,
    /// Words of `done` with a bit set, by the phase of the frame that clears
    /// them (one list, phase 0, with [`done_stagger_on`] off).
    done_words: Vec<Vec<u32>>,
    /// This table's stride and stagger (tests), not the process's.
    done_force: Option<(u32, bool)>,
    /// When each live backing's page was last named.
    last_named: named::NamedTable,
    /// Takes so far (wrapping): [`named::Named::take`].
    takes: u32,
    /// The take's dedupe of the pages to back, kept for its capacity (WPR 1320: a new set each
    /// take spent ~6% of the submit thread growing).
    seen: HashSet<PhysPage>,
    /// Virtual pages with an entry in `map`.
    mapped: u64,
    aliases: HashMap<PhysPage, VaSet>,
    backed: HashMap<PhysPage, BackedInfo>,
    /// The backing each virtual page is bound to (`bound[va]`).
    bound: BoundTable,
    /// Per backing: the virtual pages bound to it (`bound_rev[b]`) and the
    /// page it belongs to while it lives (`page_of[b]`).
    rev: RevTable,
    sections: HashMap<SectionId, HashSet<u32>>,
    binds: Vec<Bind>,
    /// The first parking address (the window's end).
    park_base: u64,
    /// Parking pages handed out so far (a bump pointer), and returned ones.
    park_next: u64,
    park_free: Vec<u64>,
    /// Backing → its parking address (a parked backing has no other bound
    /// address, or is about to be unparked).
    parked: HashMap<Backing, u64>,
    park_peak: u64,
    park_full: u64,
    /// vk-vram-fast-retire-and-reback: pages the budget's reclaim took and
    /// that were named and backed again soon after, with the frame they came
    /// back in ([`PageTable::note_recalled`]). [`PageTable::cold`] hands them
    /// out only after every other cold page, for `recall_frames` frames.
    recall: HashMap<PhysPage, u32>,
    /// How long a recalled page keeps that place (0: never; the default).
    recall_frames: u32,
    /// The frame `recall` was last pruned of expired entries.
    recall_pruned: u32,
    /// H29: a bind queued since the last take moves a virtual page off a
    /// real backing (a remap: the backend's flush of it waits for the card's
    /// readers). [`PageTable::remap_queued`].
    remap_queued: bool,
    /// [`PageTable::set_map_log`]: whether slot changes are logged.
    map_log_on: bool,
    /// Every slot that changed since the last take of the binds, in order:
    /// its address, and whether a page shows there now.
    map_log: Vec<(u64, bool)>,
    /// The part of `map_log` that the last take of the binds closed.
    map_log_taken: Vec<(u64, bool)>,
    /// H20 ([`AliasMemo`]): changes of `aliases` so far, and the pages of
    /// the last ones (`alias_log[i]` is change `alias_seq - len + i`; at
    /// most [`ALIAS_LOG_CAP`] kept).
    alias_seq: u64,
    alias_log: Vec<PhysPage>,
}

/// H20: the alias changes [`Inner::alias_log`] keeps (older ones are let go
/// in halves; a memo older than what is kept starts again).
const ALIAS_LOG_CAP: usize = 1 << 15;

impl Inner {
    /// Logs that slot `va` changed ([`PageTable::set_map_log`]).
    fn log_map(&mut self, va: u64, mapped: bool) {
        if self.map_log_on {
            self.map_log.push((va, mapped));
        }
    }

    /// The log so far belongs to the binds being taken.
    fn close_map_log(&mut self) {
        let mut log = std::mem::take(&mut self.map_log);
        self.map_log_taken.append(&mut log);
    }

    /// H20: `phys`'s alias list changed (every change of `aliases` calls
    /// this).
    #[inline]
    fn note_alias(&mut self, phys: PhysPage) {
        if self.alias_log.len() >= ALIAS_LOG_CAP {
            self.alias_log.drain(..ALIAS_LOG_CAP / 2);
        }
        self.alias_log.push(phys);
        self.alias_seq += 1;
    }

    /// Binds `b` at a parking page. False (counted, the first reports
    /// printed) if none is free: the backing stays orphaned.
    fn park(&mut self, b: Backing) -> bool {
        let va = match self.park_free.pop() {
            Some(va) => va,
            None if self.park_next < PARK_PAGES => {
                let va = self.park_base + self.park_next * PAGE;
                self.park_next += 1;
                va
            }
            None => {
                self.park_full += 1;
                if self.park_full <= PARK_FULL_LOGGED {
                    eprintln!(
                        "victory-mem: parking area full ({PARK_PAGES} pages): backing {b:?} \
                         is left with no bound address ({} so far)",
                        self.park_full
                    );
                }
                return false;
            }
        };
        self.bind(va, Some(b));
        self.park_peak = self.park_peak.max(self.parked.len() as u64);
        true
    }

    /// Gives `b`'s parking page back (a zero bind), if it has one.
    fn unpark(&mut self, b: Backing) {
        if self.parked.is_empty() {
            return;
        }
        if let Some(va) = self.parked.get(&b).copied() {
            self.bind(va, None);
        }
    }

    /// Whether `phys` still belongs in its section's page set.
    fn fix_member(&mut self, phys: PhysPage) {
        if self.aliases.contains_key(&phys) || self.backed.contains_key(&phys) {
            self.sections
                .entry(phys.section)
                .or_default()
                .insert(phys.page);
        } else if let Some(set) = self.sections.get_mut(&phys.section) {
            set.remove(&phys.page);
            if set.is_empty() {
                self.sections.remove(&phys.section);
            }
        }
    }

    fn add_alias(&mut self, phys: PhysPage, va: u64) {
        use std::collections::hash_map::Entry;
        self.note_alias(phys);
        match self.aliases.entry(phys) {
            Entry::Occupied(mut e) => e.get_mut().insert_sorted(va),
            Entry::Vacant(e) => {
                e.insert(VaSet::One(va));
            }
        }
        self.sections
            .entry(phys.section)
            .or_default()
            .insert(phys.page);
    }

    fn remove_alias(&mut self, phys: PhysPage, va: u64) {
        use std::collections::hash_map::Entry;
        if let Entry::Occupied(mut e) = self.aliases.entry(phys) {
            let emptied = e.get_mut().remove_sorted(va);
            if emptied {
                e.remove();
            }
            self.note_alias(phys);
            if emptied {
                self.fix_member(phys);
            }
        }
    }

    /// Queues "bind `va` to `to`" unless it is bound so already.
    /// Returns the previous backing bound at `va`.
    fn bind(&mut self, va: u64, to: Option<Backing>) -> Option<Backing> {
        let slot = self.bound.slot(va);
        let cur = decode_backing(*slot);
        if cur == to {
            return cur;
        }
        *slot = encode_backing(to);
        if let Some(old) = cur {
            self.remap_queued = true;
            self.rev.edit(old, |s| {
                if s.vas.as_mut().is_some_and(|v| v.swap_remove(va)) {
                    s.vas = None;
                }
            });
        }
        if let Some(b) = to {
            self.rev.edit(b, |s| match &mut s.vas {
                Some(v) => v.push_unsorted(va),
                None => s.vas = Some(VaSet::One(va)),
            });
        }
        if va >= self.park_base {
            // A parking page: track who sits there, recycle it when emptied.
            if let Some(old) = cur {
                self.parked.remove(&old);
            }
            match to {
                Some(b) => {
                    self.parked.insert(b, va);
                }
                None => self.park_free.push(va),
            }
        }
        self.binds.push(Bind { va, to });
        cur
    }

    /// Forgets `phys`'s backing and zero-binds every virtual page bound to
    /// it, in address order. Returns the backing.
    fn forget_backing(&mut self, phys: PhysPage) -> Option<Backing> {
        let info = self.backed.remove(&phys)?;
        let vas = self.rev.edit(info.backing, |s| {
            s.page = None;
            s.vas.clone()
        });
        match vas {
            Some(VaSet::One(va)) => {
                self.bind(va, None);
            }
            Some(VaSet::Many(mut vas)) => {
                vas.sort_unstable();
                for va in vas {
                    self.bind(va, None);
                }
            }
            None => {}
        }
        self.fix_member(phys);
        Some(info.backing)
    }
}

/// How often (in frames) `take_newly_named` clears the per-frame `done` bits
/// (`VICTORY_MEM_DONE_STRIDE`, default 16 in production, 1 in unit tests).
fn done_stride() -> u32 {
    static S: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        std::env::var("VICTORY_MEM_DONE_STRIDE")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n: &u32| n >= 1)
            .unwrap_or(if cfg!(test) { 1 } else { 16 })
    })
}

/// `VICTORY_MEM_DONE_STAGGER` (default on; `=0` off): a word of the `done`
/// bits is cleared every [`done_stride`] frames as before, but each frame
/// clears its own share of the words, not one frame in `stride` all of them.
///
/// All at once, the first release of that frame looks every named page of
/// the title up again (its stamp): GiBs of weak names, ~100 ns a page, 12 ms
/// for 131,072 pages (`p99_bench_names_and_take`) on the submit thread, one
/// frame in 16. A page's stamp is as fresh either way: at most `stride`
/// frames old while it is named every frame.
fn done_stagger_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_MEM_DONE_STAGGER").map_or(true, |v| v.trim() != "0"))
}

/// The frame phase (of `stride`) that clears word `w` of `done`: neighbours
/// (4 MiB of addresses each) take turns, so a long range is spread evenly.
fn done_phase(w: usize, stride: u32) -> usize {
    w % stride as usize
}

/// `VICTORY_MEM_NAME_DONE=0` turns the per-frame done bits off.
fn done_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_MEM_NAME_DONE").as_deref() != Ok("0"))
}

impl PageTable {
    /// A table for the virtual `window` (both ends 64 KiB aligned; the
    /// sparse pool's title range). Panics on an unaligned or empty window.
    pub fn new(window: Range) -> PageTable {
        Self::with_pin_tree(window, crate::pin_tree::pin_tree_switch())
    }

    /// [`new`](PageTable::new) with Wave 27A's pin tiling on or off
    /// (`VICTORY_VK_W27A_PIN`); fixed for the table's life.
    pub fn with_pin_tree(window: Range, tree: bool) -> PageTable {
        assert!(
            !window.is_empty() && window.start % PAGE == 0 && window.end % PAGE == 0,
            "page table window must be 64 KiB aligned and non-empty: {window:?}"
        );
        let n = usize::try_from(window.len() / PAGE).expect("window too large");
        let words = n.div_ceil(64);
        PageTable {
            window,
            map: ZeroedArray::new(n),
            stamp: ZeroedArray::new(n),
            map_seq: Padded(AtomicU64::new(0)),
            named: ZeroedArray::new(words),
            done: ZeroedArray::new(words),
            skipped: ZeroedArray::new(words),
            summary: ZeroedArray::new(words.div_ceil(64)),
            pins: ZeroedArray::new(n),
            pin_up: tree.then(|| crate::pin_tree::PinLevels::new(n)),
            pinned_pages: Padded(AtomicU64::new(0)),
            outside: Padded(AtomicU64::new(0)),
            parked_now: Padded(AtomicU64::new(0)),
            cold_youngest: AtomicU64::new(0),
            inner: Padded(Mutex::new(Inner {
                bound: BoundTable::new(window),
                park_base: window.end,
                ..Inner::default()
            })),
        }
    }

    /// The parking pages: the `PARK_PAGES` pages just past the window. A
    /// title address never resolves there; the backend's pool covers them.
    pub fn parking(&self) -> Range {
        Range::new(self.window.end, PARK_PAGES * PAGE)
    }

    /// Mirrors the parked count for the lock-free `parked_any`.
    fn note_parked(&self, inner: &Inner) {
        self.parked_now
            .store(inner.parked.len() as u64, Ordering::Relaxed);
    }

    /// Whether any backing is parked now (a load: the submission's give-back
    /// pass skips the page-table lock when not).
    pub fn parked_any(&self) -> bool {
        self.parked_now.load(Ordering::Relaxed) != 0
    }

    /// The virtual window this table covers.
    pub fn window(&self) -> Range {
        self.window
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The index of the virtual page holding `va`, if inside the window.
    fn index(&self, va: u64) -> Option<usize> {
        self.window
            .contains(va)
            .then(|| ((va - self.window.start) / PAGE) as usize)
    }

    /// The title address of virtual page `i`.
    fn va_of(&self, i: usize) -> u64 {
        self.window.start + i as u64 * PAGE
    }

    /// The pages `[i0, i1)` of the window that `range` touches.
    fn span(&self, range: Range) -> Option<(usize, usize)> {
        let c = range.intersect(&self.window)?;
        let i0 = ((c.start - self.window.start) / PAGE) as usize;
        let i1 = (c.end - self.window.start).div_ceil(PAGE) as usize;
        Some((i0, i1))
    }

    /// Counts a name (or pin) of `range` that reaches outside the window.
    pub(crate) fn note_outside(&self, range: Range) {
        if !range.is_empty() && (range.start < self.window.start || range.end > self.window.end) {
            self.outside.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Sets the named bits of pages `[i0, i1)`: each word, then its summary
    /// bit. See the implementation notes for the skip (`may_skip`: only
    /// `name` and `map`; `pin` passes false).
    fn set_named(&self, i0: usize, i1: usize, may_skip: bool) {
        debug_assert!(i0 < i1 && i1 <= self.map.len());
        let (w0, w1) = (i0 / 64, (i1 - 1) / 64);
        for w in w0..=w1 {
            let lo = if w == w0 { i0 % 64 } else { 0 };
            let hi = if w == w1 { (i1 - 1) % 64 } else { 63 };
            let mask = bit_mask(lo, hi);
            let sum = &self.summary[w / 64];
            let sbit = 1u64 << (w % 64);
            let word = &self.named[w];
            if may_skip
                && word.load(Ordering::Acquire) & mask == mask
                && sum.load(Ordering::Acquire) & sbit != 0
            {
                continue;
            }
            if may_skip && done_on() && self.done[w].load(Ordering::Acquire) & mask == mask {
                if self.skipped[w].load(Ordering::Relaxed) & mask != mask {
                    self.skipped[w].fetch_or(mask, Ordering::AcqRel);
                }
                continue;
            }
            word.fetch_or(mask, Ordering::AcqRel);
            if sum.load(Ordering::Acquire) & sbit == 0 {
                sum.fetch_or(sbit, Ordering::AcqRel);
            }
        }
    }

    /// Whether virtual page `i` has a named bit set.
    fn is_named(&self, i: usize) -> bool {
        self.named[i / 64].load(Ordering::Acquire) & (1u64 << (i % 64)) != 0
    }

    /// Slot `i` is about to change its mapping (the caller holds the mutex
    /// and stores the new `map` entry right after): bumps `map_seq` and
    /// stamps the slot with its low 32 bits. The stamp goes in before the
    /// entry's Release store, so a reader that sees the new entry (Acquire)
    /// sees the new stamp.
    fn note_change(&self, i: usize) {
        let seq = self.map_seq.fetch_add(1, Ordering::AcqRel) + 1;
        self.stamp[i].store(seq as u32, Ordering::Relaxed);
        self.undo(i);
    }

    /// Clears page `i`'s done bit; a name skipped for it this frame is set
    /// again (it must still reach the next take).
    fn undo(&self, i: usize) {
        let bit = 1u64 << (i % 64);
        if self.done[i / 64].fetch_and(!bit, Ordering::AcqRel) & bit != 0
            && self.skipped[i / 64].fetch_and(!bit, Ordering::AcqRel) & bit != 0
        {
            self.set_named(i, i + 1, false);
        }
    }

    /// The number of slot changes so far (map, remap, unmap, section drop):
    /// what the recorder captures with its address snapshot, to hand to
    /// [`resolve_unchanged`](PageTable::resolve_unchanged) later (WP-M27).
    /// A change that finishes after this load has a larger value.
    pub fn map_seq(&self) -> u64 {
        self.map_seq.load(Ordering::Acquire)
    }

    /// Test only: moves `map_seq` to `to`, to reach the 2^32 wrap of the
    /// stamps without four billion maps.
    #[cfg(test)]
    pub(crate) fn set_map_seq_for_test(&self, to: u64) {
        self.map_seq.store(to, Ordering::Release);
    }

    // ---- xmem (any thread, cold path) ------------------------------------

    /// xmem mapped physical page `phys` at the 64 KiB virtual page `va`
    /// (replacing what showed there, as `CopyPageMappings` does). Returns
    /// the physical page that showed there before.
    ///
    /// Queues a bind at `va` if `phys` is backed (to its backing), or if
    /// `va` is bound to another backing (to the zero page). If `va` is
    /// pinned, sets its named bit, so the next take backs `phys`.
    ///
    /// A `va` outside the window is ignored (returns `None`: class A and C
    /// addresses have no page table entries). Panics on
    /// `SectionId(u32::MAX)` (it has no encoding).
    pub fn map(&self, va: u64, phys: PhysPage) -> Option<PhysPage> {
        debug_assert!(va % PAGE == 0, "map at an unaligned address {va:#x}");
        let i = self.index(va)?;
        self.map_held(&mut self.lock(), i, phys)
    }

    /// [`map`](PageTable::map) of each `(va, phys)` in turn, [`MAP_PIECE`] of
    /// them a hold of the table's lock. Returns, for each, whether `va` is
    /// inside the window.
    pub fn map_many(&self, maps: &[(u64, PhysPage)]) -> Vec<bool> {
        let mut taken = Vec::with_capacity(maps.len());
        for piece in maps.chunks(MAP_PIECE) {
            let mut inner = self.lock();
            for &(va, phys) in piece {
                let i = self.index(va);
                if let Some(i) = i {
                    self.map_held(&mut inner, i, phys);
                }
                taken.push(i.is_some());
            }
        }
        taken
    }

    /// [`map`](PageTable::map) at the window's page `i`, with the lock held.
    fn map_held(&self, inner: &mut Inner, i: usize, phys: PhysPage) -> Option<PhysPage> {
        assert!(
            phys.section.0 != u32::MAX,
            "SectionId(u32::MAX) cannot be mapped"
        );
        let va = self.va_of(i);
        // Writers of `map` hold the mutex, so a plain load sees the latest.
        let old = decode(self.map[i].load(Ordering::Relaxed));
        self.note_change(i);
        self.map[i].store(encode(phys), Ordering::Release);
        match old {
            Some(o) if o == phys => {}
            Some(o) => inner.remove_alias(o, va),
            None => inner.mapped += 1,
        }
        inner.add_alias(phys, va);
        inner.log_map(va, true);
        let to = inner.backed.get(&phys).map(|b| b.backing);
        let was = inner.bind(va, to);
        // The binding `va` had (the page shown there, or a ghost left by an
        // unmap) may have been its backing's last bound address: park it at
        // a parking page in the same batch, so it keeps a target (WP-M13).
        if let Some(b) = was
            && to != Some(b)
            && inner
                .rev
                .get(b)
                .is_some_and(|s| s.vas.is_none() && s.page.is_some())
        {
            inner.park(b);
        }
        // The new page's backing has a real address now: its parking page
        // (if it was parked) goes back.
        if let Some(b) = to {
            inner.unpark(b);
        }
        self.note_parked(inner);
        if self.pinned_at(i) {
            self.set_named(i, i + 1, true);
        }
        old
    }

    /// xmem unmapped the virtual page `va`; returns what showed there.
    /// Queues no bind (the binding stays until the backing goes or `va` is
    /// mapped again; nothing names an unmapped page).
    pub fn unmap(&self, va: u64) -> Option<PhysPage> {
        let i = self.index(va)?;
        self.unmap_held(&mut self.lock(), i)
    }

    /// [`unmap`](PageTable::unmap) of each of `vas` in turn, [`MAP_PIECE`] of
    /// them a hold of the table's lock: those that showed a page.
    pub fn unmap_many(&self, vas: &[u64]) -> Vec<u64> {
        let mut gone = Vec::with_capacity(vas.len());
        for piece in vas.chunks(MAP_PIECE) {
            let mut inner = self.lock();
            for &va in piece {
                if let Some(i) = self.index(va)
                    && self.unmap_held(&mut inner, i).is_some()
                {
                    gone.push(va);
                }
            }
        }
        gone
    }

    /// [`unmap`](PageTable::unmap) of the window's page `i`, with the lock held.
    fn unmap_held(&self, inner: &mut Inner, i: usize) -> Option<PhysPage> {
        let va = self.va_of(i);
        let old = decode(self.map[i].load(Ordering::Relaxed))?;
        self.note_change(i);
        self.map[i].store(0, Ordering::Release);
        inner.mapped -= 1;
        inner.remove_alias(old, va);
        inner.log_map(va, false);
        Some(old)
    }

    // ---- lock-free, any thread -------------------------------------------

    /// The physical page at `va`, if mapped (record-time resolution).
    pub fn phys_at(&self, va: u64) -> Option<PhysPage> {
        let i = self.index(va)?;
        decode(self.map[i].load(Ordering::Acquire))
    }

    /// Calls `f` for each 64 KiB piece of `range` inside the window, in
    /// address order: `(va of the piece, Some(run))` where a physical page
    /// is mapped, `(va, None)` where none is. Parts of `range` outside the
    /// window are skipped. No allocation (the write log's record path).
    pub fn for_each_run(&self, range: Range, f: impl FnMut(u64, Option<PhysRange>)) {
        let mut f = f;
        let Some(c) = range.intersect(&self.window) else {
            return;
        };
        let mut i = ((c.start - self.window.start) / PAGE) as usize;
        let mut at = c.start;
        while at < c.end {
            let va = self.va_of(i);
            let end = c.end.min(va + PAGE);
            let run = decode(self.map[i].load(Ordering::Acquire)).map(|page| PhysRange {
                page,
                offset: (at - va) as u32,
                len: (end - at) as u32,
            });
            f(va, run);
            at = end;
            i += 1;
        }
    }

    /// `range` as physical runs (one per mapped page touched; unmapped
    /// pieces left out). Allocates: for tests and cold paths.
    pub fn resolve(&self, range: Range) -> Vec<PhysRange> {
        let mut out = Vec::new();
        self.for_each_run(range, |_, run| out.extend(run));
        out
    }

    /// The card names `range` for one use (any thread; sets bits only).
    /// Parts outside the window are counted in `outside` and ignored.
    ///
    /// `outside` counts names (one per call that reaches outside the
    /// window), not pages.
    pub fn name(&self, range: Range) {
        self.note_outside(range);
        if let Some((i0, i1)) = self.span(range) {
            self.set_named(i0, i1, true);
        }
    }

    /// [`name`](PageTable::name) except the pages `skip` marks: `skip(p)`
    /// gives pages `p..p + 64` (64 KiB page numbers, `va >> 16`) as bits, bit
    /// `k` set to leave page `p + k` unnamed. A weak name: what it leaves out
    /// is backed only if something else names it.
    pub fn name_masked(&self, range: Range, skip: impl Fn(u64) -> u64) {
        self.note_outside(range);
        let Some((i0, i1)) = self.span(range) else {
            return;
        };
        let base = self.window.start / PAGE;
        let (w0, w1) = (i0 / 64, (i1 - 1) / 64);
        let done = done_on();
        for w in w0..=w1 {
            let lo = if w == w0 { i0 % 64 } else { 0 };
            let hi = if w == w1 { (i1 - 1) % 64 } else { 63 };
            let keep = bit_mask(lo, hi) & !skip(base + (w as u64) * 64);
            if keep == 0 {
                continue;
            }
            // vk-note-use-lockfree (uProf 1737: `name_weak` 10.8k samples at
            // IPC 2.6, i.e. many words, little missing): the same GiB-long
            // weak ranges are named by every list of a submission and again
            // by every submission of a frame. When each run below would be a
            // no-op in `set_named` (every kept page already named with its
            // summary bit, or every kept page done and already marked
            // skipped), the word is passed over with one or two loads in
            // place of the run walk and its per-run loads: the same state.
            let word = self.named[w].load(Ordering::Acquire);
            if word & keep == keep
                && self.summary[w / 64].load(Ordering::Acquire) & (1u64 << (w % 64)) != 0
            {
                continue;
            }
            if done
                && self.done[w].load(Ordering::Acquire) & keep == keep
                && self.skipped[w].load(Ordering::Relaxed) & keep == keep
            {
                continue;
            }
            // The kept bits as runs of pages, each named as `name` would.
            let mut m = keep;
            while m != 0 {
                let a = m.trailing_zeros() as usize;
                let run = (m >> a).trailing_ones() as usize;
                self.set_named(w * 64 + a, w * 64 + a + run, true);
                m &= !bit_mask(a, a + run - 1);
            }
        }
    }

    /// A heap descriptor names `range` for as long as it lives: counts +1 on
    /// every virtual page it touches and names them.
    pub fn pin(&self, range: Range) {
        self.note_outside(range);
        let Some((i0, i1)) = self.span(range) else {
            return;
        };
        // Count first, name second (see the implementation notes). The pages
        // newly pinned go to the shared counter in one add.
        if let Some(up) = &self.pin_up {
            let nodes = up.pin(&self.pins, i0, i1);
            crate::pin_tree::note(false, (i1 - i0) as u64, nodes);
            self.set_named(i0, i1, true);
            return;
        }
        crate::pin_tree::note(false, (i1 - i0) as u64, (i1 - i0) as u64);
        let mut first = 0u64;
        for pin in &self.pins[i0..i1] {
            if pin.fetch_add(1, Ordering::AcqRel) == 0 {
                first += 1;
            }
        }
        if first != 0 {
            self.pinned_pages.fetch_add(first, Ordering::Relaxed);
        }
        self.set_named(i0, i1, true);
    }

    /// The descriptor that pinned `range` is overwritten or gone. An unpin
    /// below 0 is a caller bug: debug builds panic, release saturates at 0.
    pub fn unpin(&self, range: Range) {
        let Some((i0, i1)) = self.span(range) else {
            return;
        };
        if let Some(up) = &self.pin_up {
            let (nodes, under) = up.unpin(&self.pins, i0, i1);
            crate::pin_tree::note(true, (i1 - i0) as u64, nodes);
            if let Some(i) = under
                && cfg!(debug_assertions)
            {
                panic!("unpin below 0 at {:#x}", self.va_of(i));
            }
            return;
        }
        crate::pin_tree::note(true, (i1 - i0) as u64, (i1 - i0) as u64);
        let mut last = 0u64;
        for (k, pin) in self.pins[i0..i1].iter().enumerate() {
            match pin.fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| v.checked_sub(1)) {
                Ok(1) => last += 1,
                Ok(_) => {}
                Err(_) => {
                    if cfg!(debug_assertions) {
                        panic!("unpin below 0 at {:#x}", self.va_of(i0 + k));
                    }
                }
            }
        }
        if last != 0 {
            self.pinned_pages.fetch_sub(last, Ordering::Relaxed);
        }
    }

    /// Whether the virtual page holding `va` is pinned.
    pub fn pinned(&self, va: u64) -> bool {
        self.index(va).is_some_and(|i| self.pinned_at(i))
    }

    /// Whether every page of `range` inside the window is pinned (the
    /// pages outside it are never pinned and not asked about, as [`pin`]
    /// ignores them). `VICTORY_VK_CREATE_TIME_PIN_VERIFY`'s check.
    ///
    /// [`pin`]: PageTable::pin
    pub fn all_pinned(&self, range: Range) -> bool {
        let Some((i0, i1)) = self.span(range) else {
            return true;
        };
        (i0..i1).all(|i| self.pinned_at(i))
    }

    /// Whether virtual page `i` is pinned.
    #[inline]
    fn pinned_at(&self, i: usize) -> bool {
        match &self.pin_up {
            Some(up) => up.pinned(&self.pins, i),
            None => self.pins[i].load(Ordering::Acquire) > 0,
        }
    }

    /// Whether this table counts pins by node (Wave 27A).
    pub fn pin_tree(&self) -> bool {
        self.pin_up.is_some()
    }

    // ---- submission sequence ---------------------------------------------

    /// Takes the virtual pages named since the last take, resolves each to
    /// its physical page now, and returns the physical pages that need
    /// backing. Backed pages named again get `frame` as their last-named
    /// stamp (the frame clock for [`cold`](PageTable::cold)).
    ///
    /// Contract with the backend: a submission's pages are guaranteed
    /// backed only if their names were set after the previous take. So the
    /// submit path names each list's `Recorded::named` itself, right before
    /// this call; record-time names are only an early hint. (A list executed
    /// twice, or recorded before an earlier submission's take, is then still
    /// covered.)
    ///
    /// Cost: proportional to the summary words plus the named words, not to
    /// the window.
    ///
    /// `stamped` counts distinct physical pages, as `back` does. A named
    /// virtual page with nothing mapped is counted in `unmapped` and its
    /// name is dropped (a later map names it again only if it is pinned).
    pub fn take_newly_named(&self, frame: u32) -> NewlyNamed {
        self.take_newly_named_with_seq(frame).0
    }

    /// [`take_newly_named`](PageTable::take_newly_named) plus the table's
    /// `map_seq` captured under the same hold of `inner` (used by
    /// `Engine::drop_pages` to order dropped pages against re-maps).
    pub(crate) fn take_newly_named_with_seq(&self, frame: u32) -> (NewlyNamed, u64) {
        let mut inner = self.lock();
        inner.frame = frame;
        let use_done = done_on();
        self.clear_done_for(&mut inner, frame);
        let (stride, stagger) = Self::done_rule(&inner);
        inner.takes = inner.takes.wrapping_add(1).max(1);
        let take = inner.takes;
        let mut out = NewlyNamed::default();
        let mut seen = std::mem::take(&mut inner.seen);
        seen.clear();
        let dense = named::take_dense_on();
        for (sw, sum) in self.summary.iter().enumerate() {
            if sum.load(Ordering::Relaxed) == 0 {
                continue;
            }
            // Summary first, then the words it names (no lost bit).
            let mut s = sum.swap(0, Ordering::AcqRel);
            while s != 0 {
                let w = sw * 64 + s.trailing_zeros() as usize;
                s &= s - 1;
                let mut bits = self.named[w].swap(0, Ordering::AcqRel);
                if use_done {
                    bits &= !self.done[w].load(Ordering::Acquire);
                }
                let mut now_done = 0u64;
                while bits != 0 {
                    let i = w * 64 + bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let Some(phys) = decode(self.map[i].load(Ordering::Acquire)) else {
                        out.unmapped += 1;
                        out.unmapped_at.push(self.va_of(i));
                        // Mark unmapped slots done until `map()` clears `done`
                        // via `note_change`, avoiding re-scanning unmapped holes
                        // on every submission.
                        now_done |= 1u64 << (i % 64);
                        continue;
                    };
                    let backing = if dense {
                        // The binds queued so far bind every address of a
                        // backed page to its backing, and one of a page
                        // without to nothing.
                        let bound = decode_backing(inner.bound.slots[i]);
                        debug_assert_eq!(bound, inner.backed.get(&phys).map(|b| b.backing));
                        bound
                    } else {
                        inner.backed.get(&phys).map(|b| b.backing)
                    };
                    match backing.map(|b| inner.last_named.slot(b)) {
                        // Seen at another alias in this take: not marked, a
                        // later take does it.
                        Some(named) if named.take == take => {}
                        Some(named) => {
                            out.stamped += 1;
                            *named = named::Named { frame, take };
                            now_done |= 1u64 << (i % 64);
                        }
                        None => {
                            if seen.insert(phys) {
                                out.back.push(phys);
                            }
                        }
                    }
                }
                if use_done && now_done != 0 {
                    if self.done[w].fetch_or(now_done, Ordering::AcqRel) == 0 {
                        let phase = if stagger { done_phase(w, stride) } else { 0 };
                        if inner.done_words.len() <= phase {
                            inner.done_words.resize_with(phase + 1, Vec::new);
                        }
                        inner.done_words[phase].push(w as u32);
                    }
                }
            }
        }
        // A set grown far past this take's needs is let go.
        if seen.capacity() > 4 * seen.len().max(1 << 16) {
            seen = HashSet::default();
        }
        inner.seen = seen;
        let seq = self.map_seq.load(Ordering::Acquire);
        (out, seq)
    }

    /// A submission of `frame` begins: the done bits of another frame are
    /// cleared before its names (so a page named once a frame is taken, and
    /// stamped, every frame). The engine calls it before naming.
    pub fn start_frame(&self, frame: u32) {
        let mut inner = self.lock();
        self.clear_done_for(&mut inner, frame);
    }

    fn clear_done_for(&self, inner: &mut Inner, frame: u32) {
        let (stride, stagger) = Self::done_rule(inner);
        // Staggered: `done_frame` is the frame itself, and the phases of the
        // frames since then are cleared (all of them past a stride, or when
        // the frame number went back).
        let at = if stagger { frame } else { frame / stride };
        if inner.done_frame == Some(at) {
            return;
        }
        let since = inner.done_frame.map_or(u32::MAX, |d| frame.wrapping_sub(d));
        // A frame a little behind: a list another queue held over the end of
        // its frame. The words due by the later frame are cleared already,
        // and the stamps stay within the stride. It cleared all of them, and
        // the frame's own next release a share again: every such release
        // looked the title's whole named set up (65,536 pages: 3.4 ms a
        // frame for 0.27, `p99_bench_take_with_queues_a_frame_apart`).
        if stagger && inner.done_frame.is_some() && since.wrapping_neg() <= stride {
            return;
        }
        for (phase, words) in inner.done_words.iter_mut().enumerate() {
            // How many frames ago this phase's turn was, seen from `frame`.
            let ago = (frame % stride + stride - phase as u32 % stride) % stride;
            if stagger && since < stride && ago >= since {
                continue;
            }
            for w in words.drain(..) {
                self.done[w as usize].store(0, Ordering::Release);
                self.skipped[w as usize].store(0, Ordering::Release);
            }
        }
        inner.done_frame = Some(at);
    }

    /// The stride and stagger of the `done` bits' clearing in force.
    fn done_rule(inner: &Inner) -> (u32, bool) {
        inner
            .done_force
            .unwrap_or_else(|| (done_stride(), done_stagger_on()))
    }

    /// Tests: this table's `done` stride and stagger (set before any name).
    #[cfg(test)]
    pub(crate) fn force_done_rule(&self, stride: u32, stagger: bool) {
        self.lock().done_force = Some((stride, stagger));
    }

    /// Clears the done bits of every virtual page `phys` shows at (its
    /// backing is about to go).
    fn undo_aliases(&self, inner: &Inner, phys: PhysPage) {
        if let Some(vas) = inner.aliases.get(&phys) {
            for &va in vas.as_slice() {
                if let Some(i) = self.index(va) {
                    self.undo(i);
                }
            }
        }
    }

    /// Records the backing made for `phys` (stamped with the frame of the
    /// take that asked for it) and queues a bind at every virtual page
    /// `phys` shows at.
    ///
    /// Setting a different backing for an already backed page rebinds every
    /// virtual page the old one was bound to as well; freeing the old
    /// backing is the caller's.
    ///
    /// **False, and `b` is not recorded**, when `phys` has no alias now (the
    /// title unmapped its last address between the take that named it and
    /// this call) and no earlier backing: nothing would be bound to `b`, so
    /// it could be neither filled nor read back. The caller frees `b`
    /// (WP-M13).
    pub fn set_backing(&self, phys: PhysPage, b: Backing) -> bool {
        check_backing(b);
        let mut inner = self.lock();
        let mut vas = inner
            .aliases
            .get(&phys)
            .map(VaSet::to_vec)
            .unwrap_or_default();
        if vas.is_empty() && !inner.backed.contains_key(&phys) {
            return false;
        }
        let stamp = inner.frame;
        inner.last_named.set(b, stamp);
        let prev = inner.backed.insert(phys, BackedInfo { backing: b });
        inner.rev.edit(b, |s| s.page = Some(phys));
        if let Some(prev) = prev.filter(|p| p.backing != b) {
            inner.rev.edit(prev.backing, |s| {
                s.page = None;
                if let Some(stale) = &s.vas {
                    vas.extend_from_slice(stale.as_slice());
                }
            });
            vas.sort_unstable();
            vas.dedup();
        }
        for va in vas {
            inner.bind(va, Some(b));
        }
        // A replaced parked backing's parking page was just rebound to `b`.
        if inner.rev.vas(b).is_some_and(|v| v.len() > 1) {
            inner.unpark(b);
        }
        // `phys` had an alias or a backing before, so its section's set
        // holds it already (the `sections` invariant): no `fix_member`.
        debug_assert!(
            inner
                .sections
                .get(&phys.section)
                .is_some_and(|s| s.contains(&phys.page))
        );
        self.note_parked(&inner);
        true
    }

    /// Wave 121: batched `set_backing` under ONE `PageTable` lock and ONE
    /// `note_parked` refresh, reusing a single `vas` buffer across the batch.
    /// Calls `on_result(phys, b, ok)` for each entry in order (with the lock
    /// still held; `on_result` must not re-enter `PageTable`).
    pub fn set_backings_many(
        &self,
        entries: &[(PhysPage, Backing)],
        mut on_result: impl FnMut(PhysPage, Backing, bool),
    ) {
        if entries.is_empty() {
            return;
        }
        let mut inner = self.lock();
        let stamp = inner.frame;
        let mut vas: Vec<u64> = Vec::new();
        for &(phys, b) in entries {
            check_backing(b);
            vas.clear();
            if let Some(set) = inner.aliases.get(&phys) {
                vas.extend_from_slice(set.as_slice());
            }
            if vas.is_empty() && !inner.backed.contains_key(&phys) {
                on_result(phys, b, false);
                continue;
            }
            inner.last_named.set(b, stamp);
            let prev = inner.backed.insert(phys, BackedInfo { backing: b });
            inner.rev.edit(b, |s| s.page = Some(phys));
            if let Some(prev) = prev.filter(|p| p.backing != b) {
                inner.rev.edit(prev.backing, |s| {
                    s.page = None;
                    if let Some(stale) = &s.vas {
                        vas.extend_from_slice(stale.as_slice());
                    }
                });
                vas.sort_unstable();
                vas.dedup();
            }
            for &va in &vas {
                inner.bind(va, Some(b));
            }
            if inner.rev.vas(b).is_some_and(|v| v.len() > 1) {
                inner.unpark(b);
            }
            // As in `set_backing`: no `fix_member`.
            debug_assert!(
                inner
                    .sections
                    .get(&phys.section)
                    .is_some_and(|s| s.contains(&phys.page))
            );
            on_result(phys, b, true);
        }
        self.note_parked(&inner);
    }

    /// The pages whose backing is parked (no title address bound to it), in
    /// no particular order. The engine's give-back pass asks for these each
    /// submission when [`parked_any`](PageTable::parked_any).
    pub fn parked_pages(&self) -> Vec<PhysPage> {
        let inner = self.lock();
        inner
            .parked
            .keys()
            .filter_map(|b| inner.rev.page(*b))
            .collect()
    }

    /// Takes `phys`'s backing back if it is still parked (nothing but its
    /// parking page bound to it): queues the zero bind of the parking page,
    /// which goes back to the free list, and returns the backing for the
    /// backend to free. `None` if a `map` gave the page an address meanwhile
    /// (or it lost its backing).
    pub fn give_back(&self, phys: PhysPage) -> Option<Backing> {
        let mut inner = self.lock();
        let b = inner.backed.get(&phys)?.backing;
        let park = inner.parked.get(&b).copied()?;
        if inner.rev.vas(b).map(VaSet::as_slice) != Some(&[park][..]) {
            return None;
        }
        self.undo_aliases(&inner, phys);
        let out = inner.forget_backing(phys);
        self.note_parked(&inner);
        out
    }

    /// Takes the queued binds, in the order they were queued.
    pub fn take_binds(&self) -> Vec<Bind> {
        let mut inner = self.lock();
        inner.remap_queued = false;
        inner.close_map_log();
        std::mem::take(&mut inner.binds)
    }

    /// Logs every change of a slot (map, unmap, a dropped section's pages)
    /// from now on, for [`take_map_log`](PageTable::take_map_log)
    /// (`victory-vk`'s `VICTORY_VK_SPARSE_UNMAP_STAMP`). Each take of the
    /// binds moves the log on, so take it after each one.
    pub fn set_map_log(&self, on: bool) {
        let mut inner = self.lock();
        inner.map_log_on = on;
        inner.map_log.clear();
        inner.map_log_taken.clear();
    }

    /// The slot changes logged up to the last [`take_binds`](PageTable::
    /// take_binds) (or its resolving form), in order: `(va, mapped now)`.
    /// They are closed in the same hold of the lock as the binds, so the
    /// bind of a logged `map` is in that take or an earlier one.
    pub fn take_map_log(&self) -> Vec<(u64, bool)> {
        std::mem::take(&mut self.lock().map_log_taken)
    }

    /// H29: whether a bind queued since the last take moves a virtual page
    /// off a real backing (a remap). The budget's reclaim sends its zero
    /// binds (remaps too) with a batch that holds one already, so they add
    /// no wait for the card's readers of their own. A hint: the backend's
    /// batch may still drop a remap that a later bind undid.
    pub fn remap_queued(&self) -> bool {
        self.lock().remap_queued
    }

    /// H29: of `pages` (a cold list [`cold`](Self::cold) gave a little
    /// earlier), the ones that are cold still, by `cold`'s rule: backed,
    /// last named before `now - frames`, no alias pinned. In `pages`' order.
    /// [`clear_backing`](Self::clear_backing) checks names and pins again in
    /// its own hold of the lock.
    pub fn still_cold(&self, pages: &[PhysPage], now: u32, frames: u32) -> Vec<PhysPage> {
        let inner = self.lock();
        pages
            .iter()
            .copied()
            .filter(|phys| {
                let Some(info) = inner.backed.get(phys) else {
                    return false;
                };
                let age = now.wrapping_sub(inner.last_named.frame(info.backing));
                if age <= frames || age >= 0x8000_0000 {
                    return false;
                }
                !inner
                    .aliases
                    .get(phys)
                    .is_some_and(|vas| vas.as_slice().iter().any(|&va| self.pinned(va)))
            })
            .collect()
    }

    /// [`take_binds`](PageTable::take_binds), and in the same hold of the
    /// table's lock `ranges` resolved to physical runs: what the card will
    /// write through, given the binds taken (a `map` after this call is for
    /// the next take). The release claims these runs, not a later resolution
    /// of the same addresses (WP-M13).
    ///
    /// The ranges are merged first (sorted, overlapping and touching ones
    /// joined): a list declares a written range once per draw or dispatch,
    /// and runs 1150-1152 hung resolving and claiming thousands of copies of
    /// the same range each release. The bytes covered are the same.
    pub fn take_binds_resolving(&self, ranges: &[Range]) -> (Vec<Bind>, Vec<PhysRange>) {
        let mut merged = ranges.to_vec();
        crate::log::union_ranges(&mut merged);
        let mut inner = self.lock();
        inner.remap_queued = false;
        inner.close_map_log();
        let binds = std::mem::take(&mut inner.binds);
        let mut runs = Vec::new();
        for r in merged {
            self.for_each_run(r, |_, run| runs.extend(run));
        }
        (binds, runs)
    }

    /// `ranges` as physical runs, **leaving out the virtual pages whose slot
    /// changed after `seq0`** (a [`map_seq`](PageTable::map_seq) the caller
    /// captured with the addresses it holds), and how many such pages it
    /// left out (WP-M27). The ranges are merged first, as
    /// `take_binds_resolving` does, so a page is looked at and counted once
    /// however many ranges name it. Unmapped slots that did not change since
    /// `seq0` are left out silently, as `resolve` does; one that was unmapped
    /// after `seq0` is counted.
    ///
    /// Lock-free and takes no binds: a post-hoc claim has no submission to
    /// bind for. The skip test is wrap-aware on the stamps' low 32 bits:
    /// "changed after" is `stamp - seq0 > 0` as a signed 32-bit difference,
    /// right while a slot's last change is fewer than 2^31 changes old (a
    /// slot unchanged for longer reads as changed after: skipped, safe).
    pub fn resolve_unchanged(&self, ranges: &[Range], seq0: u64) -> (Vec<PhysRange>, u64) {
        let mut merged = ranges.to_vec();
        crate::log::union_ranges(&mut merged);
        let seq0 = seq0 as u32;
        let mut runs = Vec::new();
        let mut skipped = 0u64;
        // Merged ranges ascend and may share a page (touching ones are
        // joined, near ones are not): count a skipped page once.
        let mut last_skipped = None;
        for r in merged {
            let Some(c) = r.intersect(&self.window) else {
                continue;
            };
            let mut i = ((c.start - self.window.start) / PAGE) as usize;
            let mut at = c.start;
            while at < c.end {
                let va = self.va_of(i);
                let end = c.end.min(va + PAGE);
                // The entry first, the stamp second: an entry that is the
                // new one brings its stamp (see `note_change`).
                let entry = self.map[i].load(Ordering::Acquire);
                let stamp = self.stamp[i].load(Ordering::Relaxed);
                if (stamp.wrapping_sub(seq0) as i32) > 0 {
                    if last_skipped != Some(i) {
                        skipped += 1;
                        last_skipped = Some(i);
                    }
                } else if let Some(page) = decode(entry) {
                    runs.push(PhysRange {
                        page,
                        offset: (at - va) as u32,
                        len: (end - at) as u32,
                    });
                }
                at = end;
                i += 1;
            }
        }
        (runs, skipped)
    }

    pub fn backing(&self, phys: PhysPage) -> Option<Backing> {
        self.lock().backed.get(&phys).map(|i| i.backing)
    }

    /// Wave 30: batched `backing()` lookup for `pages` under ONE lock.
    pub fn backings(&self, pages: &[PhysPage]) -> Vec<Option<Backing>> {
        let inner = self.lock();
        pages
            .iter()
            .map(|p| inner.backed.get(p).map(|i| i.backing))
            .collect()
    }

    /// For each of `pages`, whether it has a backing: one hold of the lock
    /// (the claim's check, once per distinct page).
    pub fn backed_pages(&self, pages: &[PhysPage]) -> Vec<bool> {
        let inner = self.lock();
        pages.iter().map(|p| inner.backed.contains_key(p)).collect()
    }

    /// Every virtual page `phys` shows at now, ascending.
    pub fn aliases(&self, phys: PhysPage) -> Vec<u64> {
        self.lock()
            .aliases
            .get(&phys)
            .map(VaSet::to_vec)
            .unwrap_or_default()
    }

    /// Batched `(is_backed, aliases)` lookup for `pages` under **one** lock
    /// of the page table (replaces ~1,400 per-page locks in `WriteLog::drain`).
    pub fn backed_and_aliases(
        &self,
        pages: &[PhysPage],
        need_aliases: &[bool],
    ) -> Vec<(bool, Vec<u64>)> {
        let inner = self.lock();
        pages
            .iter()
            .zip(need_aliases.iter())
            .map(|(p, &want)| {
                let backed = inner.backed.contains_key(p);
                let aliases = if want {
                    inner.aliases.get(p).map(VaSet::to_vec).unwrap_or_default()
                } else {
                    Vec::new()
                };
                (backed, aliases)
            })
            .collect()
    }

    /// Wave 23B ([`crate::w23b`]): [`backed_and_aliases`](Self::backed_and_aliases)
    /// into the caller's vectors, flat: `backed[i]` for `pages[i]`, and its
    /// aliases (when `need_aliases[i]`, in the same order) at
    /// `aliases[ends[i - 1]..ends[i]]` (from 0 for the first). No allocation
    /// under the lock once the vectors have their capacity.
    pub fn backed_and_aliases_flat(
        &self,
        pages: &[PhysPage],
        need_aliases: &[bool],
        backed: &mut Vec<bool>,
        aliases: &mut Vec<u64>,
        ends: &mut Vec<u32>,
    ) {
        backed.clear();
        aliases.clear();
        ends.clear();
        backed.reserve(pages.len());
        ends.reserve(pages.len());
        aliases.reserve(pages.len() * 2);
        let inner = self.lock();
        for (p, &want) in pages.iter().zip(need_aliases.iter()) {
            backed.push(inner.backed.contains_key(p));
            if want && let Some(v) = inner.aliases.get(p) {
                aliases.extend_from_slice(v.as_slice());
            }
            ends.push(aliases.len() as u32);
        }
    }

    /// Wave H10a: scans `pages`'s aliases under one hold of the page-table lock,
    /// recording only `(page_index, va)` pairs where `want(va)` is true and
    /// returning the count of aliases skipped. Avoids `inner.backed` lookups
    /// and writes zero output for pages with no matching alias.
    pub fn filter_aliases(
        &self,
        pages: &[PhysPage],
        mut want: impl FnMut(u64) -> bool,
        hits: &mut Vec<(usize, u64)>,
    ) -> u64 {
        hits.clear();
        let mut skipped = 0u64;
        let inner = self.lock();
        for (k, p) in pages.iter().enumerate() {
            if let Some(v) = inner.aliases.get(p) {
                for &va in v.as_slice() {
                    if want(va) {
                        hits.push((k, va));
                    } else {
                        skipped += 1;
                    }
                }
            }
        }
        skipped
    }

    /// H20 ([`AliasMemo`]): makes `memo` hold the alias lists of `pages`
    /// (ascending, each once) as they are now, in one short hold of the
    /// lock: a page the memo holds whose list has not changed since its
    /// last refresh is copied from the memo (the table's change log says
    /// which changed), every other one is looked up. Afterwards
    /// [`AliasMemo::aliases`]`(k)` is `pages[k]`'s list, exactly what
    /// [`aliases`](Self::aliases) would return for it inside this hold.
    pub fn refresh_alias_memo(&self, memo: &mut AliasMemo, pages: &[PhysPage]) {
        debug_assert!(
            pages.windows(2).all(|w| w[0] < w[1]),
            "ascending, once each"
        );
        let inner = self.lock();
        let AliasMemo {
            seq,
            pages: m_pages,
            ends: m_ends,
            vas: m_vas,
            n_pages,
            n_ends,
            n_vas,
            changed,
            want,
            stats,
        } = memo;
        changed.clear();
        let kept = match *seq {
            Some(s) if inner.alias_seq - s <= inner.alias_log.len() as u64 => {
                let n = (inner.alias_seq - s) as usize;
                changed.extend_from_slice(&inner.alias_log[inner.alias_log.len() - n..]);
                true
            }
            _ => false,
        };
        // The common case: no alias changed and the same pages asked as the
        // memo holds (the same hot set again). Nothing to merge or copy.
        if kept && changed.is_empty() && m_pages.as_slice() == pages {
            want.clear();
            want.extend(0..pages.len() as u32);
            stats[0] += pages.len() as u64;
            *seq = Some(inner.alias_seq);
            return;
        }
        // Too many pages carried that were not asked for: keep only this
        // call's (the memo follows the hot set, it does not grow with it).
        let carry = kept && m_pages.len() <= 4 * pages.len() + 4096;
        if !carry {
            m_pages.clear();
            m_ends.clear();
            m_vas.clear();
            stats[2] += 1;
        }
        if changed.len() > 1 {
            changed.sort_unstable();
            changed.dedup();
        }
        n_pages.clear();
        n_ends.clear();
        n_vas.clear();
        want.clear();
        let is_changed = |c: &mut usize, p: PhysPage| -> bool {
            while *c < changed.len() && changed[*c] < p {
                *c += 1;
            }
            *c < changed.len() && changed[*c] == p
        };
        let (mut m, mut c, mut k) = (0usize, 0usize, 0usize);
        // A union of the memo's pages (those not changed) and `pages`, in
        // order; `want[k]` is `pages[k]`'s place in it.
        while m < m_pages.len() || k < pages.len() {
            let take_memo = k >= pages.len() || (m < m_pages.len() && m_pages[m] <= pages[k]);
            let p = if take_memo { m_pages[m] } else { pages[k] };
            let asked = k < pages.len() && pages[k] == p;
            let in_memo = take_memo;
            let fresh = in_memo && !is_changed(&mut c, p);
            if fresh {
                let lo = if m == 0 { 0 } else { m_ends[m - 1] as usize };
                n_vas.extend_from_slice(&m_vas[lo..m_ends[m] as usize]);
                if asked {
                    stats[0] += 1;
                }
            } else if asked {
                if let Some(v) = inner.aliases.get(&p) {
                    n_vas.extend_from_slice(v.as_slice());
                }
                stats[1] += 1;
            }
            if fresh || asked {
                if asked {
                    want.push(n_pages.len() as u32);
                }
                n_pages.push(p);
                n_ends.push(n_vas.len() as u32);
            }
            if in_memo {
                m += 1;
            }
            if asked {
                k += 1;
            }
        }
        *seq = Some(inner.alias_seq);
        drop(inner);
        std::mem::swap(m_pages, n_pages);
        std::mem::swap(m_ends, n_ends);
        std::mem::swap(m_vas, n_vas);
    }

    /// Backed physical pages with no virtual page bound to their backing (as
    /// of the queued binds), ascending. Nothing can push to, fill or copy
    /// back from such a page: the sparse pool has no address for it (WP-M13).
    /// A diagnostic and the tests' invariant (`backed ⇒ bound`); it scans
    /// every backed page, so not a per-frame call.
    pub fn orphans(&self) -> Vec<PhysPage> {
        let inner = self.lock();
        let mut out: Vec<PhysPage> = inner
            .backed
            .iter()
            .filter(|(_, info)| inner.rev.vas(info.backing).is_none())
            .map(|(phys, _)| *phys)
            .collect();
        out.sort_unstable();
        out
    }

    /// Frames since the most recently named page of the last
    /// [`cold_walk`](Self::cold_walk) result was named (0: it was empty).
    pub fn cold_youngest(&self) -> u32 {
        self.cold_youngest.load(Ordering::Relaxed) as u32
    }

    /// Up to `limit` backed physical pages last named before
    /// `now - frames` (wrapping arithmetic on the frame clock), longest idle
    /// first (by [`idle_class`]; within one, pages that empty their block
    /// first), never one with a pinned alias. The budget reclaims their
    /// backing (after `OwnershipTable::split_reclaim`: card-owned pages are
    /// copied back first).
    ///
    /// Cost: a scan of every backed page (and its aliases) under the mutex,
    /// O(backed). Called under memory pressure, not per frame. A stamp ahead
    /// of `now` (half the clock or more) is not cold.
    ///
    /// Pages recalled within `recall_frames` ([`Self::note_recalled`]) come
    /// after every other cold page: the reclaim takes them only when the
    /// others do not make `limit`.
    pub fn cold(&self, now: u32, frames: u32, limit: usize) -> Vec<PhysPage> {
        self.cold_with_filter(now, frames, limit, |_| false)
    }

    /// [`Self::cold`] without the pages `skip` names (12-17: the card-owned
    /// pages, `Engine::cold_for_reclaim`). A skipped page is never handed
    /// out and is not counted cold for its block, so it neither takes a
    /// place under `limit` nor makes its block look drainable: it still
    /// counts in the block's live pages.
    ///
    /// **Why.** Over a 2.5 h session 5,408 card-owned pages (338 MB) went
    /// cold. The budget's reclaim cannot free them (`split_reclaim` hands
    /// them back for a copy-back), yet as the oldest pages they filled
    /// 87-95 % of `limit` (`asked=52,075 freed=6,775 card_left=45,268`) and
    /// made their mixed blocks look 100 % drainable: the reclaim freed
    /// almost nothing, the sparse pool's free list ran dry (2 MB) and it
    /// made 325 more 4 MiB blocks (+1.3 GB of card memory, WDDM paging).
    ///
    /// `skip` runs under the table's lock: it must not take a lock (pass a
    /// snapshot).
    pub fn cold_with_filter(
        &self,
        now: u32,
        frames: u32,
        limit: usize,
        skip: impl Fn(&PhysPage) -> bool,
    ) -> Vec<PhysPage> {
        self.cold_walk(now, frames, limit, skip, Walk::Whole)
    }

    /// [`Self::cold_with_filter`], its walk over the backed pages by `walk`.
    pub fn cold_walk(
        &self,
        now: u32,
        frames: u32,
        limit: usize,
        skip: impl Fn(&PhysPage) -> bool,
        walk: Walk,
    ) -> Vec<PhysPage> {
        if limit == 0 {
            return Vec::new();
        }
        let mut inner = self.lock();
        let recall_frames = inner.recall_frames;
        if recall_frames == 0 {
            inner.recall.clear();
        } else if !inner.recall.is_empty() && now.wrapping_sub(inner.recall_pruned) >= 64 {
            inner
                .recall
                .retain(|_, at| now.wrapping_sub(*at) < recall_frames);
            inner.recall_pruned = now;
        }
        drop(inner);
        let recalled = |inner: &Inner, phys: &PhysPage| {
            recall_frames != 0
                && inner
                    .recall
                    .get(phys)
                    .is_some_and(|&at| now.wrapping_sub(at) < recall_frames)
        };
        // Count total live pages and cold unpinned pages per `Backing::block`
        // so we prioritize 100%-drainable blocks (where evicting all cold pages
        // empties the entire Vulkan memory block for `vkFreeMemory`). Blocks
        // are small dense indices: counted in vectors, not maps (this walks
        // every backed page under the table's lock, every 250 ms while over
        // the budget's high mark: `rel[reclaim]` ~1 ms a frame, run 1929).
        let mut block_total: Vec<u32> = Vec::new();
        let mut block_cold: Vec<u32> = Vec::new();
        // The frames since a cold page of the block was last named.
        let mut block_young: Vec<u32> = Vec::new();
        let mut cold: Vec<(u32, u32, bool, PhysPage)> = Vec::new();
        self.visit_backed(walk, |inner, phys, info| {
            let blk = info.backing.block as usize;
            if blk >= block_total.len() {
                block_total.resize(blk + 1, 0);
                block_cold.resize(blk + 1, 0);
                block_young.resize(blk + 1, u32::MAX);
            }
            block_total[blk] += 1;
            let age = now.wrapping_sub(inner.last_named.frame(info.backing));
            if age <= frames || age >= 0x8000_0000 || skip(phys) {
                return;
            }
            let pinned = inner
                .aliases
                .get(phys)
                .is_some_and(|vas| vas.as_slice().iter().any(|&va| self.pinned(va)));
            if !pinned {
                block_cold[blk] += 1;
                block_young[blk] = block_young[blk].min(age);
                cold.push((blk as u32, age, recalled(inner, phys), *phys));
            }
        });
        // Order:
        // 1. Recalled pages last of all (`false` sorts first).
        // 2. The longest idle first, by [`idle_class`]: a page is never taken
        //    before one of a longer class, whatever its block. (Whole cold
        //    blocks used to go first at any age: 64 pages named 31 frames ago
        //    went before a page that nothing had named for minutes.)
        // 3. Within a class, the blocks that this and the longer classes empty
        //    (`total == cold`, their last named page is of this class), the
        //    smallest live count first, so that a pass frees the most blocks.
        // 4. The other pages, oldest first.
        // The key is computed once per page (the comparator used to look the
        // blocks up in two maps for each comparison).
        let mut keyed: Vec<(ColdKey, PhysPage)> = cold
            .into_iter()
            .map(|(blk, age, recalled, phys)| {
                let b = blk as usize;
                let class = idle_class(age);
                let drain = block_total[b] == block_cold[b] && idle_class(block_young[b]) == class;
                let (total, block) = if drain { (block_total[b], blk) } else { (0, 0) };
                let key = (
                    recalled,
                    u32::MAX - class,
                    !drain,
                    total,
                    block,
                    u32::MAX - age,
                );
                (key, phys)
            })
            .collect();
        if keyed.len() > limit {
            keyed.select_nth_unstable(limit);
            keyed.truncate(limit);
        }
        keyed.sort_unstable();
        let youngest = keyed.iter().map(|(key, _)| u32::MAX - key.5).min();
        self.cold_youngest
            .store(u64::from(youngest.unwrap_or(0)), Ordering::Relaxed);
        keyed.into_iter().map(|(_, phys)| phys).collect()
    }

    /// Calls `visit` for every backed page, with the table's lock held as
    /// `walk` says.
    fn visit_backed(&self, walk: Walk, mut visit: impl FnMut(&Inner, &PhysPage, &BackedInfo)) {
        match walk {
            Walk::Whole => {
                let inner = self.lock();
                for (phys, info) in &inner.backed {
                    visit(&inner, phys, info);
                }
            }
            Walk::Pieces => {
                // The list first (a copy of plain data), then the look-ups of
                // each piece in a hold of their own. The thread is raised while
                // it holds the lock, which `vk-pipe-submit` wants next.
                let n = self.lock().backed.len();
                // Written once before the lock is held: its memory is there.
                let none = (
                    PhysPage {
                        section: SectionId(0),
                        page: 0,
                    },
                    BackedInfo {
                        backing: Backing { block: 0, page: 0 },
                    },
                );
                let mut pages: Vec<(PhysPage, BackedInfo)> = vec![none; n + n / 16];
                pages.clear();
                {
                    let _up = crate::ceiling::raise();
                    let inner = self.lock();
                    pages.extend(inner.backed.iter().map(|(p, i)| (*p, *i)));
                }
                for piece in pages.chunks(WALK_PIECE) {
                    {
                        let _up = crate::ceiling::raise();
                        let inner = self.lock();
                        for (phys, info) in piece {
                            visit(&inner, phys, info);
                        }
                    }
                    // A real pause: the lock is not a fair one, and a thread
                    // that takes it again at once has it before the one that
                    // waits is awake (measured: that one then waited for the
                    // whole scan).
                    std::thread::sleep(WALK_PAUSE);
                }
            }
        }
    }

    /// vk-vram-fast-retire-and-reback: `pages` came back in `frame` soon
    /// after the budget's reclaim took their backing (run 1957: 70% of the
    /// reclaimed pages were named and backed again within 600 frames, ~1 GB
    /// of zero binds, refills and binds every 10 s for no memory saved).
    /// [`Self::cold`] hands them out after every other cold page for the
    /// next [`Self::set_recall_frames`] frames. A no-op while that is 0.
    pub fn note_recalled(&self, pages: &[PhysPage], frame: u32) {
        if pages.is_empty() {
            return;
        }
        let mut inner = self.lock();
        if inner.recall_frames == 0 {
            return;
        }
        for &p in pages {
            inner.recall.insert(p, frame);
        }
    }

    /// How many frames a recalled page stays at the back of
    /// [`Self::cold`]'s order (0, the default: no such order).
    pub fn set_recall_frames(&self, frames: u32) {
        let mut inner = self.lock();
        inner.recall_frames = frames;
        if frames == 0 {
            inner.recall.clear();
        }
    }

    /// Recalled pages on record now (expired ones included until the next
    /// prune): the reclaim's report.
    pub fn recalled_now(&self) -> usize {
        self.lock().recall.len()
    }

    /// Of `pages`, the backed ones not named for more than `frames` frames
    /// before `now` (at least the name-done stride: a page named by this
    /// very submission can carry a stamp up to a stride old, its names
    /// skipped for their done bit) and with no alias pinned or named since
    /// the last take, each with its aliases (roadmap B3,
    /// `Engine::bypass_texture_pages`). [`clear_backing`] checks the names
    /// and pins again under its own hold of the lock.
    ///
    /// [`clear_backing`]: PageTable::clear_backing
    pub fn unneeded_backed(
        &self,
        pages: &[PhysPage],
        now: u32,
        frames: u32,
    ) -> Vec<(PhysPage, Vec<u64>)> {
        let floor = frames.max(done_stride());
        let inner = self.lock();
        let mut out = Vec::new();
        for &phys in pages {
            let Some(info) = inner.backed.get(&phys) else {
                continue;
            };
            let age = now.wrapping_sub(inner.last_named.frame(info.backing));
            if age <= floor || age >= 0x8000_0000 {
                continue;
            }
            let Some(vas) = inner.aliases.get(&phys) else {
                continue;
            };
            let vas = vas.to_vec();
            if vas
                .iter()
                .any(|&va| self.pinned(va) || self.index(va).is_some_and(|i| self.is_named(i)))
            {
                continue;
            }
            out.push((phys, vas));
        }
        out
    }

    /// Forgets the backing of `pages` (budget reclaim). Skips pages that
    /// have a pinned alias or are named since the last take (they will be
    /// needed). For every backing it forgets, queues a zero bind at each
    /// virtual page still bound to it. Returns the backings forgotten: the
    /// backend frees them after those binds and after the last submission
    /// that could read them. The pages become CPU memory until named again.
    pub fn clear_backing(&self, pages: &[PhysPage]) -> Vec<(PhysPage, Backing)> {
        let mut inner = self.lock();
        let mut out = Vec::new();
        for &phys in pages {
            if !inner.backed.contains_key(&phys) {
                continue;
            }
            let needed = inner.aliases.get(&phys).is_some_and(|vas| {
                vas.as_slice()
                    .iter()
                    .any(|&va| self.pinned(va) || self.index(va).is_some_and(|i| self.is_named(i)))
            });
            if needed {
                continue;
            }
            self.undo_aliases(&inner, phys);
            if let Some(b) = inner.forget_backing(phys) {
                out.push((phys, b));
            }
        }
        self.note_parked(&inner);
        out
    }

    /// xmem freed section `s`: unmaps its pages everywhere, forgets them,
    /// queues zero binds as `clear_backing` does, and returns its backed
    /// pages for the backend to free (as `clear_backing`). The caller also
    /// calls `OwnershipTable::drop_section`.
    pub fn drop_section(&self, s: SectionId) -> Vec<(PhysPage, Backing)> {
        let mut inner = self.lock();
        let Some(pages) = inner.sections.remove(&s) else {
            return Vec::new();
        };
        let mut pages: Vec<u32> = pages.into_iter().collect();
        pages.sort_unstable();
        let mut out = Vec::new();
        for page in pages {
            let phys = PhysPage { section: s, page };
            if let Some(vas) = inner.aliases.remove(&phys) {
                inner.note_alias(phys);
                for &va in vas.as_slice() {
                    if let Some(i) = self.index(va) {
                        self.note_change(i);
                        self.map[i].store(0, Ordering::Release);
                        inner.mapped -= 1;
                        inner.log_map(va, false);
                    }
                }
            }
            if let Some(b) = inner.forget_backing(phys) {
                out.push((phys, b));
            }
        }
        self.note_parked(&inner);
        out
    }

    /// Per-page equivalent of [`drop_section`](PageTable::drop_section):
    /// unmaps each `(va, phys)` (and any other aliases of `phys`), forgets
    /// `phys`'s backing (queuing zero binds), removes `phys` from
    /// `inner.sections`, and returns the forgotten `(phys, Backing)` pairs.
    pub fn drop_pages(&self, pages: &[(u64, PhysPage)]) -> Vec<(PhysPage, Backing)> {
        self.drop_pages_with_seq(pages).0
    }

    /// [`drop_pages`](PageTable::drop_pages) plus `map_seq` captured at the
    /// end of the lock hold.
    pub(crate) fn drop_pages_with_seq(
        &self,
        pages: &[(u64, PhysPage)],
    ) -> (Vec<(PhysPage, Backing)>, u64) {
        let mut inner = self.lock();
        let mut out = Vec::new();
        for &(va, phys) in pages {
            let mut unmapped_va = false;
            if let Some(vas) = inner.aliases.remove(&phys) {
                inner.note_alias(phys);
                for &alias_va in vas.as_slice() {
                    if alias_va == va {
                        unmapped_va = true;
                    }
                    if let Some(i) = self.index(alias_va) {
                        self.note_change(i);
                        self.map[i].store(0, Ordering::Release);
                        inner.mapped -= 1;
                        inner.log_map(alias_va, false);
                    }
                }
            }
            if !unmapped_va
                && let Some(i) = self.index(va)
                && decode(self.map[i].load(Ordering::Relaxed)) == Some(phys)
            {
                self.note_change(i);
                self.map[i].store(0, Ordering::Release);
                inner.mapped -= 1;
                inner.log_map(va, false);
            }
            if let Some(b) = inner.forget_backing(phys) {
                out.push((phys, b));
            }
            inner.fix_member(phys);
            inner.recall.remove(&phys);
        }
        self.note_parked(&inner);
        let seq = self.map_seq.load(Ordering::Acquire);
        (out, seq)
    }

    /// VRAM census (`Engine::backed_census`): every backed page with its age
    /// in frames since it was last named (against the latest take) and its
    /// aliases, flattened (`(page, age, first alias index, alias count)` into
    /// `vas`). One pass under the lock, no per-page allocation; the caller
    /// does the slow part (pins, textures, owners) with the lock dropped.
    pub fn backed_snapshot(&self) -> (Vec<(PhysPage, u32, u32, u32)>, Vec<u64>) {
        let inner = self.lock();
        let mut out = Vec::with_capacity(inner.backed.len());
        let mut vas = Vec::with_capacity(inner.backed.len() + inner.backed.len() / 8);
        for (phys, info) in &inner.backed {
            let age = inner
                .frame
                .wrapping_sub(inner.last_named.frame(info.backing));
            let first = vas.len() as u32;
            if let Some(a) = inner.aliases.get(phys) {
                vas.extend_from_slice(a.as_slice());
            }
            out.push((*phys, age, first, vas.len() as u32 - first));
        }
        (out, vas)
    }

    pub fn counters(&self) -> PageCounters {
        let inner = self.lock();
        PageCounters {
            parked: inner.parked.len() as u64,
            parked_peak: inner.park_peak,
            parking_full: inner.park_full,
            mapped: inner.mapped,
            backed: inner.backed.len() as u64,
            pinned: match &self.pin_up {
                Some(up) => up.count_pinned(&self.pins, self.pins.len()),
                None => self.pinned_pages.load(Ordering::Relaxed),
            },
            outside: self.outside.load(Ordering::Relaxed),
        }
    }
}

/// The virtual page holding `addr`.
pub const fn page_of(addr: u64) -> u64 {
    addr & !(PAGE - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: Range = Range::new(1 << 34, 1 << 30);
    const A: u64 = 1 << 34;

    /// `name_masked` before vk-note-use-lockfree's per-word no-op skip: each
    /// run of kept pages through `set_named`.
    fn name_masked_reference(t: &PageTable, range: Range, skip: impl Fn(u64) -> u64) {
        t.note_outside(range);
        let Some((i0, i1)) = t.span(range) else {
            return;
        };
        let base = t.window.start / PAGE;
        let (w0, w1) = (i0 / 64, (i1 - 1) / 64);
        for w in w0..=w1 {
            let lo = if w == w0 { i0 % 64 } else { 0 };
            let hi = if w == w1 { (i1 - 1) % 64 } else { 63 };
            let keep = bit_mask(lo, hi) & !skip(base + (w as u64) * 64);
            let mut m = keep;
            while m != 0 {
                let a = m.trailing_zeros() as usize;
                let run = (m >> a).trailing_ones() as usize;
                t.set_named(w * 64 + a, w * 64 + a + run, true);
                m &= !bit_mask(a, a + run - 1);
            }
        }
    }

    fn words(a: &[AtomicU64]) -> Vec<u64> {
        a.iter().map(|w| w.load(Ordering::Relaxed)).collect()
    }

    /// The per-word skip in `name_masked` leaves every bit (named, summary,
    /// skipped, done) and the outside count as the run walk did, from random
    /// states of those words, random masks and ranges, named again and again
    /// (the case the skip is for).
    #[test]
    fn name_masked_skip_matches_the_run_walk() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        // A small window (8 summary bits' worth of words, 32 MiB).
        let win = Range::new(1 << 34, 512 * PAGE);
        for round in 0..300 {
            let (a, b) = (PageTable::new(win), PageTable::new(win));
            // Sparse, dense or empty states, the same in both tables.
            let density = rnd() % 4;
            let pick = |r: u64| match density {
                0 => 0,
                1 => r & (r >> 7) & (r >> 13),
                2 => r,
                _ => u64::MAX,
            };
            for w in 0..a.named.len() {
                let (n, d, s) = (pick(rnd()), pick(rnd()), pick(rnd()));
                for t in [&a, &b] {
                    t.named[w].store(n, Ordering::Relaxed);
                    t.done[w].store(d, Ordering::Relaxed);
                    t.skipped[w].store(s, Ordering::Relaxed);
                }
            }
            for w in 0..a.summary.len() {
                let s = pick(rnd());
                a.summary[w].store(s, Ordering::Relaxed);
                b.summary[w].store(s, Ordering::Relaxed);
            }
            // Textures over some pages, as `full_bits` would give them.
            let tex: Vec<u64> = (0..16).map(|_| pick(rnd()) | pick(rnd())).collect();
            let skip = |p: u64| {
                let (w, s) = ((p / 64) as usize % 16, p % 64);
                if s == 0 {
                    tex[w]
                } else {
                    tex[w] >> s | tex[(w + 1) % 16] << (64 - s)
                }
            };
            for _ in 0..6 {
                // Some ranges reach past the window's ends.
                let start = win.start - 4 * PAGE + rnd() % (win.len() + 8 * PAGE);
                let len = 1 + rnd() % (win.len() / 2);
                let r = Range::new(start, len);
                for _ in 0..1 + rnd() % 3 {
                    a.name_masked(r, skip);
                    name_masked_reference(&b, r, skip);
                }
            }
            assert_eq!(words(&a.named), words(&b.named), "round {round}: named");
            assert_eq!(
                words(&a.summary),
                words(&b.summary),
                "round {round}: summary"
            );
            assert_eq!(
                words(&a.skipped),
                words(&b.skipped),
                "round {round}: skipped"
            );
            assert_eq!(words(&a.done), words(&b.done), "round {round}: done");
            assert_eq!(
                a.outside.load(Ordering::Relaxed),
                b.outside.load(Ordering::Relaxed)
            );
        }
    }

    fn p(s: u32, page: u32) -> PhysPage {
        PhysPage {
            section: SectionId(s),
            page,
        }
    }
    fn b(page: u32) -> Backing {
        Backing { block: 0, page }
    }

    #[test]
    fn aliases_share_one_backing_and_binds_come_only_from_the_queue() {
        let t = PageTable::new(W);
        assert_eq!(t.map(A, p(1, 7)), None);
        assert!(t.take_binds().is_empty()); // unbacked: nothing to bind
        t.set_backing(p(1, 7), b(3));
        assert_eq!(
            t.take_binds(),
            vec![Bind {
                va: A,
                to: Some(b(3))
            }]
        );
        assert_eq!(t.map(A + 0x100_0000, p(1, 7)), None);
        assert_eq!(
            t.take_binds(),
            vec![Bind {
                va: A + 0x100_0000,
                to: Some(b(3))
            }]
        );
        assert_eq!(t.aliases(p(1, 7)), vec![A, A + 0x100_0000]);
    }

    #[test]
    fn a_momentary_map_resolves_at_record_time() {
        let t = PageTable::new(W);
        t.map(A + 0x10_0000, p(2, 1));
        let r = t.resolve(Range::new(A + 0x10_0100, 0x40));
        assert_eq!(t.unmap(A + 0x10_0000), Some(p(2, 1)));
        assert_eq!(
            r,
            vec![PhysRange {
                page: p(2, 1),
                offset: 0x100,
                len: 0x40
            }]
        );
        assert_eq!(t.phys_at(A + 0x10_0000), None);
    }

    #[test]
    fn for_each_run_splits_at_pages_and_reports_holes() {
        let t = PageTable::new(W);
        t.map(A, p(1, 0));
        t.map(A + 2 * PAGE, p(1, 9));
        let mut got = Vec::new();
        t.for_each_run(Range::new(A + PAGE - 0x10, PAGE + 0x20), |va, r| {
            got.push((va, r))
        });
        assert_eq!(
            got,
            vec![
                (
                    A,
                    Some(PhysRange {
                        page: p(1, 0),
                        offset: (PAGE - 0x10) as u32,
                        len: 0x10
                    })
                ),
                (A + PAGE, None),
                (
                    A + 2 * PAGE,
                    Some(PhysRange {
                        page: p(1, 9),
                        offset: 0,
                        len: 0x10
                    })
                ),
            ]
        );
        // Outside the window: skipped.
        let mut n = 0;
        t.for_each_run(Range::new(0x1000, 0x1000), |_, _| n += 1);
        assert_eq!(n, 0);
    }

    #[test]
    fn only_named_pages_ask_for_backing_once() {
        let t = PageTable::new(W);
        t.map(A, p(1, 0));
        t.map(A + PAGE, p(1, 1));
        t.map(A + 2 * PAGE, p(1, 1)); // an alias of the same page
        t.name(Range::new(A + PAGE, 0x100));
        t.name(Range::new(A + 2 * PAGE, 0x100));
        t.name(Range::new(A + 5 * PAGE, 0x100)); // nothing mapped there
        t.name(Range::new(0x1000, 0x100)); // outside the window (class A)
        let n = t.take_newly_named(1);
        assert_eq!(n.back, vec![p(1, 1)]);
        assert_eq!(n.unmapped, 1);
        assert_eq!(t.counters().outside, 1);
        assert_eq!(t.take_newly_named(2), NewlyNamed::default());
    }

    #[test]
    fn cold_skips_pinned_and_recently_named_pages() {
        let t = PageTable::new(W);
        for i in 0..3u32 {
            t.map(A + u64::from(i) * PAGE, p(1, i));
            t.name(Range::new(A + u64::from(i) * PAGE, 4));
        }
        let n = t.take_newly_named(10);
        for (i, ph) in n.back.iter().enumerate() {
            t.set_backing(*ph, b(i as u32));
        }
        t.pin(Range::new(A + PAGE, 4)); // page 1: pinned
        t.name(Range::new(A + 2 * PAGE, 4)); // page 2: named again at 20
        t.take_newly_named(20);
        assert_eq!(t.cold(30, 15, 10), vec![p(1, 0)]);
        assert_eq!(t.cold(40, 15, 10), vec![p(1, 0), p(1, 2)]);
        t.unpin(Range::new(A + PAGE, 4));
        assert_eq!(t.cold(40, 15, 1), vec![p(1, 0)]); // limit, oldest first
    }

    /// Backs pages `0..n` of section 1 (named at frame 10), page `i` with
    /// `backing(i)`.
    fn backed_table(n: u32, backing: impl Fn(u32) -> Backing) -> PageTable {
        let t = PageTable::new(W);
        for i in 0..n {
            t.map(A + u64::from(i) * PAGE, p(1, i));
            t.name(Range::new(A + u64::from(i) * PAGE, 4));
        }
        let got = t.take_newly_named(10);
        assert_eq!(got.back.len(), n as usize);
        for ph in got.back {
            t.set_backing(ph, backing(ph.page));
        }
        t
    }

    /// 12-17: skipped (card-owned) pages are left out before the `limit`
    /// cut, so the CPU-owned cold pages fill it instead of being cut away.
    #[test]
    fn cold_with_filter_skips_before_the_limit() {
        let t = backed_table(4, |i| Backing { block: 0, page: i });
        let card = [p(1, 0), p(1, 1)];
        assert_eq!(t.cold(40, 15, 2), vec![p(1, 0), p(1, 1)], "the old scan");
        let got = t.cold_with_filter(40, 15, 2, |ph| card.contains(ph));
        assert_eq!(got, vec![p(1, 2), p(1, 3)]);
        // Nothing skipped: the same as `cold`.
        assert_eq!(t.cold_with_filter(40, 15, 4, |_| false), t.cold(40, 15, 4));
    }

    /// 12-17: a block with one skipped (card-owned) page among its cold
    /// CPU-owned ones is not drainable: it ranks behind a block whose pages
    /// are all CPU-owned and cold, even a bigger one (the old scan put the
    /// smaller, mixed block first, card page and all).
    #[test]
    fn cold_with_filter_keeps_a_mixed_block_from_draining() {
        // Block 0: pages 0-3 (page 3 card-owned); block 1: pages 4-8.
        let t = backed_table(9, |i| Backing {
            block: u32::from(i >= 4),
            page: i,
        });
        let card = p(1, 3);
        let old = t.cold(40, 15, 9);
        assert_eq!(&old[..4], &[p(1, 0), p(1, 1), p(1, 2), card]);
        let got = t.cold_with_filter(40, 15, 9, |ph| *ph == card);
        assert!(!got.contains(&card));
        assert_eq!(
            got,
            vec![
                p(1, 4),
                p(1, 5),
                p(1, 6),
                p(1, 7),
                p(1, 8),
                p(1, 0),
                p(1, 1),
                p(1, 2)
            ],
            "the all-CPU block drains first"
        );
        // Under a limit of 5 the reclaim empties block 1 whole.
        assert_eq!(
            t.cold_with_filter(40, 15, 5, |ph| *ph == card),
            vec![p(1, 4), p(1, 5), p(1, 6), p(1, 7), p(1, 8)]
        );
    }

    /// A block that is cold whole goes first only among pages idle as long:
    /// one named 31 frames ago does not go before pages idle for minutes.
    #[test]
    fn a_whole_cold_block_does_not_go_before_longer_idle_pages() {
        let t = PageTable::new(Range::new(A, 1 << 30));
        let name = |i: u32, frame: u32| {
            t.name(Range::new(A + u64::from(i) * PAGE, 4));
            t.take_newly_named(frame);
        };
        // Block 0 has a page in use (0) and old ones (1, 2); block 1 is cold
        // whole but was in use just now (3, 4), block 2 long ago (5, 6);
        // block 3 whole but mixed: 7 old, 8 young.
        for (i, block) in [0, 0, 0, 1, 1, 2, 2, 3, 3].into_iter().enumerate() {
            let i = i as u32;
            t.map(A + u64::from(i) * PAGE, p(1, i));
            let at = Backing { block, page: i };
            assert!(t.set_backing(p(1, i), at));
        }
        for (i, frame) in [
            (1, 10),
            (2, 20),
            (7, 25),
            (5, 30),
            (6, 40),
            (3, 4950),
            (8, 4955),
            (4, 4960),
            (0, 5000),
        ] {
            name(i, frame);
        }
        let got = |limit| t.cold(5000, 30, limit);
        // The whole block of the longest idle, then the others by age; the
        // young ones last, though both of their blocks would empty.
        assert_eq!(got(9), [5, 6, 1, 2, 7, 3, 4, 8].map(|i| p(1, i)));
        assert_eq!(t.cold_youngest(), 40);
        assert_eq!(got(5), [5, 6, 1, 2, 7].map(|i| p(1, i)));
        assert!(t.cold_youngest() > 4900);
        // With a longer cold age the young are not in it at all.
        assert_eq!(t.cold(5000, 600, 9).len(), 5);
    }

    #[test]
    fn idle_classes_double() {
        let of = [
            0,
            31,
            120,
            121,
            240,
            241,
            480,
            960,
            1920,
            3840,
            3841,
            1 << 30,
        ];
        assert_eq!(of.map(idle_class), [0, 0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 6]);
    }

    #[test]
    fn recalled_pages_go_last_until_their_window_ends() {
        let t = PageTable::new(W);
        for i in 0..3u32 {
            t.map(A + u64::from(i) * PAGE, p(1, i));
            t.name(Range::new(A + u64::from(i) * PAGE, 4));
        }
        let n = t.take_newly_named(10);
        for (i, ph) in n.back.iter().enumerate() {
            t.set_backing(*ph, b(i as u32));
        }
        // Off (the default): a note changes nothing.
        t.note_recalled(&[p(1, 0)], 30);
        assert_eq!(t.recalled_now(), 0);
        assert_eq!(t.cold(40, 15, 10), vec![p(1, 0), p(1, 1), p(1, 2)]);
        t.set_recall_frames(100);
        t.note_recalled(&[p(1, 0)], 30);
        assert_eq!(t.recalled_now(), 1);
        // Last, and left out while the others make the limit.
        assert_eq!(t.cold(40, 15, 10), vec![p(1, 1), p(1, 2), p(1, 0)]);
        assert_eq!(t.cold(40, 15, 2), vec![p(1, 1), p(1, 2)]);
        // Still cold enough on its own: taken when nothing else is.
        assert_eq!(t.cold(40, 15, 3).len(), 3);
        // 100 frames after its recall it is an ordinary cold page again,
        // and the record goes at the prune.
        assert_eq!(t.cold(130, 15, 10), vec![p(1, 0), p(1, 1), p(1, 2)]);
        assert_eq!(t.recalled_now(), 0);
        t.note_recalled(&[p(1, 2)], 130);
        t.set_recall_frames(0);
        assert_eq!(t.recalled_now(), 0);
        assert_eq!(t.cold(140, 15, 10), vec![p(1, 0), p(1, 1), p(1, 2)]);
    }

    #[test]
    fn clear_backing_zero_binds_every_bound_alias_and_renaming_backs_again() {
        let t = PageTable::new(W);
        t.map(A, p(1, 0));
        t.map(A + PAGE, p(1, 0));
        t.name(Range::new(A, 4));
        assert_eq!(t.take_newly_named(1).back, vec![p(1, 0)]);
        t.set_backing(p(1, 0), b(5));
        t.take_binds();
        t.unmap(A + PAGE); // still bound to b(5) until the backing goes
        assert_eq!(t.clear_backing(&[p(1, 0)]), vec![(p(1, 0), b(5))]);
        let mut z = t.take_binds();
        z.sort_by_key(|x| x.va);
        assert_eq!(
            z,
            vec![
                Bind { va: A, to: None },
                Bind {
                    va: A + PAGE,
                    to: None
                }
            ]
        );
        assert_eq!(t.backing(p(1, 0)), None);
        t.name(Range::new(A, 4));
        assert_eq!(t.take_newly_named(2).back, vec![p(1, 0)]);
    }

    #[test]
    fn clear_backing_skips_pinned_and_freshly_named_pages() {
        let t = PageTable::new(W);
        t.map(A, p(1, 0));
        t.map(A + PAGE, p(1, 1));
        t.name(Range::new(A, 2 * PAGE));
        for ph in t.take_newly_named(1).back {
            t.set_backing(ph, b(ph.page));
        }
        t.pin(Range::new(A, 4));
        t.name(Range::new(A + PAGE, 4)); // named since the last take
        assert!(t.clear_backing(&[p(1, 0), p(1, 1)]).is_empty());
    }

    #[test]
    fn a_page_mapped_at_a_pinned_address_is_named_by_the_map() {
        let t = PageTable::new(W);
        t.pin(Range::new(A, PAGE));
        t.take_newly_named(1); // nothing mapped yet: counted unmapped
        t.map(A, p(3, 4)); // CopyPageMappings under a live descriptor
        assert_eq!(t.take_newly_named(2).back, vec![p(3, 4)]);
    }

    /// [`PageTable::map_many`] and `unmap_many` over several holds of the lock
    /// end as the pages one by one do: some backed, some mapped already, some
    /// outside the window, one address twice.
    #[test]
    fn many_maps_and_unmaps_are_those_one_by_one() {
        let base = 1u64 << 34;
        let window = Range::new(base, 100 * PAGE);
        let (a, b) = (PageTable::new(window), PageTable::new(window));
        let at = |i: u64| base + i * PAGE;
        let page = |n: u32| PhysPage {
            section: SectionId(1 + n % 3),
            page: n,
        };
        for t in [&a, &b] {
            t.set_map_log(true);
            for i in (0..100).step_by(3) {
                t.map(at(i), page(500 + i as u32));
            }
            t.name(window);
            let back = t.take_newly_named(1).back;
            for (k, p) in back.iter().enumerate() {
                let (block, page) = (1, k as u32);
                t.set_backing(*p, Backing { block, page });
            }
            t.take_binds();
        }
        let mut maps: Vec<(u64, PhysPage)> =
            (0..110).map(|i| (at(i), page(560 - i as u32))).collect();
        maps.push((at(7), page(503)));
        let vas: Vec<u64> = (20..90).chain([25, 105]).map(at).collect();
        let one: Vec<bool> = (maps.iter())
            .map(|&(va, p)| {
                a.map(va, p);
                window.contains(va)
            })
            .collect();
        assert_eq!(b.map_many(&maps), one);
        let same = |what: &str| {
            for i in 0..100 {
                assert_eq!(a.phys_at(at(i)), b.phys_at(at(i)), "{what}: page {i}");
            }
            assert_eq!(a.map_seq(), b.map_seq(), "{what}");
            assert_eq!(a.take_binds(), b.take_binds(), "{what}");
            assert_eq!(a.take_map_log(), b.take_map_log(), "{what}");
        };
        same("mapped");
        let one: Vec<u64> = (vas.iter().copied())
            .filter(|&va| a.unmap(va).is_some())
            .collect();
        assert_eq!(b.unmap_many(&vas), one);
        same("unmapped");
    }

    #[test]
    fn a_remap_over_a_bound_page_binds_the_new_page_or_zero() {
        let t = PageTable::new(W);
        t.map(A, p(1, 0));
        t.name(Range::new(A, 4));
        t.take_newly_named(1);
        t.set_backing(p(1, 0), b(1));
        t.take_binds();
        assert_eq!(t.map(A, p(1, 1)), Some(p(1, 0))); // unbacked newcomer
        // The page lost its only address: the backing is parked, in the same
        // batch, at the first parking page (WP-M13).
        let park = t.parking().start;
        assert_eq!(
            t.take_binds(),
            vec![
                Bind { va: A, to: None },
                Bind {
                    va: park,
                    to: Some(b(1))
                }
            ]
        );
        t.map(A + PAGE, p(1, 0));
        // An address again: the parking page goes back (zero-bound).
        assert_eq!(
            t.take_binds(),
            vec![
                Bind {
                    va: A + PAGE,
                    to: Some(b(1))
                },
                Bind { va: park, to: None }
            ]
        );
        assert_eq!(t.map(A, p(1, 0)), Some(p(1, 1))); // backed again
        assert_eq!(
            t.take_binds(),
            vec![Bind {
                va: A,
                to: Some(b(1))
            }]
        );
    }

    #[test]
    fn map_log_closes_with_the_binds_and_is_off_by_default() {
        let t = PageTable::new(W);
        t.map(A, p(1, 0));
        t.take_binds();
        assert!(t.take_map_log().is_empty(), "off by default");
        t.set_map_log(true);
        t.map(A + PAGE, p(1, 1));
        t.unmap(A);
        assert_eq!(t.unmap(A), None, "nothing there: not logged");
        assert!(t.take_map_log().is_empty(), "not closed yet");
        t.take_binds_resolving(&[]);
        t.drop_section(SectionId(1));
        assert_eq!(t.take_map_log(), vec![(A + PAGE, true), (A, false)]);
        assert!(t.take_map_log().is_empty(), "taken");
        t.take_binds();
        assert_eq!(t.take_map_log(), vec![(A + PAGE, false)], "the drop");
    }

    #[test]
    fn drop_section_forgets_every_page_and_returns_backing() {
        let t = PageTable::new(W);
        t.map(A, p(7, 0));
        t.map(A + PAGE, p(7, 1));
        t.map(A + 2 * PAGE, p(8, 0));
        t.name(Range::new(A, 3 * PAGE));
        for ph in t.take_newly_named(1).back {
            t.set_backing(ph, b(ph.section.0 * 10 + ph.page));
        }
        t.take_binds();
        let mut gone = t.drop_section(SectionId(7));
        gone.sort_by_key(|x| x.0);
        assert_eq!(gone, vec![(p(7, 0), b(70)), (p(7, 1), b(71))]);
        assert_eq!(t.phys_at(A), None);
        assert_eq!(t.phys_at(A + 2 * PAGE), Some(p(8, 0)));
        assert_eq!(t.take_binds().len(), 2);
        assert_eq!(t.counters().backed, 1);
    }

    #[test]
    fn names_from_many_threads_during_maps_are_all_taken() {
        use std::sync::Arc;
        let t = Arc::new(PageTable::new(W));
        for i in 0..4096u64 {
            t.map(A + i * PAGE, p(1, i as u32));
        }
        let hs: Vec<_> = (0..8u64)
            .map(|k| {
                let t = t.clone();
                std::thread::spawn(move || {
                    for i in (k..4096).step_by(8) {
                        t.name(Range::new(A + i * PAGE + 8, 8));
                    }
                })
            })
            .collect();
        hs.into_iter().for_each(|h| h.join().unwrap());
        assert_eq!(t.take_newly_named(1).back.len(), 4096);
    }

    #[test]
    fn names_across_word_and_summary_boundaries_are_all_taken_in_order() {
        let t = PageTable::new(Range::new(A, 1 << 32)); // 65,536 pages
        let pages = [0u64, 63, 64, 4095, 4096, 4097, 20_000, 65_535];
        for &i in &pages {
            t.map(A + i * PAGE, p(1, i as u32));
        }
        // One long name over a boundary, plus single names.
        t.name(Range::new(A + 4094 * PAGE + 5, 4 * PAGE));
        for &i in &[0u64, 63, 64, 20_000, 65_535] {
            t.name(Range::new(A + i * PAGE, 1));
        }
        let n = t.take_newly_named(1);
        let want: Vec<PhysPage> = [0u32, 63, 64, 4095, 4096, 4097, 20_000, 65_535]
            .iter()
            .map(|&i| p(1, i))
            .collect();
        assert_eq!(n.back, want);
        assert_eq!(n.unmapped, 2); // pages 4094 and 4098 have no mapping
        assert_eq!(t.take_newly_named(2), NewlyNamed::default());
        // Naming again after the take is not skipped.
        t.name(Range::new(A + 4095 * PAGE, 1));
        assert_eq!(t.take_newly_named(3).back, vec![p(1, 4095)]);
    }

    #[test]
    fn pin_counts_nest_and_a_second_name_of_a_backed_page_stamps_it() {
        let t = PageTable::new(W);
        t.map(A, p(1, 0));
        t.pin(Range::new(A, 2 * PAGE));
        t.pin(Range::new(A, 1));
        assert!(t.pinned(A) && t.pinned(A + PAGE) && !t.pinned(A + 2 * PAGE));
        assert_eq!(t.counters().pinned, 2);
        t.unpin(Range::new(A, 1));
        assert!(t.pinned(A));
        t.unpin(Range::new(A, 2 * PAGE));
        assert!(!t.pinned(A) && !t.pinned(A + PAGE));
        assert_eq!(t.counters().pinned, 0);
        let n = t.take_newly_named(5);
        assert_eq!((n.back.len(), n.unmapped), (1, 1)); // pinning named both
        t.set_backing(p(1, 0), b(1));
        t.name(Range::new(A, 1));
        t.name(Range::new(A + 5, 1));
        let n = t.take_newly_named(6);
        assert_eq!((n.back.len(), n.stamped), (0, 1));
        // The stamp is now 6: not cold at 10 with a 5-frame limit.
        assert_eq!(t.cold(10, 5, 4), Vec::<PhysPage>::new());
        assert_eq!(t.cold(12, 5, 4), vec![p(1, 0)]);
    }

    #[test]
    fn all_pinned_asks_every_page_of_the_range() {
        let t = PageTable::new(W);
        assert!(!t.all_pinned(Range::new(A, 1)));
        t.pin(Range::new(A, 2 * PAGE));
        assert!(t.all_pinned(Range::new(A, 2 * PAGE)));
        assert!(t.all_pinned(Range::new(A + PAGE + 7, 9)));
        assert!(!t.all_pinned(Range::new(A + PAGE, 2 * PAGE)));
        t.unpin(Range::new(A, 2 * PAGE));
        assert!(!t.all_pinned(Range::new(A, 1)));
        // Outside the window: nothing to ask.
        assert!(t.all_pinned(Range::new(W.end + PAGE, PAGE)));
    }

    #[test]
    fn cold_follows_the_wrapping_frame_clock() {
        let t = PageTable::new(W);
        t.map(A, p(1, 0));
        t.name(Range::new(A, 1));
        t.take_newly_named(u32::MAX - 2);
        t.set_backing(p(1, 0), b(0));
        assert!(t.cold(u32::MAX - 1, 4, 4).is_empty());
        assert_eq!(t.cold(5, 4, 4), vec![p(1, 0)]); // age 8 across the wrap
        assert!(t.cold(u32::MAX - 10, 4, 4).is_empty()); // a stamp from the future
    }

    #[test]
    fn replacing_a_backing_rebinds_aliases_and_stale_pages() {
        let t = PageTable::new(W);
        t.map(A, p(1, 0));
        t.map(A + PAGE, p(1, 0));
        t.set_backing(p(1, 0), b(1));
        t.unmap(A + PAGE); // stays bound to b(1)
        t.take_binds();
        t.set_backing(p(1, 0), b(2));
        let mut binds = t.take_binds();
        binds.sort_by_key(|x| x.va);
        assert_eq!(
            binds,
            vec![
                Bind {
                    va: A,
                    to: Some(b(2))
                },
                Bind {
                    va: A + PAGE,
                    to: Some(b(2))
                }
            ]
        );
        // A map of the same page at the same address queues nothing new.
        t.map(A, p(1, 0));
        assert!(t.take_binds().is_empty());
    }

    #[test]
    fn unaligned_names_and_outside_pins_are_handled() {
        let t = PageTable::new(W);
        // A name straddling the window's start counts once as outside.
        t.map(A, p(1, 0));
        t.name(Range::new(A - 8, 16));
        assert_eq!(t.counters().outside, 1);
        assert_eq!(t.take_newly_named(1).back, vec![p(1, 0)]);
        // Maps and pins outside the window are ignored.
        assert_eq!(t.map(0x4000_0000, p(1, 1)), None);
        t.pin(Range::new(0x4000_0000, PAGE));
        assert_eq!(t.counters().pinned, 0);
        assert_eq!(t.counters().outside, 2);
        t.name(Range::new(A, 0)); // empty: nothing
        assert_eq!(t.take_newly_named(2), NewlyNamed::default());
    }

    /// Main 12-04: a backed page taken in this frame is skipped by later
    /// names of the frame; a remap names it again; a new frame takes it
    /// (and stamps it) again.
    #[test]
    fn done_pages_are_skipped_within_a_frame_and_remaps_name_again() {
        let t = PageTable::new(W);
        t.map(A, p(1, 0));
        t.start_frame(7);
        t.name(Range::new(A, 1));
        assert_eq!(t.take_newly_named(7).back, vec![p(1, 0)]);
        t.set_backing(p(1, 0), b(0));
        t.name(Range::new(A, 1));
        assert_eq!(t.take_newly_named(7).stamped, 1); // backed now: taken, done
        t.name(Range::new(A, 1));
        assert_eq!(t.take_newly_named(7), NewlyNamed::default()); // skipped
        // A remap after a skipped name: the new page is taken.
        t.name(Range::new(A, 1));
        t.map(A, p(2, 0));
        assert_eq!(t.take_newly_named(7).back, vec![p(2, 0)]);
        // Next frame: named and stamped again.
        t.set_backing(p(2, 0), b(1));
        t.start_frame(8);
        t.name(Range::new(A, 1));
        assert_eq!(t.take_newly_named(8).stamped, 1);
    }

    /// Random operations against a naive model (WP-M1's own test).
    #[test]
    fn random_ops_match_a_naive_model() {
        use std::collections::{BTreeMap, BTreeSet};
        let t = PageTable::new(W);
        let mut map: BTreeMap<u64, PhysPage> = BTreeMap::new();
        let mut backed: BTreeMap<PhysPage, Backing> = BTreeMap::new();
        let mut named: BTreeSet<u64> = BTreeSet::new();
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = |m: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % m
        };
        let steps: u32 = if cfg!(debug_assertions) {
            5_000
        } else {
            100_000
        };
        for step in 0..steps {
            let va = A + rnd(256) * PAGE;
            let ph = p(1 + rnd(4) as u32, rnd(64) as u32);
            match rnd(6) {
                0 | 1 => {
                    assert_eq!(t.map(va, ph), map.insert(va, ph));
                }
                2 => {
                    assert_eq!(t.unmap(va), map.remove(&va));
                }
                3 => {
                    t.name(Range::new(va, 1));
                    named.insert(va);
                }
                4 => {
                    let n = t.take_newly_named(step);
                    let want: BTreeSet<PhysPage> = named
                        .iter()
                        .filter_map(|v| map.get(v))
                        .filter(|q| !backed.contains_key(q))
                        .copied()
                        .collect();
                    let got: BTreeSet<PhysPage> = n.back.iter().copied().collect();
                    assert_eq!(got, want, "step {step}");
                    assert_eq!(n.back.len(), want.len(), "duplicates at step {step}");
                    for q in n.back {
                        let bk = b(step);
                        t.set_backing(q, bk);
                        backed.insert(q, bk);
                    }
                    named.clear();
                }
                _ => {
                    assert_eq!(t.phys_at(va), map.get(&va).copied());
                    assert_eq!(t.backing(ph), backed.get(&ph).copied());
                }
            }
            t.take_binds();
        }
        assert_eq!(t.counters().mapped, map.len() as u64);
    }

    /// WP-M13: whatever the title maps, unmaps and remaps, and whatever the
    /// budget and a section free do, a backed page keeps a virtual page bound
    /// to its backing (so the pool has an address to push to, fill and copy
    /// back through). Few addresses, so a remap often lands on a page's last
    /// one, bound or ghost (unmapped but still bound).
    #[test]
    fn churn_never_leaves_a_backed_page_without_a_bound_address() {
        let t = PageTable::new(W);
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let mut rnd = |m: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % m
        };
        let mut next = 0u32;
        let steps: u32 = if cfg!(debug_assertions) {
            2_000
        } else {
            20_000
        };
        for step in 0..steps {
            let va = A + rnd(6) * PAGE;
            let ph = p(1 + rnd(2) as u32, rnd(5) as u32);
            let what = match rnd(10) {
                0..=3 => {
                    t.map(va, ph);
                    "map"
                }
                4 | 5 => {
                    t.unmap(va);
                    "unmap"
                }
                6 | 7 => {
                    t.name(Range::new(va, 1));
                    for q in t.take_newly_named(step).back {
                        next += 1;
                        t.set_backing(q, b(next));
                    }
                    "name + set_backing"
                }
                8 => {
                    t.clear_backing(&[ph]);
                    "clear_backing"
                }
                _ => {
                    // Rare: the section goes (its ids are never used again in
                    // the engine, but the table must cope with reuse).
                    if rnd(8) == 0 {
                        t.drop_section(ph.section);
                    }
                    "drop_section"
                }
            };
            t.take_binds();
            assert_eq!(
                t.orphans(),
                vec![],
                "step {step} ({what} {va:#x} {ph:?}): backed pages with no bound address"
            );
        }
    }
}

/// vk-page-bind-opt: the dense bind tables and the batched pin counter.
/// (`page_golden_tests` checks the whole table against the hash-map one.)
#[cfg(all(test, not(loom)))]
mod dense_tests {
    use super::*;

    const A: u64 = 1 << 34;
    const W: Range = Range::new(A, 1 << 30);

    #[test]
    fn backings_round_trip_through_one_word_and_zero_is_none() {
        assert_eq!(encode_backing(None), 0);
        assert_eq!(decode_backing(0), None);
        for b in [
            Backing { block: 0, page: 0 },
            Backing { block: 0, page: 63 },
            Backing {
                block: 4095,
                page: 7,
            },
            Backing {
                block: u32::MAX,
                page: u32::MAX - 1,
            },
            Backing {
                block: u32::MAX - 1,
                page: u32::MAX,
            },
        ] {
            let v = encode_backing(Some(b));
            assert_ne!(v, 0);
            assert_eq!(decode_backing(v), Some(b));
        }
    }

    #[test]
    #[should_panic(expected = "cannot be bound")]
    fn the_one_backing_with_no_encoding_is_refused() {
        let t = PageTable::new(W);
        t.map(
            A,
            PhysPage {
                section: SectionId(1),
                page: 0,
            },
        );
        t.set_backing(
            PhysPage {
                section: SectionId(1),
                page: 0,
            },
            Backing {
                block: u32::MAX,
                page: u32::MAX,
            },
        );
    }

    #[test]
    fn the_bound_table_covers_the_window_and_the_parking_pages() {
        let mut t = BoundTable::new(W);
        *t.slot(A) = 1;
        *t.slot(W.end - PAGE) = 2;
        *t.slot(W.end) = 3;
        *t.slot(W.end + (PARK_PAGES - 1) * PAGE) = 4;
        assert_eq!(t.slots.len() as u64, W.len() / PAGE + PARK_PAGES);
        assert_eq!((t.slots[0], t.slots[(W.len() / PAGE) as usize - 1]), (1, 2));
        assert_eq!(t.slots[(W.len() / PAGE) as usize], 3);
        assert_eq!(*t.slots.last().unwrap(), 4);
    }

    #[test]
    #[should_panic(expected = "outside the window")]
    fn a_bind_below_the_window_panics() {
        BoundTable::new(W).slot(A - PAGE);
    }

    #[test]
    #[should_panic(expected = "outside the window")]
    fn a_bind_past_the_parking_pages_panics() {
        BoundTable::new(W).slot(W.end + PARK_PAGES * PAGE);
    }

    #[test]
    fn rev_slots_are_dense_in_reach_and_hashed_beyond_and_empty_ones_go() {
        let mut r = RevTable::default();
        let near = Backing { block: 3, page: 5 };
        let far_block = Backing {
            block: REV_BLOCKS,
            page: 0,
        };
        let far_page = Backing {
            block: 0,
            page: REV_PAGES,
        };
        let ph = PhysPage {
            section: SectionId(2),
            page: 9,
        };
        for b in [near, far_block, far_page] {
            assert!(r.get(b).is_none());
            r.edit(b, |s| s.page = Some(ph));
            r.edit(b, |s| s.vas = Some(VaSet::One(A)));
            assert_eq!(r.page(b), Some(ph));
            assert_eq!(r.vas(b).map(VaSet::as_slice), Some(&[A][..]));
        }
        assert_eq!((r.dense.len(), r.dense[3].len()), (4, 64));
        assert_eq!(r.other.len(), 2);
        // An edit that leaves nothing behind adds no fallback slot.
        r.edit(
            Backing {
                block: REV_BLOCKS + 1,
                page: 0,
            },
            |_| (),
        );
        assert_eq!(r.other.len(), 2);
        for b in [near, far_block, far_page] {
            r.edit(b, |s| *s = RevSlot::default());
            assert!(r.vas(b).is_none() && r.page(b).is_none());
        }
        assert!(r.other.is_empty());
    }

    #[test]
    fn pins_over_many_pages_count_each_newly_pinned_page_once() {
        let t = PageTable::new(W);
        t.pin(Range::new(A, 5 * PAGE));
        t.pin(Range::new(A + 3 * PAGE, 4 * PAGE));
        assert_eq!(t.counters().pinned, 7);
        t.unpin(Range::new(A, 5 * PAGE));
        assert_eq!(t.counters().pinned, 4);
        assert!(!t.pinned(A + 2 * PAGE) && t.pinned(A + 3 * PAGE));
        t.unpin(Range::new(A + 3 * PAGE, 4 * PAGE));
        assert_eq!(t.counters().pinned, 0);
        // Outside the window: counted as outside, nothing pinned.
        t.pin(Range::new(A - 2 * PAGE, 3 * PAGE));
        assert_eq!(t.counters().pinned, 1);
        assert_eq!(t.counters().outside, 1);
    }

    #[test]
    fn many_threads_pinning_and_unpinning_leave_the_counts_exact() {
        let t = PageTable::new(W);
        std::thread::scope(|s| {
            for k in 0..4u64 {
                let t = &t;
                s.spawn(move || {
                    for i in 0..2000u64 {
                        let r = Range::new(A + ((i * 7 + k) % 16) * PAGE, 1 + (i % 3) * PAGE);
                        t.pin(r);
                        if i % 2 == 0 {
                            t.unpin(r);
                        }
                    }
                });
            }
        });
        let pinned = (0..32).filter(|&i| t.pinned(A + i * PAGE)).count() as u64;
        assert_eq!(t.counters().pinned, pinned);
    }
}

/// WP-M13: the parking pages.
#[cfg(all(test, not(loom)))]
mod parking_tests {
    use super::*;

    const A: u64 = 1 << 34;
    const W: Range = Range::new(A, 1 << 30);

    fn page(i: u32) -> PhysPage {
        PhysPage {
            section: SectionId(1),
            page: i,
        }
    }

    /// Backs `page(i)` at `A` and remaps `A` to a page with no backing: its
    /// backing is parked.
    fn orphan(t: &PageTable, i: u32) {
        t.map(A, page(i));
        assert!(t.set_backing(page(i), Backing { block: 0, page: i }));
        t.map(A, page(u32::MAX - 1));
        t.take_binds();
    }

    /// Slots are recycled: more orphans than parking pages, each given back
    /// (a CPU-owned page's backing goes) or shown again at a title address
    /// (it is unparked), never runs the area out.
    #[test]
    fn parking_pages_are_recycled_so_more_orphans_than_slots_never_run_out() {
        let t = PageTable::new(W);
        let n = if cfg!(debug_assertions) {
            512
        } else {
            2 * PARK_PAGES as u32 + 100
        };
        let mut first_park_va = None;
        for i in 0..n {
            orphan(&t, i);
            assert_eq!(t.counters().parked, 1);
            if i % 2 == 0 {
                // Taken back: the parking page is zero-bound and free again.
                assert_eq!(t.parked_pages(), vec![page(i)]);
                assert!(t.give_back(page(i)).is_some());
            } else {
                // Shown again: unparked by the map.
                t.map(A + PAGE, page(i));
            }
            let binds = t.take_binds();
            let unpark_va = binds
                .iter()
                .find(|b| b.va >= t.parking().start && b.to.is_none())
                .map(|b| b.va);
            let va = unpark_va.unwrap_or_else(|| {
                panic!("round {i}: the parking page was not given back: {binds:?}")
            });
            // Slot recycling: the exact same parking VA is reused every round.
            if let Some(first) = first_park_va {
                assert_eq!(va, first, "round {i}: parking slot was not recycled");
            } else {
                first_park_va = Some(va);
            }
            let c = t.counters();
            assert_eq!((c.parked, c.parking_full), (0, 0), "round {i}");
            // Page `i` goes (its address is reused for the next round).
            t.clear_backing(&[page(i)]);
            t.take_binds();
        }
        // Only one parking page was ever in use at a time.
        assert_eq!(t.counters().parked_peak, 1);
        assert!(t.orphans().is_empty());
    }

    /// A full parking area is loud and degrades to the old behaviour for that
    /// page: counted, the backing is left with no bound address.
    #[test]
    fn a_full_parking_area_is_counted_and_leaves_the_page_orphaned() {
        let t = PageTable::new(W);
        for i in 0..PARK_PAGES as u32 {
            orphan(&t, i);
        }
        let c = t.counters();
        assert_eq!(
            (c.parked, c.parked_peak, c.parking_full),
            (PARK_PAGES, PARK_PAGES, 0)
        );
        assert!(t.orphans().is_empty());
        orphan(&t, PARK_PAGES as u32);
        let c = t.counters();
        assert_eq!(c.parking_full, 1);
        assert_eq!(t.orphans(), vec![page(PARK_PAGES as u32)]);
        // One goes back: the next orphan is parked again.
        assert!(t.give_back(page(0)).is_some());
        orphan(&t, PARK_PAGES as u32 + 1);
        assert_eq!(t.counters().parking_full, 1);
        assert_eq!(t.orphans(), vec![page(PARK_PAGES as u32)]);
    }

    /// The parking pages lie past the window: a title address never resolves
    /// there, and the table ignores a map there.
    #[test]
    fn the_parking_range_is_outside_the_window_and_never_resolves() {
        let t = PageTable::new(W);
        let park = t.parking();
        assert_eq!(park.start, W.end);
        assert_eq!(park.len(), PARK_PAGES * PAGE);
        assert!(park.intersect(&W).is_none());
        orphan(&t, 0);
        assert_eq!(t.phys_at(park.start), None);
        assert!(t.resolve(park).is_empty());
        assert_eq!(t.map(park.start, page(5)), None);
        assert_eq!(t.phys_at(park.start), None);
        t.name(park);
        assert_eq!(t.take_newly_named(1), NewlyNamed::default());
        assert_eq!(t.counters().outside, 1);
    }

    /// A page with no address when its backing arrives is not backed (the
    /// caller frees the backing).
    #[test]
    fn a_backing_for_a_page_with_no_alias_is_refused() {
        let t = PageTable::new(W);
        assert!(!t.set_backing(page(0), Backing { block: 0, page: 0 }));
        assert_eq!(t.backing(page(0)), None);
        assert!(t.take_binds().is_empty());
    }

    /// `take_binds_resolving` resolves the ranges against the page table its
    /// binds describe: a `map` after it is for the next take.
    #[test]
    fn take_binds_resolving_resolves_with_the_binds_it_takes() {
        let t = PageTable::new(W);
        t.map(A, page(0));
        t.set_backing(page(0), Backing { block: 0, page: 0 });
        let (binds, runs) = t.take_binds_resolving(&[Range::new(A + 0x10, 8)]);
        assert_eq!(binds.len(), 1);
        assert_eq!(
            runs,
            vec![PhysRange {
                page: page(0),
                offset: 0x10,
                len: 8
            }]
        );
        t.map(A, page(1));
        assert_eq!(t.take_binds_resolving(&[]).0.len(), 2, "unbind + park");
    }

    /// Runs 1150-1152 hang: a list declares the same written range once per
    /// draw or dispatch, so a release resolved thousands of copies of it to
    /// page runs (and claimed each). Copies and overlaps resolve once.
    #[test]
    fn take_binds_resolving_resolves_repeated_and_overlapping_ranges_once() {
        let t = PageTable::new(W);
        for i in 0..4u32 {
            t.map(A + u64::from(i) * PAGE, page(i));
        }
        let one = Range::new(A, 4 * PAGE);
        let (_, once) = t.take_binds_resolving(&[one]);
        let mut many = vec![one; 10_000];
        many.push(Range::new(A + 0x100, PAGE)); // inside `one`
        many.push(Range::new(A + 4 * PAGE - 8, 8)); // its last bytes
        let (_, runs) = t.take_binds_resolving(&many);
        assert_eq!(runs, once, "10,002 ranges inside one resolve as that one");
    }

    /// `backed_pages`: one hold of the lock for many pages (the claim's
    /// check, once per distinct page).
    #[test]
    fn backed_pages_answers_for_each_page_in_one_call() {
        let t = PageTable::new(W);
        t.map(A, page(0));
        t.map(A + PAGE, page(1));
        assert!(t.set_backing(page(1), Backing { block: 0, page: 1 }));
        assert_eq!(
            t.backed_pages(&[page(0), page(1), page(7)]),
            vec![false, true, false]
        );
    }
}

/// Model-checked tests (loom, t3 only; see `crate::sync`).
#[cfg(all(test, loom))]
mod loom_tests {
    use super::*;
    use crate::sync::{Arc, thread};

    const A: u64 = 1 << 34;
    const W: Range = Range::new(A, PAGE);

    fn p() -> PhysPage {
        PhysPage {
            section: SectionId(1),
            page: 0,
        }
    }

    /// Regression for the pin/take race (vk-mem review of WP-M1, db304be03):
    /// the submit thread takes a named page, backs it and reclaims it while a
    /// title thread pins it. Whatever the interleaving (and whatever stale
    /// value the pin's thread may read), a pinned page ends backed or named
    /// for the next take. With `pin` skipping its read-modify-write on a
    /// stale "already named" read, loom finds an execution where it is
    /// neither.
    #[test]
    fn loom_a_pin_racing_take_and_reclaim_is_never_lost() {
        loom::model(|| {
            let t = Arc::new(PageTable::new(W));
            t.map(A, p());
            t.name(Range::new(A, 4));
            let submit = {
                let t = t.clone();
                thread::spawn(move || {
                    for q in t.take_newly_named(1).back {
                        t.set_backing(q, Backing { block: 0, page: 0 });
                    }
                    t.clear_backing(&[p()]);
                })
            };
            t.pin(Range::new(A, 4));
            submit.join().unwrap();
            let next = t.take_newly_named(2);
            assert!(
                t.backing(p()).is_some() || next.back.contains(&p()),
                "a pinned page lost both its backing and its name"
            );
        });
    }

    /// Names from another thread during a take: each lands in this take or
    /// the next (no bit is lost between the word and its summary).
    #[test]
    fn loom_a_name_racing_a_take_lands_in_this_take_or_the_next() {
        loom::model(|| {
            let t = Arc::new(PageTable::new(W));
            t.map(A, p());
            let namer = {
                let t = t.clone();
                thread::spawn(move || t.pin(Range::new(A, 4)))
            };
            let first = t.take_newly_named(1);
            namer.join().unwrap();
            let second = t.take_newly_named(2);
            assert_eq!(first.back.len() + second.back.len(), 1);
        });
    }
}
