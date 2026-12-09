//! `VICTORY_FRONT_CACHE` (toggled!, on; `=0` off; flips in-run; landed on run
//! 944: -1.2 ms, within noise, not worse): per-thread memos for
//! the recording front end on the title's threads (cpath, main 11-30; run
//! 861's ETW, cpath/frame-chain-861-2026-11-30.md "Allocator and front
//! end"):
//! - P1: a placed view's shape number (`descriptor::words_for`), which
//!   took the views' read lock and a `BTreeMap` walk with 116-byte key
//!   compares on every `create_placed_srv` (~2 thread-ms a frame). Shapes
//!   are never removed, so a number once found stays right.
//! - P2: the shader-visible heap a descriptor handle lies in
//!   (`descriptor::shader_slot`, every `mirror`: each created view and each
//!   copied descriptor), kept with the heaps' generation, which every heap
//!   made or dropped moves.
//! - P4: `draw::State::tables`' scratch vectors reused, not allocated a draw
//!   (~8.7 thread-ms a frame of mimalloc on the recording workers).
//!
//! Counters on one line every 2^20 lookups (release builds too).

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether the memos are used now.
pub(crate) fn on() -> bool {
    crate::toggled!("VICTORY_FRONT_CACHE", on)
}

/// `VICTORY_KEEP_COPY` (toggled!, on by default; `=0` off; reaudit 12-01,
/// Neon's trace review #3): a scratch vector the caller keeps
/// ([`Scratch::keep`]) is handed over as an exact-size copy, and the
/// vector itself, with its room, goes back to the pool. Before, the vector
/// itself was kept, so the pool's next take started from nothing and grew
/// again. Run 1040 (in-run A/B at the house, 4 clean cycles): scratch made
/// per take 14% -> under 0.1%, wall +0.1 +-0.3, process thread-ms +2.0
/// +-2.8 (both null); landed under the submit-cuts rule (correct, not
/// worse, picture clean).
pub(crate) fn keep_copy() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_KEEP_COPY.with(Cell::get) {
        return on;
    }
    crate::toggled!("VICTORY_KEEP_COPY", on)
}

#[cfg(test)]
thread_local! {
    /// Tests: [`keep_copy`] as set here, on this thread.
    static TEST_KEEP_COPY: Cell<Option<bool>> = const { Cell::new(None) };
}

/// [shape hit, shape miss, slot hit, slot miss, scratch reused, scratch
/// made, entry hit, entry miss].
static COUNTS: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
static LOOKUPS: AtomicU64 = AtomicU64::new(0);

const KINDS: usize = 8;
pub(crate) const SHAPE_HIT: usize = 0;
pub(crate) const SHAPE_MISS: usize = 1;
pub(crate) const SLOT_HIT: usize = 2;
pub(crate) const SLOT_MISS: usize = 3;
pub(crate) const SCRATCH_REUSED: usize = 4;
pub(crate) const SCRATCH_MADE: usize = 5;
/// `descriptor::words_for`'s table entries: found in the thread's memo
/// (`VICTORY_ENTRY_MEMO`), or looked up under the views' lock.
pub(crate) const ENTRY_HIT: usize = 6;
pub(crate) const ENTRY_MISS: usize = 7;

thread_local! {
    /// This thread's counts not yet added to [`COUNTS`], and how many.
    static LOCAL: Cell<([u64; KINDS], u32)> = const { Cell::new(([0; KINDS], 0)) };
}

/// Counted on the calling thread and added to the shared counts once in
/// [`BATCH`] (as `crate::replay_cache::count`: shared adds a call from the
/// pool's threads at once, 1.3 thread-ms a frame in run 961).
const BATCH: u32 = 4096;

pub(crate) fn count(what: usize) {
    let full = LOCAL.with(|l| {
        let (mut c, n) = l.get();
        c[what] += 1;
        if n + 1 < BATCH {
            l.set((c, n + 1));
            None
        } else {
            l.set(([0; KINDS], 0));
            Some(c)
        }
    });
    let Some(c) = full else {
        return;
    };
    for (i, &v) in c.iter().enumerate() {
        if v != 0 {
            COUNTS[i].fetch_add(v, Relaxed);
        }
    }
    let before = LOOKUPS.fetch_add(u64::from(BATCH), Relaxed);
    if before >> 20 != (before + u64::from(BATCH)) >> 20 {
        let c: Vec<u64> = COUNTS.iter().map(|c| c.swap(0, Relaxed)).collect();
        tracing::info!(
            "front cache (VICTORY_FRONT_CACHE): since the last line, placed shapes {} found in the memo, {} looked up; heap slots {} found, {} looked up; tables' scratch {} reused, {} made; view entries {} found in the memo, {} looked up",
            c[0],
            c[1],
            c[2],
            c[3],
            c[4],
            c[5],
            c[6],
            c[7]
        );
    }
}

/// P1: entries of the per-thread shape memo (direct mapped).
const SHAPE_WAYS: usize = 256;

type Shape = (bool, [u32; 14], [u32; 14]);

thread_local! {
    static SHAPES: RefCell<Vec<(u64, Shape, u32)>> = const { RefCell::new(Vec::new()) };
}

/// A placed view shape's hash (never 0): its 28 words as 14 64-bit lanes,
/// folded pairwise by 64 x 64 -> 128-bit multiplies (wyhash's), which run
/// side by side. vk-render-words-opt: the FNV loop before was 28 multiplies
/// one after another on every placed view. Also `descriptor`'s shape table.
#[inline]
pub(crate) fn shape_hash(shape: &Shape) -> u64 {
    const K: [u64; 4] = [
        0xa076_1d64_78bd_642f,
        0xe703_7ed1_a0b4_28db,
        0x8ebc_6af0_9c88_c6e3,
        0x5899_65cc_7537_4cc3,
    ];
    #[inline(always)]
    fn mum(a: u64, b: u64) -> u64 {
        let p = u128::from(a) * u128::from(b);
        (p as u64) ^ (p >> 64) as u64
    }
    let lane = |w: &[u32; 14], i: usize| u64::from(w[2 * i]) | u64::from(w[2 * i + 1]) << 32;
    let mut h = u64::from(shape.0) ^ K[2];
    for i in 0..7 {
        // The lane number in the keys: the same words in another lane hash
        // apart.
        let k = (i as u64).wrapping_mul(K[3]);
        h = h.rotate_left(23) ^ mum(lane(&shape.1, i) ^ K[0] ^ k, lane(&shape.2, i) ^ K[1]);
    }
    // 0 marks an empty way.
    mum(h ^ K[3], K[0]) | 1
}

/// P1: the number of `shape` if this thread found it before.
pub(crate) fn shape_get(shape: &Shape) -> Option<u32> {
    let h = shape_hash(shape);
    let found = SHAPES.with(|s| {
        let s = s.borrow();
        let way = s.get(h as usize % SHAPE_WAYS)?;
        (way.0 == h && way.1 == *shape).then_some(way.2)
    });
    count(if found.is_some() {
        SHAPE_HIT
    } else {
        SHAPE_MISS
    });
    found
}

/// P1: `shape` is number `at` (shapes are never removed).
pub(crate) fn shape_put(shape: &Shape, at: u32) {
    let h = shape_hash(shape);
    SHAPES.with(|s| {
        let mut s = s.borrow_mut();
        if s.is_empty() {
            s.resize(SHAPE_WAYS, (0, (false, [0; 14], [0; 14]), 0));
        }
        s[h as usize % SHAPE_WAYS] = (h, *shape, at);
    });
}

/// P2: moved whenever a shader-visible heap is made or dropped (under the
/// heaps' write lock).
pub(crate) static HEAPS_GENERATION: AtomicU64 = AtomicU64::new(1);

thread_local! {
    /// The heap this thread found last: (generation, start, end, heap).
    static LAST_HEAP: Cell<(u64, u64, u64, usize)> = const { Cell::new((0, 0, 0, 0)) };
}

/// P2: the heap `handle` lies in, if it is the one this thread found last
/// and no heap was made or dropped since.
pub(crate) fn heap_get(handle: u64) -> Option<usize> {
    let generation = HEAPS_GENERATION.load(std::sync::atomic::Ordering::Acquire);
    let (g, start, end, at) = LAST_HEAP.with(Cell::get);
    let hit = (g == generation && (start..end).contains(&handle)).then_some(at);
    count(if hit.is_some() { SLOT_HIT } else { SLOT_MISS });
    hit
}

/// P2: `handle`'s heap is `at`, spanning `[start, end)`, as of `generation`.
pub(crate) fn heap_put(generation: u64, start: u64, end: u64, at: usize) {
    LAST_HEAP.with(|l| l.set((generation, start, end, at)));
}

/// P4: per-thread pools of scratch vectors, one pool a type; a call takes
/// its own vector (nested or reentrant calls each take another) and gives
/// it back emptied.
pub(crate) type Pool<T> = std::thread::LocalKey<RefCell<Vec<Vec<T>>>>;

thread_local! {
    /// `State::tables`: the tables made afresh.
    pub(crate) static FRESH: RefCell<Vec<Vec<u8>>> = const { RefCell::new(Vec::new()) };
    /// `State::tables`: which tables are read on the card.
    pub(crate) static CARD: RefCell<Vec<Vec<(u8, bool)>>> = const { RefCell::new(Vec::new()) };
    /// `State::tables`: a table's entries picked by index.
    pub(crate) static SELECTED: RefCell<Vec<Vec<u32>>> = const { RefCell::new(Vec::new()) };
    /// `State::tables`: a table's record words.
    pub(crate) static RECORDS: RefCell<Vec<Vec<[u32; 3]>>> = const { RefCell::new(Vec::new()) };
    /// `State::tables`: a table's used resources, and with
    /// `VICTORY_TABLES_TIGHT` the same placed by slot (null: none). Pointers
    /// into the call's used-resource list, never kept past the call.
    pub(crate) static USED: RefCell<Vec<Vec<*const victory_shader::UsedResource>>> =
        const { RefCell::new(Vec::new()) };
}

/// A scratch vector that goes back to its pool when dropped (with the
/// switch on), on every way out of the code that took it.
pub(crate) struct Scratch<T: 'static> {
    v: Vec<T>,
    pool: Option<&'static Pool<T>>,
}

/// A scratch vector from `pool` when `on`, else a new one as before.
pub(crate) fn scratch<T>(on: bool, pool: &'static Pool<T>) -> Scratch<T> {
    if on {
        Scratch {
            v: take(pool),
            pool: Some(pool),
        }
    } else {
        Scratch {
            v: Vec::new(),
            pool: None,
        }
    }
}

impl<T> Scratch<T> {
    /// The vector itself, kept by the caller (an emptied one goes back);
    /// with [`keep_copy`], from a pool, an exact-size copy, and the vector
    /// with its room goes back.
    pub(crate) fn keep(&mut self) -> Vec<T>
    where
        T: Clone,
    {
        if self.pool.is_some() && keep_copy() {
            return self.v.as_slice().to_vec();
        }
        std::mem::take(&mut self.v)
    }
}

impl<T> std::ops::Deref for Scratch<T> {
    type Target = Vec<T>;
    fn deref(&self) -> &Vec<T> {
        &self.v
    }
}

impl<T> std::ops::DerefMut for Scratch<T> {
    fn deref_mut(&mut self) -> &mut Vec<T> {
        &mut self.v
    }
}

impl<T> Drop for Scratch<T> {
    fn drop(&mut self) {
        if let Some(pool) = self.pool {
            give(pool, std::mem::take(&mut self.v));
        }
    }
}

/// Takes a scratch vector from `pool` (empty, with room left from before
/// when one was given back).
pub(crate) fn take<T>(pool: &'static std::thread::LocalKey<RefCell<Vec<Vec<T>>>>) -> Vec<T> {
    match pool.with(|p| p.borrow_mut().pop()) {
        Some(v) => {
            count(SCRATCH_REUSED);
            v
        }
        None => {
            count(SCRATCH_MADE);
            Vec::new()
        }
    }
}

/// Gives `v` back to `pool`, emptied. A pool keeps at most 8 vectors, and
/// none past 64 KiB, so one odd draw does not pin memory.
pub(crate) fn give<T>(pool: &'static std::thread::LocalKey<RefCell<Vec<Vec<T>>>>, mut v: Vec<T>) {
    if v.capacity() == 0 || v.capacity() * std::mem::size_of::<T>() > 64 << 10 {
        return;
    }
    v.clear();
    pool.with(|p| {
        let mut p = p.borrow_mut();
        if p.len() < 8 {
            p.push(v);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        static NUMBERS: RefCell<Vec<Vec<u32>>> = const { RefCell::new(Vec::new()) };
    }

    #[test]
    fn a_shape_is_found_only_as_put() {
        let a: Shape = (false, [1; 14], [2; 14]);
        let mut b = a;
        b.2[13] = 3;
        assert_eq!(shape_get(&a), None);
        shape_put(&a, 7);
        assert_eq!(shape_get(&a), Some(7));
        assert_eq!(shape_get(&b), None);
    }

    /// The same words in other places hash apart, and no shape hashes to 0.
    #[test]
    fn shapes_hash_by_place() {
        let a: Shape = (false, [1; 14], [2; 14]);
        let mut swapped = a;
        (swapped.1[0], swapped.1[2]) = (5, 1);
        let mut moved = a;
        moved.1[2] = 5;
        let mut sides = a;
        (sides.1[0], sides.2[0]) = (2, 1);
        let mut unordered = a;
        unordered.0 = true;
        let hashes = [a, swapped, moved, sides, unordered].map(|s| shape_hash(&s));
        for (i, x) in hashes.iter().enumerate() {
            assert_ne!(*x, 0);
            for y in &hashes[i + 1..] {
                assert_ne!(x, y);
            }
        }
        assert_eq!(shape_hash(&a), shape_hash(&(false, [1; 14], [2; 14])));
    }

    /// With `VICTORY_KEEP_COPY`, a kept scratch vector is a copy of the
    /// same items, and the pool's next take has the room back; without it,
    /// the vector itself is kept.
    #[test]
    fn a_kept_vector_is_copied_and_its_room_stays() {
        for copy in [true, false] {
            TEST_KEEP_COPY.with(|t| t.set(Some(copy)));
            let kept = {
                let mut s = scratch(true, &NUMBERS);
                s.extend(0..100u32);
                s.keep()
            };
            assert_eq!(kept, (0..100).collect::<Vec<_>>());
            let again = scratch(true, &NUMBERS);
            assert!(again.is_empty());
            if copy {
                assert_eq!(kept.capacity(), 100);
                assert!(again.capacity() >= 100);
            }
        }
        TEST_KEEP_COPY.with(|t| t.set(None));
    }

    #[test]
    fn a_heap_is_forgotten_when_heaps_change() {
        let g = HEAPS_GENERATION.load(Relaxed);
        heap_put(g, 0x1000, 0x2000, 42);
        assert_eq!(heap_get(0x1800), Some(42));
        assert_eq!(heap_get(0x2000), None);
        HEAPS_GENERATION.fetch_add(1, Relaxed);
        assert_eq!(heap_get(0x1800), None);
    }

    #[test]
    fn nested_takes_get_their_own_vectors() {
        let mut outer = scratch(true, &NUMBERS);
        outer.push(1);
        {
            let mut inner = scratch(true, &NUMBERS);
            inner.push(2);
            assert_eq!(*outer, [1]);
        }
        // The inner one came back emptied, with its room.
        let again = scratch(true, &NUMBERS);
        assert!(again.is_empty() && again.capacity() >= 1);
        drop(again);
        let kept = outer.keep();
        assert_eq!(kept, [1]);
        // Off: plain vectors, nothing pooled.
        let off = scratch(false, &NUMBERS);
        assert_eq!(off.capacity(), 0);
    }
}
