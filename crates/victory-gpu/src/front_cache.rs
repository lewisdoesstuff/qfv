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

/// `VICTORY_KEEP_COPY` (toggled!, off by default; an A/B bit; reaudit 12-01,
/// Neon's trace review #3): a scratch vector the caller keeps
/// ([`Scratch::keep`]) is handed over as an exact-size copy and the
/// vector itself, with its room, goes back to the pool. Before, the
/// vector itself was kept, so the pool's next take started from nothing
/// and grew again (~35k vectors made a frame at the house, 1034/1035,
/// freed later on the relay's thread).
pub(crate) fn keep_copy() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST.with(Cell::get).0 {
        return on;
    }
    crate::toggled!("VICTORY_KEEP_COPY")
}

/// `VICTORY_FRONT_SMALL` (toggled!, off by default; an A/B bit; reaudit
/// 12-01, Neon's trace review #3): the heap memo (P2) keeps the last two
/// heaps a thread found, not one (79-81% misses at the house: a thread
/// moves between two heaps), and `descriptor::words_for`'s count of views
/// named whole is added up per thread, as [`count`] is, not on one shared
/// counter from every recording thread.
pub(crate) fn small() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST.with(Cell::get).1 {
        return on;
    }
    crate::toggled!("VICTORY_FRONT_SMALL")
}

#[cfg(test)]
thread_local! {
    /// Tests: [`keep_copy`] and [`small`] as set here, on this thread.
    static TEST: Cell<(Option<bool>, Option<bool>)> = const { Cell::new((None, None)) };
}

/// [shape hit, shape miss, slot hit, slot miss, scratch reused, scratch made].
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static LOOKUPS: AtomicU64 = AtomicU64::new(0);

pub(crate) const SHAPE_HIT: usize = 0;
pub(crate) const SHAPE_MISS: usize = 1;
pub(crate) const SLOT_HIT: usize = 2;
pub(crate) const SLOT_MISS: usize = 3;
pub(crate) const SCRATCH_REUSED: usize = 4;
pub(crate) const SCRATCH_MADE: usize = 5;

thread_local! {
    /// This thread's counts not yet added to [`COUNTS`], and how many.
    static LOCAL: Cell<([u64; 6], u32)> = const { Cell::new(([0; 6], 0)) };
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
            l.set(([0; 6], 0));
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
            "front cache (VICTORY_FRONT_CACHE): since the last line, placed shapes {} found in the memo, {} looked up; heap slots {} found, {} looked up; tables' scratch {} reused, {} made",
            c[0],
            c[1],
            c[2],
            c[3],
            c[4],
            c[5]
        );
    }
}

/// P1: entries of the per-thread shape memo (direct mapped).
const SHAPE_WAYS: usize = 256;

type Shape = (bool, [u32; 14], [u32; 14]);

thread_local! {
    static SHAPES: RefCell<Vec<(u64, Shape, u32)>> = const { RefCell::new(Vec::new()) };
}

fn shape_hash(shape: &Shape) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64 ^ u64::from(shape.0);
    for &w in shape.1.iter().chain(shape.2.iter()) {
        h = (h ^ u64::from(w)).wrapping_mul(0x0100_0000_01b3);
    }
    // 0 marks an empty way.
    h | 1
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
    /// With [`small`]: the one found before it.
    static PREVIOUS_HEAP: Cell<(u64, u64, u64, usize)> = const { Cell::new((0, 0, 0, 0)) };
}

/// P2: the heap `handle` lies in, if it is the one this thread found last
/// (or, with [`small`], the one before) and no heap was made or dropped
/// since.
pub(crate) fn heap_get(handle: u64) -> Option<usize> {
    let generation = HEAPS_GENERATION.load(std::sync::atomic::Ordering::Acquire);
    let found = |(g, start, end, at): (u64, u64, u64, usize)| {
        (g == generation && (start..end).contains(&handle)).then_some(at)
    };
    let mut hit = found(LAST_HEAP.with(Cell::get));
    if hit.is_none() && small() {
        let previous = PREVIOUS_HEAP.with(Cell::get);
        hit = found(previous);
        if hit.is_some() {
            // The one before is the one now: swap the two.
            let last = LAST_HEAP.with(|l| l.replace(previous));
            PREVIOUS_HEAP.with(|p| p.set(last));
        }
    }
    count(if hit.is_some() { SLOT_HIT } else { SLOT_MISS });
    hit
}

/// P2: `handle`'s heap is `at`, spanning `[start, end)`, as of `generation`.
pub(crate) fn heap_put(generation: u64, start: u64, end: u64, at: usize) {
    let last = LAST_HEAP.with(|l| l.replace((generation, start, end, at)));
    if small() {
        PREVIOUS_HEAP.with(|p| p.set(last));
    }
}

thread_local! {
    /// This thread's [`named_whole`] counts not yet added, and how many.
    static NAMED: Cell<([u64; 2], u32)> = const { Cell::new(([0; 2], 0)) };
}

/// One view named whole of kind `kind` (0 constant, 1 placed): added to
/// `shared` at once, or with [`small`] in batches of [`BATCH`] from this
/// thread.
pub(crate) fn named_whole(kind: usize, shared: &[AtomicU64; 2]) {
    if !small() {
        shared[kind].fetch_add(1, Relaxed);
        return;
    }
    let full = NAMED.with(|l| {
        let (mut c, n) = l.get();
        c[kind] += 1;
        if n + 1 < BATCH {
            l.set((c, n + 1));
            None
        } else {
            l.set(([0; 2], 0));
            Some(c)
        }
    });
    if let Some(c) = full {
        for (s, v) in shared.iter().zip(c) {
            s.fetch_add(v, Relaxed);
        }
    }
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

    /// With `VICTORY_FRONT_SMALL`, the last two heaps are found, the one
    /// found becoming the last; a change of heaps forgets both.
    #[test]
    fn two_heaps_are_remembered_with_small() {
        TEST.with(|t| t.set((None, Some(true))));
        {
            let g = HEAPS_GENERATION.load(Relaxed);
            heap_put(g, 0x1000, 0x2000, 1);
            heap_put(g, 0x5000, 0x6000, 2);
            assert_eq!(heap_get(0x5800), Some(2));
            assert_eq!(heap_get(0x1800), Some(1), "the one before");
            assert_eq!(heap_get(0x5800), Some(2), "swapped back");
            assert_eq!(heap_get(0x9000), None);
            HEAPS_GENERATION.fetch_add(1, Relaxed);
            assert_eq!(heap_get(0x1800), None);
            assert_eq!(heap_get(0x5800), None);
        }
        TEST.with(|t| t.set((None, None)));
    }

    /// With `VICTORY_KEEP_COPY`, a kept scratch vector is a copy of the
    /// same items, and the pool's next take has the room back.
    #[test]
    fn a_kept_vector_is_copied_and_its_room_stays() {
        TEST.with(|t| t.set((Some(true), None)));
        {
            let kept = {
                let mut s = scratch(true, &NUMBERS);
                s.extend(0..100u32);
                s.keep()
            };
            assert_eq!(kept, (0..100).collect::<Vec<_>>());
            assert_eq!(kept.capacity(), 100);
            let again = scratch(true, &NUMBERS);
            assert!(again.is_empty() && again.capacity() >= 100);
        }
        TEST.with(|t| t.set((None, None)));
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
