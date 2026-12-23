//! Shapes of placed views, numbered, and found without the table's lock.
//!
//! Invariant: a shape is published before any record can name its number, and
//! is never changed after.

use super::*;

/// Whether [`words_for`] finds a placed view's shape number in
/// [`SHAPE_FIND`] (`VICTORY_SHAPE_TABLE`, toggled!, on by default; `=0`:
/// this thread's memo, then the lock, as before).
///
/// vk-render-words-opt (run 1762: 14.5% of ~350k placed views a second
/// missed the per-thread memo and took [`VIEWS`]' read lock, whose reader
/// count every render worker writes, and a `BTreeMap` walk with 116-byte
/// key compares; the memo's 256 ways of 128 bytes are all of a core's L1).
/// One table for every thread, read without a lock: a shape is numbered
/// once and never removed, and a number found is checked against the shape
/// itself ([`SHAPES_SHARED`]), so a wrong or missing find only sends the
/// view down the locked path.
pub(super) fn shape_table() -> bool {
    crate::toggled!("VICTORY_SHAPE_TABLE", on)
}

/// Slots of [`SHAPE_FIND`] (8 bytes each; untouched pages are never
/// committed), and how far a find or an insert probes. The house has 14,000
/// shapes, five minutes of driving 80,000: a buffer's length is in its shape,
/// and each model has buffers of its own lengths.
const SHAPE_FIND_SLOTS: usize = 1 << 19;
const SHAPE_FIND_PROBES: usize = 32;

/// Open addressing by [`crate::front_cache::shape_hash`]: per slot, the
/// hash's top 32 bits and the shape's number + 1 (0: empty). Written under
/// [`VIEWS`]' write lock after [`publish_shape`], never cleared.
static SHAPE_FIND: [std::sync::atomic::AtomicU64; SHAPE_FIND_SLOTS] =
    [const { std::sync::atomic::AtomicU64::new(0) }; SHAPE_FIND_SLOTS];

/// The number of `shape` (of hash `h`) from [`SHAPE_FIND`], if it is there.
#[inline]
pub(super) fn shape_find(shape: &Shape, h: u64) -> Option<u32> {
    use std::sync::atomic::Ordering::Acquire;
    let tag = h >> 32;
    let mut at = h as usize;
    for _ in 0..SHAPE_FIND_PROBES {
        at &= SHAPE_FIND_SLOTS - 1;
        let e = SHAPE_FIND[at].load(Acquire);
        if e == 0 {
            return None;
        }
        if e >> 32 == tag {
            let n = (e as u32).wrapping_sub(1);
            if shape_shared(u64::from(n)) == Some(shape) {
                return Some(n);
            }
        }
        at += 1;
    }
    None
}

/// Shape number `n` is `shape` in [`SHAPE_FIND`] (under [`VIEWS`]' write
/// lock, after [`publish_shape`]). Left out when its probes are full: its
/// finds then take the lock.
pub(super) fn shape_index_put(shape: &Shape, n: u32) {
    use std::sync::atomic::Ordering::{Relaxed, Release};
    let h = crate::front_cache::shape_hash(shape);
    let mut at = h as usize;
    for _ in 0..SHAPE_FIND_PROBES {
        at &= SHAPE_FIND_SLOTS - 1;
        if SHAPE_FIND[at].load(Relaxed) == 0 {
            SHAPE_FIND[at].store((h >> 32) << 32 | u64::from(n + 1), Release);
            return;
        }
        at += 1;
    }
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::warn!(
            shape = n,
            "descriptor: the shape table is full where a shape hashes (said once); its views take the lock"
        );
    }
}

/// Shapes a chunk of [`SHAPES_SHARED`] holds.
const SHAPE_CHUNK: usize = 1024;

/// Wave H4a: pre-decoded buffer plan for a placed shape, stored densely (24 B
/// per shape) beside [`SHAPES_SHARED`] so `sync_page_fast` handles plain placed
/// storage buffers inline without copying 112-byte [`Shape`]s, re-decoding
/// `D3D12_*_VIEW_DESC`, or polluting `XLAT2` with one-shot ring addresses.
#[derive(Clone, Copy)]
enum PlacedFast {
    Storage {
        offset: u64,
        len: u64,
        stride: u32,
        writable: bool,
    },
    Texture,
    Other,
}

static PLACED_FAST_SHARED: [std::sync::atomic::AtomicPtr<
    [std::sync::OnceLock<PlacedFast>; SHAPE_CHUNK],
>; SHAPES / SHAPE_CHUNK] =
    [const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; SHAPES / SHAPE_CHUNK];

fn placed_fast_of(shape: &Shape) -> PlacedFast {
    const BUFFER: u32 = 1;
    let &(unordered, resource, rest) = shape;
    if resource[0] != BUFFER {
        return PlacedFast::Texture;
    }
    let words: &[u32; 10] = match rest[..10].try_into() {
        Ok(w) => w,
        Err(_) => return PlacedFast::Other,
    };
    let bv = if unordered {
        victory_decode::view::uav_buffer(words)
    } else {
        victory_decode::view::srv_buffer(words)
    };
    if !(bv.stride > 0 || bv.raw) {
        return PlacedFast::Other;
    }
    let Some((offset, len)) = bv.range(0) else {
        return PlacedFast::Other;
    };
    if len == 0 {
        return PlacedFast::Other;
    }
    let stride = if bv.stride > 0 { bv.stride } else { 1 };
    PlacedFast::Storage {
        offset,
        len,
        stride,
        writable: unordered,
    }
}

/// Wave H4a: inline placed storage buffer `(address, len, stride, writable)`
/// directly from a placed descriptor record's 3 words (lock-free, zero 112-byte
/// `Shape` copy). Returns `None` for textures, typed/texel buffers, null/empty
/// views, or shapes not yet published.
#[inline]
pub(crate) fn placed_storage_inline(words: [u32; 3]) -> Option<(u64, u64, u32, bool)> {
    use std::sync::atomic::Ordering::Acquire;
    if words[0] != VIEW_TAG || (words[2] >> KIND_SHIFT) != PLACED {
        return None;
    }
    let p = payload(words[1], words[2]);
    let n = usize::try_from(p >> PLACED_ADDRESS_BITS).ok()?;
    let chunk = PLACED_FAST_SHARED.get(n / SHAPE_CHUNK)?.load(Acquire);
    if chunk.is_null() {
        return None;
    }
    // SAFETY: a chunk, once made, is never freed.
    match unsafe { &*chunk }[n % SHAPE_CHUNK].get()? {
        &PlacedFast::Storage {
            offset,
            len,
            stride,
            writable,
        } => {
            let base = p & ((1 << PLACED_ADDRESS_BITS) - 1);
            if base == 0 {
                return None;
            }
            Some((base.checked_add(offset)?, len, stride, writable))
        }
        PlacedFast::Texture | PlacedFast::Other => None,
    }
}

/// True Architecture A: placed shape `n` as the card's shape table holds it:
/// `None` while the number has no shape yet; `Some(None)` for a shape that
/// is no raw or structured buffer view (a texture, a typed buffer, an empty
/// view); `Some(Some((offset, len, stride)))` otherwise.
pub(crate) fn placed_shape_fast(n: usize) -> Option<Option<(u64, u64, u32)>> {
    use std::sync::atomic::Ordering::Acquire;
    let chunk = PLACED_FAST_SHARED.get(n / SHAPE_CHUNK)?.load(Acquire);
    if chunk.is_null() {
        return None;
    }
    // SAFETY: a chunk, once made, is never freed.
    match unsafe { &*chunk }[n % SHAPE_CHUNK].get()? {
        &PlacedFast::Storage {
            offset,
            len,
            stride,
            ..
        } => Some(Some((offset, len, stride))),
        PlacedFast::Texture | PlacedFast::Other => Some(None),
    }
}

/// True Architecture A: a placed record's payload split as the card splits
/// it: (base address, shape number).
#[inline(always)]
pub(crate) fn placed_parts(words: [u32; 3]) -> (u64, u64) {
    let p = payload(words[1], words[2]);
    (
        p & ((1 << PLACED_ADDRESS_BITS) - 1),
        p >> PLACED_ADDRESS_BITS,
    )
}

/// H18b-A: the placed resource's address a placed **buffer** view's record
/// words name (from the words alone: no shape is read); `None` for any
/// other record (a placed texture, a table entry, a constant view).
#[inline(always)]
pub(crate) fn placed_buffer_address(words: [u32; 3]) -> Option<u64> {
    if words[0] != VIEW_TAG || (words[2] >> KIND_SHIFT) != PLACED {
        return None;
    }
    let a = payload(words[1], words[2]) & ((1 << PLACED_ADDRESS_BITS) - 1);
    (a != 0).then_some(a)
}

/// Wave H8c: 1-instruction check of whether a placed descriptor record names a
/// texture (`PLACED_TEX` in top 2 kind bits), letting `vkdesc` route placed
/// textures straight to `XLAT2_TEX` with zero `PLACED_FAST_SHARED` memory loads.
#[inline(always)]
pub(crate) fn is_placed_texture(words: [u32; 3]) -> bool {
    words[0] == VIEW_TAG && (words[2] >> KIND_SHIFT) == PLACED_TEX
}

/// vk-desc-sync-opt (uProf 1737: `view_at` IPC 0.59): every shape of
/// [`Views::shapes`], by number, readable without the lock or a thread's
/// table of its own: a shape is never changed or removed once numbered, so each
/// cell is set once ([`publish_shape`], under the write lock, before a
/// record can name it) and read through its `OnceLock`'s `Acquire`. One
/// table for every thread (the per-thread copies were ~475 KB each); chunks
/// are made as shapes are numbered and never freed.
static SHAPES_SHARED: [std::sync::atomic::AtomicPtr<[std::sync::OnceLock<Shape>; SHAPE_CHUNK]>;
    SHAPES / SHAPE_CHUNK] =
    [const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; SHAPES / SHAPE_CHUNK];

/// Shape `n` in [`SHAPES_SHARED`] (none: not numbered yet).
#[inline]
pub(super) fn shape_shared(n: u64) -> Option<&'static Shape> {
    use std::sync::atomic::Ordering::Acquire;
    let n = usize::try_from(n).ok()?;
    let chunk = SHAPES_SHARED.get(n / SHAPE_CHUNK)?.load(Acquire);
    // SAFETY: a chunk, once made, is never freed.
    (!chunk.is_null())
        .then(|| unsafe { &*chunk }[n % SHAPE_CHUNK].get())
        .flatten()
}

/// Shape number `at` is `shape` (under [`VIEWS`]' write lock, so no two
/// threads make a chunk).
pub(super) fn publish_shape(at: u32, shape: Shape) {
    use std::sync::atomic::Ordering::{Acquire, Release};
    let at = at as usize;
    let Some(cell) = SHAPES_SHARED.get(at / SHAPE_CHUNK) else {
        return;
    };
    let mut chunk = cell.load(Acquire);
    if chunk.is_null() {
        // Made on the heap (~120 KB: not through the stack of a title
        // thread).
        let cells: Box<[std::sync::OnceLock<Shape>]> = (0..SHAPE_CHUNK)
            .map(|_| std::sync::OnceLock::new())
            .collect();
        let Ok(cells) = <Box<[std::sync::OnceLock<Shape>; SHAPE_CHUNK]>>::try_from(cells) else {
            return;
        };
        chunk = Box::into_raw(cells);
        cell.store(chunk, Release);
    }
    if let Some(fcell) = PLACED_FAST_SHARED.get(at / SHAPE_CHUNK) {
        let mut fchunk = fcell.load(Acquire);
        if fchunk.is_null() {
            let cells: Box<[std::sync::OnceLock<PlacedFast>]> = (0..SHAPE_CHUNK)
                .map(|_| std::sync::OnceLock::new())
                .collect();
            if let Ok(cells) =
                <Box<[std::sync::OnceLock<PlacedFast>; SHAPE_CHUNK]>>::try_from(cells)
            {
                fchunk = Box::into_raw(cells);
                fcell.store(fchunk, Release);
            }
        }
        if !fchunk.is_null() {
            // SAFETY: chunk is never freed; published under `VIEWS` write lock.
            let _ = unsafe { &*fchunk }[at % SHAPE_CHUNK].set(placed_fast_of(&shape));
        }
    }
    // SAFETY: as in `shape_shared`. A number is given once, so the cell is
    // empty (a set that finds it full would keep the same shape).
    let _ = unsafe { &*chunk }[at % SHAPE_CHUNK].set(shape);
}

/// The view of placed memory of `shape` that the record words name.
pub(super) fn placed_view(shape: &Shape, i: u32, generation: u32) -> View {
    let address = payload(i, generation) & ((1 << PLACED_ADDRESS_BITS) - 1);
    let &(unordered, resource, rest) = shape;
    let mut desc = [0u32; 16];
    desc[..10].copy_from_slice(&rest[..10]);
    (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
    desc[12..].copy_from_slice(&rest[10..]);
    View::Placed(unordered, resource, desc)
}
