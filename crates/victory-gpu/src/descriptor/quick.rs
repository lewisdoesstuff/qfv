//! Entries' generations without the table's lock, and what each thread looked
//! up lately.

use super::*;

/// Whether draws find the views their tables name without [`VIEWS`]' lock
/// (`VICTORY_VIEWS_QUICK`; on by default since run 397, `=0` off: recording
/// list calls 242 ms a frame summed against 274 in 387, and `view_at` no
/// longer waits on the lock in its WPR stacks). After upstream #3275, re-made
/// for our records.
///
/// Every slot a draw reads is looked up in [`VIEWS`] (`view_at`: 1.5 ms a
/// busy recording thread in run 363). Its read lock is shared, but taking
/// it writes its reader count, one cache line every recording thread
/// writes for every slot. Two facts make a lookup without it safe:
///
/// - Entry `i` holds one view under one generation from when [`Views::entry`]
///   gives it out until [`forget`] frees it and moves its generation on;
///   records are made only with an entry's generation of the time. So a view
///   once found for `(i, generation)` is the one there while [`LIVE`] says
///   `generation` is still entry `i`'s.
/// - Shapes of placed views are only ever added: shape `n` is the same
///   from when it is made.
///
/// Each thread keeps what it looked up lately ([`QUICK`]) and checks an
/// entry's [`LIVE`] generation before using it; anything else is looked up
/// under the lock as before.
pub(super) fn views_quick() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::switches::on_unless_0(std::env::var_os("VICTORY_VIEWS_QUICK").as_deref())
    })
}

/// Entries of [`LIVE`] a chunk holds: chunks are made as the entries grow.
const LIVE_CHUNK: usize = 4096;

/// For each entry of [`Views::list`]: the generation of the view it holds,
/// 0 while it is free. Written under [`VIEWS`]' write lock, read without
/// it. Entries past `LIVE_CHUNK * 1024` are not kept here (looked up under
/// the lock).
static LIVE: [std::sync::atomic::AtomicPtr<[std::sync::atomic::AtomicU32; LIVE_CHUNK]>; 1024] =
    [const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; 1024];

/// Entry `i`'s [`LIVE`] generation (`None`: not kept).
pub(super) fn live(i: u32) -> Option<u32> {
    use std::sync::atomic::Ordering::Acquire;
    let chunk = LIVE.get(i as usize / LIVE_CHUNK)?.load(Acquire);
    // SAFETY: a chunk, once made, is never freed.
    (!chunk.is_null()).then(|| unsafe { &(*chunk)[i as usize % LIVE_CHUNK] }.load(Acquire))
}

/// vk-desc-micro-opt: a hint that entry `i`'s [`LIVE`] word is read soon
/// (the sync's look-ahead): its line is prefetched. Never faults.
#[cfg(windows)]
#[inline(always)]
pub(crate) fn prefetch_live(i: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    let Some(at) = LIVE.get(i as usize / LIVE_CHUNK) else {
        return;
    };
    let chunk = at.load(Relaxed);
    if chunk.is_null() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `prefetcht0` only hints the cache; the address is inside a
    // chunk that is never freed.
    unsafe {
        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
            chunk
                .cast::<std::sync::atomic::AtomicU32>()
                .add(i as usize % LIVE_CHUNK)
                .cast::<i8>(),
        );
    }
}

/// Entry `i` holds a view under `generation` (0: it is free). Called under
/// [`VIEWS`]' write lock (so no two threads make a chunk).
pub(super) fn set_live(i: u32, generation: u32) {
    use std::sync::atomic::Ordering::{Acquire, Release};
    let Some(at) = LIVE.get(i as usize / LIVE_CHUNK) else {
        return;
    };
    let mut chunk = at.load(Acquire);
    if chunk.is_null() {
        chunk = Box::into_raw(Box::new(
            [const { std::sync::atomic::AtomicU32::new(0) }; LIVE_CHUNK],
        ));
        at.store(chunk, Release);
    }
    // SAFETY: as in `live`.
    unsafe { &(*chunk)[i as usize % LIVE_CHUNK] }.store(generation, Release);
}

/// Slots of each thread's [`QUICK`]: entries and shapes, by number.
const QUICK_SLOTS: usize = 1024;

/// Slots of the tagged halves of [`QUICK`] ([`view_tags`]).
const TAG_SLOTS: usize = 4096;

/// Whether a thread's [`QUICK`] keeps what it looked up as tags apart from
/// the views, four times the slots (on by default since run 616: view
/// lookups under the lock 16.2k -> 4.1k a frame, wall within noise;
/// `VICTORY_VIEW_TAGS=0` turns it off; in-run A/B). Run 609: `view_at` 11.5 ms a frame of the recording
/// threads, all its own time, in 1,024 slots of some 140 bytes each, the
/// tag beside the view: whether a slot holds the entry asked read its
/// line of a 140 KB table. Tags alone are 32 KB.
pub(super) fn view_tags() -> bool {
    crate::toggled!("VICTORY_VIEW_TAGS", on)
}

/// What a thread looked up lately: views of entries (entry, generation,
/// view) and shapes of placed views (number, shape), by number.
#[derive(Default)]
pub(super) struct Quick {
    pub(super) entries: Vec<Option<(u32, u32, View)>>,
    pub(super) shapes: Vec<Option<(u32, Shape)>>,
    /// With [`view_tags`]: per slot, `generation << 32 | entry` (0: none;
    /// generations start at 1), and the view.
    entry_tags: Vec<u64>,
    entry_views: Vec<View>,
    /// With [`view_tags`]: per slot, the shape's number + 1 (0: none), and
    /// the shape.
    shape_tags: Vec<u32>,
    shape_views: Vec<Shape>,
}

impl Quick {
    fn tagged(&mut self) {
        if self.entry_tags.is_empty() {
            self.entry_tags = vec![0; TAG_SLOTS];
            self.entry_views = vec![View::Constant(0, 0); TAG_SLOTS];
            self.shape_tags = vec![0; TAG_SLOTS];
            self.shape_views = vec![(false, [0; 14], [0; 14]); TAG_SLOTS];
        }
    }
}

std::thread_local! {
    static QUICK: std::cell::RefCell<Quick> = std::cell::RefCell::new(Quick::default());
}

/// [`view_at`] of an entry (kind 0), with [`views_quick`].
pub(super) fn entry_quick(i: u32, generation: u32) -> Option<View> {
    if view_tags() {
        return entry_tagged(i, generation);
    }
    let slot = i as usize % QUICK_SLOTS;
    let live = live(i);
    if live == Some(generation)
        && let Ok(Some(view)) = QUICK.try_with(|q| match q.borrow().entries.get(slot) {
            Some(Some((at, g, view))) if *at == i && *g == generation => Some(view.clone()),
            _ => None,
        })
    {
        count_view_at(At::EntryKept);
        return Some(view);
    }
    count_view_at(At::Locked);
    let view = view_at_locked(i, generation)?;
    // Kept only where `LIVE` can tell it went (the entry is kept there and
    // holds this generation: a free entry has moved on, `forget` sets 0).
    if live.is_some() {
        let _ = QUICK.try_with(|q| {
            if let Ok(mut q) = q.try_borrow_mut() {
                if q.entries.is_empty() {
                    q.entries.resize(QUICK_SLOTS, None);
                }
                q.entries[slot] = Some((i, generation, view.clone()));
            }
        });
    }
    Some(view)
}

/// [`entry_quick`] with [`view_tags`].
pub(super) fn entry_tagged(i: u32, generation: u32) -> Option<View> {
    let slot = i as usize % TAG_SLOTS;
    let tag = u64::from(generation) << 32 | u64::from(i);
    let live = live(i);
    if live == Some(generation)
        && let Ok(Some(view)) = QUICK.try_with(|q| {
            let q = q.borrow();
            (q.entry_tags.get(slot) == Some(&tag)).then(|| q.entry_views[slot].clone())
        })
    {
        count_view_at(At::EntryKept);
        return Some(view);
    }
    count_view_at(At::Locked);
    let view = view_at_locked(i, generation)?;
    if live.is_some() {
        let _ = QUICK.try_with(|q| {
            if let Ok(mut q) = q.try_borrow_mut() {
                q.tagged();
                q.entry_tags[slot] = tag;
                q.entry_views[slot] = view.clone();
            }
        });
    }
    Some(view)
}

/// [`placed_quick`] with [`view_tags`].
pub(super) fn placed_tagged(i: u32, generation: u32) -> Option<View> {
    let n = (payload(i, generation) >> PLACED_ADDRESS_BITS) as u32;
    let slot = n as usize % TAG_SLOTS;
    let shape = QUICK
        .try_with(|q| {
            let q = q.borrow();
            (q.shape_tags.get(slot) == Some(&(n + 1))).then(|| q.shape_views[slot])
        })
        .ok()
        .flatten();
    let shape = match shape {
        Some(shape) => {
            count_view_at(At::ShapeKept);
            shape
        }
        None => {
            count_view_at(At::ShapeLocked);
            let shape = *views_read().shapes.get(n as usize)?;
            let _ = QUICK.try_with(|q| {
                if let Ok(mut q) = q.try_borrow_mut() {
                    q.tagged();
                    q.shape_tags[slot] = n + 1;
                    q.shape_views[slot] = shape;
                }
            });
            shape
        }
    };
    Some(placed_view(&shape, i, generation))
}

/// [`Views::placed_of`] with [`views_quick`]: the shape from this thread's
/// [`QUICK`] if it has it (a shape never changes).
pub(super) fn placed_quick(i: u32, generation: u32) -> Option<View> {
    // The shared shapes first (no thread-local, no lock). Every numbered
    // shape is there; the paths below stay for one that is not.
    if let Some(shape) = shape_shared(payload(i, generation) >> PLACED_ADDRESS_BITS) {
        count_view_at(At::ShapeKept);
        return Some(placed_view(shape, i, generation));
    }
    if view_tags() {
        return placed_tagged(i, generation);
    }
    let n = (payload(i, generation) >> PLACED_ADDRESS_BITS) as u32;
    let slot = n as usize % QUICK_SLOTS;
    let shape = QUICK
        .try_with(|q| match q.borrow().shapes.get(slot) {
            Some(Some((at, shape))) if *at == n => Some(*shape),
            _ => None,
        })
        .ok()
        .flatten();
    let shape = match shape {
        Some(shape) => {
            count_view_at(At::ShapeKept);
            shape
        }
        None => {
            count_view_at(At::ShapeLocked);
            let shape = *views_read().shapes.get(n as usize)?;
            let _ = QUICK.try_with(|q| {
                if let Ok(mut q) = q.try_borrow_mut() {
                    if q.shapes.is_empty() {
                        q.shapes.resize(QUICK_SLOTS, None);
                    }
                    q.shapes[slot] = Some((n, shape));
                }
            });
            shape
        }
    };
    Some(placed_view(&shape, i, generation))
}
