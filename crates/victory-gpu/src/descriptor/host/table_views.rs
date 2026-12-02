//! `VICTORY_TABLE_VIEWS` (on by default since run 585, `=0` off;
//! live-flippable, `crate::toggled!`; 585's in-run A/B: wall -2.6 +-1.0 ms,
//! 6/6 clean cycles):
//! the buffer views a draw's table makes in its dynamic slots are made once
//! per thread into a heap the processor alone sees, keyed by the title's
//! 32-byte record, and copied from there into each later table that names
//! the same record. Run 518's profile had `State::bind` at ~159 ms a frame
//! summed over the recording threads, `buffer_srv` ~30 ms of it (the
//! shadow look-up, `CreateShaderResourceView`, and the rest of the making),
//! for some 46,000 buffer views a frame in ~8,000 tables, nearly all of
//! them the same records draw after draw. A hit is a hash, one
//! `CopyDescriptorsSimple`, and the slot's hold on the buffer.
//!
//! What a made view shows is the host copy the shadow look-up finds for its
//! memory; the answer changes only when a copy is registered, released, made
//! or let go, which `crate::shadow::tables_count` counts (the shadow's own
//! look-up cache keys on the same count). A thread's views are from one
//! count: a change empties them. Copies found by their exact bytes
//! (`crate::shadow::exact`) are kept while something holds them, and a view
//! kept here holds its buffer. Constant views (made per draw from scratch
//! memory or in place) and texture views (their host texture changes on its
//! own: levels on demand, uploads) are made as before.

use std::collections::HashMap;

use windows::Win32::Graphics::Direct3D12::*;

use super::{HostHeap, View, buffer_view_span, is_texture_view, make};

/// The kept views keyed by the record's 8 bytes (`VICTORY_TABLE_KEY8`).
#[path = "table_views8.rs"]
mod key8;

/// Whether table buffer views are kept and copied.
pub(crate) fn on() -> bool {
    crate::toggled!("VICTORY_TABLE_VIEWS", on)
}

/// Views kept per thread (a full cache is emptied and starts again).
const SLOTS: u32 = 8192;

/// With `VICTORY_REPLAY_CACHE`: the most changes of the copies' tables the
/// views outlive before they are emptied (`crate::shadow::untouched` looks
/// back no further).
const KEPT_PAST: u64 = 128;
/// The slots with [`table_big`].
const SLOTS_BIG: u32 = 65536;

/// Whether a thread keeps up to [`SLOTS_BIG`] views instead of [`SLOTS`]
/// (on by default, `VICTORY_TABLE_BIG=0` turns it off; in-run A/B). Run 594: 10-15
/// thousand cacheable views a frame were made as before because a thread's
/// 8,192 slots were full, each a `CreateShaderResourceView` of its own.
fn table_big() -> bool {
    crate::toggled!("VICTORY_TABLE_BIG", on)
}

/// Whether the kept views are found by `crate::readable_once::Quick`
/// instead of SipHash (`VICTORY_TABLE_QUICK=1`; off by default; in-run
/// A/B). Run 594: the look-up 2.5 ms a frame of the recording threads.
fn table_quick() -> bool {
    crate::toggled!("VICTORY_TABLE_QUICK")
}

/// `VICTORY_TABLE_VIEW_FRONT` (toggled!, on; `=0` off; main 12-01, option
/// (i) after run 961's samples; run 988: pool -3.0 thread-ms a frame, 7/8): a kept view is looked for first in a small
/// direct-mapped front ([`FRONT`] places a thread, keyed by the record's 32
/// bytes) before the thread's big map. Run 961: 12.0 ms a frame of
/// `State::tables` was the big map's probe (`draw.rs`, `table_view`
/// inlined), two cache misses a slot in a map of up to 65,536 views. The
/// front answers only for a view the map holds as good under the count now
/// (same slot, same resource), so what is copied is the same.
fn table_front() -> bool {
    crate::toggled!("VICTORY_TABLE_VIEW_FRONT", on)
}

/// `VICTORY_FILL_LEAN` (toggled!, on, =0 off; main 12-01, item (B) after run 996;
/// run 1007: pool -7.1 +-2.5 thread-ms, 4/4, wall -0.8 +-0.9):
/// the fill's own upkeep left out. Run 996 (plain build): `table_view`'s
/// line spent ~4 ms a frame on [`MADE_EVER`]'s insert and its two shared
/// counters (only for this module's line), and the fill ~4.9 ms on a
/// table's batch vectors and `table_done`'s ones. With the switch the set
/// and its counts are not kept, and a thread's batch vectors and ones are
/// used again.
pub(crate) fn fill_lean() -> bool {
    crate::toggled!("VICTORY_FILL_LEAN", on)
}

thread_local! {
    /// `VICTORY_FILL_LEAN`: batch vectors given back by `table_done`.
    static BATCHES: std::cell::RefCell<Vec<TableBatch>> = const { std::cell::RefCell::new(Vec::new()) };
    /// `VICTORY_FILL_LEAN`: `table_done`'s ones.
    static ONES: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Places in a thread's front (64 bytes each: 512 KiB).
const FRONT: usize = 8192;

/// One place of the front: the record, its kept view's slot, the resource
/// (raw, for the list's hold; the map holds the reference), and the cache's
/// emptyings and count of table changes it is good under.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct FrontPlace {
    record: [u8; 32],
    count: u64,
    stamp: u64,
    raw: usize,
    slot: u32,
}

const FRONT_EMPTY: FrontPlace = FrontPlace {
    record: [0; 32],
    count: u64::MAX,
    stamp: 0,
    raw: 0,
    slot: 0,
};

/// The record's place in the front.
fn front_place(record: &[u8; 32]) -> usize {
    let w = |i: usize| u64::from_le_bytes(record[i * 8..i * 8 + 8].try_into().unwrap_or([0; 8]));
    let h = w(0) ^ w(1).rotate_left(17) ^ w(2).rotate_left(31) ^ w(3).rotate_left(47);
    (h.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - FRONT.trailing_zeros())) as usize
}

thread_local! {
    /// This thread's front answers and misses, added to [`COUNTS`] in
    /// batches (the front's hits are not counted one by one in the shared
    /// counters).
    static FRONT_HERE: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
}

/// A front answer (`true`) or miss, counted.
fn front_counted(hit: bool) {
    let (mut h, mut m) = FRONT_HERE.get();
    if hit {
        h += 1;
    } else {
        m += 1;
    }
    if h + m >= 4096 {
        use std::sync::atomic::Ordering::Relaxed;
        COUNTS[0].fetch_add(h, Relaxed);
        COUNTS[8].fetch_add(h, Relaxed);
        COUNTS[9].fetch_add(m, Relaxed);
        h = 0;
        m = 0;
    }
    FRONT_HERE.set((h, m));
}

/// Since the last line: hits, views made into the cache, caches emptied by
/// a change of the copies' tables, views made as before (not cacheable or
/// not made).
/// And of those made, made before by the thread, new to it.
/// Then the front's ([`table_front`]) answers (counted in the hits too) and
/// misses.
static COUNTS: [std::sync::atomic::AtomicU64; 10] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 10];

thread_local! {
    /// The records this thread has made views of (emptied at 2^20).
    static MADE_EVER: std::cell::RefCell<std::collections::HashSet<[u8; 32]>> =
        std::cell::RefCell::new(std::collections::HashSet::new());
}

/// A kept view: its slot in the cache's heap, the resource it shows, the
/// count of table changes it was made or last found good under, and the
/// title memory it shows (`buffer_view_span`).
type KeptView = (u32, Option<ID3D12Resource>, u64, Option<(u64, u64)>);

struct Cache {
    /// Owns the slots the views are kept in.
    _heap: ID3D12DescriptorHeap,
    start: usize,
    step: usize,
    /// The count of table changes of the table being filled.
    count: u64,
    /// The count when the views were last emptied: with
    /// `VICTORY_REPLAY_CACHE` they outlive changes that do not touch them,
    /// up to `crate::shadow`'s log's reach, then are emptied (a view kept
    /// holds its buffer).
    since: u64,
    /// Record -> [`KeptView`].
    views: HashMap<[u8; 32], KeptView>,
    /// The same, hashed by `Quick` ([`table_quick`]).
    quick: crate::readable_once::Map<[u8; 32], KeptView>,
    /// Slots used (in the map of the mode in use).
    used: u32,
    /// [`table_quick`] when the views were made: another mode empties them
    /// (the two maps would name the same slots).
    mode: bool,
    /// [`table_front`]'s places (empty until first used).
    front: Vec<FrontPlace>,
    /// Emptyings of the views (from 1): a front place of another is stale.
    stamp: u64,
}

impl Cache {
    fn clear(&mut self) {
        self.views.clear();
        self.quick.clear();
        self.used = 0;
        self.stamp += 1;
    }

    /// The front's answer for `record`: its kept view's slot and resource
    /// (raw), when the map holds it as good under the count now.
    fn front_get(&self, record: &[u8; 32]) -> Option<(u32, usize)> {
        let p = self.front.get(front_place(record))?;
        (p.stamp == self.stamp && p.count == self.count && p.record == *record)
            .then_some((p.slot, p.raw))
    }

    /// `record`'s kept view, good under the count now, into the front.
    fn front_put(&mut self, record: &[u8; 32], slot: u32, resource: &Option<ID3D12Resource>) {
        if self.front.is_empty() {
            self.front = vec![FRONT_EMPTY; FRONT];
        }
        let raw = resource
            .as_ref()
            .map_or(0, |r| windows::core::Interface::as_raw(r) as usize);
        self.front[front_place(record)] = FrontPlace {
            record: *record,
            count: self.count,
            stamp: self.stamp,
            raw,
            slot,
        };
    }

    fn is_empty(&self) -> bool {
        self.used == 0
    }
}

impl Cache {
    fn new() -> Option<Cache> {
        let host = crate::host::host()?;
        // SAFETY: plain heap creation and queries on a live heap.
        unsafe {
            let heap: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: SLOTS_BIG,
                    ..Default::default()
                })
                .ok()?;
            let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            let step = host
                .device
                .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                as usize;
            Some(Cache {
                _heap: heap,
                start,
                step,
                count: u64::MAX,
                since: u64::MAX,
                views: HashMap::new(),
                quick: Default::default(),
                used: 0,
                mode: false,
                front: Vec::new(),
                stamp: 1,
            })
        }
    }

    fn at(&self, slot: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.start + slot as usize * self.step,
        }
    }
}

thread_local! {
    static CACHE: std::cell::RefCell<Option<Option<Cache>>> = const { std::cell::RefCell::new(None) };
}

/// Whether `view` is one this keeps: a buffer view, not a constant view.
fn cacheable(view: &View) -> bool {
    !matches!(view, View::Constant(..))
        && crate::descriptor::is_buffer(view)
        && !is_texture_view(view)
}

/// One table's kept views, copied into its dynamic slots in one
/// `CopyDescriptors` when the table is done ([`HostHeap::table_done`]).
pub(crate) struct TableBatch {
    dsts: Vec<D3D12_CPU_DESCRIPTOR_HANDLE>,
    srcs: Vec<D3D12_CPU_DESCRIPTOR_HANDLE>,
    /// `VICTORY_TABLE_KEY8` when the batch was started: the cache its
    /// views are looked for in (the one brought to the count then).
    key8: bool,
}

impl TableBatch {
    /// One more slot to copy (`fill_index`'s entries).
    pub(super) fn push(
        &mut self,
        dst: D3D12_CPU_DESCRIPTOR_HANDLE,
        src: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        self.dsts.push(dst);
        self.srcs.push(src);
    }
}

/// Keys a list holds a kept view's resource under (`HostList::first_use`,
/// apart from its texture keys).
const HELD: usize = 1 << 62;

impl HostHeap {
    /// A batch for a table about to be filled, when [`on`]: this thread's
    /// kept views brought to the copies' tables' count of changes now (a
    /// change empties them; never in the middle of a table, whose batch
    /// names their slots).
    pub(crate) fn table_batch(&self) -> Option<TableBatch> {
        if self.sampler || !on() {
            return None;
        }
        let count = crate::shadow::tables_count();
        let key8 = key8::on();
        let ready = key8 && key8::ready(count);
        let ready = ready
            || !key8
                && CACHE.with(|cell| {
                    let mut cell = cell.borrow_mut();
                    let Some(cache) = cell.get_or_insert_with(Cache::new).as_mut() else {
                        return false;
                    };
                    let mode = table_quick() || crate::replay_cache::on();
                    // `VICTORY_REPLAY_CACHE` (#2): views kept past changes of the
                    // copies' tables, each looked at when next named
                    // ([`HostHeap::table_view`]), for as long as the log can tell.
                    // (Emptied too once three quarters full: kept longer, the views
                    // would fill it, and a full cache makes each new view as before
                    // until emptied; run 951: up to 31k a frame.)
                    let most = if table_big() { SLOTS_BIG } else { SLOTS };
                    let kept_past = crate::replay_cache::on()
                        && cache.mode == mode
                        && count >= cache.since
                        && count - cache.since <= KEPT_PAST
                        && cache.used < most / 4 * 3;
                    if cache.count != count && kept_past {
                        cache.count = count;
                    } else if cache.count != count
                        || cache.mode != mode
                        || crate::replay_cache::on() && cache.used >= most / 4 * 3
                    {
                        if !cache.is_empty() {
                            COUNTS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        cache.clear();
                        cache.count = count;
                        cache.since = count;
                        cache.mode = mode;
                    }
                    true
                });
        if !ready {
            return None;
        }
        if fill_lean()
            && let Some(mut batch) = BATCHES.with_borrow_mut(Vec::pop)
        {
            batch.key8 = key8;
            return Some(batch);
        }
        Some(TableBatch {
            dsts: Vec::new(),
            srcs: Vec::new(),
            key8,
        })
    }

    /// The table's dynamic slot `index` shows `view`, the title record at
    /// `handle`: from this thread's kept views (made into them if new), to
    /// be copied with the batch. False if it is not one to keep (not a
    /// buffer view, not made, or no room left until the next table): the
    /// caller makes the slot as before. The list holds the view's resource
    /// (once per list), not the slot. `key`: `view`'s
    /// `descriptor::record_key`, when the caller has it from the read it
    /// decoded `view` from (`descriptor::view_keyed`); used with
    /// `VICTORY_TABLE_KEY8`, which then reads the title slot no more.
    pub(crate) fn table_view(
        &self,
        batch: &mut TableBatch,
        list: &crate::host::HostList,
        index: u32,
        view: &View,
        handle: u64,
        key: Option<u64>,
    ) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        if !cacheable(view) {
            return false;
        }
        if batch.key8 {
            return key8::table_view(self, batch, list, index, view, handle, key, table_front());
        }
        // SAFETY: the handle is a descriptor slot in title memory, as the
        // caller read the view from it.
        let record = unsafe { (handle as *const [u8; 32]).read_unaligned() };
        let front = table_front();
        if front {
            let hit = CACHE.with(|cell| {
                let cell = cell.borrow();
                let cache = cell.as_ref()?.as_ref()?;
                cache
                    .front_get(&record)
                    .map(|(slot, raw)| (cache.at(slot), raw))
            });
            front_counted(hit.is_some());
            if let Some((src, raw)) = hit {
                if raw != 0 && list.first_use(raw | HELD) {
                    // SAFETY: the front answers only while the map holds
                    // this view under the count now, its resource with it
                    // (a remade view or an emptying makes the place stale).
                    let ptr = raw as *mut core::ffi::c_void;
                    let resource = unsafe {
                        <ID3D12Resource as windows::core::Interface>::from_raw_borrowed(&ptr)
                    };
                    if let Some(resource) = resource {
                        list.keep(resource);
                    }
                }
                batch.dsts.push(self.cpu(index));
                batch.srcs.push(src);
                return true;
            }
        }
        let found = self.kept_lookup(view, &record, front);
        let Some((src, kept)) = found else {
            COUNTS[3].fetch_add(1, Relaxed);
            return false;
        };
        if let Some(resource) = &kept
            && list.first_use(windows::core::Interface::as_raw(resource) as usize | HELD)
        {
            list.keep(resource);
        }
        batch.dsts.push(self.cpu(index));
        batch.srcs.push(src);
        true
    }

    /// Descriptor homes (`super::homes`): the kept view for `view`, the
    /// title record at `handle`, from this thread's kept views (made into
    /// them if new): the slot to copy from and the resource it shows (a
    /// reference the home keeps). None if it is not one to keep. The views
    /// are brought to the copies' tables' count first, as
    /// [`HostHeap::table_batch`] does for a table.
    pub(crate) fn home_kept(
        &self,
        view: &View,
        handle: u64,
    ) -> Option<(D3D12_CPU_DESCRIPTOR_HANDLE, Option<ID3D12Resource>)> {
        if !cacheable(view) {
            return None;
        }
        // (Homes bring the views to the count with `home_views_ready` just
        // before; a flip of the switch between the two finds the other
        // cache at another count and makes the view as before.)
        if key8::on() {
            return key8::home_kept(view, handle, table_front());
        }
        // SAFETY: the handle is a descriptor slot in title memory, as the
        // caller read the view from it.
        let record = unsafe { (handle as *const [u8; 32]).read_unaligned() };
        self.kept_lookup(view, &record, table_front())
    }

    /// Brings this thread's kept views to the copies' tables' count now
    /// (homes: once a table, as [`HostHeap::table_batch`]).
    pub(crate) fn home_views_ready(&self) -> bool {
        self.table_batch().is_some()
    }

    /// [`HostHeap::table_view`]'s look in the thread's map (and the front's
    /// fill): the kept view's slot and resource, made if new.
    fn kept_lookup(
        &self,
        view: &View,
        record: &[u8; 32],
        front: bool,
    ) -> Option<(D3D12_CPU_DESCRIPTOR_HANDLE, Option<ID3D12Resource>)> {
        use std::sync::atomic::Ordering::Relaxed;
        let record = *record;
        CACHE.with(|cell| {
            let mut cell = cell.borrow_mut();
            let cache = cell.as_mut()?.as_mut()?;
            let (count, start, step) = (cache.count, cache.start, cache.step);
            let at_slot = move |slot: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: start + slot as usize * step,
            };
            let found = if cache.mode {
                cache.quick.get_mut(&record)
            } else {
                cache.views.get_mut(&record)
            };
            // A view kept from an earlier count (`VICTORY_REPLAY_CACHE`):
            // used if no change since touched its memory, else made again
            // in its slot (none of this table's batch names it yet: one
            // look a record a count).
            if let Some(kept) = found
                && kept.2 != count
            {
                let good = crate::replay_cache::on()
                    && kept
                        .3
                        .is_some_and(|(s, e)| crate::shadow::untouched(kept.2, count, s, e));
                if good {
                    COUNTS[0].fetch_add(1, Relaxed);
                    crate::replay_cache::count(crate::replay_cache::VIEW_KEPT);
                    kept.2 = count;
                } else {
                    crate::replay_cache::count(crate::replay_cache::VIEW_REMADE);
                    let Some(made) = make(view, at_slot(kept.0)) else {
                        kept.1 = None;
                        kept.2 = u64::MAX;
                        return None;
                    };
                    COUNTS[1].fetch_add(1, Relaxed);
                    *kept = (kept.0, made, count, buffer_view_span(view));
                }
                let (slot, resource) = (kept.0, kept.1.clone());
                if front {
                    cache.front_put(&record, slot, &resource);
                }
                return Some((at_slot(slot), resource));
            }
            let found = if cache.mode {
                cache.quick.get(&record)
            } else {
                cache.views.get(&record)
            };
            let (slot, kept) = match found {
                Some((slot, kept, ..)) => {
                    COUNTS[0].fetch_add(1, Relaxed);
                    (*slot, kept.clone())
                }
                None => {
                    let most = if table_big() { SLOTS_BIG } else { SLOTS };
                    if cache.used >= most {
                        return None;
                    }
                    let slot = cache.used;
                    let kept = make(view, cache.at(slot))?;
                    cache.used += 1;
                    COUNTS[1].fetch_add(1, Relaxed);
                    // Made before by this thread (its cache emptied since)
                    // or new to it (review-t1-step1: only the first kind
                    // goes with buffer entries). Not with `VICTORY_FILL_LEAN`.
                    if !fill_lean() {
                        let again = MADE_EVER.with_borrow_mut(|ever| {
                            if ever.len() >= 1 << 20 {
                                ever.clear();
                            }
                            !ever.insert(record)
                        });
                        COUNTS[if again { 4 } else { 5 }].fetch_add(1, Relaxed);
                        // Of them, views of placed memory (ring and per-frame
                        // memory: T1 makes no buffer entries of these).
                        if matches!(view, View::Placed(..)) {
                            COUNTS[if again { 6 } else { 7 }].fetch_add(1, Relaxed);
                        }
                    }
                    let span = crate::replay_cache::on()
                        .then(|| buffer_view_span(view))
                        .flatten();
                    if cache.mode {
                        cache
                            .quick
                            .insert(record, (slot, kept.clone(), count, span));
                    } else {
                        cache
                            .views
                            .insert(record, (slot, kept.clone(), count, span));
                    }
                    (slot, kept)
                }
            };
            if front {
                cache.front_put(&record, slot, &kept);
            }
            Some((cache.at(slot), kept))
        })
    }

    /// Copies the batch's kept views into their slots: one call.
    pub(crate) fn table_done(&self, mut batch: TableBatch) {
        let lean = fill_lean();
        if !batch.dsts.is_empty()
            && let Some(host) = crate::host::host()
        {
            let n = batch.dsts.len() as u32;
            let copy = |ones: &[u32]| {
                // SAFETY: `n` single-slot ranges of the host heap and `n`
                // made slots of this thread's processor-only heap, all
                // views; the arrays live through the call.
                unsafe {
                    host.device.CopyDescriptors(
                        n,
                        batch.dsts.as_ptr(),
                        Some(ones.as_ptr()),
                        n,
                        batch.srcs.as_ptr(),
                        Some(ones.as_ptr()),
                        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    );
                }
            };
            if lean {
                ONES.with_borrow_mut(|ones| {
                    if ones.len() < n as usize {
                        ones.resize(n as usize, 1);
                    }
                    copy(&ones[..n as usize]);
                });
            } else {
                copy(&vec![1u32; n as usize]);
            }
        }
        // `VICTORY_FILL_LEAN`: the vectors are used again by the thread's
        // next table.
        if lean {
            batch.dsts.clear();
            batch.srcs.clear();
            BATCHES.with_borrow_mut(|b| {
                if b.len() < 8 {
                    b.push(batch);
                }
            });
        }
    }
}

/// With the frame lines: what the kept views did per frame over `frames`.
pub(crate) fn line(frames: f64) {
    #[cfg(feature = "diagnostics")]
    key8::verify::line(frames);
    let [
        hit,
        made,
        emptied,
        plain,
        again,
        new,
        placed_again,
        placed_new,
        front_hit,
        front_miss,
    ] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        .map(|i| COUNTS[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    if hit + made + plain == 0 || frames <= 0.0 {
        return;
    }
    tracing::info!(
        "table buffer views per frame (VICTORY_TABLE_VIEWS; VICTORY_TABLE_QUICK={}, VICTORY_TABLE_BIG={}): {:.0} copied from a kept view, {:.0} made and kept, {:.1} caches emptied by a change of the copies' tables, {:.0} made as before (one CopyDescriptors a table; the list holds the views' resources); of those made and kept, {:.0} records the thread had made before (its cache emptied since), {:.0} new to it; of each, views of placed memory {:.0} and {:.0}; VICTORY_TABLE_VIEW_FRONT={}: {:.0} answered by the front (in the copied), {:.0} not",
        u8::from(table_quick()),
        u8::from(table_big()),
        hit as f64 / frames,
        made as f64 / frames,
        emptied as f64 / frames,
        plain as f64 / frames,
        again as f64 / frames,
        new as f64 / frames,
        placed_again as f64 / frames,
        placed_new as f64 / frames,
        u8::from(table_front()),
        front_hit as f64 / frames,
        front_miss as f64 / frames
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The front's places are one cache line each, and a record's place
    /// is in the front.
    #[test]
    fn front_places_are_a_line_and_in_range() {
        assert_eq!(std::mem::size_of::<FrontPlace>(), 64);
        assert!(FRONT.is_power_of_two());
        let mut seen = std::collections::HashSet::new();
        for i in 0..4096u64 {
            let mut record = [0u8; 32];
            record[..8].copy_from_slice(&(0x1_0000_0000 + i * 256).to_le_bytes());
            record[8..16].copy_from_slice(&(i * 3).to_le_bytes());
            let p = front_place(&record);
            assert!(p < FRONT);
            seen.insert(p);
        }
        // Records apart only in their address spread over the places.
        assert!(seen.len() > 3000, "{}", seen.len());
    }

    #[test]
    fn only_buffer_views_are_kept() {
        assert!(!cacheable(&View::Constant(0x1000, 256)));
        assert!(!cacheable(&View::Sampler([0; 13])));
        // A placed buffer (resource dimension 1) is; a placed 2D texture is not.
        let mut buffer = [0u32; 14];
        buffer[0] = 1;
        assert!(cacheable(&View::Placed(false, buffer, [0; 16])));
        let mut texture = [0u32; 14];
        texture[0] = 3;
        assert!(!cacheable(&View::Placed(false, texture, [0; 16])));
    }
}
