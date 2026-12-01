//! `VICTORY_TABLE_KEY8` (toggled!, off; Neon's layout audit item 4,
//! victory-notes/reviews/neon-data-layout-2026-12-01.md 2.1 C): the kept
//! table views of [`super`] keyed by the record's 8 bytes instead of its 32.
//!
//! Every view record is `[VIEW_TAG, i, generation]` (`descriptor.rs`
//! `KIND_SHIFT`: an entry's index and generation, or a placed view's or a
//! constant's payload under its kind), so `generation << 32 | i` names the
//! view exactly; the other 20 bytes of the slot are not the view's. With
//! that key:
//! - a front place is 32 bytes, two a cache line, and the front 256 KiB a
//!   thread (was 64 bytes, 512 KiB: all of a 5600X core's L2);
//! - a kept view is 24 bytes in the map with its key (was 80), the count
//!   it is good under kept whole and its span of title memory in a side
//!   table by slot that only a view found under an older count reads;
//! - the title slot is read once more for 12 bytes, not 32.
//!
//! What is copied is what [`super`] copies: the same views, made the same
//! way, good under the same counts. The two caches are apart (each has its
//! own heap), so the switch flips in a run; a table's batch keeps the mode
//! it was started in.

use windows::Win32::Graphics::Direct3D12::*;

use super::{
    COUNTS, HELD, HostHeap, KEPT_PAST, SLOTS, SLOTS_BIG, TableBatch, View, buffer_view_span,
    front_counted, make, table_big,
};

/// Whether kept views are keyed by 8 bytes.
pub(super) fn on() -> bool {
    crate::toggled!("VICTORY_TABLE_KEY8")
}

/// Places in a thread's front (32 bytes each: 256 KiB).
const FRONT: usize = 8192;

/// One place of the front: the view's key, its resource (raw, for the
/// list's hold; the map holds the reference), its slot, and the low 32 bits
/// of the count of table changes and the cache's emptyings it is good
/// under (an emptying or a change makes it stale; 2^32 of either apart is
/// not reached: a change is about one a frame).
#[derive(Clone, Copy)]
#[repr(C, align(32))]
struct Place {
    key: u64,
    raw: usize,
    slot: u32,
    count: u32,
    stamp: u32,
}

/// (Stamps start at 1: no place of stamp 0 answers.)
const EMPTY: Place = Place {
    key: 0,
    raw: 0,
    slot: 0,
    count: 0,
    stamp: 0,
};

fn place_of(key: u64) -> usize {
    (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - FRONT.trailing_zeros())) as usize
}

/// A kept view in the map: the resource it shows, its slot in the cache's
/// heap, and the low 32 bits of the count it was made or last found good
/// under ([`Side`] has the whole count).
struct Kept {
    resource: Option<ID3D12Resource>,
    slot: u32,
    count: u32,
}

/// What only a view found under another count needs, by slot: the count
/// it is good under and the title memory it shows (`buffer_view_span`).
#[derive(Clone, Copy)]
struct Side {
    count: u64,
    span: Option<(u64, u64)>,
}

struct Cache {
    /// Owns the slots the views are kept in.
    _heap: ID3D12DescriptorHeap,
    start: usize,
    step: usize,
    /// The count of table changes of the table being filled.
    count: u64,
    /// The count when the views were last emptied.
    since: u64,
    views: crate::readable_once::Map<u64, Kept>,
    side: Vec<Side>,
    used: u32,
    front: Vec<Place>,
    /// Emptyings of the views (from 1).
    stamp: u32,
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
                views: Default::default(),
                side: Vec::new(),
                used: 0,
                front: Vec::new(),
                stamp: 1,
            })
        }
    }

    fn clear(&mut self) {
        self.views.clear();
        self.side.clear();
        self.used = 0;
        self.stamp = self.stamp.wrapping_add(1).max(1);
    }

    fn at(&self, slot: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.start + slot as usize * self.step,
        }
    }

    fn front_get(&self, key: u64) -> Option<(u32, usize)> {
        let p = self.front.get(place_of(key))?;
        (p.stamp == self.stamp && p.count == self.count as u32 && p.key == key)
            .then_some((p.slot, p.raw))
    }

    fn front_put(&mut self, key: u64, slot: u32, resource: &Option<ID3D12Resource>) {
        if self.front.is_empty() {
            self.front = vec![EMPTY; FRONT];
        }
        let raw = resource
            .as_ref()
            .map_or(0, |r| windows::core::Interface::as_raw(r) as usize);
        self.front[place_of(key)] = Place {
            key,
            raw,
            slot,
            count: self.count as u32,
            stamp: self.stamp,
        };
    }
}

thread_local! {
    static CACHE: std::cell::RefCell<Option<Option<Cache>>> = const { std::cell::RefCell::new(None) };
}

/// The key of the view record at title slot `handle`, if it is one of ours.
fn key_of(handle: u64) -> Option<u64> {
    // SAFETY: the handle is a descriptor slot in title memory, as the
    // caller read the view from it.
    let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    (words[0] == crate::descriptor::VIEW_TAG).then(|| crate::descriptor::record_key(words))
}

/// [`HostHeap::table_batch`]'s part: this thread's kept views brought to
/// the copies' tables' `count` (the same rules as [`super`]'s).
pub(super) fn ready(count: u64) -> bool {
    CACHE.with(|cell| {
        let mut cell = cell.borrow_mut();
        let Some(cache) = cell.get_or_insert_with(Cache::new).as_mut() else {
            return false;
        };
        let most = if table_big() { SLOTS_BIG } else { SLOTS };
        let replay = crate::replay_cache::on();
        let kept_past = replay
            && count >= cache.since
            && count - cache.since <= KEPT_PAST
            && cache.used < most / 4 * 3;
        if cache.count != count && kept_past {
            cache.count = count;
        } else if cache.count != count || replay && cache.used >= most / 4 * 3 {
            if cache.used != 0 {
                COUNTS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            cache.clear();
            cache.count = count;
            cache.since = count;
        }
        true
    })
}

/// [`HostHeap::table_view`] with the 8-byte key (the view is one to keep).
pub(super) fn table_view(
    heap: &HostHeap,
    batch: &mut TableBatch,
    list: &crate::host::HostList,
    index: u32,
    view: &View,
    handle: u64,
    key: Option<u64>,
    front: bool,
) -> bool {
    // The caller's key is of the read it decoded `view` from; without one
    // the slot is read again.
    let Some(key) = key.or_else(|| key_of(handle)) else {
        COUNTS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return false;
    };
    #[cfg(feature = "diagnostics")]
    verify::seen(key, view, handle);
    if front {
        let hit = CACHE.with(|cell| {
            let cell = cell.borrow();
            let cache = cell.as_ref()?.as_ref()?;
            cache
                .front_get(key)
                .map(|(slot, raw)| (cache.at(slot), raw))
        });
        front_counted(hit.is_some());
        if let Some((src, raw)) = hit {
            if raw != 0 && list.first_use(raw | HELD) {
                // SAFETY: the front answers only while the map holds this
                // view under the count now, its resource with it (a remade
                // view or an emptying makes the place stale).
                let ptr = raw as *mut core::ffi::c_void;
                let resource = unsafe {
                    <ID3D12Resource as windows::core::Interface>::from_raw_borrowed(&ptr)
                };
                if let Some(resource) = resource {
                    list.keep(resource);
                }
            }
            batch.dsts.push(heap.cpu(index));
            batch.srcs.push(src);
            return true;
        }
    }
    let Some((src, kept)) = kept_lookup(view, key, front) else {
        COUNTS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return false;
    };
    if let Some(resource) = &kept
        && list.first_use(windows::core::Interface::as_raw(resource) as usize | HELD)
    {
        list.keep(resource);
    }
    batch.dsts.push(heap.cpu(index));
    batch.srcs.push(src);
    true
}

/// [`HostHeap::home_kept`] with the 8-byte key.
pub(super) fn home_kept(
    view: &View,
    handle: u64,
    front: bool,
) -> Option<(D3D12_CPU_DESCRIPTOR_HANDLE, Option<ID3D12Resource>)> {
    kept_lookup(view, key_of(handle)?, front)
}

/// The kept view of `key` in the thread's map (and the front's fill): its
/// slot and resource, made if new. None before [`ready`] brought the views
/// to the count now (the mode was switched on in the middle of a table).
fn kept_lookup(
    view: &View,
    key: u64,
    front: bool,
) -> Option<(D3D12_CPU_DESCRIPTOR_HANDLE, Option<ID3D12Resource>)> {
    use std::sync::atomic::Ordering::Relaxed;
    CACHE.with(|cell| {
        let mut cell = cell.borrow_mut();
        let cache = cell.as_mut()?.as_mut()?;
        let count = cache.count;
        if count != crate::shadow::tables_count() {
            return None;
        }
        let (start, step) = (cache.start, cache.step);
        let at_slot = move |slot: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: start + slot as usize * step,
        };
        let (slot, resource) = match cache.views.get_mut(&key) {
            // Good under the count now (its low 32 bits: the side table is
            // not touched on this path).
            Some(kept) if kept.count == count as u32 => {
                COUNTS[0].fetch_add(1, Relaxed);
                (kept.slot, kept.resource.clone())
            }
            // Kept from an earlier count (`VICTORY_REPLAY_CACHE`): used if
            // no change since touched its memory, else made again in its
            // slot (none of this table's batch names it yet: one look a
            // record a count).
            Some(kept) => {
                let side = &mut cache.side[kept.slot as usize];
                let good = crate::replay_cache::on()
                    && side
                        .span
                        .is_some_and(|(s, e)| crate::shadow::untouched(side.count, count, s, e));
                if good {
                    COUNTS[0].fetch_add(1, Relaxed);
                    crate::replay_cache::count(crate::replay_cache::VIEW_KEPT);
                } else {
                    crate::replay_cache::count(crate::replay_cache::VIEW_REMADE);
                    let Some(made) = make(view, at_slot(kept.slot)) else {
                        kept.resource = None;
                        side.count = u64::MAX;
                        kept.count = u32::MAX;
                        return None;
                    };
                    COUNTS[1].fetch_add(1, Relaxed);
                    kept.resource = made;
                    side.span = buffer_view_span(view);
                }
                side.count = count;
                kept.count = count as u32;
                (kept.slot, kept.resource.clone())
            }
            None => {
                let most = if table_big() { SLOTS_BIG } else { SLOTS };
                if cache.used >= most {
                    return None;
                }
                let slot = cache.used;
                let made = make(view, at_slot(slot))?;
                cache.used += 1;
                COUNTS[1].fetch_add(1, Relaxed);
                let span = crate::replay_cache::on()
                    .then(|| buffer_view_span(view))
                    .flatten();
                debug_assert_eq!(cache.side.len(), slot as usize);
                cache.side.push(Side { count, span });
                cache.views.insert(
                    key,
                    Kept {
                        resource: made.clone(),
                        slot,
                        count: count as u32,
                    },
                );
                (slot, made)
            }
        };
        if front {
            cache.front_put(key, slot, &resource);
        }
        Some((at_slot(slot), resource))
    })
}

/// `VICTORY_TABLE_KEY8_VERIFY=1` (diagnostics builds, launch time): what
/// the 8-byte key rests on, checked at every use: a key always comes with
/// the same view. Each thread remembers the view it first saw under a key
/// and compares every later one; a difference is counted and the first few
/// are logged with both views and the slot's eight words. (Whether a kept
/// view still shows the right host copy is the copies' tables' count's
/// business, as with the 32-byte key; this is only about the key.)
#[cfg(feature = "diagnostics")]
pub(super) mod verify {
    use super::View;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_TABLE_KEY8_VERIFY").is_some_and(|v| v == "1"))
    }

    /// Uses checked, keys first seen, keys that came with another view.
    static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

    thread_local! {
        static SEEN: std::cell::RefCell<std::collections::HashMap<u64, View>> =
            std::cell::RefCell::new(std::collections::HashMap::new());
    }

    pub(super) fn seen(key: u64, view: &View, handle: u64) {
        if !on() {
            return;
        }
        COUNTS[0].fetch_add(1, Relaxed);
        let differs = SEEN.with_borrow_mut(|seen| {
            // (Bounded: a thread starts again at a million keys.)
            if seen.len() >= 1 << 20 {
                seen.clear();
            }
            match seen.get(&key) {
                Some(was) if was != view => Some(was.clone()),
                Some(_) => None,
                None => {
                    COUNTS[1].fetch_add(1, Relaxed);
                    seen.insert(key, view.clone());
                    None
                }
            }
        });
        if let Some(was) = differs
            && COUNTS[2].fetch_add(1, Relaxed) < 16
        {
            // SAFETY: the handle is the title's descriptor slot the caller
            // read the view from.
            let words = unsafe { (handle as *const [u32; 8]).read_unaligned() };
            tracing::warn!(
                key = format_args!("{key:#018x}"),
                ?was,
                now = ?view,
                slot = format_args!("{words:08x?}"),
                "VICTORY_TABLE_KEY8_VERIFY: a key came with another view than before"
            );
        }
    }

    /// With the frame lines.
    pub(crate) fn line(frames: f64) {
        if !on() || frames <= 0.0 {
            return;
        }
        let [uses, new, differ] = [0, 1, 2].map(|i| COUNTS[i].swap(0, Relaxed));
        tracing::info!(
            "kept table views' 8-byte keys verified per frame (VICTORY_TABLE_KEY8_VERIFY=1): {:.0} uses, {:.0} keys new to their thread, {} that came with ANOTHER VIEW than before since the last line",
            uses as f64 / frames,
            new as f64 / frames,
            differ
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two front places a cache line, a kept view with its key in 24
    /// bytes, and keys spread over the front.
    #[test]
    fn the_layouts_are_the_dense_ones() {
        assert_eq!(std::mem::size_of::<Place>(), 32);
        assert_eq!(std::mem::align_of::<Place>(), 32);
        assert_eq!(std::mem::size_of::<(u64, Kept)>(), 24);
        assert!(FRONT.is_power_of_two());
        let mut seen = std::collections::HashSet::new();
        for i in 0..4096u64 {
            // Entries: consecutive indices under one generation; placed
            // views: addresses apart by 256 under a kind.
            for key in [7 << 32 | i, 2 << 62 | (0x1_0000_0000 + i * 256)] {
                let p = place_of(key);
                assert!(p < FRONT);
                seen.insert(p);
            }
        }
        assert!(seen.len() > 5000, "{}", seen.len());
    }
}
