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

use super::{HostHeap, View, is_texture_view, make};

/// Whether table buffer views are kept and copied.
pub(crate) fn on() -> bool {
    crate::toggled!("VICTORY_TABLE_VIEWS", on)
}

/// Views kept per thread (a full cache is emptied and starts again).
const SLOTS: u32 = 8192;

/// Since the last line: hits, views made into the cache, caches emptied by
/// a change of the copies' tables, views made as before (not cacheable or
/// not made).
static COUNTS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

struct Cache {
    /// Owns the slots the views are kept in.
    _heap: ID3D12DescriptorHeap,
    start: usize,
    step: usize,
    /// The count of table changes the views are from.
    count: u64,
    /// Record -> (slot in `heap`, the resource the view shows).
    views: HashMap<[u8; 32], (u32, Option<ID3D12Resource>)>,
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
                    NumDescriptors: SLOTS,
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
                views: HashMap::new(),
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
    !matches!(view, View::Constant(..)) && view.is_buffer() && !is_texture_view(view)
}

/// One table's kept views, copied into its dynamic slots in one
/// `CopyDescriptors` when the table is done ([`HostHeap::table_done`]).
pub(crate) struct TableBatch {
    dsts: Vec<D3D12_CPU_DESCRIPTOR_HANDLE>,
    srcs: Vec<D3D12_CPU_DESCRIPTOR_HANDLE>,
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
        let ready = CACHE.with(|cell| {
            let mut cell = cell.borrow_mut();
            let Some(cache) = cell.get_or_insert_with(Cache::new).as_mut() else {
                return false;
            };
            if cache.count != count {
                if !cache.views.is_empty() {
                    COUNTS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                cache.views.clear();
                cache.count = count;
            }
            true
        });
        ready.then(|| TableBatch {
            dsts: Vec::new(),
            srcs: Vec::new(),
        })
    }

    /// The table's dynamic slot `index` shows `view`, the title record at
    /// `handle`: from this thread's kept views (made into them if new), to
    /// be copied with the batch. False if it is not one to keep (not a
    /// buffer view, not made, or no room left until the next table): the
    /// caller makes the slot as before. The list holds the view's resource
    /// (once per list), not the slot.
    pub(crate) fn table_view(
        &self,
        batch: &mut TableBatch,
        list: &crate::host::HostList,
        index: u32,
        view: &View,
        handle: u64,
    ) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        if !cacheable(view) {
            return false;
        }
        // SAFETY: the handle is a descriptor slot in title memory, as the
        // caller read the view from it.
        let record = unsafe { (handle as *const [u8; 32]).read_unaligned() };
        let found = CACHE.with(|cell| {
            let mut cell = cell.borrow_mut();
            let cache = cell.as_mut()?.as_mut()?;
            let (slot, kept) = match cache.views.get(&record) {
                Some((slot, kept)) => {
                    COUNTS[0].fetch_add(1, Relaxed);
                    (*slot, kept.clone())
                }
                None => {
                    if cache.views.len() >= SLOTS as usize {
                        return None;
                    }
                    let slot = cache.views.len() as u32;
                    let kept = make(view, cache.at(slot))?;
                    COUNTS[1].fetch_add(1, Relaxed);
                    cache.views.insert(record, (slot, kept.clone()));
                    (slot, kept)
                }
            };
            Some((cache.at(slot), kept))
        });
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

    /// Copies the batch's kept views into their slots: one call.
    pub(crate) fn table_done(&self, batch: TableBatch) {
        if batch.dsts.is_empty() {
            return;
        }
        let Some(host) = crate::host::host() else {
            return;
        };
        let n = batch.dsts.len() as u32;
        let ones = vec![1u32; n as usize];
        // SAFETY: `n` single-slot ranges of the host heap and `n` made
        // slots of this thread's processor-only heap, all views; the arrays
        // live through the call.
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
    }
}

/// With the frame lines: what the kept views did per frame over `frames`.
pub(crate) fn line(frames: f64) {
    let [hit, made, emptied, plain] =
        [0, 1, 2, 3].map(|i| COUNTS[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    if hit + made + plain == 0 || frames <= 0.0 {
        return;
    }
    tracing::info!(
        "table buffer views per frame (VICTORY_TABLE_VIEWS): {:.0} copied from a kept view, {:.0} made and kept, {:.1} caches emptied by a change of the copies' tables, {:.0} made as before (one CopyDescriptors a table; the list holds the views' resources)",
        hit as f64 / frames,
        made as f64 / frames,
        emptied as f64 / frames,
        plain as f64 / frames
    );
}

#[cfg(test)]
mod tests {
    use super::*;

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
