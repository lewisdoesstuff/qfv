//! `VICTORY_TABLE_VIEWS` (off by default; live-flippable, `crate::toggled!`):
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
    crate::toggled!("VICTORY_TABLE_VIEWS")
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

impl HostHeap {
    /// [`HostHeap::make_at`] for a table's dynamic slot `index` whose title
    /// record at `handle` names `view`: from this thread's kept views when
    /// [`on`] and the view is a buffer view.
    pub(crate) fn make_at_kept(&self, index: u32, view: &View, handle: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        if self.sampler || !on() || !cacheable(view) {
            self.make_at(index, view);
            return;
        }
        // SAFETY: the handle is a descriptor slot in title memory, as the
        // caller read the view from it.
        let record = unsafe { (handle as *const [u8; 32]).read_unaligned() };
        let count = crate::shadow::tables_count();
        let done = CACHE.with(|cell| {
            let mut cell = cell.borrow_mut();
            let Some(cache) = cell.get_or_insert_with(Cache::new).as_mut() else {
                return false;
            };
            if cache.count != count || cache.views.len() >= SLOTS as usize {
                if cache.count != count && !cache.views.is_empty() {
                    COUNTS[2].fetch_add(1, Relaxed);
                }
                cache.views.clear();
                cache.count = count;
            }
            let Some(host) = crate::host::host() else {
                return false;
            };
            let (slot, kept) = match cache.views.get(&record) {
                Some((slot, kept)) => {
                    COUNTS[0].fetch_add(1, Relaxed);
                    (*slot, kept.clone())
                }
                None => {
                    let slot = cache.views.len() as u32;
                    // Not made (no host copy yet, or a view the host takes
                    // not): as before, into the slot itself.
                    let Some(kept) = make(view, cache.at(slot)) else {
                        return false;
                    };
                    COUNTS[1].fetch_add(1, Relaxed);
                    cache.views.insert(record, (slot, kept.clone()));
                    (slot, kept)
                }
            };
            // SAFETY: a slot of the host heap and a made slot of this
            // thread's processor-only heap, both of views.
            unsafe {
                host.device.CopyDescriptorsSimple(
                    1,
                    self.cpu(index),
                    cache.at(slot),
                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                );
            }
            self.keep(index, kept);
            true
        });
        if !done {
            COUNTS[3].fetch_add(1, Relaxed);
            self.make_at(index, view);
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
        "table buffer views per frame (VICTORY_TABLE_VIEWS): {:.0} copied from a kept view, {:.0} made and kept, {:.1} caches emptied by a change of the copies' tables, {:.0} made as before",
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
