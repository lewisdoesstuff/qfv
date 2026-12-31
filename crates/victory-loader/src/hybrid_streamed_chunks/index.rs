//! Lock-free two-level granule index for `hybrid_streamed_chunks`.
//!
//! Reference: `SavageCore/EngineHook` commit `a0f91fcef` (GPL-3.0-or-later),
//! `crates/enginehook-adapter/src/streamed_chunks/index.rs`.
//!
//! Every block served by this module is its own `VirtualAlloc` reservation:
//! its base is 64 KiB aligned and its reservation covers whole 64 KiB granules.
//! Each entry packs `(base_granule, page_count, class, slab_flag)` into one
//! `AtomicU64`, allowing lock-free lookup on `chunk_free`, `slab_block_free`,
//! `page_count_map`, `heap_free_unowned`, and `decommit_range`.

use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering};

use super::Class;

const GRANULE_SHIFT: u32 = 16;
const LEAF_BITS: u32 = 16;
const TOP_BITS: u32 = 15;
const LEAF: usize = 1 << LEAF_BITS;
const TOP: usize = 1 << TOP_BITS;
/// First address past the indexed 47-bit user space.
const LIMIT: usize = 1 << (GRANULE_SHIFT + LEAF_BITS + TOP_BITS);
const PAGE_SHIFT: u32 = 12;
const CLASS_BIT: u64 = 1 << 31;
const SLAB_BIT: u64 = 1 << 63;

type Leaf = [AtomicU64; LEAF];

/// `(base, page_end, class)` of the live block holding an address.
pub(super) type Held = (usize, usize, Class);

pub(super) struct Index {
    top: [AtomicPtr<Leaf>; TOP],
}

fn encode(base: usize, end: usize, class: Class, slab: bool) -> Option<u64> {
    if !base.is_multiple_of(1 << GRANULE_SHIFT) || end <= base || end > LIMIT {
        return None;
    }
    let pages = u32::try_from((end - base) >> PAGE_SHIFT).ok()?;
    if pages == 0 || ((u64::from(pages) << 32) & SLAB_BIT) != 0 {
        return None;
    }
    let class_bit = if class == Class::TxdStaging {
        CLASS_BIT
    } else {
        0
    };
    let slab_bit = if slab { SLAB_BIT } else { 0 };
    Some(slab_bit | ((pages as u64) << 32) | class_bit | ((base >> GRANULE_SHIFT) as u64))
}

fn decode(entry: u64) -> Held {
    let base = ((entry & (CLASS_BIT - 1)) as usize) << GRANULE_SHIFT;
    let end = base + ((((entry & !SLAB_BIT) >> 32) as usize) << PAGE_SHIFT);
    let class = if entry & CLASS_BIT != 0 {
        Class::TxdStaging
    } else {
        Class::Objects
    };
    (base, end, class)
}

impl Index {
    pub(super) const fn new() -> Self {
        Self {
            top: [const { AtomicPtr::new(std::ptr::null_mut()) }; TOP],
        }
    }

    /// Lock-free lookup of the live block whose committed pages hold `address`.
    #[inline]
    pub(super) fn find(&self, address: usize) -> Option<Held> {
        self.find_block(address).map(|(held, _)| held)
    }

    /// Lock-free lookup returning `((base, page_end, class), is_slab)`.
    #[inline]
    pub(super) fn find_block(&self, address: usize) -> Option<(Held, bool)> {
        if address >= LIMIT {
            return None;
        }
        let granule = address >> GRANULE_SHIFT;
        let leaf = self.top[granule >> LEAF_BITS].load(Ordering::Acquire);
        if leaf.is_null() {
            return None;
        }
        // SAFETY: published leaves are never freed while the index lives.
        let entry = unsafe { (*leaf)[granule & (LEAF - 1)].load(Ordering::Acquire) };
        if entry == 0 {
            return None;
        }
        let held = decode(entry);
        (address < held.1).then_some((held, (entry & SLAB_BIT) != 0))
    }

    /// Publishes `base..end` across every granule in `base..base + span`.
    /// Callers must hold the book lock.
    pub(super) fn publish_block(
        &self,
        base: usize,
        end: usize,
        span: usize,
        class: Class,
        slab: bool,
    ) -> bool {
        let Some(entry) = encode(base, end, class, slab) else {
            return false;
        };
        if span < end - base || base.checked_add(span).is_none_or(|stop| stop > LIMIT) {
            return false;
        }
        self.store(base, span, entry);
        true
    }

    /// Clears every granule in `base..base + span`. Callers must hold the book lock.
    pub(super) fn clear(&self, base: usize, span: usize) {
        self.store(base, span, 0);
    }

    fn store(&self, base: usize, span: usize, entry: u64) {
        let first = base >> GRANULE_SHIFT;
        let last = (base + span.max(1) - 1) >> GRANULE_SHIFT;
        for granule in first..=last {
            let leaf = self.leaf(granule >> LEAF_BITS, entry != 0);
            if leaf.is_null() {
                continue;
            }
            // SAFETY: published leaves are never freed while the index lives.
            unsafe { (*leaf)[granule & (LEAF - 1)].store(entry, Ordering::Release) };
        }
    }

    fn leaf(&self, top: usize, make: bool) -> *mut Leaf {
        let slot = &self.top[top];
        let leaf = slot.load(Ordering::Acquire);
        if !leaf.is_null() || !make {
            return leaf;
        }
        let layout = std::alloc::Layout::new::<Leaf>();
        // SAFETY: zeroed `[AtomicU64; LEAF]` is a valid empty leaf table.
        let fresh = unsafe { std::alloc::alloc_zeroed(layout) }.cast::<Leaf>();
        if fresh.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        slot.store(fresh, Ordering::Release);
        fresh
    }
}

impl Drop for Index {
    fn drop(&mut self) {
        for slot in &mut self.top {
            let leaf = *slot.get_mut();
            if !leaf.is_null() {
                // SAFETY: allocated by `leaf` with this layout; exclusive `&mut self`.
                unsafe { std::alloc::dealloc(leaf.cast(), std::alloc::Layout::new::<Leaf>()) };
            }
        }
    }
}
