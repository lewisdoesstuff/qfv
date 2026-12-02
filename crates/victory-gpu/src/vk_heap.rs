//! Title-visible memory under the Vulkan backend (`VICTORY_BACKEND=vk`):
//! package WP-M18 (vk-mem). Spec: victory-notes/vk/mem-M18-high-band.md.
//!
//! **Phase 1: the API and its tests. Every body is `todo!()`.**
//!
//! # Why
//!
//! Memory the title gets from `XMemAllocDefault` (and `Memory::new` for heaps,
//! `allocate_upload`) lies in the Rust heap, above 2^41, and nothing tells the
//! arena glue about it, so a buffer there resolves to `Miss::Homeless` and the
//! card can't read it (run 1117: copy sources and descriptors at 0x201…).
//! Those addresses also break the 40-bit rule (research §2a).
//!
//! # What
//!
//! Under vk, those paths allocate from one region reserved once in
//! `[2^37, 2^40)` (above the class B window, below 2^40), carved into slabs of
//! [`SLAB`] bytes. Each slab is committed whole and reported to the glue as
//! one class A reservation (`Arenas::on_reserved` + `on_committed`), so the
//! glue's lazy `HostImport` covers it once, with no growth churn. Blocks
//! bigger than [`DEDICATED`] get a reservation of their own. Buffers and
//! other memory live in separate slabs, so naming a buffer never pins the
//! texture bytes of another allocation. A freed block returns to its slab's
//! free list only once the card has passed the epoch of the free
//! ([`Later::after_latest`], over `Retire::after`); a dedicated block's home
//! goes at once and its import is retired at that epoch.
//!
//! Everything that needs the OS or the card goes through [`Space`] and
//! [`Later`], so the allocator runs on the CPU against fakes.

use std::sync::Arc;

use crate::vk_arenas::{Arenas, POOL_END};

/// The region is reserved inside `[REGION_LOWEST, REGION_HIGHEST)`: above the
/// class B pool window `[0, 2^37)`, below the 40-bit line.
pub(crate) const REGION_LOWEST: u64 = POOL_END;
pub(crate) const REGION_HIGHEST: u64 = 1 << 40;
/// Address space reserved once (`VICTORY_VK_HEAP_RESERVE_GB`).
pub(crate) const RESERVE: u64 = 64 << 30;
/// A slab: committed whole, one class A reservation (`VICTORY_VK_HEAP_SLAB_MB`).
pub(crate) const SLAB: u64 = 32 << 20;
/// A block over this gets its own reservation.
pub(crate) const DEDICATED: u64 = 8 << 20;

/// What a block is for. The card names `Buffer` memory (and imports its
/// slab); `Other` (textures, unknown callers) is never named as a buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Purpose {
    Buffer,
    Other,
}

/// A block handed out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Block {
    pub at: u64,
    /// Bytes: the size asked, rounded up to the alignment asked (at least 16).
    pub len: u64,
    /// The pages were never used before, so they are zero: the caller may
    /// skip zeroing. A reused block is not fresh.
    pub fresh: bool,
}

/// Address space and commit, the OS side (a fake in tests).
pub(crate) trait Space: Send + Sync + 'static {
    /// Reserves `len` bytes (64 KiB aligned) inside `[lowest, highest)`.
    fn reserve(&self, len: u64, lowest: u64, highest: u64) -> Option<u64>;
    /// Commits `[at, at + len)` of what `reserve` gave; `false` on failure.
    fn commit(&self, at: u64, len: u64) -> bool;
    /// Decommits `[at, at + len)`.
    fn decommit(&self, at: u64, len: u64);
}

/// "After the card is past everything submitted so far", the card side.
pub(crate) trait Later: Send + Sync + 'static {
    /// Runs `f` once the epoch that is the latest submitted now has passed.
    fn after_latest(&self, f: Box<dyn FnOnce() + Send>);
}

/// Live counters (what is held now) and all-time ones (`allocs`, `frees`,
/// `refused`, `foreign_frees`, `fresh`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HeapCounters {
    pub allocs: u64,
    pub frees: u64,
    /// Bytes of blocks not freed (a freed block leaves this at once, before
    /// it is reusable).
    pub live_bytes: u64,
    /// Slabs and their bytes.
    pub slabs: u64,
    pub slab_bytes: u64,
    /// Dedicated reservations held, and their bytes.
    pub dedicated: u64,
    pub dedicated_bytes: u64,
    /// Frees waiting for the card.
    pub pending_frees: u64,
    /// Allocations refused for want of room (the caller used the Rust heap).
    pub refused: u64,
    /// `free` calls for an address that isn't a live block of ours.
    pub foreign_frees: u64,
    /// Allocations whose pages were fresh (zeroing skipped).
    pub fresh: u64,
}

/// Where a title allocation path gets its memory under vk (`route`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Path {
    /// `XMemAllocDefault`, the 4-byte-aligned general path.
    XMemAllocDefault,
    /// `XMemAllocDefault` with the 32-bit attribute (an `XMemVirtualAlloc`).
    XMemAlloc32Bit,
    /// `create_heap`'s `Memory::new`.
    CreateHeap,
    /// `allocate_upload`.
    AllocateUpload,
    /// Descriptor heap memory (`Memory::zeroed`): the card reads vk's own.
    DescriptorHeap,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Route {
    /// From the region, for this purpose.
    Region(Purpose),
    /// As before (the Rust heap, or `XMemVirtualAlloc`).
    Rust,
}

/// Which paths use the region: only memory the card can name, and only under
/// vk. `Purpose` for `XMemAllocDefault` is the default (`Other`); a caller
/// that knows better (`for_resource` for a buffer) says so through
/// [`with_purpose`].
pub(crate) fn route(_path: Path, _vk: bool) -> Route {
    todo!("WP-M18")
}

/// The allocator. One process-global instance serves the call sites
/// ([`alloc`], [`free`]); tests build their own over fakes.
pub(crate) struct Heap {
    _glue: Arc<Arenas>,
    _space: Arc<dyn Space>,
    _later: Arc<dyn Later>,
}

impl Heap {
    pub(crate) fn new(glue: Arc<Arenas>, space: Arc<dyn Space>, later: Arc<dyn Later>) -> Heap {
        Heap {
            _glue: glue,
            _space: space,
            _later: later,
        }
    }

    /// `size` bytes aligned to `align` (a power of two), or `None` (counted
    /// as `refused`, logged): no room in the region or a failed commit.
    pub(crate) fn alloc(&self, _size: u64, _align: u64, _purpose: Purpose) -> Option<Block> {
        todo!("WP-M18")
    }

    /// Frees the block at `at`. `false`: not a live block of ours (counted as
    /// `foreign_frees`), nothing done.
    pub(crate) fn free(&self, _at: u64) -> bool {
        todo!("WP-M18")
    }

    /// Whether `at` lies in the region (a block of ours, live or not).
    pub(crate) fn owns(&self, _at: u64) -> bool {
        todo!("WP-M18")
    }

    pub(crate) fn counters(&self) -> HeapCounters {
        todo!("WP-M18")
    }
}

/// The purpose the next [`alloc`] on this thread is for (`for_resource`
/// around the title's hook call): runs `f` with it set.
pub(crate) fn with_purpose<R>(_purpose: Purpose, _f: impl FnOnce() -> R) -> R {
    todo!("WP-M18")
}

/// The process-global heap, over the real `Space` and the backend's `Retire`.
/// Made on first use (the region is reserved on its first allocation).
pub(crate) fn global() -> &'static Heap {
    todo!("WP-M18")
}

/// Call site (`XMemAllocDefault`, `create_heap`, `allocate_upload`): under
/// vk only.
pub(crate) fn alloc(_size: u64, _align: u64, _purpose: Purpose) -> Option<Block> {
    todo!("WP-M18")
}

/// Call site (`XMemFreeDefault`, `Memory::drop`, `Upload::drop`): `true` if
/// the block was ours.
pub(crate) fn free(_at: u64) -> bool {
    todo!("WP-M18")
}
