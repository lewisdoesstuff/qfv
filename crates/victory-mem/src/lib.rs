//! victory-mem: the backend-agnostic memory engine (redesign Stage 1; used
//! by D3D12 and by victory-vk). Interface only: every body is `todo!()`
//! until its work package lands (victory-notes/vk/WORK-PACKAGES.md).
//! Revised after Neon's review (vk/review-triage-2026-12-02.md, A1-A5) and
//! re-review (vk/review-neon-design-2-2026-12-02.md, C-new-1/2; vk-mem's
//! signature pass, vk/mem-signatures-2026-12-02.md).
//!
//! **Pieces.** [`RangeTable`] (virtual map), [`PageTable`] (class B physical
//! pages, naming, backing, binds), [`TextureIndex`] (textures by virtual
//! range), [`WriteLog`] (producer writes), [`OwnershipTable`] (card/CPU
//! ownership, copy-back), [`copy::plan`], [`Budget`], and [`Engine`], which
//! holds them and owns the order they are used in at a submission.
//!
//! **Two layers.**
//! 1. **Virtual map** ([`RangeTable`]): title virtual range → [`Home`] (class,
//!    kind, arena, *virtual* offset in the arena). One entry per class A
//!    import, per class C arena, per section placeholder. Changes only when
//!    an arena or placeholder is made or goes, never on a 64 KiB page map,
//!    so a translation made at record time stays valid across queue-ordered
//!    `CopyPageMappings` (L25).
//! 2. **Physical pages** ([`page::PageTable`]): for class B, which physical
//!    section page ([`PhysPage`]) shows at each 64 KiB virtual page, its
//!    aliases, its card backing (only once the card names it:
//!    naming-by-bound) and its owner ([`own`]). Writes, alias dedup,
//!    backing and copy-back go by physical page. Textures are watched by
//!    virtual range ([`texidx`]), for every class.
//!
//! **One home per byte.** A class A or C byte has exactly one home. A class B
//! physical page has one card backing, shared by every alias. Nothing is
//! ever kept current in two places by comparison or asking.
//!
//! The rules learned the hard way (12-01/12-02 memory work):
//! 1. **Move in title-buffer units and never straddle a memory-kind
//!    boundary** ([`units`]). Class C is never split by kind (Option E failed
//!    twice: `redesign/inplace-classc-option-e-2026-12-02.md`).
//! 2. **Refuse unbounded copies from card or uncached memory**
//!    ([`copy::plan`]).
//! 3. **Never ask the OS what an address is on a per-frame path**
//!    (`VirtualQuery` in class C: 3.1 ms a call). Our tables answer; counters
//!    are exact and per arena, kept per thread and summed off the hot path.
//! 4. **A record names physical pages at record time**: the title maps a
//!    page into the 0x801 range for a moment and unmaps it (274 maps and
//!    289 unmaps a second), so a write is never resolved through a virtual
//!    address at drain time (A2).
//!
//! Platform: builds and tests natively on Linux (t3) as on Windows; the
//! Windows-only page watch lives in [`platform`] with a Linux stub.

#![allow(unused_variables)] // skeleton: goes when the last todo!() does

pub mod budget;
pub mod ceiling;
pub mod committed;
pub mod copy;
pub mod cpu;
pub mod dense;
pub mod desc_feed;
pub mod engine;
pub mod fast_copy;
pub mod final_class;
pub mod finals;
pub mod fxhash;
pub mod guard;
pub mod heap_feed;
pub mod log;
pub mod own;
pub mod page;
pub mod pin_tree;
#[cfg(all(test, not(loom)))]
mod pin_tree_tests;
pub mod platform;
pub mod presence;
pub mod resid;
pub mod safe_copy;
pub(crate) mod sync;
// Loom models written ahead of their packages (main 12-02; t3, --cfg loom).
#[cfg(test)]
mod claim_written_tests;
#[cfg(test)]
mod cpuwatch_tests;
#[cfg(test)]
mod final_class_tests;
#[cfg(all(test, loom))]
mod loom_log;
#[cfg(all(test, loom))]
mod loom_own;
#[cfg(all(test, not(loom)))]
mod page_golden_tests;
pub mod table;
pub mod texidx;
pub mod w23b;
#[cfg(all(test, not(loom)))]
mod w23b_tests;
pub mod w28b;
#[cfg(all(test, not(loom)))]
mod w28b_tests;

pub use budget::{Budget, Headroom, Watermarks};
pub use copy::{CopyPlan, Refused};
pub use engine::{ClaimWrittenCounters, Engine, SubmissionPlan};
pub use log::{Drained, Producer, WriteLog};
pub use own::{CopyBackPlan, Owner, OwnershipTable, PushPlan, Reclaimable};
pub use page::{Backing, Bind, NewlyNamed, PageTable, Walk};
pub use resid::ResidencyPolicy;
pub use table::{ArenaCounters, ArenaId, RangeTable};
pub use texidx::TextureIndex;

/// The title's 64 KiB page (the console's mapping granule).
pub const PAGE: u64 = 0x1_0000;
/// The 2 MiB region (large pages, class C arenas, sparse pre-touch unit).
pub const REGION: u64 = 0x20_0000;

/// A half-open title address range `[start, end)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Range {
    pub start: u64,
    pub end: u64,
}

impl Range {
    pub const fn new(start: u64, len: u64) -> Range {
        Range {
            start,
            end: start + len,
        }
    }
    pub const fn len(&self) -> u64 {
        self.end - self.start
    }
    pub const fn is_empty(&self) -> bool {
        self.end <= self.start
    }
    pub const fn contains(&self, addr: u64) -> bool {
        self.start <= addr && addr < self.end
    }
    /// The overlap of two ranges, if any.
    pub fn intersect(&self, other: &Range) -> Option<Range> {
        let r = Range {
            start: self.start.max(other.start),
            end: self.end.min(other.end),
        };
        (!r.is_empty()).then_some(r)
    }
}

/// A physical section (xmem's physical-page allocation the title maps views of).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SectionId(pub u32);

/// One 64 KiB physical page of a section.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PhysPage {
    pub section: SectionId,
    pub page: u32,
}

/// A run of bytes inside one physical page (writes name these).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PhysRange {
    pub page: PhysPage,
    pub offset: u32,
    pub len: u32,
}

/// Card progress: the timeline value each backend queue has reached (or
/// must reach). Queues are the backend's (victory-vk: graphics, compute,
/// transfer). A resource touched by several queues is free once every
/// queue's value is passed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct GpuEpoch(pub [u64; 3]);

impl GpuEpoch {
    /// Whether `done` (the values reached) covers this epoch on every queue.
    pub fn passed(&self, done: &GpuEpoch) -> bool {
        self.0
            .iter()
            .zip(done.0.iter())
            .all(|(want, got)| want <= got)
    }
    /// The later of two epochs, queue by queue.
    pub fn max(&self, other: &GpuEpoch) -> GpuEpoch {
        GpuEpoch(std::array::from_fn(|i| self.0[i].max(other.0[i])))
    }
}

/// A texture the backend made over title memory (for invalidation, A4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TextureId(pub u32);

/// The three classes of GPU-visible title memory, by where their home is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Class {
    /// **A: in place in PC memory.** CPU-written, cached title memory
    /// (`0x2004`, `0x22004`): the card reads the title's own pages
    /// (Vulkan: `VK_EXT_external_memory_host`). No copies.
    InPlace,
    /// **B: section views on the card.** Physical-page sections the title
    /// maps at one or more addresses (`0x801` pool, `0x8404` ring, `0x2404`
    /// outside class C). A page's home is one card backing page, made when
    /// the card first names the page, shared by its aliases, kept current
    /// only from the producer write log.
    Section,
    /// **C: card memory at the title's address.** `0x2404` class C: card
    /// memory (ReBAR) placed at the title's own address, whole. Never split
    /// by kind.
    CardArena,
}

/// The kind of memory a home is in: what a move may not straddle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    /// Cached PC memory (class A).
    PcCached,
    /// Card memory the CPU sees write-combined (class C).
    CardMapped,
    /// Card memory the CPU never maps (class B backing).
    CardOnly,
}

/// Where one virtual range of title memory lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Home {
    pub class: Class,
    pub kind: Kind,
    /// The arena the range belongs to (its counters, its backend object).
    pub arena: ArenaId,
    /// Byte offset of the range's start in the arena's *virtual* space
    /// (class B: the placeholder's place in the sparse pool; stable for the
    /// placeholder's life).
    pub offset: u64,
}

/// One unit a move works in: a title buffer (or one producer write) cut
/// at home boundaries, so it lies in one home of one kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unit {
    pub range: Range,
    pub home: Home,
}

/// Cuts `range` into units at every home boundary of `table` (rule 1).
/// A part of `range` with no home is returned in `Err` (a move of it is a
/// bug the caller reports; nothing is guessed).
///
/// Each unit's `home.offset` is the offset of *that unit's* start (the home
/// of a clipped part is moved like [`RangeTable::overlapping`] does). The gap
/// returned is the whole stretch up to the next home, or to the end of
/// `range` if no home follows. An empty `range` has no units.
pub fn units(table: &RangeTable, range: Range) -> Result<Vec<Unit>, Range> {
    let mut out = Vec::new();
    if range.is_empty() {
        return Ok(out);
    }
    let mut cursor = range.start;
    for (part, home) in table.overlapping(range) {
        if part.start > cursor {
            return Err(Range {
                start: cursor,
                end: part.start,
            });
        }
        out.push(Unit { range: part, home });
        cursor = part.end;
    }
    if cursor < range.end {
        return Err(Range {
            start: cursor,
            end: range.end,
        });
    }
    Ok(out)
}
