//! victory-mem: the backend-agnostic memory engine (redesign Stage 1; used
//! by D3D12 and by victory-vk). Interface only: every body is `todo!()`
//! until its work package lands (victory-notes/vk/WORK-PACKAGES.md).
//!
//! **One home per title address.** Every GPU-visible title byte has exactly
//! one home, in one of three [`Class`]es, and the card reads it there. A
//! byte is never kept current in two places; anything that would need a
//! second copy is a design problem, not a sync job.
//!
//! The rules learned the hard way (12-01/12-02 memory work), which every
//! module here keeps:
//! 1. **Move in title-buffer units and never straddle a memory-kind
//!    boundary.** A unit ([`Unit`]) is one title buffer (or one
//!    producer's write) cut at every [`Kind`] boundary of the
//!    [`RangeTable`]; a copy or bind of a unit never crosses from one kind
//!    of memory to another.
//! 2. **Refuse unbounded whole-buffer copies from card or uncached
//!    memory** ([`copy::plan`]): reads from there run at ~76 MB/s on the
//!    CPU; a copy must name its exact range, and a range with no producer
//!    write is not copied at all.
//! 3. **Never ask the OS what an address is on a hot path.** `VirtualQuery`
//!    inside class C costs 3.1 ms a call (208 µs in the ring). Every
//!    question is answered from our own [`RangeTable`], which keeps exact
//!    per-arena counters ([`ArenaCounters`]).
//!
//! Platform: builds and tests natively on Linux (t3) as on Windows; the
//! Windows-only page watch lives in [`platform`] with a Linux stub.

#![allow(unused_variables)] // skeleton: goes when the last todo!() does

pub mod copy;
pub mod hot;
pub mod log;
pub mod platform;
pub mod table;

pub use copy::{CopyPlan, Refused};
pub use hot::HotSet;
pub use log::{Producer, Write, WriteLog};
pub use table::{ArenaCounters, ArenaId, RangeTable};

/// The title's 64 KiB page (the console's mapping granule).
pub const PAGE: u64 = 0x1_0000;
/// The 2 MiB region (large pages, class C pieces, sparse pre-touch unit).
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

/// The three classes of GPU-visible title memory, by where their home is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Class {
    /// **A: in place in PC memory.** CPU-written, cached title memory
    /// (`0x2004`, `0x22004`): the card reads the title's own pages
    /// (D3D12: an opened heap; Vulkan: `VK_EXT_external_memory_host`).
    /// No copies; the CPU→card order is a submission-time flush only.
    InPlace,
    /// **B: section views on the card.** Physical-page sections the title
    /// maps at one or more addresses (`0x801` pool, `0x8404` ring, `0x2404`
    /// outside class C): home is card pages (D3D12: tiled; Vulkan: sparse
    /// buffer pages) kept current **only** from the producer write log
    /// ([`WriteLog`]): DirectStorage completions, xmem map/unmap, write-back
    /// hooks, HLE writers. Never write-watched, never guard-faulted.
    Section,
    /// **C: card memory at the title's address.** `0x2404` class C (2 MiB
    /// private, write-combined): home is card memory placed at the title's
    /// own address (ReBAR / GPU_UPLOAD), except the pieces the title's CPU
    /// reads hot (Option E), whose home is cached PC memory at that address.
    CardArena,
}

/// The kind of memory a home is in: what a move may not straddle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    /// Cached PC memory (class A homes; class C Option E pieces).
    PcCached,
    /// Card memory the CPU sees write-combined (class C card pieces).
    CardMapped,
    /// Card memory the CPU never maps (class B pages).
    CardOnly,
}

/// Where one range of title memory lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Home {
    pub class: Class,
    pub kind: Kind,
    /// The arena the range belongs to (its counters, its backend object).
    pub arena: ArenaId,
    /// Byte offset of the range's start inside the arena's backing.
    pub offset: u64,
}

/// One unit a move works in: a title buffer (or one producer write) cut
/// at kind boundaries, so it lies in one home of one kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unit {
    pub range: Range,
    pub home: Home,
}

/// Cuts `range` into units at every home boundary of `table` (rule 1).
/// A part of `range` with no home is returned in `Err` (a move of it is a
/// bug the caller reports; nothing is guessed).
pub fn units(table: &RangeTable, range: Range) -> Result<Vec<Unit>, Range> {
    todo!("WP-M1")
}
