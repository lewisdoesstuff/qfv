//! B4 (`VICTORY_VK_GPU_DESC=1`, default off): the view heap's plain buffer
//! descriptors written by a compute program in the submission's prelude,
//! instead of by the descriptor sync on the CPU.
//!
//! **What moves to the card.** The sync still reads every changed record
//! (it must: textures, class B pins, table entries and the residency stamps
//! stay on the CPU), and still keeps the slot's kind byte, its last-seen
//! fingerprint and its strides entry. For three kinds of change over a
//! *plain* slot (no image, texel, pin, BDA record or acceleration structure)
//! it then hands the card a 16-byte op instead of resolving the address,
//! packing the descriptor and writing the write-combined heap and its
//! shadow: a constant buffer view, a placed storage buffer view (both a
//! title address and a length: `TRANSLATE`), and a non-view record over a
//! buffer slot (`NULL`). The program ([`spv`], `gpu_desc.hlsl`) turns the
//! title address into a card address through a page table ([`PageTable`]:
//! one `u64` per 64 KiB title page, published only for pages a single class
//! A or C home covers whole) and packs the descriptor with the heap's
//! verified `FastBufDesc` (bit-identical to the CPU's).
//!
//! **Ordering (no CPU wait, ever).** A slot's card write lands when its
//! batch's prelude runs, after every CPU write made before the batch was
//! sealed. A CPU write to a slot whose card write may still be pending
//! (`op_at[slot]` names a batch whose timeline value has not passed) is
//! therefore not made in place: it becomes a `LITERAL` op of the open batch
//! (or, with the ring full, a `vkCmdUpdateBuffer` after the dispatch), so it
//! lands after the pending one, in queue order. Within one batch a slot has
//! at most one live op: a newer op cancels (NOPs) the older one. A CPU write
//! to a slot whose last card write has passed is made in place and its
//! shadow refreshed ([`CpuWrite::Force`]: the shadow was stale).
//!
//! **Cross-queue.** The recorder sets `Prepared::wrote`, so the submitter's
//! prelude wait (`VICTORY_VK_PREP_WAIT`, on by default; required) puts the
//! other queues' next batches behind it.
//!
//! **Ring.** Ops live in one host-visible ring of [`RING_ENTRIES`]; a batch
//! takes a contiguous region, freed when its value passes. The program
//! clears every entry it reads, so a reused region is zero (NOP). No room:
//! the sync falls back to the CPU path for that slot (counted).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use ash::vk;

use crate::addr::AddrTable;
use crate::device::{Buf, Device};
use crate::error::{Error, Result};

#[path = "gpu_desc_spv.rs"]
pub mod spv;

/// `VICTORY_VK_GPU_DESC=1` (read once).
pub fn requested() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_GPU_DESC").is_ok_and(|v| v.trim() == "1"))
}

/// `VICTORY_VK_GPU_DESC_CHECK=1`: sampled ops are checked against the CPU's
/// descriptor once their batch passed (read back from the heap).
pub fn check_requested() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_GPU_DESC_CHECK").is_ok_and(|v| v.trim() == "1"))
}

// ---- ops ----------------------------------------------------------------

pub const OP_NOP: u32 = 0;
pub const OP_TRANSLATE: u32 = 1;
pub const OP_NULL: u32 = 2;
pub const OP_LITERAL: u32 = 3;
pub const OP_PAYLOAD: u32 = 4;
pub const TYPE_SHIFT: u32 = 24;
pub const SLOT_MASK: u32 = (1 << TYPE_SHIFT) - 1;

/// Title page size, as a shift (64 KiB), and the page table's entries
/// (2^23 pages: 512 GiB of title addresses).
pub const PAGE_SHIFT: u32 = 16;
pub const PAGE_ENTRIES: usize = 1 << 23;
/// Most pages one translated view may span (4 MiB); longer views stay on
/// the CPU path (the program checks each page's contiguity).
pub const MAX_SPAN_PAGES: u64 = 64;
/// Entries of the op ring (16 bytes each: 16 MiB).
pub const RING_ENTRIES: usize = 1 << 20;
/// Entries a thread reserves at once.
const CHUNK: usize = 64;
/// The smallest region a batch opens with.
const MIN_REGION: usize = 4096;
/// Sealed batches remembered for their completion (older ones are judged
/// by the floor of every evicted one).
const BATCH_SLOTS: usize = 4096;

/// A translate op: a storage descriptor of `len` bytes at title `address`.
pub fn op_translate(slot: u32, address: u64, len: u32) -> [u32; 4] {
    [
        (slot & SLOT_MASK) | OP_TRANSLATE << TYPE_SHIFT,
        address as u32,
        (address >> 32) as u32,
        len,
    ]
}

/// A null op: null `kind` (`NullKind` index).
pub fn op_null(slot: u32, kind: u32) -> [u32; 4] {
    [(slot & SLOT_MASK) | OP_NULL << TYPE_SHIFT, kind, 0, 0]
}

/// A literal op (two entries): the 16 bytes `lo`, `hi`.
pub fn op_literal(slot: u32, lo: u64, hi: u64) -> [[u32; 4]; 2] {
    [
        [
            (slot & SLOT_MASK) | OP_LITERAL << TYPE_SHIFT,
            lo as u32,
            (lo >> 32) as u32,
            hi as u32,
        ],
        [OP_PAYLOAD << TYPE_SHIFT, (hi >> 32) as u32, 0, 0],
    ]
}

/// The packing the program does (`FastBufDesc`'s fields).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Packing {
    pub lo_mask: u64,
    pub hi_mask: u64,
    pub len_sub: u64,
}

impl Packing {
    /// `FastBufDesc::pack`, the same arithmetic.
    pub fn pack(self, address: u64, len: u64) -> Option<[u8; 16]> {
        if len == 0 || len > u64::from(u32::MAX) {
            return None;
        }
        let lo = address | self.lo_mask;
        let hi = ((len - self.len_sub) & 0xffff_ffff) | self.hi_mask;
        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&lo.to_le_bytes());
        out[8..].copy_from_slice(&hi.to_le_bytes());
        Some(out)
    }
}

fn words_bytes(w: [u32; 4]) -> [u8; 16] {
    let mut out = [0u8; 16];
    for (i, x) in w.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&x.to_le_bytes());
    }
    out
}

/// The program's work for op entry `i` of `ops`, in Rust (tests, and the
/// reference the CHECK mode is held to): the slot and the 16 bytes written,
/// or `None` for an entry that writes nothing (NOP, payload).
pub fn model_op(
    ops: &[[u32; 4]],
    i: usize,
    page: &dyn Fn(u64) -> u64,
    pk: Packing,
    nulls: &[[u8; 16]; 6],
    storage_null: usize,
) -> Option<(u32, [u8; 16])> {
    let op = ops[i];
    let slot = op[0] & SLOT_MASK;
    let null = |k: usize| nulls[k.min(5)];
    match op[0] >> TYPE_SHIFT {
        OP_TRANSLATE => {
            let address = u64::from(op[1]) | u64::from(op[2]) << 32;
            let len = op[3];
            let out = (|| {
                if len == 0 {
                    return None;
                }
                let first = address >> PAGE_SHIFT;
                let last = address.checked_add(u64::from(len) - 1)? >> PAGE_SHIFT;
                if last >= PAGE_ENTRIES as u64 || last - first >= MAX_SPAN_PAGES {
                    return None;
                }
                let e = page(first);
                if e == 0 {
                    return None;
                }
                for k in 1..=(last - first) {
                    if page(first + k) != e.wrapping_add(k << PAGE_SHIFT) {
                        return None;
                    }
                }
                let card = e.wrapping_add(address & 0xffff);
                pk.pack(card, u64::from(len))
            })();
            Some((slot, out.unwrap_or_else(|| null(storage_null))))
        }
        OP_NULL => Some((slot, null(op[1] as usize))),
        OP_LITERAL => {
            let pay = ops.get(i + 1).copied().unwrap_or_default();
            Some((slot, words_bytes([op[1], op[2], op[3], pay[1]])))
        }
        _ => None,
    }
}

// ---- telemetry -----------------------------------------------------------

/// Counters since the last [`take_counts`]: see [`COUNT_NAMES`].
pub static COUNTS: [AtomicU64; 32] = [const { AtomicU64::new(0) }; 32];
pub const C_TRANSLATE: usize = 0;
pub const C_NULL: usize = 1;
pub const C_LITERAL: usize = 2;
pub const C_OVERFLOW: usize = 3;
pub const C_NO_ROOM: usize = 4;
pub const C_BATCHES: usize = 5;
pub const C_ENTRIES: usize = 6;
pub const C_FORCE: usize = 7;
pub const C_PUBLISHED: usize = 8;
pub const C_CONFLICTS: usize = 9;
pub const C_REVAL_PAGES: usize = 10;
pub const C_REVAL_US: usize = 11;
pub const C_CHECK_OK: usize = 12;
pub const C_CHECK_BAD: usize = 13;
pub const C_CHECK_SKIP: usize = 14;
pub const C_ARENA_CLEARED: usize = 15;
/// True Architecture A: CPU writes that took a card slot back.
pub const C_X_TAKEN: usize = 16;
pub const C_X_STRIDE_LIT: usize = 17;
pub const C_X_STRIDE_FORCE: usize = 18;
pub const C_X_STRIDE_OVERFLOW: usize = 19;
pub const C_X_RUNS: usize = 20;
pub const C_X_CLAIMS: usize = 21;
pub const C_X_NO_ROOM: usize = 22;
/// True Architecture A: CPU writes of binding 0 / the strides entry carried
/// in the open batch's run (`XCore::take_slot_lit`), not as ops.
pub const C_X_LANE_B0: usize = 23;
pub const C_X_LANE_ST: usize = 24;
/// V3: CPU writes of binding 1 of a slot whose binding 1 the card may
/// have written: TEXEL ops of the open batch, in place, without room.
pub const C_X_TEXEL_OP: usize = 25;
pub const C_X_TEXEL_FORCE: usize = 26;
pub const C_X_TEXEL_OVERFLOW: usize = 27;
/// V4: CPU writes of binding 2 of a slot the card may have written (IMG
/// ops of the open batch, in place, without room), and slots taken back
/// from an image (their card state dropped in queue order).
pub const C_X_IMG_OP: usize = 28;
pub const C_X_IMG_FORCE: usize = 29;
pub const C_X_IMG_OVERFLOW: usize = 30;
pub const C_X_IMG_DROPS: usize = 31;
pub const COUNT_NAMES: [&str; 32] = [
    "translate",
    "null",
    "literal",
    "overflow",
    "no_room",
    "batches",
    "entries",
    "force",
    "published",
    "conflicts",
    "reval_pages",
    "reval_us",
    "check_ok",
    "check_bad",
    "check_skip",
    "arena_cleared",
    "x_taken",
    "x_stride_lit",
    "x_stride_force",
    "x_stride_overflow",
    "x_runs",
    "x_claims",
    "x_no_room",
    "x_lane_b0",
    "x_lane_st",
    "x_texel_op",
    "x_texel_force",
    "x_texel_overflow",
    "x_img_op",
    "x_img_force",
    "x_img_overflow",
    "x_img_drops",
];

fn bump(i: usize, n: u64) {
    COUNTS[i].fetch_add(n, Ordering::Relaxed);
}

/// Takes the counters (zeroing them).
pub fn take_counts() -> [u64; 32] {
    std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed))
}

// ---- the page table ------------------------------------------------------

/// The title -> card page table the program reads, its CPU shadow, and the
/// bits that say which pages a translate may use. A page is published only
/// when one class A or C home run covers its 64 KiB whole (so every address
/// in it resolves through the entry), and only under the address table the
/// entries were checked against ([`PageTable::sync_gen`]: a new table
/// re-checks every published page before any is used again).
pub struct PageTable {
    /// The table the card reads (`PAGE_ENTRIES` u64; mapped).
    entries: *mut u64,
    shadow: Box<[AtomicU64]>,
    ready: Box<[AtomicU64]>,
    /// Pages two homes claimed under one table: never published again
    /// until the next table.
    poison: Box<[AtomicU64]>,
    /// `Arc::as_ptr` of the address table the bits hold for (0: none).
    generation: AtomicUsize,
    /// Keeps `generation`'s table alive (no address reuse) and serializes every
    /// change of an entry.
    held: Mutex<Option<Arc<AddrTable>>>,
}

// SAFETY: `entries` is a mapping written only under `held` (u64 stores,
// aligned); everything else is atomics.
unsafe impl Send for PageTable {}
// SAFETY: as above.
unsafe impl Sync for PageTable {}

fn zeroed_atomics(n: usize) -> Box<[AtomicU64]> {
    let mut v = std::mem::ManuallyDrop::new(vec![0u64; n]);
    let (ptr, len, cap) = (v.as_mut_ptr(), v.len(), v.capacity());
    // SAFETY: `AtomicU64` has the size, alignment and bit validity of `u64`;
    // the allocation came from a `Vec<u64>` and ownership moves whole.
    unsafe { Vec::from_raw_parts(ptr.cast::<AtomicU64>(), len, cap) }.into_boxed_slice()
}

/// Whether a resolved home's class is one the card reads in place.
fn class_ok(c: victory_mem::Class) -> bool {
    matches!(
        c,
        victory_mem::Class::InPlace | victory_mem::Class::CardArena
    )
}

impl PageTable {
    /// # Safety
    /// `entries` points at `PAGE_ENTRIES` zeroed, 8-aligned `u64`s that
    /// outlive the table and that nothing else writes.
    pub unsafe fn new(entries: *mut u64) -> PageTable {
        PageTable {
            entries,
            shadow: zeroed_atomics(PAGE_ENTRIES),
            ready: zeroed_atomics(PAGE_ENTRIES / 64),
            poison: zeroed_atomics(PAGE_ENTRIES / 64),
            generation: AtomicUsize::new(0),
            held: Mutex::new(None),
        }
    }

    fn bit(bits: &[AtomicU64], p: usize) -> bool {
        bits[p / 64].load(Ordering::Acquire) >> (p % 64) & 1 != 0
    }

    fn set_bit(bits: &[AtomicU64], p: usize, on: bool) {
        let m = 1u64 << (p % 64);
        if on {
            bits[p / 64].fetch_or(m, Ordering::AcqRel);
        } else {
            bits[p / 64].fetch_and(!m, Ordering::AcqRel);
        }
    }

    /// Writes page `p`'s entry (card and shadow); under `held`.
    fn write(&self, p: usize, entry: u64) {
        self.shadow[p].store(entry, Ordering::Release);
        // SAFETY: `p < PAGE_ENTRIES` (callers), the mapping's contract.
        unsafe { std::ptr::write_volatile(self.entries.add(p), entry) };
    }

    /// The pages of `[address, address + len)`, if it fits the table and the
    /// span limit.
    pub fn span(address: u64, len: u64) -> Option<(usize, usize)> {
        if len == 0 {
            return None;
        }
        let last = address.checked_add(len - 1)? >> PAGE_SHIFT;
        let first = address >> PAGE_SHIFT;
        (last < PAGE_ENTRIES as u64 && last - first < MAX_SPAN_PAGES)
            .then_some((first as usize, last as usize))
    }

    /// The current generation (an address table's pointer), 0 if none.
    pub fn generation(&self) -> usize {
        self.generation.load(Ordering::Acquire)
    }

    /// Whether a translate of `[address, address + len)` may go to the card
    /// under the table `generation`: every page published and contiguous.
    pub fn ready(&self, generation: usize, address: u64, len: u64) -> bool {
        if generation == 0 || self.generation() != generation {
            return false;
        }
        let Some((first, last)) = Self::span(address, len) else {
            return false;
        };
        let mut prev = 0u64;
        for p in first..=last {
            if !Self::bit(&self.ready, p) {
                return false;
            }
            let e = self.shadow[p].load(Ordering::Acquire);
            if e == 0 || (p > first && e != prev.wrapping_add(1 << PAGE_SHIFT)) {
                return false;
            }
            prev = e;
        }
        true
    }

    /// The card address of title `address` as the card would resolve it now
    /// (CHECK, tests): 0 when not published.
    pub fn card_of(&self, address: u64) -> u64 {
        let p = (address >> PAGE_SHIFT) as usize;
        if p >= PAGE_ENTRIES || !Self::bit(&self.ready, p) {
            return 0;
        }
        let e = self.shadow[p].load(Ordering::Acquire);
        if e == 0 {
            0
        } else {
            e.wrapping_add(address & 0xffff)
        }
    }

    /// The entry of page `p` (the program's input; tests).
    pub fn entry(&self, p: u64) -> u64 {
        self.shadow
            .get(p as usize)
            .map_or(0, |e| e.load(Ordering::Acquire))
    }

    /// The CPU resolved `[address, address + len)` under table `generation` to a
    /// class A or C home run `[lo, hi)` whose first byte is `base_card` on
    /// the card: publishes the pages of the view that the run covers whole.
    pub fn publish(
        &self,
        generation: usize,
        address: u64,
        len: u64,
        lo: u64,
        hi: u64,
        base_card: u64,
    ) {
        let Some((first, last)) = Self::span(address, len) else {
            return;
        };
        if generation == 0 || self.generation() != generation {
            return;
        }
        // A page the run covers in part has another home (or none) for the
        // rest under this table: never published until the next one.
        let part = |ps: u64, pe: u64| (ps < lo || pe > hi) && ps < hi && pe > lo;
        let mut slow = false;
        for p in first..=last {
            let (ps, pe) = ((p as u64) << PAGE_SHIFT, (p as u64 + 1) << PAGE_SHIFT);
            if part(ps, pe) {
                if !Self::bit(&self.poison, p) {
                    slow = true;
                    break;
                }
                continue;
            }
            if ps < lo || pe > hi {
                continue;
            }
            let entry = base_card.wrapping_add(ps - lo);
            if !(Self::bit(&self.ready, p) && self.shadow[p].load(Ordering::Acquire) == entry) {
                slow = true;
                break;
            }
        }
        if !slow {
            return;
        }
        let g = self.held.lock().unwrap_or_else(|e| e.into_inner());
        if self.generation() != generation {
            return;
        }
        let (mut fresh, mut conflicts) = (0u64, 0u64);
        for p in first..=last {
            let (ps, pe) = ((p as u64) << PAGE_SHIFT, (p as u64 + 1) << PAGE_SHIFT);
            if part(ps, pe) && !Self::bit(&self.poison, p) {
                Self::set_bit(&self.ready, p, false);
                Self::set_bit(&self.poison, p, true);
                self.write(p, 0);
                continue;
            }
            if ps < lo || pe > hi || Self::bit(&self.poison, p) {
                continue;
            }
            let entry = base_card.wrapping_add(ps - lo);
            let old = self.shadow[p].load(Ordering::Acquire);
            if Self::bit(&self.ready, p) {
                if old == entry {
                    continue;
                }
                // Two homes for one page under one table: neither is used.
                Self::set_bit(&self.ready, p, false);
                Self::set_bit(&self.poison, p, true);
                self.write(p, 0);
                conflicts += 1;
                continue;
            }
            self.write(p, entry);
            Self::set_bit(&self.ready, p, true);
            fresh += 1;
        }
        drop(g);
        bump(C_PUBLISHED, fresh);
        bump(C_CONFLICTS, conflicts);
    }

    /// The CPU resolved `[address, address + len)` under table `generation` to a
    /// home run `[lo, hi)` the card does not read in place (class B): the
    /// view's pages that run touches are not published until the next table.
    pub fn poison_span(&self, generation: usize, address: u64, len: u64, lo: u64, hi: u64) {
        let Some((first, last)) = Self::span(address, len) else {
            return;
        };
        let touched = |p: usize| {
            let (ps, pe) = ((p as u64) << PAGE_SHIFT, (p as u64 + 1) << PAGE_SHIFT);
            ps < hi && pe > lo
        };
        if generation == 0
            || self.generation() != generation
            || (first..=last).all(|p| !touched(p) || Self::bit(&self.poison, p))
        {
            return;
        }
        let _g = self.held.lock().unwrap_or_else(|e| e.into_inner());
        if self.generation() != generation {
            return;
        }
        for p in first..=last {
            if touched(p) && !Self::bit(&self.poison, p) {
                Self::set_bit(&self.ready, p, false);
                Self::set_bit(&self.poison, p, true);
                self.write(p, 0);
            }
        }
    }

    /// Whether `address`'s page is known unpublishable under `generation` (the
    /// sync then skips the resolve that would try to publish it).
    pub fn cold(&self, generation: usize, address: u64) -> bool {
        let p = (address >> PAGE_SHIFT) as usize;
        p >= PAGE_ENTRIES || (self.generation() == generation && Self::bit(&self.poison, p))
    }

    /// Makes `table` the generation, re-checking every published (or
    /// poisoned) page against it first. Returns the generation to use: the
    /// table's, or 0 when another thread is re-checking (the caller then
    /// uses the CPU path).
    pub fn sync_gen(&self, table: &Arc<AddrTable>) -> usize {
        let want = Arc::as_ptr(table) as usize;
        if self.generation() == want {
            return want;
        }
        let Ok(mut g) = self.held.try_lock() else {
            return 0;
        };
        if self.generation() == want {
            return want;
        }
        let t0 = std::time::Instant::now();
        // Nothing is ready while the entries are re-checked.
        self.generation.store(0, Ordering::Release);
        let mut pages = 0u64;
        for w in 0..self.ready.len() {
            let mut bits =
                self.ready[w].load(Ordering::Acquire) | self.poison[w].load(Ordering::Acquire);
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let p = w * 64 + b;
                let ps = (p as u64) << PAGE_SHIFT;
                let entry = match table.resolve_with_bounds(ps, 1 << PAGE_SHIFT) {
                    Ok((r, _, _, _)) if class_ok(r.class) => r.address,
                    _ => 0,
                };
                Self::set_bit(&self.poison, p, false);
                if entry == 0 {
                    Self::set_bit(&self.ready, p, false);
                    self.write(p, 0);
                } else {
                    if self.shadow[p].load(Ordering::Acquire) != entry {
                        self.write(p, entry);
                    }
                    Self::set_bit(&self.ready, p, true);
                }
                pages += 1;
            }
        }
        *g = Some(table.clone());
        self.generation.store(want, Ordering::Release);
        drop(g);
        bump(C_REVAL_PAGES, pages);
        bump(C_REVAL_US, t0.elapsed().as_micros() as u64);
        want
    }

    /// An arena's object (card addresses `[lo, hi)`) went: its pages are
    /// cleared at once (an in-flight batch then writes nulls, never an
    /// address into the freed object).
    pub fn arena_removed(&self, lo: u64, hi: u64) {
        let _g = self.held.lock().unwrap_or_else(|e| e.into_inner());
        let mut n = 0u64;
        for w in 0..self.ready.len() {
            let mut bits = self.ready[w].load(Ordering::Acquire);
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let p = w * 64 + b;
                let e = self.shadow[p].load(Ordering::Acquire);
                if e >= lo && e < hi {
                    Self::set_bit(&self.ready, p, false);
                    self.write(p, 0);
                    n += 1;
                }
            }
        }
        bump(C_ARENA_CLEARED, n);
    }
}

// ---- batches -------------------------------------------------------------

/// A slot's last op: `serial << 32 | kind << 30 | index`.
pub type OpRef = u64;
const REF_SINGLE: u64 = 0;
const REF_LITERAL: u64 = 1;
const REF_OVERFLOW: u64 = 2;

fn opref(serial: u64, kind: u64, idx: usize) -> OpRef {
    serial << 32 | kind << 30 | (idx as u64 & ((1 << 30) - 1))
}

fn ref_serial(r: OpRef) -> u64 {
    r >> 32
}

fn ref_kind(r: OpRef) -> u64 {
    (r >> 30) & 3
}

fn ref_idx(r: OpRef) -> usize {
    (r & ((1 << 30) - 1)) as usize
}

/// What a CPU write of a slot does ([`Core::cpu_write`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuWrite {
    /// No card write was ever made there: the usual write (the shadow holds).
    Plain,
    /// The slot's card writes all passed: write in place, refreshing the
    /// shadow whatever it holds.
    Force,
    /// A card write may be pending: the bytes went into the open batch.
    Routed,
}

/// The open batch: ops pushed since the last seal.
struct Open {
    serial: u64,
    /// Its region of the ring: `[start, limit)` (empty: no room).
    start: usize,
    limit: usize,
    /// Entries reserved from `start` (whole chunks).
    cursor: AtomicUsize,
    /// Literals that found no room: recorded with `vkCmdUpdateBuffer` after
    /// the dispatch (`u32::MAX` slot: cancelled).
    overflow: Mutex<Vec<(u32, [u32; 4])>>,
    /// True Architecture A: the batch's staging region.
    x: crate::desc::xlat::XOpen,
    /// Strides ops that found no room: `(slot, stride, title address)`
    /// (`u32::MAX` slot: cancelled).
    st_overflow: Mutex<Vec<(u32, u32, u64)>>,
    /// V3: TEXEL ops (binding 1) that found no room: `(slot, words)`
    /// (`u32::MAX` slot: cancelled).
    tx_overflow: Mutex<Vec<(u32, [u32; 4])>>,
    /// V4: IMG ops (binding 2) that found no room, likewise.
    im_overflow: Mutex<Vec<(u32, [u32; 4])>>,
}

struct BatchSlot {
    serial: AtomicU64,
    qi: AtomicU32,
    value: AtomicU64,
}

struct Ring {
    /// Where the next region starts.
    head: usize,
    /// Sealed batches holding a region, in ring order: (serial, start, end).
    inflight: VecDeque<(u64, usize, usize)>,
}

/// A sealed batch, to record.
pub struct Sealed {
    pub serial: u64,
    pub start: usize,
    pub count: usize,
    pub overflow: Vec<(u32, [u32; 4])>,
    /// True Architecture A: the batch's staged runs and its strides ops
    /// that found no room.
    pub runs: crate::desc::xlat::XSealed,
    pub st_overflow: Vec<(u32, u32, u64)>,
    /// V3: its TEXEL ops that found no room (binding 1's words).
    pub tx_overflow: Vec<(u32, [u32; 4])>,
    /// V4: its image table changes, slot drops, sweep and IMG ops that
    /// found no room.
    pub img: crate::desc::xlat::XImg,
}

/// Check samples: (op, slot, expected bytes).
type Sample = (OpRef, u32, [u8; 16]);

/// The batch logic, without Vulkan (the ring's memory is a pointer, the
/// timelines' values are given): ops, the per-slot ordering, seals.
pub struct Core {
    /// The ring (`RING_ENTRIES` entries of four words; mapped, zeroed).
    ring_words: *const AtomicU32,
    entries: usize,
    op_at: Box<[AtomicU64]>,
    open: RwLock<Open>,
    open_serial: AtomicU64,
    ring: Mutex<Ring>,
    batches: Box<[BatchSlot]>,
    /// Per queue, the highest value of a batch evicted from `batches`.
    floor: [AtomicU64; 3],
    /// Per queue, the highest completed timeline value seen.
    done: [AtomicU64; 3],
    checks: Mutex<Vec<Sample>>,
    /// True Architecture A's ownership bits, group runs and staging ring
    /// ([`crate::desc::xlat`]); `None`: B4 only.
    pub x: Option<crate::desc::xlat::XCore>,
    /// This core's number (a thread's reserved run names it: a core made
    /// where a dropped one was is another).
    id: usize,
}

/// The next [`Core::id`].
static CORE_IDS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);

// SAFETY: the ring is accessed through atomics only; the rest is atomics
// and locks.
unsafe impl Send for Core {}
// SAFETY: as above.
unsafe impl Sync for Core {}

thread_local! {
    /// A thread's reserved run: (core, serial, next, end).
    static RUN: std::cell::Cell<(usize, u64, usize, usize)> =
        const { std::cell::Cell::new((0, 0, 0, 0)) };
}

/// A pusher's hold on the open batch (a seal waits for it).
pub struct Writer<'a> {
    core: &'a Core,
    open: std::sync::RwLockReadGuard<'a, Open>,
}

impl Core {
    /// # Safety
    /// `ring` points at `entries * 4` zeroed, 16-aligned `u32`s that outlive
    /// the core; only the card (after a seal) and this core touch them.
    pub unsafe fn new(ring: *mut u32, entries: usize, slots: u32) -> Core {
        // SAFETY: the caller's contract.
        unsafe { Self::with_xlat(ring, entries, slots, None) }
    }

    /// [`Core::new`] with true Architecture A's state over the staging ring
    /// `stage` (`Some`).
    ///
    /// # Safety
    /// As [`Core::new`]; `stage` as [`crate::desc::xlat::XCore::new`]'s.
    pub unsafe fn with_xlat(
        ring: *mut u32,
        entries: usize,
        slots: u32,
        stage: Option<*mut u8>,
    ) -> Core {
        // SAFETY: the caller's contract.
        let x = stage.map(|s| unsafe { crate::desc::xlat::XCore::new(s, slots) });
        let core = Core {
            id: CORE_IDS.fetch_add(1, Ordering::Relaxed),
            ring_words: ring.cast::<AtomicU32>(),
            entries,
            op_at: zeroed_atomics(slots as usize),
            open: RwLock::new(Open {
                serial: 1,
                start: 0,
                limit: 0,
                cursor: AtomicUsize::new(0),
                overflow: Mutex::new(Vec::new()),
                x: Default::default(),
                st_overflow: Mutex::new(Vec::new()),
                tx_overflow: Mutex::new(Vec::new()),
                im_overflow: Mutex::new(Vec::new()),
            }),
            open_serial: AtomicU64::new(1),
            ring: Mutex::new(Ring {
                head: 0,
                inflight: VecDeque::new(),
            }),
            batches: (0..BATCH_SLOTS)
                .map(|_| BatchSlot {
                    serial: AtomicU64::new(0),
                    qi: AtomicU32::new(0),
                    value: AtomicU64::new(0),
                })
                .collect(),
            floor: Default::default(),
            done: Default::default(),
            checks: Mutex::new(Vec::new()),
            x,
        };
        {
            let mut o = core.open.write().unwrap_or_else(|e| e.into_inner());
            let mut r = core.ring.lock().unwrap_or_else(|e| e.into_inner());
            (o.start, o.limit) = core.region(&mut r);
            drop(r);
            if let Some(x) = &core.x {
                x.reopen(&mut o.x, &|s| core.done(s));
            }
        }
        core
    }

    fn word(&self, i: usize) -> &AtomicU32 {
        debug_assert!(i < self.entries * 4);
        // SAFETY: inside the ring (`new`'s contract).
        unsafe { &*self.ring_words.add(i) }
    }

    fn put(&self, idx: usize, w: [u32; 4]) {
        for (k, x) in w.into_iter().enumerate() {
            self.word(idx * 4 + k).store(x, Ordering::Relaxed);
        }
    }

    /// The entry at `idx` (tests, diagnostics).
    pub fn entry(&self, idx: usize) -> [u32; 4] {
        std::array::from_fn(|k| self.word(idx * 4 + k).load(Ordering::Relaxed))
    }

    /// Clears `[start, start + count)` (tests stand in for the program).
    pub fn clear(&self, start: usize, count: usize) {
        for i in start * 4..(start + count) * 4 {
            self.word(i).store(0, Ordering::Relaxed);
        }
    }

    /// Records the timeline values passed (non-decreasing per queue).
    pub fn set_done(&self, done: [u64; 3]) {
        for (d, v) in self.done.iter().zip(done) {
            d.fetch_max(v, Ordering::AcqRel);
        }
    }

    /// Whether every card write of batch `serial` has landed.
    pub fn done(&self, serial: u64) -> bool {
        if serial == 0 {
            return true;
        }
        if serial >= self.open_serial.load(Ordering::Acquire) {
            return false;
        }
        let b = &self.batches[serial as usize % BATCH_SLOTS];
        if b.serial.load(Ordering::Acquire) == serial {
            let q = b.qi.load(Ordering::Acquire) as usize;
            return self.done[q.min(2)].load(Ordering::Acquire) >= b.value.load(Ordering::Acquire);
        }
        (0..3)
            .all(|q| self.done[q].load(Ordering::Acquire) >= self.floor[q].load(Ordering::Acquire))
    }

    /// The region the next batch takes: `(start, limit)`, empty when the
    /// ring has no room. Under `ring`.
    fn region(&self, r: &mut Ring) -> (usize, usize) {
        while let Some(&(s, _, _)) = r.inflight.front() {
            if !self.done(s) {
                break;
            }
            r.inflight.pop_front();
        }
        let n = self.entries;
        let Some(&(_, tail, _)) = r.inflight.front() else {
            r.head = 0;
            return (0, n);
        };
        // In flight: `[tail, head)` when `head > tail`, else `[tail, n)` and
        // `[0, head)` (`head == tail`: the ring is full).
        let head = r.head;
        if head > tail {
            if n - head >= MIN_REGION {
                return (head, n);
            }
            if tail >= MIN_REGION {
                r.head = 0;
                return (0, tail);
            }
            (head, head)
        } else if head < tail && tail - head >= MIN_REGION {
            (head, tail)
        } else {
            (head, head)
        }
    }

    /// Holds the open batch for pushes (one per page of a sync).
    pub fn writer(&self) -> Writer<'_> {
        Writer {
            core: self,
            open: self.open.read().unwrap_or_else(|e| e.into_inner()),
        }
    }

    /// Whether `slot`'s shadow may be stale (a card write was made or is
    /// pending there since the CPU last wrote it).
    pub fn owned(&self, slot: u32) -> bool {
        self.op_at
            .get(slot as usize)
            .is_some_and(|r| r.load(Ordering::Acquire) != 0)
            || self.x.as_ref().is_some_and(|x| x.owned(slot))
    }

    /// The op last pushed for `slot` (0: none since the CPU took it back).
    pub fn op_of(&self, slot: u32) -> OpRef {
        self.op_at
            .get(slot as usize)
            .map_or(0, |r| r.load(Ordering::Acquire))
    }

    /// A CPU write of `slot` with `lo`, `hi`: see [`CpuWrite`].
    pub fn cpu_write(&self, slot: u32, lo: u64, hi: u64) -> CpuWrite {
        let Some(cell) = self.op_at.get(slot as usize) else {
            return CpuWrite::Plain;
        };
        // True Architecture A: a slot the card owns (or whose binding 0 the
        // card wrote last) becomes the CPU's; the write lands behind any run
        // of its group the card has not finished.
        let x_stale = self.x.as_ref().is_some_and(|x| x.b0_stale(slot));
        if !x_stale && cell.load(Ordering::Acquire) == 0 {
            return CpuWrite::Plain;
        }
        let w = self.writer();
        let mut x_pending = false;
        if x_stale && let Some(x) = &self.x {
            use crate::desc::xlat::{Lit, Taken};
            if x.gpu.clear(slot) {
                x.stale_st.set(slot);
            }
            // V4: an image the card may hold here is dropped in queue order;
            // a sweep before the drop may still write binding 0, so the
            // write goes behind it (as an op) unless it rides the open run.
            let img_pending = self.img_take(&w, x, slot);
            bump(C_X_TAKEN, 1);
            let lit = Lit::B0([lo as u32, (lo >> 32) as u32, hi as u32, (hi >> 32) as u32]);
            match x.take_slot_lit(slot, w.open.serial, |s| self.done(s), lit) {
                Taken::Lane => {
                    // The card makes it in the group's open run: the batch's
                    // only write of binding 0 there (an op of it in this
                    // batch goes), and the slot's later writes in the batch
                    // find the lane again (`stale_b0` stays).
                    x.stale_b0.set(slot);
                    let prev = cell.swap(0, Ordering::AcqRel);
                    w.cancel(prev);
                    bump(C_X_LANE_B0, 1);
                    return CpuWrite::Routed;
                }
                Taken::Pending => {
                    x.stale_b0.clear(slot);
                    x_pending = true;
                }
                Taken::Free => {
                    x.stale_b0.clear(slot);
                    x_pending = img_pending;
                }
            }
        }
        loop {
            let prev = cell.load(Ordering::Acquire);
            if prev == 0 && !x_pending {
                if x_stale {
                    bump(C_FORCE, 1);
                    return CpuWrite::Force;
                }
                return CpuWrite::Plain;
            }
            let ser = ref_serial(prev);
            if !x_pending && ser != w.open.serial && self.done(ser) {
                if cell
                    .compare_exchange(prev, 0, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    bump(C_FORCE, 1);
                    return CpuWrite::Force;
                }
                continue;
            }
            let new = match w.reserve(2) {
                Some(idx) => {
                    let [a, b] = op_literal(slot, lo, hi);
                    self.put(idx, a);
                    self.put(idx + 1, b);
                    opref(w.open.serial, REF_LITERAL, idx)
                }
                None => {
                    let [a, b] = op_literal(slot, lo, hi);
                    let mut ov = w.open.overflow.lock().unwrap_or_else(|e| e.into_inner());
                    ov.push((slot, [a[1], a[2], a[3], b[1]]));
                    bump(C_OVERFLOW, 1);
                    opref(w.open.serial, REF_OVERFLOW, ov.len() - 1)
                }
            };
            if cell
                .compare_exchange(prev, new, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                if ser == w.open.serial {
                    w.cancel(prev);
                }
                bump(C_LITERAL, 1);
                return CpuWrite::Routed;
            }
            w.cancel(new);
        }
    }

    /// True Architecture A: a CPU write of `slot`'s strides entry (`stride`,
    /// title address `addr`), as [`Core::cpu_write`] for binding 0: `Plain`
    /// (the shadow holds), `Force` (in place, whatever the shadow says) or
    /// `Routed` (a STRIDE op of the open batch, behind the card's pending
    /// write). Always `Plain` without true Architecture A.
    pub fn cpu_write_stride(&self, slot: u32, stride: u32, addr: u64) -> CpuWrite {
        let Some(x) = &self.x else {
            return CpuWrite::Plain;
        };
        let Some(cell) = x.st_at.get(slot as usize) else {
            return CpuWrite::Plain;
        };
        let stale = x.st_stale(slot);
        if !stale && cell.load(Ordering::Acquire) == 0 {
            return CpuWrite::Plain;
        }
        let w = self.writer();
        let mut pending = false;
        if stale {
            use crate::desc::xlat::{Lit, Taken};
            if x.gpu.clear(slot) {
                x.stale_b0.set(slot);
            }
            // V4: the slot's image (if any) dropped (the sweep writes no
            // strides entry: nothing to wait for here).
            let _ = self.img_take(&w, x, slot);
            bump(C_X_TAKEN, 1);
            match x.take_slot_lit(slot, w.open.serial, |s| self.done(s), Lit::St(stride, addr)) {
                Taken::Lane => {
                    // As `cpu_write`'s lane: the batch's only write of the
                    // entry (a STRIDE op of it in this batch goes).
                    x.stale_st.set(slot);
                    let prev = cell.swap(0, Ordering::AcqRel);
                    w.cancel_stride(prev);
                    bump(C_X_LANE_ST, 1);
                    return CpuWrite::Routed;
                }
                Taken::Pending => {
                    x.stale_st.clear(slot);
                    pending = true;
                }
                Taken::Free => {
                    x.stale_st.clear(slot);
                }
            }
        }
        loop {
            let prev = cell.load(Ordering::Acquire);
            let ser = ref_serial(prev);
            if !pending && (prev == 0 || (ser != w.open.serial && self.done(ser))) {
                if prev != 0
                    && cell
                        .compare_exchange(prev, 0, Ordering::AcqRel, Ordering::Acquire)
                        .is_err()
                {
                    continue;
                }
                if !stale && prev == 0 {
                    return CpuWrite::Plain;
                }
                bump(C_X_STRIDE_FORCE, 1);
                return CpuWrite::Force;
            }
            let op = [
                (slot & SLOT_MASK) | crate::desc::xlat::OP_STRIDE << TYPE_SHIFT,
                stride,
                addr as u32,
                (addr >> 32) as u32,
            ];
            let new = match w.reserve(1) {
                Some(idx) => {
                    self.put(idx, op);
                    opref(w.open.serial, REF_SINGLE, idx)
                }
                None => {
                    let mut ov = w.open.st_overflow.lock().unwrap_or_else(|e| e.into_inner());
                    ov.push((slot, stride, addr));
                    bump(C_X_STRIDE_OVERFLOW, 1);
                    opref(w.open.serial, REF_OVERFLOW, ov.len() - 1)
                }
            };
            if cell
                .compare_exchange(prev, new, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                if ser == w.open.serial {
                    w.cancel_stride(prev);
                }
                bump(C_X_STRIDE_LIT, 1);
                return CpuWrite::Routed;
            }
            w.cancel_stride(new);
        }
    }

    /// V3 (true Architecture A): a CPU write of `slot`'s binding 1 (the
    /// texel array; `lo`, `hi` its 16 bytes), as [`Core::cpu_write_stride`]
    /// for the strides entry: `Plain` (the card never wrote it: the texel
    /// shadow holds), `Force` (the card's writes passed: in place, whatever
    /// the shadow says) or `Routed` (a TEXEL op of the open batch, behind the
    /// card's pending write; the slot is masked in its group's open run, so
    /// that run's translate leaves binding 1 alone). Always `Plain` without
    /// true Architecture A.
    pub fn cpu_write_texel(&self, slot: u32, lo: u64, hi: u64) -> CpuWrite {
        let Some(x) = &self.x else {
            return CpuWrite::Plain;
        };
        let Some(cell) = x.tx_at.get(slot as usize) else {
            return CpuWrite::Plain;
        };
        let stale = x.tx.get(slot) || x.gpu.get(slot);
        if !stale && cell.load(Ordering::Acquire) == 0 {
            return CpuWrite::Plain;
        }
        let w = self.writer();
        let mut pending = false;
        if stale {
            if x.gpu.clear(slot) {
                x.stale_b0.set(slot);
                x.stale_st.set(slot);
            }
            x.tx.clear(slot);
            // V4: the slot's image (if any) dropped (no sweep writes binding
            // 1: nothing to wait for here).
            let _ = self.img_take(&w, x, slot);
            bump(C_X_TAKEN, 1);
            pending = x.take_slot(slot, w.open.serial, |s| self.done(s));
        }
        loop {
            let prev = cell.load(Ordering::Acquire);
            let ser = ref_serial(prev);
            if !pending && (prev == 0 || (ser != w.open.serial && self.done(ser))) {
                if prev != 0
                    && cell
                        .compare_exchange(prev, 0, Ordering::AcqRel, Ordering::Acquire)
                        .is_err()
                {
                    continue;
                }
                if !stale && prev == 0 {
                    return CpuWrite::Plain;
                }
                bump(C_X_TEXEL_FORCE, 1);
                return CpuWrite::Force;
            }
            let words = [lo as u32, (lo >> 32) as u32, hi as u32, (hi >> 32) as u32];
            let new = match w.reserve(2) {
                Some(idx) => {
                    self.put(
                        idx,
                        [
                            (slot & SLOT_MASK) | crate::desc::xlat::OP_TEXEL << TYPE_SHIFT,
                            words[0],
                            words[1],
                            words[2],
                        ],
                    );
                    self.put(idx + 1, [OP_PAYLOAD << TYPE_SHIFT, words[3], 0, 0]);
                    opref(w.open.serial, REF_LITERAL, idx)
                }
                None => {
                    let mut ov = w.open.tx_overflow.lock().unwrap_or_else(|e| e.into_inner());
                    ov.push((slot, words));
                    bump(C_X_TEXEL_OVERFLOW, 1);
                    opref(w.open.serial, REF_OVERFLOW, ov.len() - 1)
                }
            };
            if cell
                .compare_exchange(prev, new, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                if ser == w.open.serial {
                    w.cancel_texel(prev);
                }
                bump(C_X_TEXEL_OP, 1);
                return CpuWrite::Routed;
            }
            w.cancel_texel(new);
        }
    }

    /// V4: `slot` goes back to the CPU: an image the card may hold there is
    /// dropped in the prelude of the open batch (its state cleared, binding 2
    /// back to the image null: the CPU's image shadow). True while a batch
    /// the card has not finished may still write the slot outside its
    /// group's runs (a sweep before the drop): a CPU write of binding 0 or
    /// binding 2 then goes behind it, as an op.
    fn img_take(&self, w: &Writer<'_>, x: &crate::desc::xlat::XCore, slot: u32) -> bool {
        let Some(cell) = x.img_at.get(slot as usize) else {
            return false;
        };
        if x.img.clear(slot) {
            x.push_img(crate::desc::xlat::ImgOp::Drop { slot }, false);
            cell.store(w.open.serial << 32, Ordering::Release);
            bump(C_X_IMG_DROPS, 1);
            return true;
        }
        let v = cell.load(Ordering::Acquire);
        if v == 0 {
            return false;
        }
        if self.done(v >> 32) {
            let _ = cell.compare_exchange(v, 0, Ordering::AcqRel, Ordering::Acquire);
            return false;
        }
        true
    }

    /// V4 (true Architecture A): a CPU write of `slot`'s binding 2 (the image
    /// array; `lo`, `hi` its 16 bytes), as [`Core::cpu_write_texel`] for
    /// binding 1: `Plain` (the card never wrote it: the image shadow holds),
    /// `Force` (the card's writes passed: in place) or `Routed` (an IMG op of
    /// the open batch, behind the card's pending writes and the slot's drop).
    /// Always `Plain` without true Architecture A.
    pub fn cpu_write_image(&self, slot: u32, lo: u64, hi: u64) -> CpuWrite {
        let Some(x) = &self.x else {
            return CpuWrite::Plain;
        };
        let Some(cell) = x.i2_at.get(slot as usize) else {
            return CpuWrite::Plain;
        };
        let pend_at = x
            .img_at
            .get(slot as usize)
            .is_some_and(|c| c.load(Ordering::Acquire) != 0);
        let stale = x.img.get(slot) || x.gpu.get(slot);
        if !stale && !pend_at && cell.load(Ordering::Acquire) == 0 {
            return CpuWrite::Plain;
        }
        let w = self.writer();
        let mut pending = self.img_take(&w, x, slot);
        if x.gpu.clear(slot) {
            x.stale_b0.set(slot);
            x.stale_st.set(slot);
            bump(C_X_TAKEN, 1);
            // The group's open run leaves the slot alone from here; one of
            // an earlier batch may still write binding 2 (an image null).
            pending |= x.take_slot(slot, w.open.serial, |s| self.done(s));
        }
        loop {
            let prev = cell.load(Ordering::Acquire);
            let ser = ref_serial(prev);
            if !pending && (prev == 0 || (ser != w.open.serial && self.done(ser))) {
                if prev != 0
                    && cell
                        .compare_exchange(prev, 0, Ordering::AcqRel, Ordering::Acquire)
                        .is_err()
                {
                    continue;
                }
                if !stale && prev == 0 {
                    return CpuWrite::Plain;
                }
                bump(C_X_IMG_FORCE, 1);
                return CpuWrite::Force;
            }
            let words = [lo as u32, (lo >> 32) as u32, hi as u32, (hi >> 32) as u32];
            let new = match w.reserve(2) {
                Some(idx) => {
                    self.put(
                        idx,
                        [
                            (slot & SLOT_MASK) | crate::desc::xlat::OP_IMG << TYPE_SHIFT,
                            words[0],
                            words[1],
                            words[2],
                        ],
                    );
                    self.put(idx + 1, [OP_PAYLOAD << TYPE_SHIFT, words[3], 0, 0]);
                    opref(w.open.serial, REF_LITERAL, idx)
                }
                None => {
                    let mut ov = w.open.im_overflow.lock().unwrap_or_else(|e| e.into_inner());
                    ov.push((slot, words));
                    bump(C_X_IMG_OVERFLOW, 1);
                    opref(w.open.serial, REF_OVERFLOW, ov.len() - 1)
                }
            };
            if cell
                .compare_exchange(prev, new, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                if ser == w.open.serial {
                    w.cancel_img(prev);
                }
                bump(C_X_IMG_OP, 1);
                return CpuWrite::Routed;
            }
            w.cancel_img(new);
        }
    }

    /// Seals the open batch for a release on queue `qi` whose first item
    /// signals `value`; `None` when it holds nothing. The next batch opens.
    pub fn seal(&self, qi: u32, value: u64) -> Option<Sealed> {
        let mut o = self.open.write().unwrap_or_else(|e| e.into_inner());
        let reserved = o.cursor.load(Ordering::Acquire);
        let x_reserved = o.x.cursor.load(Ordering::Acquire);
        let st_overflow_n = o
            .st_overflow
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len();
        let tx_overflow_n = o
            .tx_overflow
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len();
        let im_overflow_n = o
            .im_overflow
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len();
        let img_pending = self.x.as_ref().is_some_and(|x| x.img_pending());
        let overflow = std::mem::take(&mut *o.overflow.lock().unwrap_or_else(|e| e.into_inner()));
        if reserved == 0
            && overflow.is_empty()
            && x_reserved == 0
            && st_overflow_n == 0
            && tx_overflow_n == 0
            && im_overflow_n == 0
            && !img_pending
        {
            return None;
        }
        let mut img = crate::desc::xlat::XImg::default();
        if let Some(x) = &self.x {
            (img.ops, img.sweep) = x.take_img();
        }
        img.overflow =
            std::mem::take(&mut *o.im_overflow.lock().unwrap_or_else(|e| e.into_inner()))
                .into_iter()
                .filter(|e| e.0 != u32::MAX)
                .collect();
        let st_overflow =
            std::mem::take(&mut *o.st_overflow.lock().unwrap_or_else(|e| e.into_inner()));
        let tx_overflow =
            std::mem::take(&mut *o.tx_overflow.lock().unwrap_or_else(|e| e.into_inner()));
        let serial = o.serial;
        let count = reserved.min(o.limit - o.start);
        let slot = &self.batches[serial as usize % BATCH_SLOTS];
        let old = slot.serial.load(Ordering::Acquire);
        if old != 0 {
            let q = slot.qi.load(Ordering::Acquire) as usize;
            self.floor[q.min(2)].fetch_max(slot.value.load(Ordering::Acquire), Ordering::AcqRel);
        }
        slot.qi.store(qi, Ordering::Release);
        slot.value.store(value, Ordering::Release);
        slot.serial.store(serial, Ordering::Release);
        let start = o.start;
        {
            let mut r = self.ring.lock().unwrap_or_else(|e| e.into_inner());
            if count > 0 {
                r.inflight.push_back((serial, start, start + count));
                r.head = start + count;
            }
            self.open_serial.store(serial + 1, Ordering::Release);
            o.serial = serial + 1;
            (o.start, o.limit) = self.region(&mut r);
        }
        o.cursor.store(0, Ordering::Release);
        let runs = match &self.x {
            Some(x) => {
                let s = x.seal(&mut o.x, serial, &|s| self.done(s));
                bump(C_X_RUNS, s.count as u64);
                s
            }
            None => Default::default(),
        };
        bump(C_BATCHES, 1);
        bump(C_ENTRIES, count as u64);
        Some(Sealed {
            serial,
            start,
            count,
            overflow: overflow.into_iter().filter(|e| e.0 != u32::MAX).collect(),
            runs,
            st_overflow: st_overflow
                .into_iter()
                .filter(|e| e.0 != u32::MAX)
                .collect(),
            tx_overflow: tx_overflow
                .into_iter()
                .filter(|e| e.0 != u32::MAX)
                .collect(),
            img,
        })
    }

    /// An open batch with no region and nothing in it looks for room again
    /// (the ring may have drained since it opened).
    pub fn retry_region(&self) {
        let x_full = |o: &Open| {
            self.x.is_some() && o.x.limit <= o.x.start && o.x.cursor.load(Ordering::Acquire) == 0
        };
        {
            let o = self.open.read().unwrap_or_else(|e| e.into_inner());
            if (o.limit > o.start || o.cursor.load(Ordering::Acquire) != 0) && !x_full(&o) {
                return;
            }
        }
        let mut o = self.open.write().unwrap_or_else(|e| e.into_inner());
        if let Some(x) = &self.x
            && x_full(&o)
        {
            x.reopen(&mut o.x, &|s| self.done(s));
        }
        if o.limit > o.start || o.cursor.load(Ordering::Acquire) != 0 {
            return;
        }
        let mut r = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        (o.start, o.limit) = self.region(&mut r);
    }

    /// The open batch's serial (diagnostics).
    pub fn open_serial(&self) -> u64 {
        self.open_serial.load(Ordering::Acquire)
    }

    /// A check sample: `slot` should read `expected` once `op` landed.
    pub fn expect(&self, op: OpRef, slot: u32, expected: [u8; 16]) {
        let mut c = self.checks.lock().unwrap_or_else(|e| e.into_inner());
        if c.len() < 1 << 16 {
            c.push((op, slot, expected));
        }
    }

    /// Checks the samples whose batch passed against `read(slot)`; returns
    /// the mismatches (slot, expected, read), for the log.
    pub fn check(&self, read: impl Fn(u32) -> [u8; 16]) -> Vec<(u32, [u8; 16], [u8; 16])> {
        let samples: Vec<Sample> = {
            let mut c = self.checks.lock().unwrap_or_else(|e| e.into_inner());
            let (ready, keep): (Vec<Sample>, Vec<Sample>) =
                c.drain(..).partition(|s| self.done(ref_serial(s.0)));
            *c = keep;
            ready
        };
        let mut bad = Vec::new();
        let (mut ok, mut skip) = (0u64, 0u64);
        for (op, slot, want) in samples {
            if self.op_of(slot) != op {
                skip += 1;
                continue;
            }
            let got = read(slot);
            if self.op_of(slot) != op {
                skip += 1;
            } else if got == want {
                ok += 1;
            } else {
                bad.push((slot, want, got));
            }
        }
        bump(C_CHECK_OK, ok);
        bump(C_CHECK_SKIP, skip);
        bump(C_CHECK_BAD, bad.len() as u64);
        bad
    }
}

impl Writer<'_> {
    /// Reserves `n` (1 or 2) adjacent entries of the open batch.
    fn reserve(&self, n: usize) -> Option<usize> {
        let o = &*self.open;
        if o.limit <= o.start {
            return None;
        }
        let me = self.core.id;
        let (owner, serial, next, end) = RUN.with(|c| c.get());
        if owner == me && serial == o.serial && next + n <= end {
            RUN.with(|c| c.set((owner, serial, next + n, end)));
            return Some(next);
        }
        let s = o.cursor.fetch_add(CHUNK, Ordering::AcqRel);
        if o.start + s + CHUNK > o.limit {
            bump(C_NO_ROOM, 1);
            return None;
        }
        let at = o.start + s;
        RUN.with(|c| c.set((me, o.serial, at + n, at + CHUNK)));
        Some(at)
    }

    /// Cancels `r` if it is an op of the open batch.
    fn cancel(&self, r: OpRef) {
        if r == 0 || ref_serial(r) != self.open.serial {
            return;
        }
        let idx = ref_idx(r);
        match ref_kind(r) {
            REF_SINGLE => self.core.put(idx, [0; 4]),
            REF_LITERAL => {
                self.core.put(idx, [0; 4]);
                self.core.put(idx + 1, [0; 4]);
            }
            _ => {
                let mut ov = self.open.overflow.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(e) = ov.get_mut(idx) {
                    e.0 = u32::MAX;
                }
            }
        }
    }

    /// Cancels STRIDE op `r` if it is one of the open batch.
    fn cancel_stride(&self, r: OpRef) {
        if r == 0 || ref_serial(r) != self.open.serial {
            return;
        }
        let idx = ref_idx(r);
        match ref_kind(r) {
            REF_SINGLE => self.core.put(idx, [0; 4]),
            _ => {
                let mut ov = self
                    .open
                    .st_overflow
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                if let Some(e) = ov.get_mut(idx) {
                    e.0 = u32::MAX;
                }
            }
        }
    }

    /// V3: cancels TEXEL op `r` if it is one of the open batch.
    fn cancel_texel(&self, r: OpRef) {
        if r == 0 || ref_serial(r) != self.open.serial {
            return;
        }
        let idx = ref_idx(r);
        match ref_kind(r) {
            REF_LITERAL => {
                self.core.put(idx, [0; 4]);
                self.core.put(idx + 1, [0; 4]);
            }
            _ => {
                let mut ov = self
                    .open
                    .tx_overflow
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                if let Some(e) = ov.get_mut(idx) {
                    e.0 = u32::MAX;
                }
            }
        }
    }

    /// V4: cancels IMG op `r` if it is one of the open batch.
    fn cancel_img(&self, r: OpRef) {
        if r == 0 || ref_serial(r) != self.open.serial {
            return;
        }
        let idx = ref_idx(r);
        match ref_kind(r) {
            REF_LITERAL => {
                self.core.put(idx, [0; 4]);
                self.core.put(idx + 1, [0; 4]);
            }
            _ => {
                let mut ov = self
                    .open
                    .im_overflow
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                if let Some(e) = ov.get_mut(idx) {
                    e.0 = u32::MAX;
                }
            }
        }
    }

    /// The open batch's serial.
    pub fn serial(&self) -> u64 {
        self.open.serial
    }

    /// True Architecture A: a run of the open batch for group `g`, slots
    /// `[lo, hi)` ([`crate::desc::xlat::XCore::stage`]); `None` without it
    /// or without room.
    pub fn stage(&self, g: u32, lo: u32, hi: u32) -> Option<crate::desc::xlat::Run<'_>> {
        let r = self
            .core
            .x
            .as_ref()?
            .stage(&self.open.x, self.open.serial, g, lo, hi);
        if r.is_none() {
            bump(C_X_NO_ROOM, 1);
        }
        r
    }

    /// True Architecture A: `slot` (the CPU's, its CPU state plain) becomes
    /// the card's: its shadows go stale, and a CPU write of it made in this
    /// batch is cancelled (the run that takes it is newer). The caller seeds
    /// the slot in its run. True when a CPU write of binding 1 was cancelled
    /// (V3: the caller seeds the slot as maybe holding a texel descriptor, so
    /// the card writes binding 1 whatever the record).
    pub fn claim(&self, slot: u32) -> bool {
        let Some(x) = &self.core.x else { return false };
        x.gpu.set(slot);
        x.stale_b0.clear(slot);
        x.stale_st.clear(slot);
        if let Some(cell) = self.core.op_at.get(slot as usize) {
            let prev = cell.swap(0, Ordering::AcqRel);
            // An op of a sealed batch still lands first (queue order).
            self.cancel(prev);
        }
        if let Some(cell) = x.st_at.get(slot as usize) {
            let prev = cell.swap(0, Ordering::AcqRel);
            self.cancel_stride(prev);
        }
        let mut texel = false;
        if let Some(cell) = x.tx_at.get(slot as usize) {
            let prev = cell.swap(0, Ordering::AcqRel);
            texel = prev != 0 && ref_serial(prev) == self.open.serial;
            self.cancel_texel(prev);
        }
        // V4: an IMG op of the slot is not cancelled: the caller hands over
        // no slot whose IMG op or drop the card has not finished
        // (`XCore::img_busy`; the ops run after the translate).
        bump(C_X_CLAIMS, 1);
        texel
    }

    /// True Architecture A: card slot `slot` goes back to the CPU (its record
    /// needs the CPU path); the caller masks it in its run. V4: an image the
    /// card may hold there is dropped in this batch's prelude.
    pub fn release(&self, slot: u32) -> bool {
        let Some(x) = &self.core.x else { return false };
        let _ = self.core.img_take(self, x, slot);
        if x.gpu.clear(slot) {
            x.stale_b0.set(slot);
            x.stale_st.set(slot);
            true
        } else {
            false
        }
    }

    /// V4: the slot's image goes to the card in this batch (a DF_IMG record
    /// in its group's run): a later CPU write of binding 0 or binding 2 goes
    /// behind the card's, and taking it back drops it in queue order.
    pub fn give_img(&self, slot: u32) {
        if let Some(x) = &self.core.x {
            x.img.set(slot);
        }
    }

    /// Whether the batch `serial` names is done (dictionary ways).
    pub fn done(&self, serial: u64) -> bool {
        self.core.done(serial)
    }

    /// Makes `new` `slot`'s last op, cancelling the one it replaces in
    /// this batch.
    fn link(&self, slot: u32, new: OpRef) {
        let cell = &self.core.op_at[slot as usize];
        let mut prev = cell.load(Ordering::Acquire);
        loop {
            match cell.compare_exchange_weak(prev, new, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => break,
                Err(p) => prev = p,
            }
        }
        self.cancel(prev);
    }

    fn push(&self, slot: u32, w: [u32; 4]) -> Option<OpRef> {
        if slot as usize >= self.core.op_at.len() {
            return None;
        }
        let idx = self.reserve(1)?;
        self.core.put(idx, w);
        let r = opref(self.open.serial, REF_SINGLE, idx);
        self.link(slot, r);
        Some(r)
    }

    /// A translate op for `slot`; `None`: no room (the CPU path writes it).
    pub fn translate(&self, slot: u32, address: u64, len: u32) -> Option<OpRef> {
        let r = self.push(slot, op_translate(slot, address, len));
        if r.is_some() {
            bump(C_TRANSLATE, 1);
        }
        r
    }

    /// A null op for `slot` (`kind`: `NullKind` index).
    pub fn null(&self, slot: u32, kind: u32) -> Option<OpRef> {
        let r = self.push(slot, op_null(slot, kind));
        if r.is_some() {
            bump(C_NULL, 1);
        }
        r
    }
}

// ---- Vulkan ----------------------------------------------------------------

/// The program's push constants (`gpu_desc.hlsl`'s `Push`).
#[repr(C)]
#[derive(Clone, Copy)]
struct Push {
    ops: u64,
    pages: u64,
    heap: u64,
    nulls: u64,
    lo_mask: [u32; 2],
    hi_mask: [u32; 2],
    count: u32,
    len_sub: u32,
    storage_null: u32,
    spare: u32,
}

/// The card side: the ring, the page table, the nulls and the program.
pub struct GpuDesc {
    pub core: Core,
    pub pages: PageTable,
    device: ash::Device,
    sems: [vk::Semaphore; 3],
    ring: Buf,
    table: Buf,
    nulls: Buf,
    heap_buffer: vk::Buffer,
    /// Binding 0's first byte on the card, and in the buffer.
    heap_at: u64,
    heap_base: u64,
    packing: Packing,
    storage_null: u32,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    /// True Architecture A's card side (`VICTORY_VK_GPU_DESC_XLAT`): its
    /// program runs the batch's ops too.
    pub xlat: Option<crate::desc::xlat::XlatGpu>,
    /// H25 (`VICTORY_VK_CARD_TIME`): the card time of each prelude's view
    /// heap writes ([`GpuDesc::record`]), reported as its own line.
    clock: Option<Mutex<crate::list::card_time::PreludeClock>>,
}

fn mapped_zeroed(dev: &Device, size: u64) -> Result<Buf> {
    let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER;
    let buf = dev
        .buffer(size, usage, host | vk::MemoryPropertyFlags::HOST_CACHED)
        .or_else(|_| dev.buffer(size, usage, host))
        .map_err(Error::Other)?;
    // SAFETY: mapped, `size` bytes, ours.
    unsafe { std::ptr::write_bytes(buf.mapped, 0, size as usize) };
    Ok(buf)
}

/// On unless `VICTORY_VK_PRELUDE_BARRIER_OPT=0`: narrow the `PRELUDE_DESC`
/// pre-barrier and post-barrier in [`GpuDesc::record`] from `ALL_COMMANDS`
/// (`MEMORY_READ | MEMORY_WRITE`) to the exact stages and accesses the
/// descriptor heap/ring/xlat pipeline actually uses, avoiding full ROP
/// color/depth cache flushes on every prelude on the graphics queue.
#[inline]
pub fn prelude_barrier_opt_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_VK_PRELUDE_BARRIER_OPT").as_deref() != Ok("0");
        tracing::info!(
            on,
            "vk VICTORY_VK_PRELUDE_BARRIER_OPT (narrow PRELUDE_DESC pre/post barriers)"
        );
        on
    })
}

/// Pre-barrier for [`GpuDesc::record`]: orders prior reads/writes of the
/// descriptor buffer, staging ring, strides table, and xlat buffers before
/// the prelude's compute dispatches and transfers.
///
/// When `opt` is true, avoids `ALL_COMMANDS` and `MEMORY_READ | MEMORY_WRITE`:
/// prior graphics shaders only *read* the descriptor buffer (`ALL_GRAPHICS`
/// execution dependency covers WAR without flushing color/depth ROP caches),
/// and prior writes to the heap/strides/xlat/ring buffers are from
/// `COMPUTE_SHADER` (`SHADER_STORAGE_WRITE`) or `ALL_TRANSFER`
/// (`TRANSFER_WRITE`). Host writes to the staging ring are ordered by
/// `vkQueueSubmit`.
#[inline]
pub(crate) fn prelude_pre_barrier(
    opt: bool,
) -> (
    vk::PipelineStageFlags2,
    vk::AccessFlags2,
    vk::PipelineStageFlags2,
    vk::AccessFlags2,
) {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    if opt {
        (
            S::ALL_GRAPHICS | S::COMPUTE_SHADER | S::ALL_TRANSFER,
            A::SHADER_STORAGE_WRITE | A::TRANSFER_WRITE,
            S::COMPUTE_SHADER | S::ALL_TRANSFER,
            A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE | A::TRANSFER_READ | A::TRANSFER_WRITE,
        )
    } else {
        (
            S::ALL_COMMANDS,
            A::MEMORY_READ | A::MEMORY_WRITE,
            S::COMPUTE_SHADER | S::ALL_TRANSFER,
            A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE | A::TRANSFER_WRITE,
        )
    }
}

/// Post-barrier for [`GpuDesc::record`]: publishes newly written descriptors,
/// strides, and cleared ring/stats to subsequent graphics/compute shaders,
/// transfers, and host readers without a generic `ALL_COMMANDS` /
/// `MEMORY_READ` stall.
#[inline]
pub(crate) fn prelude_post_barrier(
    opt: bool,
) -> (
    vk::PipelineStageFlags2,
    vk::AccessFlags2,
    vk::PipelineStageFlags2,
    vk::AccessFlags2,
) {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    if opt {
        (
            S::COMPUTE_SHADER | S::ALL_TRANSFER,
            A::SHADER_STORAGE_WRITE | A::TRANSFER_WRITE,
            S::ALL_GRAPHICS | S::COMPUTE_SHADER | S::ALL_TRANSFER | S::HOST,
            A::DESCRIPTOR_BUFFER_READ_EXT
                | A::SHADER_STORAGE_READ
                | A::SHADER_READ
                | A::TRANSFER_READ
                | A::TRANSFER_WRITE
                | A::HOST_READ
                | A::HOST_WRITE,
        )
    } else {
        (
            S::COMPUTE_SHADER | S::ALL_TRANSFER,
            A::SHADER_STORAGE_WRITE | A::TRANSFER_WRITE,
            S::ALL_COMMANDS | S::HOST,
            A::MEMORY_READ
                | A::DESCRIPTOR_BUFFER_READ_EXT
                | A::SHADER_READ
                | A::HOST_READ
                | A::HOST_WRITE,
        )
    }
}

impl GpuDesc {
    /// Made by `Heap::enable_gpu_desc`: `heap_buffer` and `heap_at`
    /// (binding 0 on the card), `heap_base` (in the buffer), `slots`, the
    /// verified packing, the six nulls, and the submitter's timelines.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dev: &Device,
        heap_buffer: vk::Buffer,
        heap_at: u64,
        heap_base: u64,
        slots: u32,
        packing: Packing,
        nulls: &[[u8; 16]; 6],
        storage_null: u32,
        sems: [vk::Semaphore; 3],
        xlat: Option<&crate::desc::xlat::XlatSetup>,
    ) -> Result<GpuDesc> {
        let d = &dev.device;
        let xg = match xlat {
            Some(s) => Some(crate::desc::xlat::XlatGpu::new(dev, s)?),
            None => None,
        };
        // The host only publishes/cancels entries with stores. The compute
        // pass consumes and clears them. PageTable is unused by Arch A.
        let bytes = (RING_ENTRIES * 16) as u64;
        let ring = match dev.shader_input(bytes, "desc_ops").map_or_else(
            || mapped_zeroed(dev, bytes),
            |b| {
                // SAFETY: fresh coherent mapping of the entire ring.
                unsafe { std::ptr::write_bytes(b.mapped, 0, bytes as usize) };
                Ok(b)
            },
        ) {
            Ok(r) => r,
            Err(e) => {
                if let Some(x) = &xg {
                    x.destroy(dev);
                }
                return Err(e);
            }
        };
        let table = match mapped_zeroed(dev, (PAGE_ENTRIES * 8) as u64) {
            Ok(t) => t,
            Err(e) => {
                dev.free(&ring);
                return Err(e);
            }
        };
        let nulls_buf = match mapped_zeroed(dev, 6 * 16) {
            Ok(n) => n,
            Err(e) => {
                dev.free(&ring);
                dev.free(&table);
                return Err(e);
            }
        };
        let free = |e: Error| {
            dev.free(&ring);
            dev.free(&table);
            dev.free(&nulls_buf);
            if let Some(x) = &xg {
                x.destroy(dev);
            }
            e
        };
        for (i, n) in nulls.iter().enumerate() {
            // SAFETY: mapped, 96 bytes.
            unsafe { std::ptr::copy_nonoverlapping(n.as_ptr(), nulls_buf.mapped.add(i * 16), 16) };
        }
        // SAFETY: valid create info; the words are SPIR-V (`spv`).
        let module = unsafe {
            d.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(&spv::SPIRV),
                None,
            )
        }
        .map_err(|r| free(Error::vk("vkCreateShaderModule (gpu desc)", r)))?;
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(std::mem::size_of::<Push>() as u32)];
        // SAFETY: valid create info.
        let layout = unsafe {
            d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push),
                None,
            )
        };
        let layout = match layout {
            Ok(l) => l,
            Err(r) => {
                // SAFETY: made above, unused.
                unsafe { d.destroy_shader_module(module, None) };
                return Err(free(Error::vk("vkCreatePipelineLayout (gpu desc)", r)));
            }
        };
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let mut ci = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout)];
        // Not robust (the program bounds its own reads). The chain is added
        // on the stage: only the create call below reads it, while `rob`
        // is alive.
        let mut rob = crate::shader::pipeline::robustness(false);
        ci[0].stage.p_next = crate::shader::pipeline::robustness_p_next(&mut rob);
        // SAFETY: valid create info.
        let made = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &ci, None) };
        // SAFETY: the module is not needed after pipeline creation.
        unsafe { d.destroy_shader_module(module, None) };
        let pipeline = match made {
            Ok(p) => p[0],
            Err((_, r)) => {
                // SAFETY: made above, unused.
                unsafe { d.destroy_pipeline_layout(layout, None) };
                return Err(free(Error::vk("vkCreateComputePipelines (gpu desc)", r)));
            }
        };
        // SAFETY: the ring is mapped, zeroed, 16-aligned (a mapping), and
        // lives as long as `self`; the table likewise.
        let mut core = unsafe {
            Core::with_xlat(
                ring.mapped.cast::<u32>(),
                RING_ENTRIES,
                slots,
                xg.as_ref().map(|x| x.stage.mapped),
            )
        };
        if xg.as_ref().is_some_and(|x| x.cache_stage) {
            core.x.as_mut().unwrap().cache_stage();
        }
        // SAFETY: as above.
        let pages = unsafe { PageTable::new(table.mapped.cast::<u64>()) };
        Ok(GpuDesc {
            core,
            pages,
            device: d.clone(),
            sems,
            ring,
            table,
            nulls: nulls_buf,
            heap_buffer,
            heap_at,
            heap_base,
            packing,
            storage_null,
            layout,
            pipeline,
            xlat: xg,
            clock: crate::list::card_time::on()
                .then(|| {
                    crate::list::card_time::PreludeClock::new(
                        d,
                        crate::list::card_time::PRELUDE_DESC,
                        f64::from(dev.props.limits.timestamp_period),
                    )
                })
                .flatten()
                .map(Mutex::new),
        })
    }

    /// Whether this is true Architecture A's writer (B4's page path is off).
    pub fn is_xlat(&self) -> bool {
        self.xlat.is_some()
    }

    /// The packing the program does.
    pub fn packing(&self) -> Packing {
        self.packing
    }

    /// Reads the timelines (no wait) into the core.
    pub fn refresh_done(&self) {
        let mut done = [0u64; 3];
        for (v, &s) in done.iter_mut().zip(&self.sems) {
            if s != vk::Semaphore::null() {
                // SAFETY: the submitter's semaphore, alive while the backend is.
                *v = unsafe { self.device.get_semaphore_counter_value(s) }.unwrap_or(0);
            }
        }
        self.core.set_done(done);
    }

    /// The page table's generation for `table` ([`PageTable::sync_gen`]),
    /// re-checked while no page of a sync is between its readiness check and
    /// its push (the open batch's write lock, held for the re-check: pages
    /// take microseconds, and the caller holds no [`Writer`]): an op is never
    /// pushed on a readiness answer of an older table. 0: use the CPU path.
    pub fn sync_gen(&self, table: &Arc<AddrTable>) -> usize {
        let want = Arc::as_ptr(table) as usize;
        if self.pages.generation() == want {
            return want;
        }
        let _w = self.core.open.write().unwrap_or_else(|e| e.into_inner());
        self.pages.sync_gen(table)
    }

    /// Seals the open batch and records it into `cb` (the release prelude on
    /// queue `qi`, whose first item signals `value`). True if anything was
    /// recorded (the caller sets `Prepared::wrote`).
    pub fn record(&self, cb: vk::CommandBuffer, qi: u32, value: u64) -> bool {
        // Only the title's graphics and compute queues run the program.
        if qi > 1 || value == 0 {
            return false;
        }
        self.refresh_done();
        // A batch that opened on a full ring takes the room freed since.
        self.core.retry_region();
        let Some(s) = self.core.seal(qi, value) else {
            return false;
        };
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        let d = &self.device;
        // H25: the span's card time (`VICTORY_VK_CARD_TIME`), its barriers
        // included.
        let timed = self.clock.as_ref().and_then(|c| {
            c.lock()
                .unwrap_or_else(|e| e.into_inner())
                .begin(d, cb)
                .map(|pair| (c, pair))
        });
        let barrier = |src: (S, A), dst: (S, A)| {
            let m = [vk::MemoryBarrier2::default()
                .src_stage_mask(src.0)
                .src_access_mask(src.1)
                .dst_stage_mask(dst.0)
                .dst_access_mask(dst.1)];
            // SAFETY: `cb` is recording (the caller's contract).
            unsafe {
                d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&m))
            };
        };
        // Everything before on the queue (reads of the heap, the ring
        // DMA), before the program writes the heap.
        let (pss, psa, pds, pda) = prelude_pre_barrier(prelude_barrier_opt_on());
        barrier((pss, psa), (pds, pda));
        if let Some(x) = &self.xlat {
            // True Architecture A: the staged runs, then the ops (the CPU's
            // own writes behind pending card writes; never of a slot a run of
            // this batch writes), with one program.
            x.record(
                cb,
                s.serial,
                s.runs,
                self.ring.address + (s.start as u64) * 16,
                s.count,
                &s.st_overflow,
                &s.tx_overflow,
                &s.img,
            );
        } else if s.count > 0 {
            let p = Push {
                ops: self.ring.address + (s.start as u64) * 16,
                pages: self.table.address,
                heap: self.heap_at,
                nulls: self.nulls.address,
                lo_mask: [
                    self.packing.lo_mask as u32,
                    (self.packing.lo_mask >> 32) as u32,
                ],
                hi_mask: [
                    self.packing.hi_mask as u32,
                    (self.packing.hi_mask >> 32) as u32,
                ],
                count: s.count as u32,
                len_sub: self.packing.len_sub as u32,
                storage_null: self.storage_null,
                spare: 0,
            };
            // SAFETY: `Push` is plain data.
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    (&p as *const Push).cast::<u8>(),
                    std::mem::size_of::<Push>(),
                )
            };
            // SAFETY: `cb` is recording outside a render pass; the pipeline
            // and layout are ours; the buffers live as long as the backend.
            unsafe {
                d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipeline);
                d.cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::COMPUTE, 0, bytes);
                d.cmd_dispatch(cb, (s.count as u32).div_ceil(64), 1, 1);
            }
        }
        if !s.overflow.is_empty() {
            barrier(
                (S::COMPUTE_SHADER, A::SHADER_STORAGE_WRITE),
                (S::ALL_TRANSFER, A::TRANSFER_WRITE),
            );
            for (slot, w) in &s.overflow {
                let at = self.heap_base + u64::from(*slot) * 16;
                // SAFETY: the heap has TRANSFER_DST; 16 bytes, 4-aligned;
                // outside a render pass.
                unsafe { d.cmd_update_buffer(cb, self.heap_buffer, at, &words_bytes(*w)) };
            }
        }
        // The heap's new descriptors before every later command reads them;
        // the cleared ring before the host reuses it.
        let (qss, qsa, qds, qda) = prelude_post_barrier(prelude_barrier_opt_on());
        barrier((qss, qsa), (qds, qda));
        if let Some((c, pair)) = timed {
            c.lock().unwrap_or_else(|e| e.into_inner()).end(d, cb, pair);
        }
        true
    }

    /// Frees the objects (no work may use them any more).
    pub fn destroy(&self, dev: &Device) {
        // SAFETY: the caller's contract.
        unsafe {
            dev.device.destroy_pipeline(self.pipeline, None);
            dev.device.destroy_pipeline_layout(self.layout, None);
        }
        dev.free(&self.ring);
        dev.free(&self.table);
        dev.free(&self.nulls);
        if let Some(x) = &self.xlat {
            x.destroy(dev);
        }
        if let Some(c) = &self.clock {
            c.lock()
                .unwrap_or_else(|e| e.into_inner())
                .destroy(&dev.device);
        }
    }
}

// ---- tests -----------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const NULLS: [[u8; 16]; 6] = [
        [0xff, 0xff, 0xff, 0xff, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0xfe; 16],
        [0; 16],
        [0; 16],
        [7; 16],
        [9; 16],
    ];

    /// The packing NVIDIA's probe found (FastBufDesc shape: a high mask in
    /// the top word, a length minus one).
    const PK: Packing = Packing {
        lo_mask: 0,
        hi_mask: 0x0100_0000_0000_0000,
        len_sub: 1,
    };

    struct Mem {
        mem: Vec<u32>,
    }

    impl Mem {
        fn new(entries: usize) -> Mem {
            Mem {
                mem: vec![0; entries * 4],
            }
        }
    }

    fn core(ring: &mut Mem, slots: u32) -> Core {
        let n = ring.mem.len() / 4;
        // SAFETY: the vec outlives the core in every test (declared first).
        unsafe { Core::new(ring.mem.as_mut_ptr(), n, slots) }
    }

    fn ops_of(c: &Core, s: &Sealed) -> Vec<[u32; 4]> {
        (s.start..s.start + s.count).map(|i| c.entry(i)).collect()
    }

    /// Runs a sealed batch the way the program does, on `heap` (16 bytes a
    /// slot), and clears its entries; then its overflow literals.
    fn run(c: &Core, s: &Sealed, page: &dyn Fn(u64) -> u64, heap: &mut [[u8; 16]]) {
        let ops = ops_of(c, s);
        for i in 0..ops.len() {
            if let Some((slot, bytes)) = model_op(&ops, i, page, PK, &NULLS, 5) {
                heap[slot as usize] = bytes;
            }
        }
        c.clear(s.start, s.count);
        for (slot, w) in &s.overflow {
            heap[*slot as usize] = words_bytes(*w);
        }
    }

    #[test]
    fn vk_cpu_gpu_desc_spirv_is_from_this_hlsl() {
        let fnv = |src: &[u8]| {
            let mut h = 0xcbf2_9ce4_8422_2325_u64;
            for &b in src.iter().filter(|&&b| b != b'\r') {
                h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
            }
            h
        };
        assert_eq!(
            fnv(include_bytes!("gpu_desc.hlsl")),
            spv::HLSL_HASH,
            "gpu_desc_spv.rs is stale: recompile gpu_desc.hlsl"
        );
        assert_eq!(spv::SPIRV[0], 0x0723_0203);
    }

    #[test]
    fn vk_cpu_gpu_desc_push_constants_match_the_program() {
        // gpu_desc.hlsl's Push: four u64, two uint2, four uint.
        assert_eq!(std::mem::size_of::<Push>(), 64);
        assert_eq!(std::mem::offset_of!(Push, lo_mask), 32);
        assert_eq!(std::mem::offset_of!(Push, count), 48);
        assert_eq!(std::mem::offset_of!(Push, storage_null), 56);
    }

    #[test]
    fn vk_cpu_gpu_desc_translate_is_the_cpu_packing_bit_for_bit() {
        // A page table with two contiguous pages at 0x10_0000_0000 and one
        // lone page.
        let page = |p: u64| match p {
            0x40 => 0x10_0000_0000,
            0x41 => 0x10_0001_0000,
            0x50 => 0x22_0000_0000,
            0x51 => 0x77_0000_0000,
            _ => 0,
        };
        let cases: [(u64, u32, Option<u64>); 6] = [
            (0x40_0010, 0x100, Some(0x10_0000_0010)),
            (0x40_fff0, 0x40, Some(0x10_0000_fff0)), // spans 0x40..0x41
            (0x50_0100, 0x80, Some(0x22_0000_0100)),
            (0x50_ff00, 0x200, None), // 0x51 is not contiguous
            (0x60_0000, 0x10, None),  // unpublished
            (0x40_0000, 0, None),
        ];
        for (address, len, card) in cases {
            let ops = [op_translate(17, address, len)];
            let (slot, bytes) = model_op(&ops, 0, &page, PK, &NULLS, 5).unwrap();
            assert_eq!(slot, 17);
            let want = match card {
                Some(c) => PK.pack(c, u64::from(len)).unwrap(),
                None => NULLS[5],
            };
            assert_eq!(bytes, want, "{address:#x} + {len:#x}");
        }
        // The packing is FastBufDesc's: lo = address | mask, hi = len - sub
        // under the high mask.
        let b = PK.pack(0x12_3456_7890, 0x1000).unwrap();
        assert_eq!(
            u64::from_le_bytes(b[..8].try_into().unwrap()),
            0x12_3456_7890
        );
        assert_eq!(
            u64::from_le_bytes(b[8..].try_into().unwrap()),
            0x0100_0000_0000_0fff
        );
    }

    #[test]
    fn vk_cpu_gpu_desc_nulls_and_literals_write_their_bytes() {
        let lo = 0x1122_3344_5566_7788u64;
        let hi = 0x99aa_bbcc_ddee_ff00u64;
        let [a, b] = op_literal(3, lo, hi);
        let ops = [op_null(9, 4), a, b];
        let never = |_: u64| 0;
        assert_eq!(
            model_op(&ops, 0, &never, PK, &NULLS, 5),
            Some((9, NULLS[4]))
        );
        let mut want = [0u8; 16];
        want[..8].copy_from_slice(&lo.to_le_bytes());
        want[8..].copy_from_slice(&hi.to_le_bytes());
        assert_eq!(model_op(&ops, 1, &never, PK, &NULLS, 5), Some((3, want)));
        assert_eq!(model_op(&ops, 2, &never, PK, &NULLS, 5), None);
        assert_eq!(model_op(&[[0; 4]], 0, &never, PK, &NULLS, 5), None);
    }

    #[test]
    fn vk_cpu_gpu_desc_a_slot_has_one_live_op_a_batch_and_the_last_wins() {
        let mut ring = Mem::new(1 << 14);
        let c = core(&mut ring, 64);
        let page = |p: u64| if p == 1 { 0x9_0000_0000 } else { 0 };
        let mut heap = vec![[0u8; 16]; 64];
        {
            let w = c.writer();
            w.translate(5, 0x1_0000, 0x40).unwrap();
            w.translate(5, 0x1_0100, 0x40).unwrap();
            w.null(6, 4).unwrap();
            w.translate(6, 0x1_0200, 0x10).unwrap();
        }
        let s = c.seal(0, 10).unwrap();
        run(&c, &s, &page, &mut heap);
        assert_eq!(heap[5], PK.pack(0x9_0000_0100, 0x40).unwrap());
        assert_eq!(heap[6], PK.pack(0x9_0000_0200, 0x10).unwrap());
        // The program cleared what it read.
        assert!((s.start..s.start + s.count).all(|i| c.entry(i) == [0; 4]));
        // Nothing open: nothing to seal.
        assert!(c.seal(0, 11).is_none());
    }

    #[test]
    fn vk_cpu_gpu_desc_cpu_writes_wait_their_turn_behind_pending_card_writes() {
        let mut ring = Mem::new(1 << 14);
        let c = core(&mut ring, 64);
        let page = |p: u64| if p == 1 { 0x9_0000_0000 } else { 0 };
        let mut heap = vec![[0u8; 16]; 64];
        // A slot no card write touched: the plain path.
        assert_eq!(c.cpu_write(1, 1, 2), CpuWrite::Plain);
        // Batch 1: slot 5 translated, sealed on queue 0 at value 10.
        c.writer().translate(5, 0x1_0000, 0x40).unwrap();
        let s1 = c.seal(0, 10).unwrap();
        assert!(c.owned(5));
        // Not passed: a CPU write is routed into batch 2 (a literal).
        assert_eq!(c.cpu_write(5, 0xaa, 0xbb), CpuWrite::Routed);
        // And a second one replaces it (one live op).
        assert_eq!(c.cpu_write(5, 0xcc, 0xdd), CpuWrite::Routed);
        let s2 = c.seal(1, 3).unwrap();
        // The card runs them in queue order.
        run(&c, &s1, &page, &mut heap);
        run(&c, &s2, &page, &mut heap);
        let mut want = [0u8; 16];
        want[..8].copy_from_slice(&0xccu64.to_le_bytes());
        want[8..].copy_from_slice(&0xddu64.to_le_bytes());
        assert_eq!(heap[5], want);
        // Batch 2 (queue 1, value 3) passes: the slot is the CPU's again,
        // and its first write refreshes the stale shadow.
        c.set_done([10, 3, 0]);
        assert_eq!(c.cpu_write(5, 1, 1), CpuWrite::Force);
        assert!(!c.owned(5));
        assert_eq!(c.cpu_write(5, 1, 1), CpuWrite::Plain);
    }

    #[test]
    fn vk_cpu_gpu_desc_a_translate_after_a_literal_in_one_batch_wins() {
        let mut ring = Mem::new(1 << 14);
        let c = core(&mut ring, 64);
        let page = |p: u64| if p == 1 { 0x9_0000_0000 } else { 0 };
        let mut heap = vec![[0u8; 16]; 64];
        c.writer().translate(7, 0x1_0000, 0x40).unwrap();
        let s1 = c.seal(0, 10).unwrap();
        assert_eq!(c.cpu_write(7, 0xaa, 0xbb), CpuWrite::Routed);
        c.writer().translate(7, 0x1_0400, 0x20).unwrap();
        let s2 = c.seal(0, 11).unwrap();
        run(&c, &s1, &page, &mut heap);
        run(&c, &s2, &page, &mut heap);
        assert_eq!(heap[7], PK.pack(0x9_0000_0400, 0x20).unwrap());
    }

    #[test]
    fn vk_cpu_gpu_desc_a_full_ring_falls_back_and_routes_through_the_overflow() {
        // Room for exactly one region of MIN_REGION entries.
        let mut ring = Mem::new(MIN_REGION);
        let c = core(&mut ring, 8);
        let page = |p: u64| if p == 1 { 0x9_0000_0000 } else { 0 };
        let mut heap = vec![[0u8; 16]; 8];
        c.writer().translate(2, 0x1_0000, 0x40).unwrap();
        let s1 = c.seal(0, 10).unwrap();
        // The ring is held by batch 1 (not passed): no room for batch 2.
        assert!(c.writer().translate(3, 0x1_0000, 0x40).is_none());
        // A CPU write behind batch 1's pending op goes to the overflow.
        assert_eq!(c.cpu_write(2, 0x55, 0x66), CpuWrite::Routed);
        let s2 = c.seal(0, 11).unwrap();
        assert_eq!(s2.count, 0);
        assert_eq!(s2.overflow.len(), 1);
        run(&c, &s1, &page, &mut heap);
        run(&c, &s2, &page, &mut heap);
        assert_eq!(u64::from_le_bytes(heap[2][..8].try_into().unwrap()), 0x55);
        // Batch 1 passed: the ring is free again.
        c.set_done([10, 0, 0]);
        c.retry_region();
        assert!(c.writer().translate(3, 0x1_0000, 0x40).is_some());
    }

    #[test]
    fn vk_cpu_xlat_binding_1_writes_go_behind_the_cards_and_a_claim_cancels_them() {
        use crate::desc::xlat::{self as xl, GROUP_SLOTS, OP_TEXEL};
        // V3: the CPU's write of binding 1 of a slot whose binding 1 the
        // card may have written (`tx`) is a TEXEL op while a run of its group
        // may still write it, the slot masked in the open batch's run; a
        // claim of the slot in the same batch cancels the op (and says so,
        // for the seed); once the card's writes passed: in place.
        let mut ring = Mem::new(MIN_REGION * 4);
        let n = ring.mem.len() / 4;
        let mut stage = vec![0u128; xl::STAGE_RUNS * xl::RUN_BYTES / 16];
        // SAFETY: both outlive the core (declared first).
        let c = unsafe {
            Core::with_xlat(
                ring.mem.as_mut_ptr(),
                n,
                1024,
                Some(stage.as_mut_ptr().cast::<u8>()),
            )
        };
        let x = c.x.as_ref().unwrap();
        let slot = 2 * GROUP_SLOTS + 3;
        // Never the card's: the usual write.
        assert_eq!(c.cpu_write_texel(7, 1, 2), CpuWrite::Plain);
        // The card's (staged in the open batch, binding 1 maybe written).
        {
            let w = c.writer();
            let run = w.stage(2, 0, 8).unwrap();
            assert!(!w.claim(slot));
            run.seed(3, true, false);
        }
        x.tx.set(slot);
        assert_eq!(c.cpu_write_texel(slot, 0x11, 0x22), CpuWrite::Routed);
        assert!(!x.tx.get(slot) && !x.gpu.get(slot), "the CPU's now");
        assert!(x.stale_b0.get(slot) && x.stale_st.get(slot));
        let op_ref = x.tx_at[slot as usize].load(Ordering::Acquire);
        assert_ne!(op_ref, 0);
        let idx = ref_idx(op_ref);
        assert_eq!(
            c.entry(idx),
            [slot | OP_TEXEL << TYPE_SHIFT, 0x11, 0, 0x22],
            "the op: binding 1's first three words"
        );
        assert_eq!(c.entry(idx + 1), [OP_PAYLOAD << TYPE_SHIFT, 0, 0, 0]);
        // A second write in the batch replaces the first.
        assert_eq!(
            c.cpu_write_texel(slot, 0x33, 0x4400_0000_0000_0055),
            CpuWrite::Routed
        );
        assert_eq!(c.entry(idx), [0; 4], "the first op cancelled");
        let idx2 = ref_idx(x.tx_at[slot as usize].load(Ordering::Acquire));
        assert_eq!(c.entry(idx2 + 1)[1], 0x4400_0000);
        // Handed to the card again in the batch: the op goes, the claim says.
        {
            let w = c.writer();
            let _run = w.stage(2, 0, 8).unwrap();
            assert!(w.claim(slot), "a binding 1 write of this batch cancelled");
        }
        assert_eq!(c.entry(idx2), [0; 4]);
        assert_eq!(c.entry(idx2 + 1), [0; 4]);
        assert_eq!(x.tx_at[slot as usize].load(Ordering::Acquire), 0);
        // Sealed, not passed: a write goes behind it as an op of the next.
        x.tx.set(slot);
        let s1 = c.seal(0, 10).unwrap();
        assert!(s1.tx_overflow.is_empty());
        assert_eq!(c.cpu_write_texel(slot, 5, 6), CpuWrite::Routed);
        let s2 = c.seal(0, 11).unwrap();
        assert!((s2.start..s2.start + s2.count).any(|i| c.entry(i)[0] >> TYPE_SHIFT == OP_TEXEL));
        // Passed: in place.
        c.set_done([11, 0, 0]);
        x.tx.set(slot);
        assert_eq!(c.cpu_write_texel(slot, 7, 8), CpuWrite::Force);
        assert_eq!(
            c.cpu_write_texel(slot, 9, 9),
            CpuWrite::Plain,
            "the shadow holds"
        );
    }

    #[test]
    fn vk_cpu_xlat_binding_2_writes_go_behind_the_cards_image_and_its_drop() {
        use crate::desc::xlat::{self as xl, GROUP_SLOTS, ImgOp, OP_IMG};
        // V4: a slot the card may hold an image in (`img`): taking it back
        // (a CPU write of binding 0) drops the card's state in the open
        // batch's prelude, and a CPU write of binding 2 goes behind the drop
        // as an IMG op until that batch is done; then in place, then plain.
        let mut ring = Mem::new(MIN_REGION * 4);
        let n = ring.mem.len() / 4;
        let mut stage = vec![0u128; xl::STAGE_RUNS * xl::RUN_BYTES / 16];
        // SAFETY: both outlive the core (declared first).
        let c = unsafe {
            Core::with_xlat(
                ring.mem.as_mut_ptr(),
                n,
                1024,
                Some(stage.as_mut_ptr().cast::<u8>()),
            )
        };
        let x = c.x.as_ref().unwrap();
        let slot = 2 * GROUP_SLOTS + 5;
        // Never the card's: the usual write.
        assert_eq!(c.cpu_write_image(7, 1, 2), CpuWrite::Plain);
        // The card's, with a texture view (binding 2 its).
        {
            let w = c.writer();
            let run = w.stage(2, 0, 8).unwrap();
            assert!(!w.claim(slot));
            run.seed(5, false, false);
            w.give_img(slot);
        }
        assert!(x.img.get(slot) && x.owned(slot) && x.b0_stale(slot));
        // Sealed and in flight: its sweep may still write the slot.
        let s0 = c.seal(0, 10).unwrap();
        assert!(s0.img.ops.is_empty());
        // Taken back by a binding 0 write: dropped in the next prelude; the
        // write goes behind the card's (a run of its group is in flight).
        assert_eq!(c.cpu_write(slot, 0xaa, 0xbb), CpuWrite::Routed);
        assert!(!x.img.get(slot) && !x.gpu.get(slot), "the CPU's now");
        let open = c.open_serial();
        assert_eq!(x.img_at[slot as usize].load(Ordering::Acquire), open << 32);
        assert!(x.img_busy(slot, |s| c.done(s)), "not handed over again yet");
        // Binding 2: an IMG op behind the drop.
        assert_eq!(c.cpu_write_image(slot, 0x11, 0x22), CpuWrite::Routed);
        let op_ref = x.i2_at[slot as usize].load(Ordering::Acquire);
        let idx = ref_idx(op_ref);
        assert_eq!(c.entry(idx), [slot | OP_IMG << TYPE_SHIFT, 0x11, 0, 0x22]);
        assert_eq!(c.entry(idx + 1), [OP_PAYLOAD << TYPE_SHIFT, 0, 0, 0]);
        // A second write in the batch replaces the first.
        assert_eq!(c.cpu_write_image(slot, 0x33, 0x44), CpuWrite::Routed);
        assert_eq!(c.entry(idx), [0; 4], "the first op cancelled");
        let s1 = c.seal(0, 11).unwrap();
        assert_eq!(s1.img.ops, vec![ImgOp::Drop { slot }]);
        assert!(!s1.img.sweep);
        // Sealed, not passed: still behind it (an op of the next batch).
        assert_eq!(c.cpu_write_image(slot, 0x55, 0x66), CpuWrite::Routed);
        let s2 = c.seal(0, 12).unwrap();
        assert!(s2.img.ops.is_empty());
        // Passed: in place once, then the shadow holds.
        c.set_done([12, 0, 0]);
        assert!(!x.img_busy(slot, |s| c.done(s)));
        assert_eq!(c.cpu_write_image(slot, 0x77, 0x88), CpuWrite::Force);
        assert_eq!(c.cpu_write_image(slot, 0x77, 0x88), CpuWrite::Plain);
        assert_eq!(x.img_at[slot as usize].load(Ordering::Acquire), 0);
        // A card slot released by a staging (its record the CPU's): dropped
        // in that batch too.
        {
            let w = c.writer();
            let run = w.stage(2, 0, 8).unwrap();
            assert!(!w.claim(slot));
            run.seed(5, false, false);
            w.give_img(slot);
        }
        {
            let w = c.writer();
            assert!(w.release(slot));
        }
        assert!(!x.img.get(slot));
        let s3 = c.seal(0, 13).unwrap();
        assert_eq!(s3.img.ops, vec![ImgOp::Drop { slot }]);
        // Binding 1 and the strides entry take the slot back too (no wait:
        // no sweep writes them), the image dropped all the same.
        c.set_done([13, 0, 0]);
        {
            let w = c.writer();
            let run = w.stage(2, 0, 8).unwrap();
            assert!(!w.claim(slot + 1));
            run.seed(6, false, false);
            w.give_img(slot + 1);
        }
        let _ = c.seal(0, 14).unwrap();
        c.set_done([14, 0, 0]);
        assert_eq!(c.cpu_write_stride(slot + 1, 4, 0x1000), CpuWrite::Force);
        assert!(!x.img.get(slot + 1));
        let s5 = c.seal(0, 15).unwrap();
        assert_eq!(s5.img.ops, vec![ImgOp::Drop { slot: slot + 1 }]);
    }

    #[test]
    fn vk_cpu_gpu_desc_regions_wrap_and_never_overlap_a_batch_in_flight() {
        let n = MIN_REGION * 3;
        let mut ring = Mem::new(n);
        let c = core(&mut ring, 4096);
        let mut sealed = Vec::new();
        for b in 0..6u64 {
            {
                let w = c.writer();
                for k in 0..MIN_REGION as u32 / 2 {
                    if w.null(k, 5).is_none() {
                        break;
                    }
                }
            }
            if let Some(s) = c.seal(0, 100 + b) {
                sealed.push((s.serial, s.start, s.start + s.count, 100 + b));
            }
            // Regions in flight never overlap.
            for (i, a) in sealed.iter().enumerate() {
                for bb in &sealed[i + 1..] {
                    if !c.done(a.0) && !c.done(bb.0) {
                        assert!(a.2 <= bb.1 || bb.2 <= a.1, "{a:?} overlaps {bb:?}");
                    }
                }
            }
            // The card keeps up with all but the last two.
            if sealed.len() > 2 {
                let v = sealed[sealed.len() - 3].3;
                c.set_done([v, 0, 0]);
                let (_, s, e, _) = sealed[sealed.len() - 3];
                c.clear(s, e - s);
            }
        }
        assert!(sealed.len() >= 4);
    }

    #[test]
    fn vk_cpu_gpu_desc_evicted_batches_are_judged_by_the_floor() {
        // Room for every batch's chunk: `first` (never passed) holds the
        // ring's tail throughout.
        let mut ring = Mem::new(1 << 19);
        let c = core(&mut ring, 8);
        c.writer().null(1, 5).unwrap();
        let first = c.seal(0, 5).unwrap().serial;
        for v in 0..BATCH_SLOTS as u64 {
            // Empty batches take no serial: push one op each.
            assert!(c.seal(1, 0).is_none());
            c.writer().null(2, 5).unwrap();
            let s = c.seal(1, 100 + v).unwrap();
            c.clear(s.start, s.count);
            c.set_done([0, 100 + v, 0]);
        }
        // `first`'s slot was reused: it counts as passed only once every
        // queue passed the floor of what was evicted.
        assert!(!c.done(first));
        c.set_done([5, 100, 0]);
        assert!(c.done(first));
    }

    #[test]
    fn vk_cpu_gpu_desc_pages_publish_only_whole_pages_of_one_home() {
        let mut table = vec![0u64; PAGE_ENTRIES];
        // SAFETY: the vec outlives the table.
        let pt = unsafe { PageTable::new(table.as_mut_ptr()) };
        let generation = 0x1000usize;
        pt.generation.store(generation, Ordering::Release);
        // A home run [0x1_8000, 0x5_0000) at card 0x7_0000_8000: page 1
        // starts before it (not whole), pages 2..=4 are whole.
        let (lo, hi, base) = (0x1_8000u64, 0x5_0000u64, 0x7_0000_8000u64);
        pt.publish(generation, 0x1_8000, 0x3_8000, lo, hi, base);
        assert!(!pt.ready(generation, 0x1_8000, 0x10));
        assert!(pt.ready(generation, 0x2_0000, 0x3_0000));
        assert_eq!(pt.entry(2), 0x7_0001_0000);
        assert_eq!(table[2], 0x7_0001_0000);
        assert_eq!(pt.card_of(0x3_0010), 0x7_0002_0010);
        // Another table: nothing is ready.
        assert!(!pt.ready(generation + 1, 0x2_0000, 0x10));
        // A second home claiming page 3 under the same table poisons it.
        pt.publish(
            generation,
            0x3_0000,
            0x100,
            0x3_0000,
            0x4_0000,
            0x55_0000_0000,
        );
        assert!(!pt.ready(generation, 0x3_0000, 0x10));
        assert_eq!(table[3], 0);
        pt.publish(generation, 0x3_0000, 0x100, lo, hi, base);
        assert!(
            !pt.ready(generation, 0x3_0000, 0x10),
            "poisoned until the next table"
        );
        // Spans of pages from different homes are not contiguous.
        pt.publish(
            generation,
            0x5_0000,
            0x1_0000,
            0x5_0000,
            0x6_0000,
            0x99_0000_0000,
        );
        assert!(pt.ready(generation, 0x5_0000, 0x10));
        assert!(!pt.ready(generation, 0x4_ff00, 0x200));
        // An arena removal clears its pages at once.
        pt.arena_removed(0x7_0000_0000, 0x7_1000_0000);
        assert!(!pt.ready(generation, 0x2_0000, 0x10));
        assert_eq!(table[2], 0);
        assert!(pt.ready(generation, 0x5_0000, 0x10));
    }

    #[test]
    fn vk_cpu_gpu_desc_pages_no_single_home_covers_are_cold_until_the_next_table() {
        let mut table = vec![0u64; PAGE_ENTRIES];
        // SAFETY: the vec outlives the table.
        let pt = unsafe { PageTable::new(table.as_mut_ptr()) };
        let generation = 0x2000usize;
        pt.generation.store(generation, Ordering::Release);
        // A run ending inside page 9: page 8 whole, page 9 in part (cold).
        pt.publish(
            generation,
            0x8_0000,
            0x1_8000,
            0x8_0000,
            0x9_8000,
            0x3_0000_0000,
        );
        assert!(pt.ready(generation, 0x8_0000, 0x1_0000));
        assert!(!pt.ready(generation, 0x9_0000, 0x10));
        assert!(pt.cold(generation, 0x9_4000));
        assert!(!pt.cold(generation, 0x8_4000));
        // The run that covers the rest of page 9 does not publish it either.
        pt.publish(
            generation,
            0x9_8000,
            0x100,
            0x9_8000,
            0xa_0000,
            0x4_0000_0000,
        );
        assert!(!pt.ready(generation, 0x9_8000, 0x10));
        assert_eq!(table[9], 0);
        // A class B home (resolved, not read in place): its pages go cold,
        // a published one included; pages outside the run are left.
        pt.publish(
            generation,
            0xb_0000,
            0x1_0000,
            0xb_0000,
            0xc_0000,
            0x5_0000_0000,
        );
        assert!(pt.ready(generation, 0xb_0000, 0x10));
        pt.poison_span(generation, 0xb_0000, 0x2_0000, 0xa_0000, 0xc_0000);
        assert!(!pt.ready(generation, 0xb_0000, 0x10));
        assert!(pt.cold(generation, 0xb_0010));
        assert!(!pt.cold(generation, 0xc_0010));
        assert_eq!(table[0xb], 0);
        // Under another table's generation nothing is cold (the re-check
        // clears the marks when it makes that table current).
        assert!(!pt.cold(generation + 1, 0xb_0010));
        // A stale generation changes nothing.
        pt.poison_span(generation + 1, 0x8_0000, 0x10, 0x8_0000, 0x9_0000);
        assert!(pt.ready(generation, 0x8_0000, 0x10));
    }

    #[test]
    fn vk_cpu_gpu_desc_check_samples_compare_landed_slots_only() {
        let mut ring = Mem::new(1 << 14);
        let c = core(&mut ring, 8);
        let a = c.writer().null(1, 5).unwrap();
        let b = c.writer().null(2, 5).unwrap();
        c.expect(a, 1, NULLS[5]);
        c.expect(b, 2, NULLS[5]);
        c.seal(0, 10).unwrap();
        // Not passed: nothing checked yet.
        assert!(c.check(|_| [0; 16]).is_empty());
        // Slot 2 was taken back by a later op: skipped.
        c.writer().null(2, 4).unwrap();
        c.set_done([10, 0, 0]);
        let bad = c.check(|s| if s == 1 { NULLS[5] } else { [1; 16] });
        assert!(bad.is_empty());
        c.expect(c.op_of(2), 2, NULLS[4]);
        c.seal(0, 11).unwrap();
        c.set_done([11, 0, 0]);
        let bad = c.check(|_| [3; 16]);
        assert_eq!(bad, vec![(2, NULLS[4], [3; 16])]);
    }

    #[test]
    fn vk_cpu_prelude_barriers_narrow_correctly() {
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;

        let (ss_off, sa_off, ds_off, da_off) = prelude_pre_barrier(false);
        assert_eq!(ss_off, S::ALL_COMMANDS);
        assert_eq!(sa_off, A::MEMORY_READ | A::MEMORY_WRITE);
        assert_eq!(ds_off, S::COMPUTE_SHADER | S::ALL_TRANSFER);
        assert!(
            da_off.contains(A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE | A::TRANSFER_WRITE)
        );

        let (ss_on, sa_on, ds_on, da_on) = prelude_pre_barrier(true);
        assert!(!ss_on.contains(S::ALL_COMMANDS));
        assert!(ss_on.contains(S::ALL_GRAPHICS | S::COMPUTE_SHADER | S::ALL_TRANSFER));
        assert!(!sa_on.intersects(A::MEMORY_READ | A::MEMORY_WRITE));
        assert_eq!(sa_on, A::SHADER_STORAGE_WRITE | A::TRANSFER_WRITE);
        assert_eq!(ds_on, S::COMPUTE_SHADER | S::ALL_TRANSFER);
        assert!(da_on.contains(
            A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE | A::TRANSFER_READ | A::TRANSFER_WRITE
        ));

        let (_, _, qds_off, qda_off) = prelude_post_barrier(false);
        assert!(qds_off.contains(S::ALL_COMMANDS | S::HOST));
        assert!(qda_off.contains(A::MEMORY_READ));

        let (qss_on, qsa_on, qds_on, qda_on) = prelude_post_barrier(true);
        assert_eq!(qss_on, S::COMPUTE_SHADER | S::ALL_TRANSFER);
        assert_eq!(qsa_on, A::SHADER_STORAGE_WRITE | A::TRANSFER_WRITE);
        assert!(!qds_on.contains(S::ALL_COMMANDS));
        assert!(qds_on.contains(S::ALL_GRAPHICS | S::COMPUTE_SHADER | S::ALL_TRANSFER | S::HOST));
        assert!(!qda_on.contains(A::MEMORY_READ));
        assert!(qda_on.contains(
            A::DESCRIPTOR_BUFFER_READ_EXT
                | A::SHADER_STORAGE_READ
                | A::SHADER_READ
                | A::TRANSFER_READ
                | A::TRANSFER_WRITE
                | A::HOST_READ
                | A::HOST_WRITE
        ));
    }
}
