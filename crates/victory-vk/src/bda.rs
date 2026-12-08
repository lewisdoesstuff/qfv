//! Stage 4A Phase 2 (`VICTORY_VK_BDA_RECORDS=1`): the host half of the GPU-side
//! record decode (`victory-shader` `emit_spirv/bda_records.rs`).
//!
//! Translated shaders read a heap buffer or constant buffer view by loading
//! the view's 32-byte record from [`BdaState`]'s **record mirror** (slot `i`
//! at `mirror + 32 * i`), turning the title address in it into a card address
//! through the **page table** (`u64[2^23]`, title page = address `>> 16` ->
//! the card address of that 64 KiB page, 0 = unmapped), and loading, storing
//! or doing an atomic through that. No `VkDescriptorSet` slot is written for
//! such a view: `victory-gpu`'s `vkdesc` keeps the mirror (one 32-byte store per
//! changed record) and publishes the pages a record names, once each.
//!
//! One `meta` buffer holds the **header** the push constants point to
//! (`{ mirror, page table, sink_read, sink_write }`, 32 bytes at offset 0), then
//! the two **sink pages** (4 KiB each: zeros that every invalid load reads, and
//! scratch that every invalid store or atomic lands on), so no access needs a
//! branch.
//!
//! Pages and arenas. A page is **published** when its entry holds the card
//! address of its first byte and its home is class A or C (an arena the card
//! reads in place: nothing to pin or back). A class B (sparse section) page
//! also gets its entry, but is never marked published: its views keep the old
//! descriptor path, whose pin is what backs the page. Removing an arena
//! (`Backend::remove_arena`) clears the entries that pointed into its object and
//! remembers their pages; adding it again (a grown import under the same id)
//! points them at the new object.
//!
//! All memory is host-visible (device-local over ReBAR where the card has it;
//! `VICTORY_VK_BDA_HOST=1` forces system memory). The CPU keeps shadows of the
//! records and the page table, so nothing is ever *read* back through the BAR.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

#[repr(align(64))]
struct CacheAligned<T>(T);

thread_local! {
    static RECORDS_LOCAL: Cell<u32> = const { Cell::new(0) };
}

use ash::vk;
use victory_mem::ArenaId;

use crate::addr::AddrTable;
use crate::device::{Buf, Device};
use crate::error::{Error, Result};

/// Title page size, as a shift (64 KiB).
pub const PAGE_SHIFT: u32 = 16;
/// Entries of the page table (2^23 pages = 512 GiB of title address space).
pub const PAGE_ENTRIES: usize = 1 << 23;
/// Slots of the record mirror (the GPU masks a slot into them).
pub const RECORD_SLOTS: usize = 1 << 21;
/// Bytes of a host mirror record (`[addr_lo, addr_hi, size, stride]`).
pub const RECORD_BYTES: usize = 16;
/// Bytes of the header (four `u64`s).
pub const HEADER_BYTES: u64 = 32;
/// Bytes of each sink page.
pub const SINK_BYTES: u64 = 4096;
/// Offsets in the meta buffer: the header, then the two sinks (256-aligned).
const SINK_READ_AT: u64 = 256;
const SINK_WRITE_AT: u64 = SINK_READ_AT + SINK_BYTES;
const META_BYTES: u64 = SINK_WRITE_AT + SINK_BYTES;

static ENABLED: AtomicBool = AtomicBool::new(false);
static HEADER_ADDR: AtomicU64 = AtomicU64::new(0);

/// Turns the mode on (once, before `Backend::new`: the frontend checks its
/// prerequisites, `VICTORY_VK_DIRECT_SPIRV=1` and `VICTORY_RECORD_BUFFERS=1`).
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Relaxed);
}

/// Whether translated shaders decode records on the card: every stage's push
/// block then carries the header pointer, and the cache keys say so.
pub fn enabled() -> bool {
    ENABLED.load(Relaxed)
}

/// The device address of the header, 0 until the backend made it.
pub fn header_address() -> u64 {
    HEADER_ADDR.load(Relaxed)
}

/// What the pages did (for the frontend's log).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BdaStats {
    /// Pages published (entry written, class A or C).
    pub published: u64,
    /// Class B pages whose entry was written (the old path pins them).
    pub section_pages: u64,
    /// A published page's entry changed to another address (two homes share
    /// the page, or a stale entry): the later view wins.
    pub conflicts: u64,
    /// Pages cleared because their arena's object went.
    pub cleared: u64,
    /// Pages pointed at an arena's new object after it was added again.
    pub repaired: u64,
    /// Records stored in the mirror (changed ones only).
    pub records: u64,
}

pub struct BdaState {
    dev: Arc<Device>,
    /// `u64[2^23]` page table (host-visible).
    table: Buf,
    /// `2^21` records of 16 bytes (host-visible).
    mirror: Buf,
    /// The header and both sinks.
    meta: Buf,
    /// CPU shadow of the page table (8 bytes per page).
    page_shadow: Box<[AtomicU64]>,
    /// CPU shadow of the records (two `u64` per slot).
    shadow: Box<[AtomicU64]>,
    /// Bit `p` = page `p` is published (class A or C, entry valid).
    published: Box<[AtomicU64]>,
    /// One more than the highest slot stored (so a reset zeroes only that).
    high_water: CacheAligned<AtomicU32>,
    /// Serializes publishing and clearing (a page's entry and its bit).
    lock: Mutex<()>,
    /// Pages cleared by `arena_removed`, by arena, until it is added again.
    repair: Mutex<HashMap<ArenaId, Vec<u32>>>,
    published_n: AtomicU64,
    section_n: AtomicU64,
    conflicts_n: AtomicU64,
    cleared_n: AtomicU64,
    repaired_n: AtomicU64,
    records_n: CacheAligned<AtomicU64>,
}

// SAFETY: the mapped buffers are written through the atomics' discipline
// (disjoint slots per thread, the lock for pages); the device is shared.
unsafe impl Send for BdaState {}
// SAFETY: as above.
unsafe impl Sync for BdaState {}

/// `n` zeroed atomics (a `calloc`: untouched pages are never committed).
fn zeroed_atomics(n: usize) -> Box<[AtomicU64]> {
    let mut v = std::mem::ManuallyDrop::new(vec![0u64; n]);
    let (ptr, len, cap) = (v.as_mut_ptr(), v.len(), v.capacity());
    // SAFETY: `AtomicU64` has the size, alignment and bit validity of `u64`;
    // the allocation came from a `Vec<u64>` and ownership moves whole.
    unsafe { Vec::from_raw_parts(ptr.cast::<AtomicU64>(), len, cap) }.into_boxed_slice()
}

/// A mapped buffer of `size` bytes, zeroed: device-local over the BAR if the
/// card has it, else system memory.
fn mapped_zeroed(dev: &Device, size: u64) -> Result<Buf> {
    use vk::MemoryPropertyFlags as M;
    let host = std::env::var("VICTORY_VK_BDA_HOST").is_ok_and(|v| v == "1");
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER;
    let wants = [
        M::DEVICE_LOCAL | M::HOST_VISIBLE | M::HOST_COHERENT,
        M::HOST_VISIBLE | M::HOST_COHERENT,
    ];
    let mut last = String::from("no memory type");
    for want in wants.iter().skip(usize::from(host)) {
        match dev.buffer(size, usage, *want) {
            Ok(b) if !b.mapped.is_null() => {
                // SAFETY: the buffer's own mapping, `size` bytes.
                unsafe { std::ptr::write_bytes(b.mapped, 0, size as usize) };
                return Ok(b);
            }
            Ok(b) => {
                dev.free(&b);
                last = "memory not mappable".into();
            }
            Err(e) => last = e,
        }
    }
    Err(Error::Other(format!("bda: a {size}-byte buffer: {last}")))
}

impl BdaState {
    /// Makes the three buffers and the header; publishes the header's address.
    pub fn new(dev: &Arc<Device>) -> Result<BdaState> {
        let table = mapped_zeroed(dev, (PAGE_ENTRIES * 8) as u64)?;
        let mirror = mapped_zeroed(dev, (RECORD_SLOTS * RECORD_BYTES) as u64)?;
        let meta = mapped_zeroed(dev, META_BYTES)?;
        let header = [
            mirror.address,
            table.address,
            meta.address + SINK_READ_AT,
            meta.address + SINK_WRITE_AT,
        ];
        // SAFETY: the meta buffer's mapping, 32 bytes at its start.
        unsafe { std::ptr::copy_nonoverlapping(header.as_ptr().cast::<u8>(), meta.mapped, 32) };
        HEADER_ADDR.store(meta.address, Relaxed);
        tracing::info!(
            header = format_args!("{:#x}", meta.address),
            mirror = format_args!("{:#x}", mirror.address),
            table = format_args!("{:#x}", table.address),
            "vk: BDA records (VICTORY_VK_BDA_RECORDS): 32 MiB record mirror, 64 MiB page table"
        );
        Ok(BdaState {
            dev: dev.clone(),
            table,
            mirror,
            meta,
            page_shadow: zeroed_atomics(PAGE_ENTRIES),
            shadow: zeroed_atomics(RECORD_SLOTS * 2),
            published: zeroed_atomics(PAGE_ENTRIES / 64),
            high_water: CacheAligned(AtomicU32::new(0)),
            lock: Mutex::new(()),
            repair: Mutex::new(HashMap::new()),
            published_n: AtomicU64::new(0),
            section_n: AtomicU64::new(0),
            conflicts_n: AtomicU64::new(0),
            cleared_n: AtomicU64::new(0),
            repaired_n: AtomicU64::new(0),
            records_n: CacheAligned(AtomicU64::new(0)),
        })
    }

    pub fn stats(&self) -> BdaStats {
        BdaStats {
            published: self.published_n.load(Relaxed),
            section_pages: self.section_n.load(Relaxed),
            conflicts: self.conflicts_n.load(Relaxed),
            cleared: self.cleared_n.load(Relaxed),
            repaired: self.repaired_n.load(Relaxed),
            records: self.records_n.0.load(Relaxed),
        }
    }

    // ---- the records ------------------------------------------------------

    fn mirror_qword(&self, i: usize) -> *mut u64 {
        // SAFETY: `i` is below `RECORD_SLOTS * 2` (callers check the slot);
        // the mapping is `RECORD_SLOTS * 16` bytes and page aligned.
        unsafe { self.mirror.mapped.cast::<u64>().add(i) }
    }

    /// Slot `slot`'s 16-byte unified record (`[addr_lo, addr_hi, size, stride]`),
    /// if it changed: the shadow and the mirror (one 16-byte store). A slot past
    /// the mirror is ignored.
    pub fn store_record(&self, slot: u32, rec: &[u32; 4]) {
        let i = slot as usize;
        if i >= RECORD_SLOTS {
            return;
        }
        let q: [u64; 2] = [
            u64::from(rec[0]) | u64::from(rec[1]) << 32,
            u64::from(rec[2]) | u64::from(rec[3]) << 32,
        ];
        let base = i * 2;
        if self.shadow[base].load(Relaxed) == q[0] && self.shadow[base + 1].load(Relaxed) == q[1] {
            return;
        }
        self.shadow[base].store(q[0], Relaxed);
        self.shadow[base + 1].store(q[1], Relaxed);
        // SAFETY: slot `i`'s 16 bytes of the mirror's mapping.
        unsafe { std::ptr::copy_nonoverlapping(q.as_ptr(), self.mirror_qword(base), 2) };
        RECORDS_LOCAL.with(|c| {
            let n = c.get() + 1;
            if n >= 256 {
                c.set(0);
                self.records_n.0.fetch_add(u64::from(n), Relaxed);
            } else {
                c.set(n);
            }
        });
        let next = slot + 1;
        if next > self.high_water.0.load(Relaxed) {
            self.high_water.0.fetch_max(next, Relaxed);
        }
    }

    /// A zero record (decodes to nothing: size 0) in slot `slot`.
    pub fn clear_record(&self, slot: u32) {
        self.store_record(slot, &[0; 4]);
    }

    /// `CopyDescriptors` inside the heap: `count` records from `src` to `dst`
    /// (the ranges may overlap). Ranges past the mirror are cut.
    pub fn copy_records(&self, dst: u32, src: u32, count: u32) {
        let room = RECORD_SLOTS as u64 - u64::from(dst.max(src)).min(RECORD_SLOTS as u64);
        let count = u64::from(count).min(room) as usize;
        if count == 0 || dst == src {
            return;
        }
        let (d, s) = (dst as usize * 2, src as usize * 2);
        let n = count * 2;
        let one = |k: usize| {
            let v = self.shadow[s + k].load(Relaxed);
            if self.shadow[d + k].load(Relaxed) != v {
                self.shadow[d + k].store(v, Relaxed);
                // SAFETY: inside the mirror (`count` was cut to it).
                unsafe { self.mirror_qword(d + k).write(v) };
            }
        };
        if dst < src {
            (0..n).for_each(one);
        } else {
            (0..n).rev().for_each(one);
        }
        let next = dst + count as u32;
        if next > self.high_water.0.load(Relaxed) {
            self.high_water.0.fetch_max(next, Relaxed);
        }
    }

    /// Every record zero again (the title's heap went, or a new one was made).
    pub fn reset_records(&self) {
        let hw = self.high_water.0.swap(0, Relaxed) as usize;
        if hw == 0 {
            return;
        }
        let hw = hw.min(RECORD_SLOTS);
        for a in &self.shadow[..hw * 2] {
            a.store(0, Relaxed);
        }
        // SAFETY: the first `hw` records of the mirror's mapping.
        unsafe { std::ptr::write_bytes(self.mirror.mapped, 0, hw * RECORD_BYTES) };
    }

    // ---- the pages --------------------------------------------------------

    fn entry_ptr(&self, p: usize) -> *mut u64 {
        // SAFETY: `p` is below `PAGE_ENTRIES` (callers check); the table's
        // mapping holds that many `u64`.
        unsafe { self.table.mapped.cast::<u64>().add(p) }
    }

    fn set_bit(&self, p: usize, on: bool) {
        let (w, b) = (p / 64, 1u64 << (p % 64));
        if on {
            self.published[w].fetch_or(b, Relaxed);
        } else {
            self.published[w].fetch_and(!b, Relaxed);
        }
    }

    /// The page span `[address, address + len)` covers, if it lies in the table.
    fn span(address: u64, len: u64) -> Option<(usize, usize)> {
        let last = address.checked_add(len.checked_sub(1)?)?;
        let (first, last) = (
            (address >> PAGE_SHIFT) as usize,
            (last >> PAGE_SHIFT) as usize,
        );
        (last < PAGE_ENTRIES).then_some((first, last))
    }

    /// Whether every page of `[address, address + len)` is published: a view
    /// over them needs no descriptor and no resolve.
    pub fn pages_ready(&self, address: u64, len: u64) -> bool {
        let Some((first, last)) = Self::span(address, len) else {
            return false;
        };
        let (mut p, end) = (first, last + 1);
        while p < end {
            let (w, bit) = (p / 64, p % 64);
            // The bits of this word inside [p, end).
            let n = (64 - bit).min(end - p);
            let mask = if n == 64 {
                u64::MAX
            } else {
                ((1u64 << n) - 1) << bit
            };
            if self.published[w].load(Relaxed) & mask != mask {
                return false;
            }
            p += n;
        }
        true
    }

    /// Writes the entries of the pages of `[address, address + len)`, whose
    /// first byte `address` the card knows at `card` (one home: the resolver
    /// never straddles two). `section`: a class B home, whose pages are not
    /// marked published. False if the span does not fit the table.
    pub fn publish(&self, address: u64, len: u64, card: u64, section: bool) -> bool {
        let Some((first, last)) = Self::span(address, len) else {
            return false;
        };
        // Lock-free fast path: if every page already holds `entry` and the
        // expected published bit (especially hot for Class B `section == true`
        // views where `pages_ready` returns false), skip the global mutex and
        // WC writes completely.
        let want_pub = u64::from(!section);
        let mut all_match = true;
        for p in first..=last {
            let entry = card.wrapping_add(((p as u64) << PAGE_SHIFT).wrapping_sub(address));
            if self.page_shadow[p].load(Relaxed) != entry
                || ((self.published[p / 64].load(Relaxed) >> (p % 64)) & 1) != want_pub
            {
                all_match = false;
                break;
            }
        }
        if all_match {
            return true;
        }
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let (mut fresh, mut conflicts) = (0u64, 0u64);
        for p in first..=last {
            let entry = card.wrapping_add(((p as u64) << PAGE_SHIFT).wrapping_sub(address));
            let old = self.page_shadow[p].load(Relaxed);
            if old != entry {
                if old != 0 && self.published[p / 64].load(Relaxed) >> (p % 64) & 1 != 0 {
                    conflicts += 1;
                }
                self.page_shadow[p].store(entry, Relaxed);
                // SAFETY: `p` is below `PAGE_ENTRIES` (`span`).
                unsafe { self.entry_ptr(p).write(entry) };
            }
            self.set_bit(p, !section);
            fresh += 1;
        }
        if section {
            self.section_n.fetch_add(fresh, Relaxed);
        } else {
            self.published_n.fetch_add(fresh, Relaxed);
        }
        if conflicts != 0 {
            self.conflicts_n.fetch_add(conflicts, Relaxed);
        }
        true
    }

    /// Arena `id`'s object (card addresses `[lo, hi)`) went: its pages' entries
    /// are cleared and the pages remembered for [`Self::arena_added`].
    pub fn arena_removed(&self, id: ArenaId, lo: u64, hi: u64) {
        // An entry is the card address of a page's first byte, which lies up
        // to one page before the object (a home that starts mid-page).
        let from = lo.saturating_sub(1 << PAGE_SHIFT);
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut gone = Vec::new();
        for (w, word) in self.published.iter().enumerate() {
            let mut bits = word.load(Relaxed);
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let p = w * 64 + b;
                let e = self.page_shadow[p].load(Relaxed);
                if e >= from && e < hi {
                    self.page_shadow[p].store(0, Relaxed);
                    // SAFETY: `p` is below `PAGE_ENTRIES`.
                    unsafe { self.entry_ptr(p).write(0) };
                    self.set_bit(p, false);
                    gone.push(p as u32);
                }
            }
        }
        if gone.is_empty() {
            return;
        }
        self.cleared_n.fetch_add(gone.len() as u64, Relaxed);
        self.repair
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(id)
            .or_default()
            .extend(gone);
    }

    /// Arena `id` has an object (a grown import or a replacement arena):
    /// repair any previously-cleared pages that now resolve in `table`.
    pub fn arena_added(&self, _id: ArenaId, table: &AddrTable) {
        let mut repair_map = self.repair.lock().unwrap_or_else(|e| e.into_inner());
        if repair_map.is_empty() {
            return;
        }
        let mut all_pages = Vec::new();
        for pages in repair_map.values_mut() {
            all_pages.append(pages);
        }
        repair_map.clear();
        drop(repair_map);
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut repaired = 0u64;
        let mut still_missing = Vec::new();
        for p in all_pages {
            let p_idx = p as usize;
            let Some((card, class)) = table.page_card((p_idx as u64) << PAGE_SHIFT) else {
                still_missing.push(p);
                continue;
            };
            self.page_shadow[p_idx].store(card, Relaxed);
            // SAFETY: `p_idx` is below `PAGE_ENTRIES` (it was published).
            unsafe { self.entry_ptr(p_idx).write(card) };
            self.set_bit(p_idx, class != victory_mem::Class::Section);
            repaired += 1;
        }
        self.repaired_n.fetch_add(repaired, Relaxed);
        if !still_missing.is_empty() {
            self.repair
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .entry(_id)
                .or_default()
                .extend(still_missing);
        }
    }

    /// The entry of page `p` as the card sees it (tests, diagnostics).
    pub fn entry(&self, p: usize) -> u64 {
        self.page_shadow.get(p).map_or(0, |a| a.load(Relaxed))
    }

    /// The record in `slot` as the card sees it (tests, diagnostics).
    pub fn record(&self, slot: u32) -> [u32; 4] {
        let i = slot as usize;
        if i >= RECORD_SLOTS {
            return [0; 4];
        }
        let q0 = self.shadow[i * 2].load(Relaxed);
        let q1 = self.shadow[i * 2 + 1].load(Relaxed);
        [q0 as u32, (q0 >> 32) as u32, q1 as u32, (q1 >> 32) as u32]
    }

    /// The device address of slot 0's record, of the page table and of the
    /// sinks (tests, diagnostics).
    pub fn addresses(&self) -> [u64; 4] {
        [
            self.mirror.address,
            self.table.address,
            self.meta.address + SINK_READ_AT,
            self.meta.address + SINK_WRITE_AT,
        ]
    }
}

impl Drop for BdaState {
    fn drop(&mut self) {
        HEADER_ADDR.store(0, Relaxed);
        // The backend is gone: nothing reads these any more.
        self.dev.free(&self.table);
        self.dev.free(&self.mirror);
        self.dev.free(&self.meta);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_cpu_bda_layout_constants_match_the_shader() {
        // `emit_spirv/bda_records.rs`: 2^21 slots of 16 bytes, 2^23-entry (64 MiB) table.
        assert_eq!(PAGE_ENTRIES * 8, 64 << 20);
        assert_eq!(RECORD_SLOTS * RECORD_BYTES, 32 << 20);
        assert_eq!(HEADER_BYTES, 32);
        assert!(SINK_READ_AT >= HEADER_BYTES && SINK_READ_AT % 8 == 0 && SINK_WRITE_AT % 8 == 0);
    }

    #[test]
    fn vk_cpu_bda_page_span_covers_the_view() {
        assert_eq!(BdaState::span(0x1_0000, 1), Some((1, 1)));
        assert_eq!(BdaState::span(0x1_FFFF, 2), Some((1, 2)));
        assert_eq!(BdaState::span(0x1_0000, 0x1_0000), Some((1, 1)));
        assert_eq!(BdaState::span(0x1_0000, 0), None);
        // the title's heaps at 0x20_0000_0000 and 0x28_0000_0000 fit the 512 GiB table
        assert_eq!(
            BdaState::span(0x20_0000_0000, 1),
            Some((0x20_0000_0000 >> 16, 0x20_0000_0000 >> 16))
        );
        assert!(BdaState::span(0x28_0000_0000, 0x1000_0000).is_some());
        assert_eq!(
            BdaState::span((1 << 39) - 1, 1),
            Some((PAGE_ENTRIES - 1, PAGE_ENTRIES - 1))
        );
        assert_eq!(BdaState::span(1 << 39, 1), None, "past 512 GiB");
        assert_eq!(BdaState::span(u64::MAX, 2), None, "no overflow");
    }
}
