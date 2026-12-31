//! Per-recording resolved root-view slot cache and per-list home cache.
//!
//! `VICTORY_VK_VIEW_SLOT_CACHE` (default on; `=0` off): when a draw or dispatch
//! changes one root slot (e.g. per-draw constants), `BindMemo` must re-bind the
//! whole stage, causing `Args::bind_view` to re-run `homes::resolve`,
//! `title_buffers::extent`, and `Recorder::note_named_as` / `note_gpu_write_as`
//! for every unchanged root view in that stage.
//!
//! Within a single recording (`Side::begin()` bumps `stamp` in O(1)), a root
//! view at `(bind, slot)` with the same `(address, kind, biased)` under the
//! same `AddrTable::seq()` and `title_buffers::generation()` resolves to the
//! exact same `(at, room, is_null, unknown_addr)` AND has ALREADY called
//! `note_named_as` / `note_gpu_write_as` on this recording's `Recorder`.

use ash::vk;
use victory_vk::addr::{AddrTable, Miss, Resolved};
use victory_vk::backend::Backend;
use victory_vk::list::Bind;
use victory_vk::shader::layout::RootViewKind;

/// `VICTORY_VK_VIEW_SLOT_CACHE` (default on; `=0` off).
#[inline]
pub(super) fn view_slot_cache_on() -> bool {
    #[cfg(test)]
    match TEST_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    crate::toggled!("VICTORY_VK_VIEW_SLOT_CACHE", on)
}

#[cfg(test)]
pub(super) static TEST_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

const SLOTS: usize = 32;

#[derive(Clone, Copy, Default)]
struct SlotEntry {
    stamp: u32,
    address: u64,
    snap_seq: u64,
    buffers_gen: u64,
    at: vk::DeviceAddress,
    room: u64,
    unknown_addr: u64,
    kind: u8,
    biased: bool,
    is_null: bool,
}

/// Resolved root-view outcome returned by [`ViewSlotCache::get`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CachedView {
    pub(super) at: vk::DeviceAddress,
    pub(super) room: u64,
    /// Non-zero when the view lay in no known title buffer (re-added to `Args::unknown`).
    pub(super) unknown_addr: u64,
    /// True when an unknown UAV with `uav_unknown == 2` bound a null view.
    pub(super) is_null: bool,
}

#[inline]
fn kind_tag(kind: RootViewKind) -> u8 {
    match kind {
        RootViewKind::Cbv => 0,
        RootViewKind::Srv => 1,
        RootViewKind::Uav => 2,
    }
}

#[inline]
fn bind_idx(bind: Bind) -> usize {
    usize::from(matches!(bind, Bind::Compute))
}

/// Per-recording resolved root-view cache indexed by `(bind, slot)`.
/// Cleared in O(1) at every `Side::begin()` via a generation stamp.
pub(super) struct ViewSlotCache {
    slots: [[SlotEntry; SLOTS]; 2],
    stamp: u32,
}

impl ViewSlotCache {
    pub(super) fn new() -> Self {
        Self {
            slots: [[SlotEntry::default(); SLOTS]; 2],
            stamp: 1,
        }
    }

    /// Invalidates all entries in O(1) (called on every `Side::begin()`).
    #[inline]
    pub(super) fn clear(&mut self) {
        self.stamp = self.stamp.checked_add(1).unwrap_or_else(|| {
            self.slots = [[SlotEntry::default(); SLOTS]; 2];
            1
        });
    }

    /// Looks up a previously resolved & named root view for this recording.
    #[inline]
    pub(super) fn get(
        &self,
        bind: Bind,
        slot: u8,
        address: u64,
        kind: RootViewKind,
        biased: bool,
        snap_seq: u64,
        buffers_gen: u64,
    ) -> Option<CachedView> {
        let s = usize::from(slot);
        if s >= SLOTS {
            return None;
        }
        let e = &self.slots[bind_idx(bind)][s];
        if e.stamp == self.stamp
            && e.address == address
            && e.kind == kind_tag(kind)
            && e.biased == biased
            && e.snap_seq == snap_seq
            && e.buffers_gen == buffers_gen
        {
            Some(CachedView {
                at: e.at,
                room: e.room,
                unknown_addr: e.unknown_addr,
                is_null: e.is_null,
            })
        } else {
            None
        }
    }

    /// Caches a resolved & already-named root view for this recording.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn put(
        &mut self,
        bind: Bind,
        slot: u8,
        address: u64,
        kind: RootViewKind,
        biased: bool,
        snap_seq: u64,
        buffers_gen: u64,
        view: CachedView,
    ) {
        let s = usize::from(slot);
        if s >= SLOTS {
            return;
        }
        self.slots[bind_idx(bind)][s] = SlotEntry {
            stamp: self.stamp,
            address,
            snap_seq,
            buffers_gen,
            at: view.at,
            room: view.room,
            unknown_addr: view.unknown_addr,
            kind: kind_tag(kind),
            biased,
            is_null: view.is_null,
        };
    }
}

/// Per-`Side` 4-entry home cache avoiding TLS lookups and per-view `toggled!`
/// checks during `resolve_view` / `bind_view`.
const HOME_SLOTS: usize = 4;

#[derive(Clone, Copy)]
struct HomeEntry {
    seq: u64,
    lo: u64,
    hi: u64,
    first: Resolved,
}

impl HomeEntry {
    #[inline]
    fn get(&self, seq: u64, addr: u64, len: Option<u64>) -> Option<Resolved> {
        if self.seq != seq || addr < self.lo || addr >= self.hi {
            return None;
        }
        let into = addr - self.lo;
        let room = self.first.room - into;
        (len.unwrap_or(0) <= room).then(|| Resolved {
            offset: self.first.offset + into,
            address: self.first.address + into,
            room,
            ..self.first
        })
    }
}

pub(super) struct HomeCache {
    entries: [Option<HomeEntry>; HOME_SLOTS],
    next: usize,
}

impl HomeCache {
    pub(super) const fn new() -> Self {
        Self {
            entries: [None; HOME_SLOTS],
            next: 0,
        }
    }

    #[inline]
    pub(super) fn resolve(
        &mut self,
        b: &Backend,
        snap: &mut std::sync::Arc<AddrTable>,
        addr: u64,
        len: Option<u64>,
    ) -> Result<Resolved, Miss> {
        let seq = snap.seq();
        for e in self.entries.iter().flatten() {
            if let Some(r) = e.get(seq, addr, len) {
                return Ok(r);
            }
        }
        if let Ok((r, lo, hi, _)) = snap.resolve_with_bounds(addr, 1) {
            let before = addr - lo;
            let entry = HomeEntry {
                seq,
                lo,
                hi,
                first: Resolved {
                    offset: r.offset - before,
                    address: r.address - before,
                    room: hi - lo,
                    ..r
                },
            };
            let idx = self.next;
            self.next = (idx + 1) & (HOME_SLOTS - 1);
            self.entries[idx] = Some(entry);
            if let Some(hit) = entry.get(seq, addr, len) {
                return Ok(hit);
            }
        }
        b.resolve(snap, addr, len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_cpu_view_slot_cache_hits_and_invalidates_cleanly() {
        let mut c = ViewSlotCache::new();
        let v = CachedView {
            at: 0xDEAD_0000,
            room: 4096,
            unknown_addr: 0,
            is_null: false,
        };
        assert!(
            c.get(Bind::Graphics, 3, 0x1000, RootViewKind::Srv, false, 10, 5)
                .is_none()
        );
        c.put(
            Bind::Graphics,
            3,
            0x1000,
            RootViewKind::Srv,
            false,
            10,
            5,
            v,
        );
        // Exact match hits.
        assert_eq!(
            c.get(Bind::Graphics, 3, 0x1000, RootViewKind::Srv, false, 10, 5),
            Some(v)
        );
        // Different bind point misses.
        assert!(
            c.get(Bind::Compute, 3, 0x1000, RootViewKind::Srv, false, 10, 5)
                .is_none()
        );
        // Different slot misses.
        assert!(
            c.get(Bind::Graphics, 4, 0x1000, RootViewKind::Srv, false, 10, 5)
                .is_none()
        );
        // Different address misses.
        assert!(
            c.get(Bind::Graphics, 3, 0x2000, RootViewKind::Srv, false, 10, 5)
                .is_none()
        );
        // Different kind misses.
        assert!(
            c.get(Bind::Graphics, 3, 0x1000, RootViewKind::Uav, false, 10, 5)
                .is_none()
        );
        // Different biased flag misses.
        assert!(
            c.get(Bind::Graphics, 3, 0x1000, RootViewKind::Srv, true, 10, 5)
                .is_none()
        );
        // Different AddrTable seq misses.
        assert!(
            c.get(Bind::Graphics, 3, 0x1000, RootViewKind::Srv, false, 11, 5)
                .is_none()
        );
        // Different title_buffers generation misses.
        assert!(
            c.get(Bind::Graphics, 3, 0x1000, RootViewKind::Srv, false, 10, 6)
                .is_none()
        );
        // Clear invalidates in O(1).
        c.clear();
        assert!(
            c.get(Bind::Graphics, 3, 0x1000, RootViewKind::Srv, false, 10, 5)
                .is_none()
        );
        // Slot >= SLOTS safely bypasses without panicking.
        c.put(
            Bind::Graphics,
            63,
            0x1000,
            RootViewKind::Srv,
            false,
            10,
            5,
            v,
        );
        assert!(
            c.get(Bind::Graphics, 63, 0x1000, RootViewKind::Srv, false, 10, 5)
                .is_none()
        );
    }

    #[test]
    fn vk_cpu_heap_start_in_matches_byte_ranges() {
        let ranges = [(0x1000, 0x1000 + 32 * 100), (0x8000, 0x8000 + 16 * 50)];
        assert_eq!(
            super::super::Args::heap_start_in(ranges, 0x1000),
            Some(0x1000)
        );
        assert_eq!(
            super::super::Args::heap_start_in(ranges, 0x1000 + 32 * 99),
            Some(0x1000)
        );
        assert_eq!(
            super::super::Args::heap_start_in(ranges, 0x1000 + 32 * 100),
            None
        );
        assert_eq!(
            super::super::Args::heap_start_in(ranges, 0x8000 + 16 * 10),
            Some(0x8000)
        );
        assert_eq!(super::super::Args::heap_start_in(ranges, 0x500), None);
        assert_eq!(super::super::Args::heap_start_in([(0, 0); 2], 0), None);
    }
}
