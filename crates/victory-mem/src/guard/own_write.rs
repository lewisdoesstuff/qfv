//! Our own stores into a CPU watch's range, without a fault
//! (vk-eliminate-11mb-cpu-watch; `Engine::write_own`).
//!
//! **Why.** The title's shader-visible view heap is CPU-watched (`watch.rs`):
//! its pages are write-guarded, and a store faults, opens the unit and
//! dirties it for the next take, whose page walk reads it again. Almost every
//! store there is the runtime's own: the device's `CopyDescriptorsSimple`
//! (~1.1-1.5M slot copies / 10 s outside the ring, the title's persistent
//! global tables) and `Create*View`, which store the record's bytes at the
//! title address and then mirror the slot into victory-vk's heaps
//! themselves. Their stores faulted (one fault opens the whole 64 KiB page:
//! ~17-18k faults / 10 s on title threads), the takes re-armed the units
//! (~16-24k `VirtualProtect`s / 10 s), and the walk read ~32M slots / 10 s to
//! find ~100-180 changed (runs 2017, 2018, 2020).
//!
//! **What.** An own store goes through the page's section's own view (the
//! alias `PageBytes::alias` gives, which no protection ever touches): no
//! fault, the unit stays armed and is not dirty, so no take reports it and no
//! walk reads it. A title store to the unit still faults as before. The
//! caller does what the walk would have done for its own slots (it mirrors
//! them, and checks a copied slot's record against the slot's last seen one).
//!
//! **Where it may.** Per 64 KiB virtual page of the watch, a slot holds the
//! page's alias, or [`TITLE`] (own stores go to the title address, as before)
//! or [`UNKNOWN`] (not looked at since the last change). A page takes own
//! stores through its alias only while it is guarded for CPU watches alone:
//! mapped at that address, write-guarded, not backed or claimed by the card
//! (whose path must log and push every store) and under no texture guard
//! (whose stores must mark the texture). A store that may not is the
//! caller's to make at the title address, which faults and is recorded as
//! before.
//!
//! **No store through a stale alias.** A slot is filled and changed only
//! under the guard table's lock. Every change of what it depends on (a link
//! or unlink of the page at that address, a remap, the section's free, the
//! card backing or claiming the page, the watch going) resets it to
//! `UNKNOWN` under that lock and then waits until no own store that may have
//! read the old alias is still in flight ([`OwnWrites::invalidate`]). A
//! writer announces itself (`inflight`) before it reads the slot and leaves
//! after its copy: either it reads `UNKNOWN` (and stores at the title
//! address), or the reset sees it in flight and waits for its copy to land
//! before the change goes on (both sides `SeqCst`: the writer's increment
//! then load, the reset's swap then load). The writer reads its source
//! before it announces itself, and copies into the alias only (never
//! protected, committed when filled), so nothing in flight faults into the
//! engine, whose lock the waiting reset holds. A section's own view is
//! unmapped only after the section's free has unlinked its pages
//! (`Engine::drop_section` first), so a slot never holds an unmapped alias.

use crate::PAGE;
use crate::Range;
use crate::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
// Plain counters (a `static`: never under loom's model).
use std::sync::atomic::AtomicU64;

/// Not looked at since the last change: the writer asks the engine to look.
pub(crate) const UNKNOWN: usize = 0;
/// Own stores go to the title address (they fault as before).
pub(crate) const TITLE: usize = 1;

/// One 64 KiB virtual page of the watch (a cache line of its own: writers
/// to different pages do not share one).
#[repr(align(64))]
struct Slot {
    /// The page's first byte in its section's own view, or `UNKNOWN` /
    /// `TITLE`.
    alias: AtomicUsize,
    /// Own stores between their look at `alias` and the end of their copy.
    inflight: AtomicU32,
}

/// The own-store map of one CPU watch (`GuardTable::own_writes`).
pub struct OwnWrites {
    /// The watch's id in its table.
    pub(super) watch: u32,
    /// The watched range (own stores outside it are not this map's).
    range: Range,
    /// The 64 KiB virtual page `slots[0]` is.
    first_page: u64,
    slots: Box<[Slot]>,
}

/// Why [`OwnWrites::try_write`] wrote nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OwnMiss {
    /// The bytes are not all inside the watched range.
    NotOurs,
    /// A page of them takes own stores at the title address.
    Title,
    /// Page `j` was not looked at since its last change.
    Unknown(usize),
}

/// Counters (process totals since the last [`take_own_counts`]): own stores
/// made through an alias and their bytes, own stores left to the title
/// address, looks (fills) and the looks that found an alias, resets of a
/// slot that held an alias, and resets that waited for a store in flight.
static COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
pub(crate) const C_ALIAS: usize = 0;
pub(crate) const C_ALIAS_BYTES: usize = 1;
pub(crate) const C_TITLE: usize = 2;
pub(crate) const C_FILLS: usize = 3;
pub(crate) const C_FILLED: usize = 4;
const C_RESETS: usize = 5;
const C_WAITS: usize = 6;

pub(crate) fn count(i: usize, n: u64) {
    COUNTS[i].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

/// `[alias stores, alias bytes, title stores, looks, looks that found an
/// alias, resets of an alias, resets that waited]` since the last call.
pub fn take_own_counts() -> [u64; 7] {
    std::array::from_fn(|i| COUNTS[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

impl OwnWrites {
    /// The map of watch `watch` over `range` (its units start in the 64 KiB
    /// page `first_page`; `npages` pages), every page `UNKNOWN`.
    pub(super) fn new(watch: u32, range: Range, first_page: u64, npages: usize) -> OwnWrites {
        OwnWrites {
            watch,
            range,
            first_page,
            slots: (0..npages)
                .map(|_| Slot {
                    alias: AtomicUsize::new(UNKNOWN),
                    inflight: AtomicU32::new(0),
                })
                .collect(),
        }
    }

    /// The watched range.
    pub fn range(&self) -> Range {
        self.range
    }

    /// The slot index of the 64 KiB virtual page at `va` (inside the watch).
    fn index(&self, va: u64) -> usize {
        ((va - self.first_page) / PAGE) as usize
    }

    /// The slot's value now (under the table's lock: exact).
    pub(super) fn get(&self, j: usize) -> usize {
        self.slots
            .get(j)
            .map_or(TITLE, |s| s.alias.load(Ordering::SeqCst))
    }

    /// Sets the slot of page `j` (under the table's lock; only from
    /// `UNKNOWN`, never over an alias: a change of an alias is a reset).
    pub(super) fn set(&self, j: usize, v: usize) {
        if let Some(s) = self.slots.get(j) {
            let _ = s
                .alias
                .compare_exchange(UNKNOWN, v, Ordering::SeqCst, Ordering::SeqCst);
        }
    }

    /// Page `j` changed (under the table's lock): its slot is `UNKNOWN`, and
    /// no own store through its old alias is in flight when this returns.
    pub(super) fn invalidate(&self, j: usize) {
        let Some(s) = self.slots.get(j) else {
            return;
        };
        let old = s.alias.swap(UNKNOWN, Ordering::SeqCst);
        if old > TITLE {
            count(C_RESETS, 1);
            wait_out(s);
        }
    }

    /// Every page (the watch is going): each slot is `to` from now on (the
    /// caller's `TITLE` for a watch that is gone), with no store through an
    /// old alias in flight when this returns.
    pub(super) fn invalidate_all(&self, to: usize) {
        for s in self.slots.iter() {
            let old = s.alias.swap(to, Ordering::SeqCst);
            if old > TITLE {
                count(C_RESETS, 1);
                wait_out(s);
            }
        }
    }

    /// Stores `src` at title address `va` through the pages' aliases, a page
    /// at a time (see the module doc). Lock-free; the caller has read its
    /// source already. On a miss, the pages before it may hold their part
    /// already: the caller stores all of `src` again (the same bytes), at the
    /// title address or here after a look.
    pub(crate) fn try_write(&self, va: u64, src: &[u8]) -> Result<(), OwnMiss> {
        let len = src.len() as u64;
        let Some(end) = va.checked_add(len) else {
            return Err(OwnMiss::NotOurs);
        };
        if len == 0 || va < self.range.start || end > self.range.end {
            return Err(OwnMiss::NotOurs);
        }
        let (j0, j1) = (self.index(va), self.index(end - 1));
        let Some(slots) = self.slots.get(j0..=j1) else {
            return Err(OwnMiss::NotOurs);
        };
        let mut done = 0u64;
        for (k, s) in slots.iter().enumerate() {
            // In flight before the look: a reset after it waits for the copy.
            s.inflight.fetch_add(1, Ordering::SeqCst);
            let alias = s.alias.load(Ordering::SeqCst);
            let miss = match alias {
                UNKNOWN => Some(OwnMiss::Unknown(j0 + k)),
                TITLE => Some(OwnMiss::Title),
                _ => None,
            };
            if miss.is_none() {
                let page_va = self.first_page + (j0 + k) as u64 * PAGE;
                let from = (va + done).max(page_va);
                let to = end.min(page_va + PAGE);
                let n = (to - from) as usize;
                let at = alias + (from - page_va) as usize;
                // SAFETY: `at` is inside the 64 KiB page's alias, read above
                // while in flight (a view of the page's section, mapped and
                // committed over it while the slot holds it: the slot is
                // reset, and this store waited for, before the view can go),
                // `n` bytes from `from`, which the page holds; `src[done..]`
                // has them.
                unsafe {
                    std::ptr::copy_nonoverlapping(src.as_ptr().add(done as usize), at as *mut u8, n)
                };
                done += n as u64;
            }
            s.inflight.fetch_sub(1, Ordering::Release);
            if let Some(m) = miss {
                return Err(m);
            }
        }
        Ok(())
    }
}

/// Waits until no own store is in flight on `s` (its old alias was read
/// before the reset; it only copies, so it ends soon).
fn wait_out(s: &Slot) {
    let mut spins = 0u32;
    while s.inflight.load(Ordering::SeqCst) != 0 {
        if spins == 0 {
            count(C_WAITS, 1);
        }
        spins = spins.saturating_add(1);
        #[cfg(not(loom))]
        if spins < 128 {
            std::hint::spin_loop();
            continue;
        }
        crate::sync::thread::yield_now();
    }
}
