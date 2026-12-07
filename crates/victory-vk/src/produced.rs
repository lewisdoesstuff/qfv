//! Bytes the card already holds for a range of title memory (B2 Phase 2b
//! Stage 2, `VICTORY_VK_GPU_BCPACK_DIRECT`): the `produced()` seam between
//! DirectStorage's BCPack decode on the card (`bcpack_gpu`, victory-gpu's
//! `vk_bcpack`) and the texture uploads (`tex::prepare_upload_ring_hashed`).
//!
//! # What it saves, and what it does not
//!
//! A BCPack request decoded on the card leaves its BC blocks in the
//! decoder's slab (device-local). DirectStorage still copies them back and
//! writes them into the title's destination: title memory stays the
//! truth, because the runtime itself reads it again later (a level grown
//! back in by the residency policy, a texture re-armed after a shrink,
//! stand-ins, the audit's hashes, any CPU read), and nothing proves the
//! title never reads a destination on the CPU. The write tells the GPU
//! side, as before, and the texture's next upload of those subresources
//! would read title memory, copy the raw tiled bytes into the staging ring
//! and send them over the bus again. With this seam, a GPU-detiled
//! subresource whose whole raw span lies in one produced range reads the
//! slab instead: no CPU read of title memory, no staging copy, no upload of
//! the raw bytes. Everything else (the dirty marks, the subresource made
//! clean and resident by the upload, the fallbacks) is the normal path.
//!
//! # The rules
//!
//! - **Ranges.** An entry is a title range `[va, va + len)` whose bytes are
//!   at a slot of the slab (`Slot`, in a batch's region numbered `seq`).
//!   Entries do not overlap: a newer one replaces what it covers. An upload
//!   is served only from one entry that contains its whole span.
//! - **Coherence.** DirectStorage inserts an entry only after the bytes are
//!   in title memory and the write was told (`title_memory_written`, which
//!   [`invalidate`]s older entries there). Any later write the GPU side is
//!   told of ([`invalidate`], from victory-gpu's `title_memory_written` and
//!   `writing`) drops the entries it touches: the slab no longer holds what
//!   title memory does.
//! - **Slab reuse.** A batch claims its slab span first ([`Produced::claim`]):
//!   the regions and entries there are gone, and the leases of uploads that
//!   read it are returned. The card must not write the span until none of
//!   them is held ([`crate::mem::staging::StagingRing::held`]); the decoder
//!   waits a bounded time and otherwise gives the batch to the CPU
//!   ([`Produced::unclaim`]). Leases of dropped entries are kept as
//!   orphans until a claim has seen them free ([`Produced::forget`]).
//! - **Leases.** An upload served from the slab takes a 4-byte piece of the
//!   staging ring as its lease ([`lease_for_upload`]) and hands it on as it
//!   does its raw piece: committed at the submission's epoch, freed by
//!   `recycle` once that passed, or cancelled if the upload is dropped.
//!   The ring is taken before this module's lock, and a claim reads the ring
//!   after letting go of it: neither lock is held inside the other.
//! - **A late insert.** A slot whose region was claimed again meanwhile is
//!   refused ([`Produced::insert`] returns `false`): the request was
//!   already completed normally, so nothing is lost.
//!
//! # Limits, and what follows
//!
//! - **Visibility across queues.** The decoder's batch ends with a barrier
//!   that makes its writes available to every later command, and is waited
//!   for on the host before any slot is offered; the upload is submitted on
//!   the device's own queue after that. A semaphore from the background
//!   queue would be the spec's way; the host wait is what the slab's
//!   concurrent sharing relied on already.
//! - **Physical-page destinations** are not offered (dstorage's
//!   `produced_target`): the title addresses showing those pages would have
//!   to come from `xmem`'s views. Most streamed textures land in plain
//!   destinations; the 10 s line's `slab_*` figures say how many hit.
//! - **Uncompressed DirectStorage reads** (and zlib-only ones) could use
//!   the same seam only with a producer on the card: today their bytes go
//!   from the file to host memory and never touch the card before the
//!   upload, so there is nothing to offer. The follow-up is a device-local
//!   ring the read's bytes are copied into on the background queue
//!   (`input_dev` is that copy for BCPack's input) and offered as here;
//!   it saves the upload's CPU read of title memory and its staging copy,
//!   not the bus (the bytes cross it once either way), so it pays only for
//!   reads a texture upload follows. [`Produced::insert`] and
//!   [`Produced::claim`] need no change for it: a second producer needs its
//!   own slab address (an entry would carry its buffer) and its own seq
//!   space.
//! - **The copy back stays.** Skipping it would make title memory stale
//!   for the runtime's own readers above; the saving here is the upload's
//!   side.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

use ash::vk;

use crate::mem::staging::{Direction, Staged, StagingRing, Ticket};

/// `VICTORY_VK_GPU_BCPACK_DIRECT=1` (default 0, until an A/B): with
/// `VICTORY_VK_GPU_BCPACK=1` and `VICTORY_VK_GPU_BCPACK_UNPACK=1`, the
/// decoder's slab becomes a ring and every stream's blocks are offered to
/// the texture uploads through this module (which only read them with
/// `VICTORY_VK_GPU_DETILE=1`).
pub fn direct_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_GPU_BCPACK_DIRECT").is_ok_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
    })
}

/// A stream's bytes in the slab: `len` bytes at `offset`, in the batch
/// region `seq`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slot {
    pub seq: u64,
    pub offset: u64,
    pub len: u64,
}

/// What a batch claimed ([`Produced::claim`]): its region's number, and the
/// leases that must be free before the card writes the span.
#[derive(Debug, Default)]
pub struct Claim {
    pub seq: u64,
    pub wait: Vec<Ticket>,
}

#[derive(Clone, Copy, Debug)]
struct Region {
    seq: u64,
    start: u64,
    end: u64,
}

#[derive(Debug)]
struct Entry {
    len: u64,
    slot: Slot,
    leases: Vec<Ticket>,
}

/// Counters since the start: entries inserted, refused (stale slot),
/// replaced or invalidated by a write, dropped by a claim; uploads served,
/// and lookups that found nothing; claims that had to wait, and claims
/// given up.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub inserted: u64,
    pub refused: u64,
    pub invalidated: u64,
    pub reclaimed: u64,
    pub served: u64,
    pub missed: u64,
    pub waited: u64,
    pub unclaimed: u64,
}

/// The registry (one per process: [`global`]; tests make their own).
#[derive(Debug, Default)]
pub struct Produced {
    /// The slab: its buffer and device address (0: none yet).
    buffer: vk::Buffer,
    address: u64,
    /// Batch regions whose bytes are still in the slab.
    regions: Vec<Region>,
    /// Entries by start address; they never overlap.
    entries: BTreeMap<u64, Entry>,
    /// Leases of entries dropped while an upload may still read them:
    /// (slab span, lease).
    orphans: Vec<(u64, u64, Ticket)>,
    next_seq: u64,
    counts: Counts,
}

fn overlaps(a: (u64, u64), b: (u64, u64)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

impl Produced {
    pub fn new() -> Produced {
        Produced::default()
    }

    /// The slab entries' bytes live in.
    pub fn set_slab(&mut self, buffer: vk::Buffer, address: u64) {
        self.buffer = buffer;
        self.address = address;
    }

    pub fn counts(&self) -> Counts {
        self.counts
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Drops the entry at `start` (its leases become orphans).
    fn drop_entry(&mut self, start: u64) {
        if let Some(e) = self.entries.remove(&start) {
            let span = (e.slot.offset, e.slot.offset + e.slot.len);
            self.orphans
                .extend(e.leases.into_iter().map(|t| (span.0, span.1, t)));
        }
    }

    /// The starts of the entries that overlap title range `[va, end)`.
    fn touching(&self, va: u64, end: u64) -> Vec<u64> {
        // The one entry that starts before `va` may reach into it.
        let before = self
            .entries
            .range(..va)
            .next_back()
            .filter(|(s, e)| **s + e.len > va)
            .map(|(s, _)| *s);
        before
            .into_iter()
            .chain(self.entries.range(va..end).map(|(s, _)| *s))
            .collect()
    }

    /// A batch is about to write slab bytes `[start, end)`: the regions
    /// and entries there are gone. Returns the region's number and the
    /// leases (of the entries dropped now, and of orphans there) that must
    /// be free first.
    pub fn claim(&mut self, start: u64, end: u64) -> Claim {
        let span = (start, end);
        self.regions.retain(|r| !overlaps((r.start, r.end), span));
        let gone: Vec<u64> = self
            .entries
            .iter()
            .filter(|(_, e)| overlaps((e.slot.offset, e.slot.offset + e.slot.len), span))
            .map(|(s, _)| *s)
            .collect();
        self.counts.reclaimed += gone.len() as u64;
        for s in gone {
            self.drop_entry(s);
        }
        self.next_seq += 1;
        let seq = self.next_seq;
        self.regions.push(Region { seq, start, end });
        let wait: Vec<Ticket> = self
            .orphans
            .iter()
            .filter(|o| overlaps((o.0, o.1), span))
            .map(|o| o.2)
            .collect();
        if !wait.is_empty() {
            self.counts.waited += 1;
        }
        Claim { seq, wait }
    }

    /// The batch of region `seq` never ran (its leases stayed held): the
    /// region is dropped; its orphans stay for the next claim.
    pub fn unclaim(&mut self, seq: u64) {
        self.regions.retain(|r| r.seq != seq);
        self.counts.unclaimed += 1;
    }

    /// `tickets` were seen free: no upload reads their spans any more.
    pub fn forget(&mut self, tickets: &[Ticket]) {
        self.orphans.retain(|o| !tickets.contains(&o.2));
    }

    /// Title range `[va, va + len)` now holds the bytes of `slot`. `false`
    /// (nothing kept) if the slot's region was claimed again since, or the
    /// slot is not inside it, or the lengths differ.
    pub fn insert(&mut self, va: u64, len: u64, slot: Slot) -> bool {
        let live = self.regions.iter().any(|r| {
            r.seq == slot.seq && slot.offset >= r.start && slot.offset + slot.len <= r.end
        });
        if !live || len == 0 || len != slot.len || self.address == 0 {
            self.counts.refused += 1;
            return false;
        }
        let end = va.saturating_add(len);
        for s in self.touching(va, end) {
            self.counts.invalidated += 1;
            self.drop_entry(s);
        }
        self.entries.insert(
            va,
            Entry {
                len,
                slot,
                leases: Vec::new(),
            },
        );
        self.counts.inserted += 1;
        true
    }

    /// Title memory `[va, va + len)` was written by someone else: the
    /// entries there are dropped. Returns how many.
    pub fn invalidate(&mut self, va: u64, len: u64) -> usize {
        let gone = self.touching(va, va.saturating_add(len));
        self.counts.invalidated += gone.len() as u64;
        for &s in &gone {
            self.drop_entry(s);
        }
        gone.len()
    }

    /// The device address of title byte `start` in the slab, if one entry
    /// holds all of `[start, end)`; `lease` is recorded on it (a claim of
    /// its span waits for it).
    pub fn lease(&mut self, start: u64, end: u64, lease: Ticket) -> Option<u64> {
        let found = self
            .entries
            .range_mut(..=start)
            .next_back()
            .filter(|(s, e)| end > start && end <= **s + e.len);
        let Some((s, e)) = found else {
            self.counts.missed += 1;
            return None;
        };
        e.leases.push(lease);
        self.counts.served += 1;
        Some(self.address + e.slot.offset + (start - *s))
    }

    /// Where an upload reads from: the slab buffer.
    pub fn buffer(&self) -> vk::Buffer {
        self.buffer
    }
}

static GLOBAL: Mutex<Produced> = Mutex::new(Produced {
    buffer: vk::Buffer::null(),
    address: 0,
    regions: Vec::new(),
    entries: BTreeMap::new(),
    orphans: Vec::new(),
    next_seq: 0,
    counts: Counts {
        inserted: 0,
        refused: 0,
        invalidated: 0,
        reclaimed: 0,
        served: 0,
        missed: 0,
        waited: 0,
        unclaimed: 0,
    },
});
/// Whether [`GLOBAL`] may hold an entry (the hot paths skip its lock when
/// not).
static ANY: AtomicBool = AtomicBool::new(false);
/// Bytes of raw tiled source the uploads read from the slab instead of
/// staging them.
static SERVED_BYTES: AtomicU64 = AtomicU64::new(0);

/// The process's registry. Keep [`publish`] in step after a change.
pub fn global() -> MutexGuard<'static, Produced> {
    GLOBAL.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Says whether the registry holds entries, for the lock-free checks.
pub fn publish(p: &Produced) {
    ANY.store(!p.is_empty(), Ordering::Release);
}

/// A write to title memory `[va, va + len)` that is not the producer's own.
pub fn invalidate(va: u64, len: u64) {
    if !ANY.load(Ordering::Acquire) || len == 0 {
        return;
    }
    let mut g = global();
    g.invalidate(va, len);
    publish(&g);
}

/// An upload of title bytes `[start, end)`: the device address of `start`
/// in the slab and the lease piece (handed on with the upload's tickets),
/// or `None` (staged from title memory as before).
pub fn lease_for_upload(ring: &StagingRing, start: u64, end: u64) -> Option<(u64, Staged)> {
    if !ANY.load(Ordering::Acquire) {
        return None;
    }
    let piece = ring.take(Direction::Up, 4, 4).ok()?;
    let at = global().lease(start, end, piece.ticket);
    match at {
        Some(a) => {
            SERVED_BYTES.fetch_add(end - start, Ordering::Relaxed);
            Some((a, piece))
        }
        None => {
            ring.cancel(&[piece.ticket]);
            None
        }
    }
}

/// (counters, bytes served from the slab) since the start.
pub fn counts() -> (Counts, u64) {
    (global().counts(), SERVED_BYTES.load(Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reg() -> Produced {
        let mut p = Produced::new();
        p.set_slab(vk::Buffer::null(), 0x1_0000_0000);
        p
    }

    fn slot(c: &Claim, offset: u64, len: u64) -> Slot {
        Slot {
            seq: c.seq,
            offset,
            len,
        }
    }

    #[test]
    fn a_contained_range_is_served_at_its_offset() {
        let mut p = reg();
        let c = p.claim(0, 0x3_0000);
        assert!(c.wait.is_empty());
        assert!(p.insert(0x7000_0000, 0x1_0000, slot(&c, 0x100, 0x1_0000)));
        assert!(p.insert(0x7001_0000, 0x1_0000, slot(&c, 0x1_0100, 0x1_0000)));
        // Whole entry, and a sub-span of one.
        assert_eq!(
            p.lease(0x7000_0000, 0x7001_0000, Ticket(1)),
            Some(0x1_0000_0100)
        );
        assert_eq!(
            p.lease(0x7001_0040, 0x7001_0080, Ticket(2)),
            Some(0x1_0000_0100 + 0x1_0040)
        );
        assert_eq!(p.counts().served, 2);
    }

    #[test]
    fn spans_across_entries_or_outside_fall_back() {
        let mut p = reg();
        let c = p.claim(0, 0x3_0000);
        assert!(p.insert(0x7000_0000, 0x1_0000, slot(&c, 0, 0x1_0000)));
        assert!(p.insert(0x7001_0000, 0x1_0000, slot(&c, 0x1_0000, 0x1_0000)));
        // Two adjacent entries are not one span (their slots need not be).
        assert_eq!(p.lease(0x7000_8000, 0x7001_8000, Ticket(1)), None);
        // Before, after, empty.
        assert_eq!(p.lease(0x6fff_ff00, 0x7000_0100, Ticket(2)), None);
        assert_eq!(p.lease(0x7002_0000, 0x7002_0100, Ticket(3)), None);
        assert_eq!(p.lease(0x7000_0000, 0x7000_0000, Ticket(4)), None);
        assert_eq!(p.counts().missed, 4);
        assert_eq!(p.counts().served, 0);
    }

    #[test]
    fn a_write_drops_what_it_touches_only() {
        let mut p = reg();
        let c = p.claim(0, 0x3_0000);
        assert!(p.insert(0x7000_0000, 0x1_0000, slot(&c, 0, 0x1_0000)));
        assert!(p.insert(0x7001_0000, 0x1_0000, slot(&c, 0x1_0000, 0x1_0000)));
        // One byte at the end of the first.
        assert_eq!(p.invalidate(0x7000_ffff, 1), 1);
        assert_eq!(p.lease(0x7000_0000, 0x7000_0100, Ticket(1)), None);
        assert!(p.lease(0x7001_0000, 0x7001_0100, Ticket(2)).is_some());
        // A write just past the end touches nothing.
        assert_eq!(p.invalidate(0x7002_0000, 0x100), 0);
        assert_eq!(p.len(), 1);
    }

    #[test]
    fn a_newer_insert_replaces_what_it_covers() {
        let mut p = reg();
        let c = p.claim(0, 0x4_0000);
        assert!(p.insert(0x7000_0000, 0x2_0000, slot(&c, 0, 0x2_0000)));
        assert!(p.insert(0x7001_0000, 0x1_0000, slot(&c, 0x2_0000, 0x1_0000)));
        assert_eq!(p.len(), 1);
        assert_eq!(
            p.lease(0x7001_0000, 0x7002_0000, Ticket(1)),
            Some(0x1_0000_0000 + 0x2_0000)
        );
        assert_eq!(p.lease(0x7000_0000, 0x7000_0100, Ticket(2)), None);
    }

    #[test]
    fn a_slot_of_a_reclaimed_region_is_refused() {
        let mut p = reg();
        let old = p.claim(0, 0x2_0000);
        // The next batch wraps over the same span before the worker
        // inserts the old batch's stream.
        let new = p.claim(0, 0x1_0000);
        assert!(!p.insert(0x7000_0000, 0x1_0000, slot(&old, 0, 0x1_0000)));
        assert!(p.insert(0x7000_0000, 0x1_0000, slot(&new, 0, 0x1_0000)));
        // A slot outside its region, or of the wrong length.
        assert!(!p.insert(0x7100_0000, 0x1_0000, slot(&new, 0x8000, 0x1_0000)));
        assert!(!p.insert(0x7100_0000, 0x8000, slot(&new, 0, 0x1_0000)));
        assert_eq!(p.counts().refused, 3);
    }

    #[test]
    fn no_slab_no_entries() {
        let mut p = Produced::new();
        let c = p.claim(0, 0x1_0000);
        assert!(!p.insert(0x7000_0000, 0x1_0000, slot(&c, 0, 0x1_0000)));
    }

    #[test]
    fn a_claim_waits_for_the_leases_on_its_span() {
        let mut p = reg();
        let c = p.claim(0, 0x2_0000);
        assert!(p.insert(0x7000_0000, 0x1_0000, slot(&c, 0, 0x1_0000)));
        assert!(p.insert(0x7001_0000, 0x1_0000, slot(&c, 0x1_0000, 0x1_0000)));
        assert!(p.lease(0x7000_0000, 0x7001_0000, Ticket(7)).is_some());
        assert!(p.lease(0x7001_0000, 0x7002_0000, Ticket(8)).is_some());
        // A claim of the first slot's span: that entry goes, its lease is
        // waited for; the other stays.
        let next = p.claim(0, 0x8000);
        assert_eq!(next.wait, vec![Ticket(7)]);
        assert_eq!(p.lease(0x7000_0000, 0x7000_0100, Ticket(9)), None);
        assert!(p.lease(0x7001_0000, 0x7001_0100, Ticket(10)).is_some());
        // Given up (lease still held): the orphan stays for the next try.
        p.unclaim(next.seq);
        let again = p.claim(0, 0x8000);
        assert_eq!(again.wait, vec![Ticket(7)]);
        // Seen free: forgotten, the next claim waits for nothing there.
        p.forget(&again.wait);
        assert!(p.claim(0, 0x8000).wait.is_empty());
        assert_eq!(p.counts().unclaimed, 1);
    }

    #[test]
    fn an_invalidated_entry_keeps_its_leases_until_free() {
        let mut p = reg();
        let c = p.claim(0x1000, 0x2000);
        assert!(p.insert(0x7000_0000, 0x1000, slot(&c, 0x1000, 0x1000)));
        assert!(p.lease(0x7000_0000, 0x7000_1000, Ticket(3)).is_some());
        assert_eq!(p.invalidate(0x7000_0800, 4), 1);
        // A claim elsewhere does not wait for it ...
        assert!(p.claim(0x4000, 0x5000).wait.is_empty());
        // ... one over its slab span does.
        assert_eq!(p.claim(0x1800, 0x1900).wait, vec![Ticket(3)]);
    }

    #[test]
    fn the_global_fast_path_is_off_when_empty() {
        // Nothing inserted in the process's registry by the tests: the
        // lock-free checks say no without touching it.
        assert!(!ANY.load(Ordering::Acquire));
        invalidate(0x7000_0000, 0x1000);
    }
}
