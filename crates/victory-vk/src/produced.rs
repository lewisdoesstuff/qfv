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
//!   at a slot of the slab (`Slot`, in a batch's region numbered `seq`,
//!   written by the decoder's batch of timeline value `ready`). Entries do
//!   not overlap: a newer one replaces what it covers. An upload is served
//!   only from one entry that contains its whole span.
//! - **Coherence.** DirectStorage inserts an entry only after the bytes are
//!   in title memory and the write was told (`title_memory_written`, which
//!   [`invalidate`]s older entries there), unless it completed the request
//!   early (below). Any later write the GPU side is told of ([`invalidate`],
//!   from victory-gpu's `title_memory_written` and `writing`) drops the
//!   entries it touches: the slab no longer holds what title memory does.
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
//! - **The card's order.** The upload that reads a slot waits on the
//!   decoder's timeline for the slot's `ready` value: [`lease_for_upload`]
//!   notes it, and the submitter's release takes it ([`take_upload_wait`])
//!   as one more semaphore wait of the batch that carries the upload. That
//!   is the spec's cross-queue order; the decoder records no barrier with
//!   every later command as its scope, so its lanes' batches overlap.
//! - **A late insert.** A slot whose region was claimed again meanwhile is
//!   refused ([`Produced::insert`] returns `false`): the request was
//!   already completed normally, so nothing is lost.
//!
//! # Early completion (`VICTORY_VK_DS_EARLY`, T2.5 part 3): invariant DS-1
//!
//! A request may complete when its decode is *submitted*, with no write of
//! title memory at all ([`Produced::insert_early`]): its entry is then
//! *early*, the only copy of those bytes. **DS-1:** for every byte of such
//! a destination, either title memory holds it, or an early entry (in the
//! registry, or pinned while it is being copied back) does. Never neither.
//! What keeps it:
//!
//! - **Materialise before the bytes go.** Whatever would drop an early
//!   entry turns it into a [`Job`] first (the entry's bytes to copy from
//!   the slab into title memory) and pins its slab span until the job is
//!   [`Produced::done`]: a claim of the span ([`Claim::materialize`], run by
//!   the decoder before the card writes the span), a title write the GPU
//!   side is told of (the bytes outside the write: the title's win), a newer
//!   entry over part of it (the part it does not cover), and a CPU touch
//!   ([`cpu_touch`], all of it, before the access goes on).
//! - **Pins.** A claim over a pinned span is refused ([`Claim::pinned`]:
//!   the decoder retries or decodes on the CPU); a CPU touch of a pinned
//!   title range waits for the job to finish.
//! - **CPU reads.** Only a fault can see one: the units of an early
//!   destination must be card-owned (no access) and the fault path must
//!   call [`cpu_touch`] before any other handling opens the unit. That
//!   path belongs to the guards (victory-gpu's `watch`, victory-mem's
//!   ownership), so early completion stays off ([`early_live`]) until it
//!   calls [`install_fault_hook`]. [`Produced::holds`] checks DS-1 (tests,
//!   `VICTORY_VK_DS_EARLY_CHECK`).
//!
//! The DS-destination read census (`VICTORY_DS_READ_CENSUS=1`, [`Census`])
//! counts, per destination shape, DirectStorage writes and CPU reads seen
//! through the same fault path, and writes the shapes never read as an
//! allowlist; early completion is meant to apply only to those.
//!
//! # Limits, and what follows
//!
//! - **Physical-page destinations** are not offered (dstorage's
//!   `produced_target`): the title addresses showing those pages would have
//!   to come from `xmem`'s views. Most streamed textures land in plain
//!   destinations; the 10 s line's `slab_*` figures say how many hit.
//! - **Uncompressed DirectStorage reads** (`VICTORY_VK_DS_RAW_VRAM`, part
//!   4) use the same seam once early completion is live: the read's bytes
//!   are copied into a slab span on the background queue
//!   (`bcpack_gpu::BcpackGpu::stage_raw`) and inserted early, as a
//!   decode's are.
//! - **The copy back stays** unless the request completed early: skipping
//!   it would make title memory stale for the runtime's own readers above.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock, PoisonError};

use ash::vk;

use crate::mem::staging::{Direction, Staged, StagingRing, Ticket};

fn env_on(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

/// `VICTORY_VK_GPU_BCPACK_DIRECT=1` (default 0, until an A/B): with
/// `VICTORY_VK_GPU_BCPACK=1` and `VICTORY_VK_GPU_BCPACK_UNPACK=1`, the
/// decoder's slab becomes a ring and every stream's blocks are offered to
/// the texture uploads through this module (which only read them with
/// `VICTORY_VK_GPU_DETILE=1`).
pub fn direct_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_on("VICTORY_VK_GPU_BCPACK_DIRECT"))
}

/// `VICTORY_VK_DS_EARLY=1` (default 0) was asked for (part 3; needs
/// `VICTORY_VK_GPU_BCPACK_DIRECT`).
pub fn early_asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_on("VICTORY_VK_DS_EARLY"))
}

/// `VICTORY_VK_DS_RAW_VRAM=1` (default 0) was asked for (part 4; needs
/// early completion).
pub fn raw_vram_asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_on("VICTORY_VK_DS_RAW_VRAM"))
}

/// `VICTORY_DS_READ_CENSUS=1` (default 0, diagnostic): [`Census`].
pub fn census_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_on("VICTORY_DS_READ_CENSUS"))
}

/// Set once the guards' fault path calls [`cpu_touch`] first for every
/// fault in title memory (see the module doc).
static FAULT_HOOK: AtomicBool = AtomicBool::new(false);

/// The guards' fault path says it calls [`cpu_touch`] before it opens a
/// unit for any access: early completion may go live.
pub fn install_fault_hook() {
    FAULT_HOOK.store(true, Ordering::Release);
}

/// Early completion is live: asked for, the direct path on, and a fault
/// path that materialises on a CPU touch ([`install_fault_hook`]).
/// Logs once why not, when asked for.
pub fn early_live() -> bool {
    if !early_asked() {
        return false;
    }
    let live = direct_on() && FAULT_HOOK.load(Ordering::Acquire);
    static TOLD: AtomicBool = AtomicBool::new(false);
    if !live && !TOLD.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            direct = direct_on(),
            fault_hook = FAULT_HOOK.load(Ordering::Acquire),
            "VICTORY_VK_DS_EARLY: off (needs VICTORY_VK_GPU_BCPACK_DIRECT=1 and the guards' fault path calling produced::cpu_touch)"
        );
    }
    live
}

/// Uncompressed reads straight to the slab: asked for, and early
/// completion live.
pub fn raw_vram_live() -> bool {
    raw_vram_asked() && early_live()
}

/// A stream's bytes in the slab: `len` bytes at `offset`, in the batch
/// region `seq`, written by the decoder's batch of timeline value `ready`
/// (0: nothing to wait for).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slot {
    pub seq: u64,
    pub offset: u64,
    pub len: u64,
    pub ready: u64,
}

/// What a batch claimed ([`Produced::claim`]): its region's number, the
/// leases that must be free before the card writes the span, the early
/// entries there to copy back first (then [`Produced::done`]), and whether
/// another thread's copy-back still pins part of the span (then the claim
/// must be given up: [`Produced::unclaim`]).
#[derive(Debug, Default)]
pub struct Claim {
    pub seq: u64,
    pub wait: Vec<Ticket>,
    pub materialize: Vec<Job>,
    pub pinned: bool,
}

/// Bytes to copy from the slab into title memory: title `[va, va + len)`
/// from slab offset `offset`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub va: u64,
    pub offset: u64,
    pub len: u64,
}

/// Why an early entry is materialised.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    /// Its slab span is claimed by a later batch.
    Evict,
    /// The CPU touched it ([`cpu_touch`]).
    Fault,
    /// The title (or the kernel) wrote part of it: the rest.
    Write,
    /// A newer entry covers part of it: the rest.
    Replace,
}

/// An early entry's materialisation: its pieces (none if every byte was
/// written over), to copy once the decoder's timeline reaches `ready`; the
/// slab span stays pinned until [`Produced::done`] with `id`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Job {
    pub id: u64,
    pub ready: u64,
    pub pieces: Vec<Piece>,
    pub why: Why,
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
    /// Title memory does not hold the bytes (DS-1: this entry does).
    early: bool,
}

/// A job in progress: its slab span and title range stay the entry's.
#[derive(Clone, Copy, Debug)]
struct Pin {
    id: u64,
    slab: (u64, u64),
    title: (u64, u64),
}

/// Counters since the start: entries inserted, refused (stale slot),
/// replaced or invalidated by a write, dropped by a claim; uploads served,
/// and lookups that found nothing; claims that had to wait, and claims
/// given up. Early completion: entries inserted early, materialised (by
/// reason), materialisations that failed (DS-1 broken: logged), claims
/// refused for a pin, and leases of a slot with a timeline value.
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
    pub early: u64,
    pub on_evict: u64,
    pub on_fault: u64,
    pub on_write: u64,
    pub on_replace: u64,
    pub failed: u64,
    pub pinned: u64,
    pub ready_leases: u64,
}

/// The registry (one per process: [`global`]; tests make their own).
#[derive(Debug, Default)]
pub struct Produced {
    /// The slab: its buffer and device address (0: none yet).
    buffer: vk::Buffer,
    address: u64,
    /// The decoder's timeline semaphore (null: none yet).
    timeline: vk::Semaphore,
    /// Batch regions whose bytes are still in the slab.
    regions: Vec<Region>,
    /// Entries by start address; they never overlap.
    entries: BTreeMap<u64, Entry>,
    /// Leases of entries dropped while an upload may still read them:
    /// (slab span, lease).
    orphans: Vec<(u64, u64, Ticket)>,
    /// Early entries being copied back.
    pins: Vec<Pin>,
    /// Jobs made by inserts and invalidations, for the caller to run after
    /// letting go of the lock ([`Produced::take_jobs`]).
    jobs: Vec<Job>,
    next_seq: u64,
    next_job: u64,
    counts: Counts,
}

fn overlaps(a: (u64, u64), b: (u64, u64)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

/// `[start, end)` minus `cut` (empty `cut`: nothing cut): up to two ranges.
fn minus(start: u64, end: u64, cut: Option<(u64, u64)>) -> Vec<(u64, u64)> {
    let Some((a, b)) = cut.filter(|c| overlaps((start, end), *c)) else {
        return vec![(start, end)];
    };
    let mut out = Vec::with_capacity(2);
    if start < a {
        out.push((start, a));
    }
    if b < end {
        out.push((b, end));
    }
    out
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

    /// The decoder's timeline semaphore (the uploads wait on it).
    pub fn set_timeline(&mut self, timeline: vk::Semaphore) {
        self.timeline = timeline;
    }

    pub fn counts(&self) -> Counts {
        self.counts
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty() && self.pins.is_empty()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Early entries held (not yet in title memory), pins included.
    pub fn early_len(&self) -> usize {
        self.entries.values().filter(|e| e.early).count() + self.pins.len()
    }

    /// Drops the entry at `start` (its leases become orphans). An early
    /// one becomes a [`Job`] for its bytes outside `cut` (title bytes
    /// written over), pinned until done; returned (`None` for a plain one).
    fn drop_entry(&mut self, start: u64, cut: Option<(u64, u64)>, why: Why) -> Option<Job> {
        let e = self.entries.remove(&start)?;
        let span = (e.slot.offset, e.slot.offset + e.slot.len);
        self.orphans
            .extend(e.leases.into_iter().map(|t| (span.0, span.1, t)));
        if !e.early {
            return None;
        }
        let pieces: Vec<Piece> = minus(start, start + e.len, cut)
            .into_iter()
            .map(|(a, b)| Piece {
                va: a,
                offset: e.slot.offset + (a - start),
                len: b - a,
            })
            .collect();
        match why {
            Why::Evict => self.counts.on_evict += 1,
            Why::Fault => self.counts.on_fault += 1,
            Why::Write => self.counts.on_write += 1,
            Why::Replace => self.counts.on_replace += 1,
        }
        self.next_job += 1;
        let id = self.next_job;
        self.pins.push(Pin {
            id,
            slab: span,
            title: (start, start + e.len),
        });
        Some(Job {
            id,
            ready: e.slot.ready,
            pieces,
            why,
        })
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
    /// and entries there are gone. Returns the region's number, the leases
    /// (of the entries dropped now, and of orphans there) that must be free
    /// first, the early entries there to copy back first, and whether a
    /// copy-back in progress pins the span (give the claim up then).
    pub fn claim(&mut self, start: u64, end: u64) -> Claim {
        let span = (start, end);
        let pinned = self.pins.iter().any(|p| overlaps(p.slab, span));
        self.regions.retain(|r| !overlaps((r.start, r.end), span));
        let gone: Vec<u64> = self
            .entries
            .iter()
            .filter(|(_, e)| overlaps((e.slot.offset, e.slot.offset + e.slot.len), span))
            .map(|(s, _)| *s)
            .collect();
        self.counts.reclaimed += gone.len() as u64;
        let materialize: Vec<Job> = gone
            .into_iter()
            .filter_map(|s| self.drop_entry(s, None, Why::Evict))
            .collect();
        if pinned {
            self.counts.pinned += 1;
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
        Claim {
            seq,
            wait,
            materialize,
            pinned,
        }
    }

    /// The batch of region `seq` never ran (its leases stayed held, or a
    /// pin): the region is dropped; its orphans stay for the next claim.
    /// (The claim's own jobs must still be run and done: their entries are
    /// gone.)
    pub fn unclaim(&mut self, seq: u64) {
        self.regions.retain(|r| r.seq != seq);
        self.counts.unclaimed += 1;
    }

    /// `tickets` were seen free: no upload reads their spans any more.
    pub fn forget(&mut self, tickets: &[Ticket]) {
        self.orphans.retain(|o| !tickets.contains(&o.2));
    }

    /// Whether `slot` is a live slot of a region claimed and not reused.
    fn live(&self, len: u64, slot: &Slot) -> bool {
        self.regions
            .iter()
            .any(|r| r.seq == slot.seq && slot.offset >= r.start && slot.offset + slot.len <= r.end)
            && len != 0
            && len == slot.len
            && self.address != 0
    }

    fn put(&mut self, va: u64, len: u64, slot: Slot, early: bool) -> bool {
        if !self.live(len, &slot) {
            self.counts.refused += 1;
            return false;
        }
        let end = va.saturating_add(len);
        for s in self.touching(va, end) {
            self.counts.invalidated += 1;
            if let Some(job) = self.drop_entry(s, Some((va, end)), Why::Replace) {
                self.jobs.push(job);
            }
        }
        self.entries.insert(
            va,
            Entry {
                len,
                slot,
                leases: Vec::new(),
                early,
            },
        );
        self.counts.inserted += 1;
        if early {
            self.counts.early += 1;
        }
        true
    }

    /// Title range `[va, va + len)` now holds the bytes of `slot`. `false`
    /// (nothing kept) if the slot's region was claimed again since, or the
    /// slot is not inside it, or the lengths differ. An early entry it
    /// covers part of leaves a job for the rest ([`Produced::take_jobs`]).
    pub fn insert(&mut self, va: u64, len: u64, slot: Slot) -> bool {
        self.put(va, len, slot, false)
    }

    /// Early completion: title range `[va, va + len)` is meant to hold the
    /// bytes of `slot`, which only the slab holds (title memory is not
    /// written). `false` as [`Produced::insert`]: the caller must then
    /// write title memory itself before the request completes.
    pub fn insert_early(&mut self, va: u64, len: u64, slot: Slot) -> bool {
        self.put(va, len, slot, true)
    }

    /// Title memory `[va, va + len)` was written by someone else: the
    /// entries there are dropped (an early one leaves a job for its bytes
    /// outside the write). Returns how many.
    pub fn invalidate(&mut self, va: u64, len: u64) -> usize {
        let end = va.saturating_add(len);
        let gone = self.touching(va, end);
        self.counts.invalidated += gone.len() as u64;
        for &s in &gone {
            if let Some(job) = self.drop_entry(s, Some((va, end)), Why::Write) {
                self.jobs.push(job);
            }
        }
        gone.len()
    }

    /// The CPU touches title `[va, va + len)`: the early entries there
    /// become jobs for all of their bytes (run them before the access goes
    /// on), and whether a job in progress elsewhere pins part of the range
    /// (wait for it).
    pub fn touch(&mut self, va: u64, len: u64) -> (Vec<Job>, bool) {
        let end = va.saturating_add(len);
        let pinned = self.pins.iter().any(|p| overlaps(p.title, (va, end)));
        let early: Vec<u64> = self
            .touching(va, end)
            .into_iter()
            .filter(|s| self.entries[s].early)
            .collect();
        let jobs = early
            .into_iter()
            .filter_map(|s| self.drop_entry(s, None, Why::Fault))
            .collect();
        (jobs, pinned)
    }

    /// Whether a job in progress pins any of title `[va, va + len)`.
    pub fn pinned(&self, va: u64, len: u64) -> bool {
        let r = (va, va.saturating_add(len));
        self.pins.iter().any(|p| overlaps(p.title, r))
    }

    /// Job `id` has run (`ok`: its bytes are in title memory); its pin goes.
    pub fn done(&mut self, id: u64, ok: bool) {
        self.pins.retain(|p| p.id != id);
        if !ok {
            self.counts.failed += 1;
        }
    }

    /// The jobs inserts and invalidations made, to run after letting go of
    /// the lock.
    pub fn take_jobs(&mut self) -> Vec<Job> {
        std::mem::take(&mut self.jobs)
    }

    /// The device address of title byte `start` in the slab, and the
    /// decoder value the bytes are ready at, if one entry holds all of
    /// `[start, end)`; `lease` is recorded on it (a claim of its span waits
    /// for it).
    pub fn lease(&mut self, start: u64, end: u64, lease: Ticket) -> Option<(u64, u64)> {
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
        if e.slot.ready != 0 {
            self.counts.ready_leases += 1;
        }
        Some((self.address + e.slot.offset + (start - *s), e.slot.ready))
    }

    /// Where an upload reads from: the slab buffer.
    pub fn buffer(&self) -> vk::Buffer {
        self.buffer
    }

    /// DS-1 over title `[va, va + len)`: every byte not held by an early
    /// entry (or one being copied back) is one `title(start, end)` says
    /// title memory holds.
    pub fn holds(&self, va: u64, len: u64, title: &dyn Fn(u64, u64) -> bool) -> bool {
        let end = va.saturating_add(len);
        let mut covered: Vec<(u64, u64)> = self
            .entries
            .iter()
            .filter(|(_, e)| e.early)
            .map(|(s, e)| (*s, *s + e.len))
            .chain(self.pins.iter().map(|p| p.title))
            .filter(|r| overlaps(*r, (va, end)))
            .map(|(a, b)| (a.max(va), b.min(end)))
            .collect();
        covered.sort_unstable();
        let mut at = va;
        for (a, b) in covered {
            if a > at && !title(at, a) {
                return false;
            }
            at = at.max(b);
        }
        at >= end || title(at, end)
    }
}

static GLOBAL: Mutex<Produced> = Mutex::new(Produced {
    buffer: vk::Buffer::null(),
    address: 0,
    timeline: vk::Semaphore::null(),
    regions: Vec::new(),
    entries: BTreeMap::new(),
    orphans: Vec::new(),
    pins: Vec::new(),
    jobs: Vec::new(),
    next_seq: 0,
    next_job: 0,
    counts: Counts {
        inserted: 0,
        refused: 0,
        invalidated: 0,
        reclaimed: 0,
        served: 0,
        missed: 0,
        waited: 0,
        unclaimed: 0,
        early: 0,
        on_evict: 0,
        on_fault: 0,
        on_write: 0,
        on_replace: 0,
        failed: 0,
        pinned: 0,
        ready_leases: 0,
    },
});
/// A job finished (a CPU touch waiting for another thread's job).
static UNPINNED: Condvar = Condvar::new();
/// Whether [`GLOBAL`] may hold an entry (the hot paths skip its lock when
/// not).
static ANY: AtomicBool = AtomicBool::new(false);
/// Bytes of raw tiled source the uploads read from the slab instead of
/// staging them.
static SERVED_BYTES: AtomicU64 = AtomicU64::new(0);
/// The highest decoder value an upload leased a slot of since the last
/// release took it ([`take_upload_wait`]).
static UPLOAD_READY: AtomicU64 = AtomicU64::new(0);

/// The process's registry. Keep [`publish`] in step after a change.
pub fn global() -> MutexGuard<'static, Produced> {
    GLOBAL.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Says whether the registry holds entries, for the lock-free checks.
pub fn publish(p: &Produced) {
    ANY.store(!p.is_empty(), Ordering::Release);
}

/// What runs a materialisation: the decoder's side reads the slab, the
/// producer's side writes title memory.
pub trait Materializer: Send + Sync {
    /// Slab bytes `[offset, offset + out.len())`, written by the decoder's
    /// batch of value `ready`, into `out`; `false` if the card cannot.
    fn read_slab(&self, offset: u64, ready: u64, out: &mut [u8]) -> bool;
    /// `bytes` into title memory at `va` (the producer's own write, as its
    /// request would have made it).
    fn write_title(&self, va: u64, bytes: &[u8]) -> bool;
}

static MATERIALIZER: OnceLock<Box<dyn Materializer>> = OnceLock::new();

/// Sets the process's materialiser (once; later calls are ignored).
pub fn set_materializer(m: Box<dyn Materializer>) {
    let _ = MATERIALIZER.set(m);
}

/// Runs `job` with `m`: every piece read from the slab and written to
/// title memory. `false` if any failed.
pub fn run_job(m: &dyn Materializer, job: &Job) -> bool {
    let mut buf = Vec::new();
    job.pieces.iter().all(|p| {
        buf.clear();
        buf.resize(p.len as usize, 0);
        m.read_slab(p.offset, job.ready, &mut buf) && m.write_title(p.va, &buf)
    })
}

/// Runs `jobs` with the process's materialiser and marks them done. A job
/// that fails breaks DS-1 for its bytes: counted and logged.
pub fn run_jobs(jobs: Vec<Job>) {
    if jobs.is_empty() {
        return;
    }
    let results: Vec<(u64, bool)> = jobs
        .iter()
        .map(|job| {
            let ok = MATERIALIZER.get().is_some_and(|m| run_job(m.as_ref(), job));
            if !ok {
                tracing::error!(
                    ?job,
                    "produced: an early DirectStorage destination could not be copied back (DS-1 broken there)"
                );
            }
            (job.id, ok)
        })
        .collect();
    let mut g = global();
    for (id, ok) in results {
        g.done(id, ok);
    }
    publish(&g);
    drop(g);
    UNPINNED.notify_all();
}

/// A write to title memory `[va, va + len)` that is not the producer's own.
pub fn invalidate(va: u64, len: u64) {
    if !ANY.load(Ordering::Acquire) || len == 0 {
        return;
    }
    let jobs = {
        let mut g = global();
        g.invalidate(va, len);
        let jobs = g.take_jobs();
        publish(&g);
        jobs
    };
    run_jobs(jobs);
}

/// The guards' fault path, before it handles a CPU access to title
/// `[va, va + len)` (a read or a write): the early entries there are
/// copied into title memory first, and copies in progress there are
/// waited for. `true` if there was anything of ours there (the access
/// may go on now). Counted by the census.
pub fn cpu_touch(va: u64, len: u64) -> bool {
    if census_on() && len != 0 {
        census().note_read(va);
    }
    if !ANY.load(Ordering::Acquire) || len == 0 {
        return false;
    }
    let (jobs, mut pinned) = {
        let mut g = global();
        let (jobs, pinned) = g.touch(va, len);
        publish(&g);
        (jobs, pinned)
    };
    let mine = !jobs.is_empty();
    run_jobs(jobs);
    let any = mine || pinned;
    while pinned {
        let g = global();
        if !g.pinned(va, len) {
            break;
        }
        let g = UNPINNED
            .wait_timeout(g, std::time::Duration::from_millis(5))
            .unwrap_or_else(PoisonError::into_inner)
            .0;
        pinned = g.pinned(va, len);
    }
    any
}

/// An upload of title bytes `[start, end)`: the device address of `start`
/// in the slab and the lease piece (handed on with the upload's tickets),
/// or `None` (staged from title memory as before). The slot's decoder
/// value is noted for the release that carries the upload
/// ([`take_upload_wait`]).
pub fn lease_for_upload(ring: &StagingRing, start: u64, end: u64) -> Option<(u64, Staged)> {
    if !ANY.load(Ordering::Acquire) {
        return None;
    }
    let piece = ring.take(Direction::Up, 4, 4).ok()?;
    let at = global().lease(start, end, piece.ticket);
    match at {
        Some((a, ready)) => {
            SERVED_BYTES.fetch_add(end - start, Ordering::Relaxed);
            if ready != 0 {
                UPLOAD_READY.fetch_max(ready, Ordering::AcqRel);
            }
            Some((a, piece))
        }
        None => {
            ring.cancel(&[piece.ticket]);
            None
        }
    }
}

/// For the submitter's release, after its hook recorded the uploads: the
/// decoder's timeline and the value the slots they read are ready at, to
/// wait for in the same submission (`None`: nothing leased). Releases are
/// serialised, so what was leased since the last one is this one's (an
/// upload on another path only makes a release wait longer, never less).
pub fn take_upload_wait() -> Option<(vk::Semaphore, u64)> {
    if UPLOAD_READY.load(Ordering::Acquire) == 0 {
        return None;
    }
    let v = UPLOAD_READY.swap(0, Ordering::AcqRel);
    let timeline = global().timeline;
    (v != 0 && timeline != vk::Semaphore::null()).then_some((timeline, v))
}

/// (counters, bytes served from the slab) since the start.
pub fn counts() -> (Counts, u64) {
    (global().counts(), SERVED_BYTES.load(Ordering::Relaxed))
}

// ---------------------------------------------------------------------------
// The DS-destination read census.
// ---------------------------------------------------------------------------

/// A destination's shape, as the census keys it: BC format (0: not
/// BCPack), destination bytes, and an id of the creating site (0 if not
/// known).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Shape {
    pub format: u32,
    pub bytes: u32,
    pub site: u32,
}

/// The census (`VICTORY_DS_READ_CENSUS=1`): DirectStorage destinations by
/// title range and shape, with each shape's writes and CPU reads; the
/// shapes written and never read are the early-completion allowlist
/// (`D:/victory-data/ds-census.txt` by default,
/// `VICTORY_DS_CENSUS_FILE`).
#[derive(Debug, Default)]
pub struct Census {
    /// Title range start → (end, shape), the latest write there.
    ranges: BTreeMap<u64, (u64, Shape)>,
    /// Shape → (writes, CPU reads).
    shapes: BTreeMap<Shape, (u64, u64)>,
    /// Since the start: destinations noted, reads noted, reads that hit no
    /// noted destination.
    pub writes: u64,
    pub reads: u64,
    pub stray_reads: u64,
}

impl Census {
    /// A DirectStorage write of `shape` into title `[va, va + len)`.
    pub fn note_write(&mut self, va: u64, len: u64, shape: Shape) {
        let end = va.saturating_add(len);
        // Ranges it covers go (a destination is rewritten whole).
        let gone: Vec<u64> = self
            .ranges
            .range(..end)
            .filter(|(s, (e, _))| overlaps((**s, *e), (va, end)))
            .map(|(s, _)| *s)
            .collect();
        for s in gone {
            self.ranges.remove(&s);
        }
        self.ranges.insert(va, (end, shape));
        self.shapes.entry(shape).or_default().0 += 1;
        self.writes += 1;
    }

    /// A CPU read at `va`: its destination's shape is marked read.
    pub fn note_read(&mut self, va: u64) -> Option<Shape> {
        self.reads += 1;
        let shape = self
            .ranges
            .range(..=va)
            .next_back()
            .filter(|(_, (e, _))| va < *e)
            .map(|(_, (_, s))| *s);
        match shape {
            Some(s) => self.shapes.entry(s).or_default().1 += 1,
            None => self.stray_reads += 1,
        }
        shape
    }

    /// The shapes written and never read, sorted.
    pub fn allowlist(&self) -> Vec<Shape> {
        let mut v: Vec<Shape> = self
            .shapes
            .iter()
            .filter(|(_, (w, r))| *w > 0 && *r == 0)
            .map(|(s, _)| *s)
            .collect();
        v.sort_unstable();
        v
    }

    /// The file's text: a line a shape, `format bytes site writes reads`
    /// (hex site), the allowlist being those with 0 reads.
    pub fn to_text(&self) -> String {
        let mut out = String::from("# ds read census: format bytes site writes reads\n");
        for (s, (w, r)) in &self.shapes {
            out += &format!("{} {} {:#x} {w} {r}\n", s.format, s.bytes, s.site);
        }
        out
    }

    /// The allowlist from a census file's text (shapes with 0 reads).
    pub fn allowlist_from(text: &str) -> Vec<Shape> {
        let mut v: Vec<Shape> = text
            .lines()
            .filter(|l| !l.trim_start().starts_with('#'))
            .filter_map(|l| {
                let f: Vec<&str> = l.split_whitespace().collect();
                let [format, bytes, site, writes, reads] = f[..] else {
                    return None;
                };
                let site = u32::from_str_radix(site.trim_start_matches("0x"), 16).ok()?;
                let (writes, reads): (u64, u64) = (writes.parse().ok()?, reads.parse().ok()?);
                (writes > 0 && reads == 0).then_some(Shape {
                    format: format.parse().ok()?,
                    bytes: bytes.parse().ok()?,
                    site,
                })
            })
            .collect();
        v.sort_unstable();
        v
    }
}

static CENSUS: Mutex<Census> = Mutex::new(Census {
    ranges: BTreeMap::new(),
    shapes: BTreeMap::new(),
    writes: 0,
    reads: 0,
    stray_reads: 0,
});

/// The process's census.
pub fn census() -> MutexGuard<'static, Census> {
    CENSUS.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The census file's path.
pub fn census_path() -> std::path::PathBuf {
    std::env::var_os("VICTORY_DS_CENSUS_FILE")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("D:/victory-data/ds-census.txt"))
}

/// Writes the census file (`VICTORY_DS_READ_CENSUS`); the 10 s line's
/// figures: destinations, reads, stray reads, shapes allowed.
pub fn census_save() -> Option<(u64, u64, u64, usize)> {
    let c = census();
    let text = c.to_text();
    let figures = (c.writes, c.reads, c.stray_reads, c.allowlist().len());
    drop(c);
    if let Err(e) = std::fs::write(census_path(), text) {
        tracing::warn!("produced: the DS read census could not be written ({e})");
    }
    Some(figures)
}

/// The allowlist a previous census run wrote (empty if none).
pub fn census_allowlist() -> &'static [Shape] {
    static LIST: OnceLock<Vec<Shape>> = OnceLock::new();
    LIST.get_or_init(|| {
        std::fs::read_to_string(census_path())
            .map(|t| Census::allowlist_from(&t))
            .unwrap_or_default()
    })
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
            ready: 0,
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
            Some((0x1_0000_0100, 0))
        );
        assert_eq!(
            p.lease(0x7001_0040, 0x7001_0080, Ticket(2)),
            Some((0x1_0000_0100 + 0x1_0040, 0))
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
        // Plain entries leave no jobs.
        assert!(p.take_jobs().is_empty());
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
            Some((0x1_0000_0000 + 0x2_0000, 0))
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
        assert!(!p.insert_early(0x7000_0000, 0x1_0000, slot(&c, 0, 0x1_0000)));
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
        assert!(!cpu_touch(0x7000_0000, 0x1000));
        assert_eq!(take_upload_wait(), None);
    }

    #[test]
    fn a_lease_hands_back_the_slots_decoder_value() {
        let mut p = reg();
        let c = p.claim(0, 0x2_0000);
        let mut s = slot(&c, 0, 0x1_0000);
        s.ready = 41;
        assert!(p.insert(0x7000_0000, 0x1_0000, s));
        assert_eq!(
            p.lease(0x7000_0000, 0x7000_1000, Ticket(1)),
            Some((0x1_0000_0000, 41))
        );
        assert_eq!(p.counts().ready_leases, 1);
    }

    #[test]
    fn minus_cuts_at_most_two_pieces() {
        assert_eq!(minus(0, 10, None), vec![(0, 10)]);
        assert_eq!(minus(0, 10, Some((3, 5))), vec![(0, 3), (5, 10)]);
        assert_eq!(minus(0, 10, Some((0, 5))), vec![(5, 10)]);
        assert_eq!(minus(0, 10, Some((5, 20))), vec![(0, 5)]);
        assert_eq!(minus(0, 10, Some((0, 10))), Vec::<(u64, u64)>::new());
        assert_eq!(minus(0, 10, Some((10, 20))), vec![(0, 10)]);
    }

    // -----------------------------------------------------------------
    // DS-1 with a fake slab and fake title memory.
    // -----------------------------------------------------------------

    /// Title memory of 4 pages (each byte with whether it holds the truth),
    /// a slab, and the truth: what each title byte should read.
    struct World {
        base: u64,
        title: Vec<u8>,
        valid: Vec<bool>,
        truth: Vec<u8>,
        slab: Vec<u8>,
        reads: std::cell::Cell<u64>,
    }

    const BASE: u64 = 0x7000_0000;
    const TITLE: usize = 0x4_0000;
    const SLAB: usize = 0x4_0000;

    impl World {
        fn new() -> World {
            World {
                base: BASE,
                title: vec![0; TITLE],
                valid: vec![true; TITLE],
                truth: vec![0; TITLE],
                slab: vec![0; SLAB],
                reads: std::cell::Cell::new(0),
            }
        }

        fn at(&self, va: u64) -> usize {
            (va - self.base) as usize
        }

        /// The card decodes `bytes` into the slab at `offset`.
        fn decode(&mut self, offset: u64, bytes: &[u8]) {
            self.slab[offset as usize..offset as usize + bytes.len()].copy_from_slice(bytes);
        }

        /// An early completion: the truth changes, title memory does not.
        fn early(&mut self, va: u64, bytes: &[u8]) {
            let a = self.at(va);
            self.truth[a..a + bytes.len()].copy_from_slice(bytes);
            self.valid[a..a + bytes.len()]
                .iter_mut()
                .for_each(|v| *v = false);
        }

        /// The title writes (after the write, as the GPU side is told).
        fn title_write(&mut self, va: u64, bytes: &[u8]) {
            let a = self.at(va);
            self.title[a..a + bytes.len()].copy_from_slice(bytes);
            self.truth[a..a + bytes.len()].copy_from_slice(bytes);
            self.valid[a..a + bytes.len()]
                .iter_mut()
                .for_each(|v| *v = true);
        }

        fn holds(&self, p: &Produced) -> bool {
            p.holds(self.base, TITLE as u64, &|a, b| {
                let (a, b) = (self.at(a), self.at(b));
                self.valid[a..b].iter().all(|v| *v)
            })
        }

        /// Every valid title byte reads the truth.
        fn consistent(&self) -> bool {
            (0..TITLE).all(|i| !self.valid[i] || self.title[i] == self.truth[i])
        }

        fn run(&mut self, p: &mut Produced, jobs: Vec<Job>) {
            for job in jobs {
                for piece in &job.pieces {
                    let (o, a) = (piece.offset as usize, self.at(piece.va));
                    let n = piece.len as usize;
                    let bytes = self.slab[o..o + n].to_vec();
                    self.title[a..a + n].copy_from_slice(&bytes);
                    self.valid[a..a + n].iter_mut().for_each(|v| *v = true);
                    self.reads.set(self.reads.get() + 1);
                }
                p.done(job.id, true);
            }
        }
    }

    fn pattern(seed: u8, n: usize) -> Vec<u8> {
        (0..n)
            .map(|i| seed.wrapping_mul(31).wrapping_add(i as u8))
            .collect()
    }

    #[test]
    fn ds1_eviction_materialises_before_the_span_is_reused() {
        let (mut w, mut p) = (World::new(), reg());
        let c = p.claim(0, 0x2_0000);
        let (a, b) = (pattern(1, 0x1_0000), pattern(2, 0x1_0000));
        w.decode(0, &a);
        w.decode(0x1_0000, &b);
        let (mut sa, mut sb) = (slot(&c, 0, 0x1_0000), slot(&c, 0x1_0000, 0x1_0000));
        (sa.ready, sb.ready) = (5, 5);
        assert!(p.insert_early(BASE, 0x1_0000, sa));
        w.early(BASE, &a);
        assert!(p.insert_early(BASE + 0x2_0000, 0x1_0000, sb));
        w.early(BASE + 0x2_0000, &b);
        assert!(w.holds(&p));
        assert_eq!(p.early_len(), 2);
        // The ring wraps over the first slot: it is copied back first.
        let next = p.claim(0, 0x8000);
        assert!(!next.pinned);
        assert_eq!(next.materialize.len(), 1);
        let job = &next.materialize[0];
        assert_eq!((job.why, job.ready), (Why::Evict, 5));
        assert_eq!(
            job.pieces,
            vec![Piece {
                va: BASE,
                offset: 0,
                len: 0x1_0000
            }]
        );
        // Until the job is done its bytes are pinned (DS-1 still holds),
        // and a second claim over the span is refused.
        assert!(w.holds(&p));
        assert!(p.claim(0x4000, 0x4100).pinned);
        w.run(&mut p, next.materialize);
        assert!(w.holds(&p) && w.consistent());
        // Only now may the card overwrite the span.
        w.decode(0, &pattern(9, 0x8000));
        assert!(w.holds(&p) && w.consistent());
        assert_eq!(&w.title[..0x1_0000], a.as_slice());
        assert_eq!(p.counts().on_evict, 1);
        assert!(!p.claim(0x4000, 0x4100).pinned);
    }

    #[test]
    fn ds1_a_title_write_keeps_its_bytes_and_materialises_the_rest() {
        let (mut w, mut p) = (World::new(), reg());
        let c = p.claim(0, 0x1_0000);
        let a = pattern(3, 0x1_0000);
        w.decode(0, &a);
        assert!(p.insert_early(BASE + 0x1_0000, 0x1_0000, slot(&c, 0, 0x1_0000)));
        w.early(BASE + 0x1_0000, &a);
        // The title writes 16 bytes in the middle (told after the write).
        w.title_write(BASE + 0x1_8000, &[0xee; 16]);
        assert_eq!(p.invalidate(BASE + 0x1_8000, 16), 1);
        let jobs = p.take_jobs();
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].why, Why::Write);
        assert_eq!(
            jobs[0].pieces,
            vec![
                Piece {
                    va: BASE + 0x1_0000,
                    offset: 0,
                    len: 0x8000
                },
                Piece {
                    va: BASE + 0x1_8010,
                    offset: 0x8010,
                    len: 0x7ff0
                }
            ]
        );
        assert!(w.holds(&p));
        w.run(&mut p, jobs);
        assert!(w.holds(&p) && w.consistent());
        // The title's bytes won.
        assert_eq!(&w.title[0x1_8000..0x1_8010], &[0xee; 16]);
        assert_eq!(w.title[0x1_7fff], a[0x7fff]);
        assert_eq!(w.title[0x1_8010], a[0x8010]);
        assert_eq!(p.early_len(), 0);
    }

    #[test]
    fn ds1_a_cpu_touch_materialises_all_of_it_first() {
        let (mut w, mut p) = (World::new(), reg());
        let c = p.claim(0, 0x2_0000);
        let a = pattern(4, 0x2_0000);
        w.decode(0, &a);
        assert!(p.insert_early(BASE, 0x2_0000, slot(&c, 0, 0x2_0000)));
        w.early(BASE, &a);
        // A plain entry beside it is left alone.
        let b = pattern(5, 0x1_0000);
        w.title_write(BASE + 0x3_0000, &b);
        let c2 = p.claim(0x2_0000, 0x3_0000);
        assert!(p.insert(BASE + 0x3_0000, 0x1_0000, slot(&c2, 0x2_0000, 0x1_0000)));
        let (jobs, pinned) = p.touch(BASE + 0x1_2345, 1);
        assert!(!pinned);
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].why, Why::Fault);
        assert_eq!(jobs[0].pieces[0].len, 0x2_0000);
        // While it runs, a second touch of the range sees the pin.
        assert!(p.touch(BASE, 4).1);
        w.run(&mut p, jobs);
        assert!(w.holds(&p) && w.consistent());
        assert_eq!(&w.title[..0x2_0000], a.as_slice());
        // Untouched: the plain entry still serves uploads.
        assert!(
            p.lease(BASE + 0x3_0000, BASE + 0x3_0100, Ticket(1))
                .is_some()
        );
        assert_eq!(p.touch(BASE + 0x3_0000, 4).0, Vec::new());
    }

    #[test]
    fn ds1_a_newer_entry_over_part_of_an_early_one_leaves_the_rest() {
        let (mut w, mut p) = (World::new(), reg());
        let c = p.claim(0, 0x3_0000);
        let a = pattern(6, 0x2_0000);
        w.decode(0, &a);
        assert!(p.insert_early(BASE, 0x2_0000, slot(&c, 0, 0x2_0000)));
        w.early(BASE, &a);
        // A newer early destination over its second half.
        let b = pattern(7, 0x1_0000);
        w.decode(0x2_0000, &b);
        assert!(p.insert_early(BASE + 0x1_0000, 0x1_0000, slot(&c, 0x2_0000, 0x1_0000)));
        w.early(BASE + 0x1_0000, &b);
        let jobs = p.take_jobs();
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].why, Why::Replace);
        assert_eq!(
            jobs[0].pieces,
            vec![Piece {
                va: BASE,
                offset: 0,
                len: 0x1_0000
            }]
        );
        assert!(w.holds(&p));
        w.run(&mut p, jobs);
        assert!(w.holds(&p) && w.consistent());
        // The newer one is served, and is still early.
        assert_eq!(
            p.lease(BASE + 0x1_0000, BASE + 0x2_0000, Ticket(1))
                .map(|l| l.0),
            Some(0x1_0000_0000 + 0x2_0000)
        );
        assert_eq!(p.early_len(), 1);
    }

    #[test]
    fn ds1_holds_detects_a_hole() {
        let (mut w, mut p) = (World::new(), reg());
        let c = p.claim(0, 0x1_0000);
        let a = pattern(8, 0x1_0000);
        w.decode(0, &a);
        assert!(p.insert_early(BASE, 0x1_0000, slot(&c, 0, 0x1_0000)));
        w.early(BASE, &a);
        // Dropping an early entry without its job (what the rules forbid)
        // leaves bytes nobody holds.
        p.entries.clear();
        assert!(!w.holds(&p));
    }

    /// A long random walk of early inserts, title writes, CPU touches and
    /// ring wraps: DS-1 holds after every step, and every valid title byte
    /// reads what it should.
    #[test]
    fn ds1_holds_over_a_random_walk() {
        let (mut w, mut p) = (World::new(), reg());
        let mut seed = 0x1234_5678_9abc_def1_u64;
        let mut rnd = move |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        const UNIT: u64 = 0x4000;
        let mut cursor = 0u64;
        for step in 0..1200 {
            match rnd(4) {
                0 | 1 => {
                    // A destination of 1-3 units decoded early.
                    let units = 1 + rnd(3);
                    let len = units * UNIT;
                    if cursor + len > SLAB as u64 {
                        cursor = 0;
                    }
                    let c = p.claim(cursor, cursor + len);
                    if c.pinned {
                        p.unclaim(c.seq);
                        w.run(&mut p, c.materialize);
                        continue;
                    }
                    let seq = c.seq;
                    w.run(&mut p, c.materialize);
                    let bytes = pattern(step as u8, len as usize);
                    w.decode(cursor, &bytes);
                    let va = BASE + rnd(TITLE as u64 / UNIT - units + 1) * UNIT;
                    let s = Slot {
                        seq,
                        offset: cursor,
                        len,
                        ready: step + 1,
                    };
                    assert!(p.insert_early(va, len, s));
                    w.early(va, &bytes);
                    let jobs = p.take_jobs();
                    w.run(&mut p, jobs);
                    cursor += len;
                }
                2 => {
                    let len = 1 + rnd(0x2000);
                    let va = BASE + rnd(TITLE as u64 - len);
                    let bytes = pattern(step as u8 ^ 0x5a, len as usize);
                    w.title_write(va, &bytes);
                    p.invalidate(va, len);
                    let jobs = p.take_jobs();
                    w.run(&mut p, jobs);
                }
                _ => {
                    let va = BASE + rnd(TITLE as u64 - 8);
                    let (jobs, pinned) = p.touch(va, 8);
                    assert!(!pinned, "nothing runs on another thread here");
                    w.run(&mut p, jobs);
                    // The access sees the truth.
                    let a = w.at(va);
                    assert!(w.valid[a..a + 8].iter().all(|v| *v));
                    assert_eq!(&w.title[a..a + 8], &w.truth[a..a + 8]);
                }
            }
            assert!(w.holds(&p), "DS-1 broken at step {step}");
            assert!(w.consistent(), "a stale title byte at step {step}");
        }
        // Everything touched at the end reads the truth.
        let (jobs, _) = p.touch(BASE, TITLE as u64);
        w.run(&mut p, jobs);
        assert_eq!(w.title, w.truth);
        assert!(p.counts().early > 50);
        assert!(w.reads.get() > 0);
    }

    #[test]
    fn run_job_reads_the_slab_and_writes_title_memory() {
        struct Fake {
            slab: Vec<u8>,
            title: Mutex<Vec<(u64, Vec<u8>)>>,
            ready: AtomicU64,
        }
        impl Materializer for Fake {
            fn read_slab(&self, offset: u64, ready: u64, out: &mut [u8]) -> bool {
                self.ready.fetch_max(ready, Ordering::Relaxed);
                let o = offset as usize;
                out.copy_from_slice(&self.slab[o..o + out.len()]);
                true
            }
            fn write_title(&self, va: u64, bytes: &[u8]) -> bool {
                self.title.lock().unwrap().push((va, bytes.to_vec()));
                true
            }
        }
        let f = Fake {
            slab: pattern(1, 64),
            title: Mutex::new(Vec::new()),
            ready: AtomicU64::new(0),
        };
        let job = Job {
            id: 1,
            ready: 9,
            pieces: vec![
                Piece {
                    va: 0x100,
                    offset: 4,
                    len: 8,
                },
                Piece {
                    va: 0x200,
                    offset: 32,
                    len: 4,
                },
            ],
            why: Why::Fault,
        };
        assert!(run_job(&f, &job));
        let t = f.title.lock().unwrap();
        assert_eq!(t[0], (0x100, f.slab[4..12].to_vec()));
        assert_eq!(t[1], (0x200, f.slab[32..36].to_vec()));
        assert_eq!(f.ready.load(Ordering::Relaxed), 9);
    }

    #[test]
    fn the_census_allows_shapes_never_read() {
        let mut c = Census::default();
        let tex = Shape {
            format: 7,
            bytes: 0x1_0000,
            site: 0x12_3456,
        };
        let read = Shape {
            format: 1,
            bytes: 0x1_0000,
            site: 0,
        };
        c.note_write(0x7000_0000, 0x1_0000, tex);
        c.note_write(0x7001_0000, 0x1_0000, read);
        c.note_write(0x7002_0000, 0x1_0000, tex);
        assert_eq!(c.note_read(0x7001_8000), Some(read));
        assert_eq!(c.note_read(0x7100_0000), None);
        assert_eq!(c.allowlist(), vec![tex]);
        assert_eq!((c.writes, c.reads, c.stray_reads), (3, 2, 1));
        // A rewrite of a range replaces its shape.
        c.note_write(0x7001_0000, 0x1_0000, tex);
        assert_eq!(c.note_read(0x7001_0000), Some(tex));
        assert!(c.allowlist().is_empty());
        // Through the file's text.
        let mut c = Census::default();
        c.note_write(0x7000_0000, 0x1_0000, tex);
        c.note_write(0x7001_0000, 0x1_0000, read);
        c.note_read(0x7001_0000);
        let text = c.to_text();
        assert_eq!(Census::allowlist_from(&text), vec![tex]);
        assert!(Census::allowlist_from("# nothing\nbad line\n").is_empty());
    }
}
