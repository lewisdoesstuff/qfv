//! T3.1 Phase 1 (`VICTORY_VK_BINDLESS_VIEWS=1`, default off): the bindless
//! view table (plan `vk/STRUCTURAL-REWRITES-PLAN-2026-12-08.md` §4).
//!
//! A translated shader reads the title's record from the card copy of the
//! view heap (root SRV `t251`, the ring-VRAM copy), takes the record's entry
//! `i` and generation, and indexes **this table by `i`**, not the slot heap
//! by slot. The host writes a table entry only when a *view* changes
//! (creation, release, a texture swap, an address remap, a texture that
//! arrives late), never from page state sampled at prelude time.
//!
//! **Index spaces** (no new descriptor set; only binding counts grow):
//! - descriptors: set-0 slots `VT_DESC_BASE + 2·i + bank`, two banks per
//!   entry, in the same three bindings as the title's slots;
//! - records: the strides buffer at `VT_REC_AT`, 16 bytes per entry:
//!   `{genbank, stride, addr_lo, addr_hi}`; `genbank = gen | bank << 31`
//!   (0: no view).
//!
//! **The atomic swap.** A rewrite goes to the bank that is not published,
//! and only once every submission that could have read it has passed
//! ([`Banks::pick`]); the stride and address are stored, a `SeqCst` fence
//! drains the write-combined buffers, then `genbank` is published. The
//! published bank is never written, so no wave reads a torn descriptor.
//!
//! What lives where: this module owns the ABI mirror, the switches, the
//! bank state machine (pure, unit-tested with a fake clock), the record
//! stores and the two small buffers (the zero records page and the verify
//! counters). `victory-gpu/src/vkdesc/bindless.rs` owns the event hooks and the
//! translation of views into banks.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

use ash::vk;
use victory_mem::GpuEpoch;

use crate::device::{Buf, Device};

/// The ABI shared with the translator (W2's `victory-shader/src/emit/shader.rs`).
///
/// **Mirrored locally** until W2 lands; main deduplicates on merge (W3 after
/// W2). One deliberate change from plan §4: `VT_DESC_BASE` is
/// `HOST_VIEW_SLOTS` (1,249,280), not 1,245,440, because the memory path's
/// copy views occupy `NULL_VIEW_SLOT .. NULL_VIEW_SLOT + mempath::RUN`
/// (4,096 slots) and a base inside that run would overwrite them.
pub mod abi {
    /// First set-0 slot of the view table's descriptors: entry `i`, bank
    /// `b` is slot `VT_DESC_BASE + 2·i + b`.
    pub const VT_DESC_BASE: u32 = 1_249_280;
    /// Entries in the table (3·2¹⁸). Entries at or past it take the slot
    /// path, in the shader and the CPU sync alike (`vt_over`).
    pub const VT_CAP: u32 = 786_432;
    /// Byte offset of the records in the `t255` strides buffer (24 MiB,
    /// just past the strides and address tables).
    pub const VT_REC_AT: u32 = 24 << 20;
    /// Bytes of one record.
    pub const VT_REC_BYTES: u32 = 16;
    /// The generation bits of `genbank` and of a kind-0 record's dword 2.
    pub const GEN_MASK: u32 = (1 << 30) - 1;
    /// The bank bit of `genbank`.
    pub const BANK_SHIFT: u32 = 31;
    /// Root SRV `t<SLOT_RECORDS>`: the card copy of the title's view heap
    /// (C2's slot, `emit::SLOT_RECORDS`).
    pub const SLOT_RECORDS: u8 = 251;
    /// Root UAV `u<SLOT_RECORD_VERIFY>`: the verify counters
    /// (`VICTORY_VK_BINDLESS_VERIFY=1`; `emit::SLOT_RECORD_VERIFY`).
    pub const SLOT_RECORD_VERIFY: u8 = 249;
    /// Bytes per title record in the view heap (a D3D12 view descriptor).
    pub const RECORD_BYTES: u32 = 32;
    /// The record tag of our `Create*View` hooks (`descriptor::VIEW_TAG`).
    pub const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");
    /// `VICTORY_VK_BINDLESS_VERIFY=1`: the first dword of the counters in
    /// `u249` (W2's `emit::BINDLESS_VERIFY_AT`): [`VERIFY_COPIES`] copies of
    /// [`VERIFY_CLASSES`] dwords; dword `VERIFY_AT + 8·copy + class` counts
    /// the reads of `class` at title slots `slot % 32 == copy`. The host sums
    /// the copies.
    pub const VERIFY_AT: u32 = 1792;
    /// Classes (W2's `BindlessVerify`): ok, wrong, missed, stale, other,
    /// over, dead, unchecked. The gate: wrong = missed = 0.
    pub const VERIFY_CLASSES: usize = 8;
    /// See [`VERIFY_AT`].
    pub const VERIFY_COPIES: usize = 32;
    /// The verify classes' names, in order.
    pub const VERIFY_NAMES: [&str; VERIFY_CLASSES] = [
        "ok",
        "wrong",
        "missed",
        "stale",
        "other",
        "over",
        "dead",
        "unchecked",
    ];
    /// One past the last view-table descriptor slot.
    pub const VT_SLOTS_END: u32 = VT_DESC_BASE + 2 * VT_CAP;
}

use abi::*;

// The base sits past every slot the host heap already uses, and the
// records sit past the strides and address tables.
const _: () = assert!(VT_DESC_BASE >= crate::desc::HOST_VIEW_SLOTS);
const _: () = assert!(VT_REC_AT as u64 >= crate::desc::heap::STRIDES_BYTES);
const _: () = assert!(VT_DESC_BASE % 2 == 0);
const _: () = assert!(VIEW_TAG == 0x4549_5676);
const _: () = assert!(GEN_MASK & (1 << BANK_SHIFT) == 0);
const _: () =
    assert!(VERIFY_AT as u64 * 4 + (VERIFY_COPIES * VERIFY_CLASSES) as u64 * 4 <= VERIFY_BYTES);

/// Bytes of the strides buffer with the records after its tables.
pub const STRIDES_BYTES_VT: u64 = VT_REC_AT as u64 + VT_CAP as u64 * VT_REC_BYTES as u64;

fn env_is(name: &str, want: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v.trim() == want)
}

/// `VICTORY_VK_BINDLESS_VIEWS=1`: the view table is kept and the heap and
/// strides buffer grow for it. Off by default (then nothing here allocates
/// or runs).
pub fn requested() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_is("VICTORY_VK_BINDLESS_VIEWS", "1"))
}

/// `VICTORY_VK_BINDLESS_VERIFY=1` (with the views): the picture comes from
/// the slot path and the shaders count each access's view-table decision
/// into the verify buffer (`u249`); the CPU sync then skips nothing.
pub fn verify_requested() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| requested() && env_is("VICTORY_VK_BINDLESS_VERIFY", "1"))
}

/// `VICTORY_VK_BINDLESS_CHECK=n` (host only): every `n`-th changed kind-0
/// slot is still translated the old way and compared with entry `i`'s
/// published bank. 0: off.
pub fn check_every() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        if !requested() {
            return 0;
        }
        std::env::var("VICTORY_VK_BINDLESS_CHECK")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0)
    })
}

/// The heap's slot count for `slots` asked: the host view heap
/// (`HOST_VIEW_SLOTS`) grows to [`VT_SLOTS_END`] with the switch on; any
/// other count (tests, small heaps) is left as it is.
pub fn heap_slots(slots: u32) -> u32 {
    heap_slots_with(slots, requested())
}

/// [`heap_slots`] with the switch given (tests).
pub fn heap_slots_with(slots: u32, on: bool) -> u32 {
    if on && slots == crate::desc::HOST_VIEW_SLOTS {
        VT_SLOTS_END
    } else {
        slots
    }
}

/// Bytes of the strides buffer: the records follow the tables with the
/// switch on.
pub fn strides_bytes() -> u64 {
    if requested() {
        STRIDES_BYTES_VT
    } else {
        crate::desc::heap::STRIDES_BYTES
    }
}

/// The set-0 slot of entry `i`'s bank `bank`.
#[inline]
pub fn vt_slot(i: u32, bank: u8) -> u32 {
    debug_assert!(i < VT_CAP && bank < 2);
    VT_DESC_BASE + 2 * i + u32::from(bank & 1)
}

/// The entry and bank of a view-table slot, if `slot` is one.
#[inline]
pub fn entry_of_slot(slot: u32) -> Option<(u32, u8)> {
    (VT_DESC_BASE..VT_SLOTS_END)
        .contains(&slot)
        .then(|| ((slot - VT_DESC_BASE) / 2, ((slot - VT_DESC_BASE) & 1) as u8))
}

/// `genbank` of generation `generation` in bank `bank` (0 for generation 0).
#[inline]
pub fn genbank(generation: u32, bank: u8) -> u32 {
    let g = generation & GEN_MASK;
    if g == 0 {
        0
    } else {
        g | u32::from(bank & 1) << BANK_SHIFT
    }
}

/// The bank a non-zero `genbank` names.
#[inline]
pub fn bank_of(genbank: u32) -> u8 {
    (genbank >> BANK_SHIFT) as u8
}

/// The generation a `genbank` names.
#[inline]
pub fn gen_of(genbank: u32) -> u32 {
    genbank & GEN_MASK
}

/// Whether record `words` is the view table's (W2's `emit::vt_record`): our
/// tag, kind 0 with a non-zero generation, an entry below [`VT_CAP`]. The
/// sync skips exactly these with the switch on.
#[inline]
pub const fn vt_record(words: [u32; 3]) -> bool {
    words[0] == VIEW_TAG && words[2].wrapping_sub(1) < GEN_MASK && words[1] < VT_CAP
}

/// What the shader decides for a record (the plan's sequence), on the
/// host: for the checker and the tests. `words` are the record's first
/// three dwords, `published` entry `rec.y`'s `genbank`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    /// A live entry: this descriptor slot.
    Live(u32),
    /// A dead kind-0 record (released, stale generation): the null slot.
    Null,
    /// Not a kind-0 record of ours, or past the cap: the record's own slot.
    Slot,
}

/// The shader's decision for record `words` given entry `words[1]`'s
/// published `genbank` (`published(i)`).
pub fn decide(words: [u32; 3], published: impl FnOnce(u32) -> u32) -> Decision {
    if !vt_record(words) {
        return Decision::Slot;
    }
    let [_, i, g] = words;
    let gb = published(i);
    if gen_of(gb) == g {
        Decision::Live(vt_slot(i, bank_of(gb)))
    } else {
        Decision::Null
    }
}

// ---- the bank state machine ----------------------------------------------

/// The submission clock the bank rule reads (the backend's submitter and
/// retire queue; a fake one in the tests).
pub trait Clock {
    /// Every queue's latest submitted value (reserved values included).
    fn submitted(&self) -> GpuEpoch;
    /// Every queue's value the card has reached.
    fn done(&self) -> GpuEpoch;
}

/// One entry's bank state (CPU only).
#[derive(Clone, Copy, Debug, Default)]
struct Ent {
    /// The `genbank` published (0: none).
    published: u32,
    /// The bank of the last publish.
    last: u8,
    /// Per bank: the epoch after which it may be written (the submitted
    /// epoch read when it stopped being the published one).
    free_at: [GpuEpoch; 2],
}

/// Which bank a rewrite may go to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pick {
    Bank(u8),
    /// No bank may be written before this epoch has passed (deferred).
    /// [`UNKNOWN`]: a bank was just let go and its epoch is being read;
    /// wait for what is submitted now.
    Busy(GpuEpoch),
}

/// The `free_at` of a bank let go whose epoch is not read yet: never
/// passed, so nothing picks it in between ([`Banks::freed_at`] sets it).
pub const UNKNOWN: GpuEpoch = GpuEpoch([u64::MAX; 3]);

const SHARDS: usize = 64;

/// Every entry's bank state: [`Pick`], publish and unpublish under a
/// short per-shard lock that is never held across a call out (the release
/// hook takes it from under the title's view lock, so the submitter's clock
/// is read outside it: a bank let go is [`UNKNOWN`] until
/// [`Banks::freed_at`]).
pub struct Banks {
    shards: Box<[Mutex<Vec<Ent>>]>,
}

impl Default for Banks {
    fn default() -> Self {
        Self::new()
    }
}

impl Banks {
    pub fn new() -> Banks {
        Banks {
            shards: (0..SHARDS).map(|_| Mutex::new(Vec::new())).collect(),
        }
    }

    fn with<R>(&self, i: u32, f: impl FnOnce(&mut Ent) -> R) -> R {
        let mut s = self.shards[i as usize % SHARDS]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let at = i as usize / SHARDS;
        if at >= s.len() {
            s.resize(at + 1, Ent::default());
        }
        f(&mut s[at])
    }

    /// Entry `i`'s published `genbank` (0: none).
    pub fn published(&self, i: u32) -> u32 {
        let s = self.shards[i as usize % SHARDS]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        s.get(i as usize / SHARDS).map_or(0, |e| e.published)
    }

    /// The bank a rewrite of entry `i` may go to now: never the published
    /// one, and only once `done` has passed its `free_at`. Unpublished, the
    /// bank that has been free longer is tried first.
    pub fn pick(&self, i: u32, clock: &dyn Clock) -> Pick {
        let done = clock.done();
        self.with(i, |e| {
            let (cands, n) = if e.published != 0 {
                ([1 - bank_of(e.published), 0], 1)
            } else {
                ([1 - e.last, e.last], 2)
            };
            for &b in &cands[..n] {
                if e.free_at[b as usize].passed(&done) {
                    return Pick::Bank(b);
                }
            }
            Pick::Busy(e.free_at[cands[0] as usize])
        })
    }

    /// Publishes `generation` in `bank` for entry `i` if `live()` (checked
    /// under the lock, so a release that ran first wins; `live` must take
    /// no lock): `store` writes the record's `genbank` word (the caller
    /// stored the stride and address and fenced before). `None`: not
    /// published. `Some(freed)`: published, and `freed` is the bank
    /// published before, now [`UNKNOWN`] until the caller reads the
    /// submitted epoch (after this returns) into [`Banks::freed_at`].
    pub fn publish(
        &self,
        i: u32,
        generation: u32,
        bank: u8,
        live: impl FnOnce() -> bool,
        store: impl FnOnce(u32),
    ) -> Option<Option<u8>> {
        let gb = genbank(generation, bank);
        if gb == 0 {
            return None;
        }
        self.with(i, |e| {
            if !live() {
                return None;
            }
            store(gb);
            let freed = (e.published != 0 && bank_of(e.published) != bank).then(|| {
                let old = bank_of(e.published);
                e.free_at[old as usize] = UNKNOWN;
                old
            });
            e.published = gb;
            e.last = bank;
            Some(freed)
        })
    }

    /// Entry `i` names nothing any more (its view was released): `store(0)`.
    /// Only if the published generation is `generation` (`None`: any).
    /// Returns the bank let go (published until now; [`UNKNOWN`] until
    /// [`Banks::freed_at`]), `None` if nothing was published.
    pub fn unpublish(
        &self,
        i: u32,
        generation: Option<u32>,
        store: impl FnOnce(u32),
    ) -> Option<u8> {
        self.with(i, |e| {
            if e.published == 0 || generation.is_some_and(|g| gen_of(e.published) != g & GEN_MASK) {
                return None;
            }
            store(0);
            let old = bank_of(e.published);
            e.free_at[old as usize] = UNKNOWN;
            e.published = 0;
            Some(old)
        })
    }

    /// Bank `bank` of entry `i`, let go by [`Banks::publish`] or
    /// [`Banks::unpublish`], is free once `submitted` (read after the
    /// `genbank` store: everything that could have read the bank) has
    /// passed.
    pub fn freed_at(&self, i: u32, bank: u8, submitted: GpuEpoch) {
        self.with(i, |e| {
            let f = &mut e.free_at[bank as usize & 1];
            if *f == UNKNOWN {
                *f = submitted;
            }
        });
    }
}

// ---- the records ----------------------------------------------------------

/// The records' mapping in the strides buffer (`VT_REC_AT`, [`VT_CAP`] ×
/// 16 bytes, write-combined: stored, never read).
pub struct Records {
    ptr: *mut u8,
    cap: u32,
    /// Keeps the backing alive for records made over owned memory (tests).
    _owned: Option<Box<[AtomicU32]>>,
}

// SAFETY: the mapping lives as long as the strides buffer (the backend's,
// for the process); stores are atomic words.
unsafe impl Send for Records {}
// SAFETY: as above.
unsafe impl Sync for Records {}

impl Records {
    /// Records over `ptr` (the strides buffer's mapping at `VT_REC_AT`).
    ///
    /// # Safety
    /// `ptr` is 16-aligned, mapped for `cap * 16` bytes and outlives the
    /// returned value.
    pub unsafe fn from_mapping(ptr: *mut u8, cap: u32) -> Records {
        Records {
            ptr,
            cap,
            _owned: None,
        }
    }

    /// Records over plain memory (tests, the CPU set).
    pub fn owned(cap: u32) -> Records {
        let mut v: Box<[AtomicU32]> = (0..cap as usize * 4).map(|_| AtomicU32::new(0)).collect();
        let ptr = v.as_mut_ptr().cast::<u8>();
        Records {
            ptr,
            cap,
            _owned: Some(v),
        }
    }

    pub fn cap(&self) -> u32 {
        self.cap
    }

    #[inline]
    fn word(&self, i: u32, w: usize) -> Option<&AtomicU32> {
        if i >= self.cap || w >= 4 {
            return None;
        }
        // SAFETY: inside the mapping (`i < cap`, 16 bytes each); 4-aligned.
        Some(unsafe { AtomicU32::from_ptr(self.ptr.cast::<u32>().add(i as usize * 4 + w)) })
    }

    /// Stores entry `i`'s stride and title address, then a `SeqCst` fence
    /// (drains the write-combined buffers) so the `genbank` that follows is
    /// never seen before them.
    pub fn store_body(&self, i: u32, stride: u32, address: u64) {
        let (Some(s), Some(lo), Some(hi)) = (self.word(i, 1), self.word(i, 2), self.word(i, 3))
        else {
            return;
        };
        s.store(stride, Ordering::Relaxed);
        lo.store(address as u32, Ordering::Relaxed);
        hi.store((address >> 32) as u32, Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::SeqCst);
    }

    /// Stores entry `i`'s `genbank`, then a fence (published to the card).
    pub fn store_genbank(&self, i: u32, gb: u32) {
        if let Some(w) = self.word(i, 0) {
            w.store(gb, Ordering::Release);
            std::sync::atomic::fence(Ordering::SeqCst);
        }
    }

    /// Reads entry `i`'s record (tests only: the mapping is write-combined).
    pub fn read(&self, i: u32) -> Option<[u32; 4]> {
        (i < self.cap).then(|| {
            std::array::from_fn(|w| self.word(i, w).map_or(0, |a| a.load(Ordering::Acquire)))
        })
    }
}

// ---- the buffers ----------------------------------------------------------

/// The two small buffers bindless binds: the zero records page (`t251`
/// while the heap's records are not on the card) and the verify counters
/// (`u249`, with `VICTORY_VK_BINDLESS_VERIFY=1`).
pub struct Buffers {
    zero: Buf,
    verify: Option<Buf>,
    /// The verify counters (every copy) at the last read (deltas are
    /// reported).
    last: Mutex<Vec<u32>>,
}

/// Per class, the sum over the copies of each counter's wrapping delta
/// since `last` (`now` and `last`: copy-major, [`VERIFY_CLASSES`] per
/// copy); `last` becomes `now`.
pub fn sum_copies(now: &[u32], last: &mut Vec<u32>) -> [u64; VERIFY_CLASSES] {
    last.resize(now.len(), 0);
    let mut out = [0u64; VERIFY_CLASSES];
    for (k, (&n, l)) in now.iter().zip(last.iter_mut()).enumerate() {
        out[k % VERIFY_CLASSES] += u64::from(n.wrapping_sub(*l));
        *l = n;
    }
    out
}

/// Bytes of the zero records page.
pub const ZERO_BYTES: u64 = 4096;
/// Bytes of the verify buffer: the whole `u249` dword range the shaders
/// address (2,048 dwords; W2's counters at dwords 1,792 to 2,047).
pub const VERIFY_BYTES: u64 = 2048 * 4;

const REBAR: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(
    vk::MemoryPropertyFlags::DEVICE_LOCAL.as_raw()
        | vk::MemoryPropertyFlags::HOST_VISIBLE.as_raw()
        | vk::MemoryPropertyFlags::HOST_COHERENT.as_raw(),
);

fn small_buffer(dev: &Device, size: u64) -> crate::error::Result<Buf> {
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
    // Card memory when there is a host-visible kind of it (the verify
    // counters take one atomic per shader access), else system memory.
    let b = dev.buffer(size, usage, REBAR).or_else(|_| {
        dev.buffer(
            size,
            usage,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
    });
    let b = b.map_err(crate::error::Error::Other)?;
    // SAFETY: mapped (host visible), `size` bytes, ours.
    unsafe { std::ptr::write_bytes(b.mapped, 0, size as usize) };
    Ok(b)
}

impl Buffers {
    pub fn new(dev: &Device, verify: bool) -> crate::error::Result<Buffers> {
        let zero = small_buffer(dev, ZERO_BYTES)?;
        let verify = if verify {
            match small_buffer(dev, VERIFY_BYTES) {
                Ok(v) => Some(v),
                Err(e) => {
                    dev.free(&zero);
                    return Err(e);
                }
            }
        } else {
            None
        };
        Ok(Buffers {
            zero,
            verify,
            last: Mutex::new(Vec::new()),
        })
    }

    /// The zero page's device address and bytes.
    pub fn zero(&self) -> (u64, u64) {
        (self.zero.address, ZERO_BYTES)
    }

    /// The verify buffer's device address and bytes, if it was made.
    pub fn verify(&self) -> Option<(u64, u64)> {
        self.verify.as_ref().map(|v| (v.address, VERIFY_BYTES))
    }

    /// The verify counters since the last call, per class (each copy's
    /// wrapping delta, summed), if the buffer was made.
    pub fn verify_delta(&self) -> Option<[u64; VERIFY_CLASSES]> {
        let v = self.verify.as_ref()?;
        let now: Vec<u32> = (0..VERIFY_COPIES * VERIFY_CLASSES)
            .map(|k| {
                // SAFETY: mapped, `VERIFY_BYTES` bytes (checked above to hold
                // every counter), 4-aligned; the card adds to these words,
                // the host only reads them.
                unsafe {
                    v.mapped
                        .cast::<u32>()
                        .add(VERIFY_AT as usize + k)
                        .read_volatile()
                }
            })
            .collect();
        let mut last = self.last.lock().unwrap_or_else(|e| e.into_inner());
        Some(sum_copies(&now, &mut last))
    }

    pub fn destroy(self, dev: &Device) {
        dev.free(&self.zero);
        if let Some(v) = &self.verify {
            dev.free(v);
        }
    }
}

// ---- the heap's records copy --------------------------------------------------

/// `t251`'s own copy of the title's view heap records, for a heap the
/// ring's VRAM copy does not hold whole (run 1674: the heap's first 11 MB
/// sit before the `0x8404` ring, its other 27 MB in it).
///
/// Card memory the host can write (ReBAR) when there is such a kind, else
/// host memory. The host only writes it (write-combined: never read it
/// back outside tests) and the card only reads it. The host writes the
/// bytes the title wrote, at the sync before the submit that reads them,
/// so the card sees what it would see reading the title's heap directly:
/// the title does not rewrite a record that in-flight work still reads.
pub struct HeapCopy {
    ptr: *mut u8,
    len: u64,
    address: u64,
    buf: Option<Buf>,
    _owned: Option<Box<[u8]>>,
}

// SAFETY: plain mapped (or owned) memory. Writers write disjoint ranges or
// are serialized by the caller (`bindless::MIRROR`'s lock).
unsafe impl Send for HeapCopy {}
// SAFETY: as above.
unsafe impl Sync for HeapCopy {}

impl HeapCopy {
    /// A copy of `len` bytes on the card (ReBAR), else in host memory the
    /// card reads.
    pub fn new(dev: &Device, len: u64) -> crate::error::Result<HeapCopy> {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let b = dev.buffer(len, usage, REBAR).or_else(|_| {
            dev.buffer(
                len,
                usage,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
        });
        let b = b.map_err(crate::error::Error::Other)?;
        if b.mapped.is_null() {
            dev.free(&b);
            return Err(crate::error::Error::Other(
                "the heap copy's memory is not mapped".into(),
            ));
        }
        Ok(HeapCopy {
            ptr: b.mapped,
            len,
            address: b.address,
            buf: Some(b),
            _owned: None,
        })
    }

    /// A copy over plain memory (tests, the CPU set); its "device address"
    /// is the host pointer.
    pub fn owned(len: u64) -> HeapCopy {
        let mut v = vec![0u8; len as usize].into_boxed_slice();
        let ptr = v.as_mut_ptr();
        HeapCopy {
            ptr,
            len,
            address: ptr as u64,
            buf: None,
            _owned: Some(v),
        }
    }

    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The copy's device address.
    pub fn address(&self) -> u64 {
        self.address
    }

    /// Copies `bytes` to `offset`, clipped to the copy: the bytes written.
    /// No fence: [`HeapCopy::fence`] once after a batch of writes.
    #[inline]
    pub fn write(&self, offset: u64, bytes: &[u8]) -> usize {
        if offset >= self.len {
            return 0;
        }
        let n = bytes.len().min((self.len - offset) as usize);
        // SAFETY: `[offset, offset + n)` is inside the mapping; `bytes` is
        // host memory, not the mapping.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.ptr.add(offset as usize), n);
        }
        n
    }

    /// Drains the write-combined buffers (after a batch of writes, before
    /// the submit that reads them).
    #[inline]
    pub fn fence() {
        std::sync::atomic::fence(Ordering::SeqCst);
    }

    /// Reads bytes at `offset` (tests only: the mapping is write-combined).
    pub fn read(&self, offset: u64, out: &mut [u8]) -> usize {
        if offset >= self.len {
            return 0;
        }
        let n = out.len().min((self.len - offset) as usize);
        // SAFETY: inside the mapping.
        unsafe {
            std::ptr::copy_nonoverlapping(self.ptr.add(offset as usize), out.as_mut_ptr(), n);
        }
        n
    }

    /// Frees the card buffer (idle: no submission reads it any more).
    pub fn destroy(self, dev: &Device) {
        if let Some(b) = &self.buf {
            dev.free(b);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn a_heap_copy_writes_clipped_to_its_bytes() {
        let c = HeapCopy::owned(16);
        assert_eq!(c.len(), 16);
        assert_ne!(c.address(), 0);
        assert_eq!(c.write(4, &[1, 2, 3]), 3);
        assert_eq!(c.write(14, &[7, 8, 9]), 2, "clipped at the end");
        assert_eq!(c.write(16, &[5]), 0, "past the end");
        HeapCopy::fence();
        let mut out = [0u8; 16];
        assert_eq!(c.read(0, &mut out), 16);
        assert_eq!(out, [0, 0, 0, 0, 1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 7, 8]);
    }

    /// A clock the test moves by hand: one queue's value is enough.
    struct Fake {
        submitted: Cell<u64>,
        done: Cell<u64>,
    }

    impl Fake {
        fn new() -> Fake {
            Fake {
                submitted: Cell::new(0),
                done: Cell::new(0),
            }
        }
        fn submit(&self) {
            self.submitted.set(self.submitted.get() + 1);
        }
        fn finish_all(&self) {
            self.done.set(self.submitted.get());
        }
    }

    impl Clock for Fake {
        fn submitted(&self) -> GpuEpoch {
            GpuEpoch([self.submitted.get(), 0, 0])
        }
        fn done(&self) -> GpuEpoch {
            GpuEpoch([self.done.get(), 0, 0])
        }
    }

    fn bank(p: Pick) -> u8 {
        match p {
            Pick::Bank(b) => b,
            Pick::Busy(e) => panic!("busy until {e:?}"),
        }
    }

    #[test]
    fn abi_mirror_is_pinned() {
        assert_eq!(VT_DESC_BASE, crate::desc::HOST_VIEW_SLOTS);
        assert_eq!(
            VT_DESC_BASE,
            crate::desc::NULL_VIEW_SLOT + crate::mempath::RUN
        );
        assert_eq!(VT_REC_AT, 25_165_824);
        assert_eq!(VT_CAP, 3 << 18);
        assert_eq!(GEN_MASK, 0x3FFF_FFFF);
        assert_eq!(VT_SLOTS_END, 1_249_280 + 1_572_864);
        assert_eq!(STRIDES_BYTES_VT, (24 << 20) + (12 << 20));
        assert_eq!(vt_slot(0, 0), VT_DESC_BASE);
        assert_eq!(vt_slot(5, 1), VT_DESC_BASE + 11);
        assert_eq!(entry_of_slot(VT_DESC_BASE + 11), Some((5, 1)));
        assert_eq!(entry_of_slot(VT_DESC_BASE - 1), None);
        assert_eq!(entry_of_slot(VT_SLOTS_END), None);
        assert_eq!(entry_of_slot(VT_SLOTS_END - 1), Some((VT_CAP - 1, 1)));
    }

    #[test]
    fn the_heap_grows_only_with_the_switch_and_only_the_host_heap() {
        let host = crate::desc::HOST_VIEW_SLOTS;
        assert_eq!(heap_slots_with(host, false), host);
        assert_eq!(heap_slots_with(host, true), VT_SLOTS_END);
        assert_eq!(heap_slots_with(64, true), 64);
    }

    #[test]
    fn genbank_packs_generation_and_bank() {
        assert_eq!(genbank(0, 1), 0, "generation 0 is no view");
        let gb = genbank(7, 1);
        assert_eq!(gen_of(gb), 7);
        assert_eq!(bank_of(gb), 1);
        assert_eq!(bank_of(genbank(7, 0)), 0);
        // A generation past 30 bits loses the kind bits (never a bank).
        assert_eq!(gen_of(genbank(GEN_MASK, 1)), GEN_MASK);
        assert_eq!(bank_of(genbank(GEN_MASK, 0)), 0);
    }

    /// Publishes as the host does: the store under the lock, then the
    /// submitted epoch read into the bank let go.
    fn put(banks: &Banks, clock: &Fake, i: u32, g: u32, b: u8, store: impl FnOnce(u32)) -> bool {
        match banks.publish(i, g, b, || true, store) {
            None => false,
            Some(freed) => {
                if let Some(f) = freed {
                    banks.freed_at(i, f, clock.submitted());
                }
                true
            }
        }
    }

    /// Releases as the release hook does.
    fn release(
        banks: &Banks,
        clock: &Fake,
        i: u32,
        g: Option<u32>,
        store: impl FnOnce(u32),
    ) -> bool {
        match banks.unpublish(i, g, store) {
            None => false,
            Some(f) => {
                banks.freed_at(i, f, clock.submitted());
                true
            }
        }
    }

    #[test]
    fn create_publishes_and_a_repoint_flips_to_the_other_bank() {
        let banks = Banks::new();
        let clock = Fake::new();
        let recs = Records::owned(16);
        // Create: either bank is free.
        let b0 = bank(banks.pick(3, &clock));
        recs.store_body(3, 4, 0x12_3456_789a);
        assert!(put(&banks, &clock, 3, 9, b0, |gb| recs.store_genbank(3, gb)));
        assert_eq!(recs.read(3), Some([genbank(9, b0), 4, 0x3456_789a, 0x12]));
        // A repoint goes to the other bank while the first is published.
        clock.submit();
        clock.finish_all();
        let b1 = bank(banks.pick(3, &clock));
        assert_ne!(b1, b0);
        // Work in flight at the flip may read the old bank.
        clock.submit();
        assert!(put(&banks, &clock, 3, 9, b1, |gb| recs.store_genbank(3, gb)));
        assert_eq!(gen_of(banks.published(3)), 9);
        assert_eq!(bank_of(banks.published(3)), b1);
        assert_eq!(recs.read(3).map(|r| r[0]), Some(genbank(9, b1)));
        // The old bank is free only once what was submitted at the flip has
        // passed.
        let p = banks.pick(3, &clock);
        assert!(matches!(p, Pick::Busy(_)), "{p:?}");
        clock.finish_all();
        assert_eq!(bank(banks.pick(3, &clock)), b0);
    }

    #[test]
    fn the_published_bank_is_never_picked() {
        let banks = Banks::new();
        let clock = Fake::new();
        for round in 0..10u32 {
            clock.submit();
            clock.finish_all();
            let b = bank(banks.pick(1, &clock));
            let before = banks.published(1);
            if before != 0 {
                assert_ne!(b, bank_of(before), "round {round}");
            }
            assert!(put(&banks, &clock, 1, 5, b, |_| {}));
        }
    }

    #[test]
    fn a_bank_let_go_is_busy_until_its_epoch_is_read() {
        let banks = Banks::new();
        let clock = Fake::new();
        let b0 = bank(banks.pick(6, &clock));
        assert!(put(&banks, &clock, 6, 1, b0, |_| {}));
        clock.submit();
        clock.finish_all();
        let b1 = bank(banks.pick(6, &clock));
        // Published, but the epoch of the bank let go (b0) is not read yet.
        assert_eq!(banks.publish(6, 1, b1, || true, |_| {}), Some(Some(b0)));
        assert_eq!(banks.pick(6, &clock), Pick::Busy(UNKNOWN));
        banks.freed_at(6, b0, clock.submitted());
        assert_eq!(
            bank(banks.pick(6, &clock)),
            b0,
            "the card passed it already"
        );
        // A release lets the published bank go the same way.
        assert_eq!(banks.unpublish(6, Some(1), |_| {}), Some(b1));
        clock.finish_all();
        // b0 was let go long ago: the reuse takes it, never b1 before its
        // epoch is read.
        assert_eq!(bank(banks.pick(6, &clock)), b0);
        banks.freed_at(6, b1, clock.submitted());
        // `freed_at` only fills a bank still waiting for its epoch.
        banks.freed_at(6, b0, GpuEpoch([99, 0, 0]));
        assert_eq!(bank(banks.pick(6, &clock)), b0);
    }

    #[test]
    fn a_release_unpublishes_and_a_reused_entry_takes_the_bank_free_longer() {
        let banks = Banks::new();
        let clock = Fake::new();
        let b0 = bank(banks.pick(2, &clock));
        assert!(put(&banks, &clock, 2, 1, b0, |_| {}));
        // A flip, so bank b0 was let go at an old epoch and b1 is published.
        clock.submit();
        clock.finish_all();
        let b1 = bank(banks.pick(2, &clock));
        assert!(put(&banks, &clock, 2, 1, b1, |_| {}));
        clock.submit();
        clock.finish_all();
        // Release at generation 1: the published bank waits for what was
        // submitted until now.
        clock.submit();
        let mut stored = None;
        assert!(release(&banks, &clock, 2, Some(1), |gb| stored = Some(gb)));
        assert_eq!(stored, Some(0));
        assert_eq!(banks.published(2), 0);
        // Reused (generation 2) before the card passed the release: the
        // bank that was not published at the release is free.
        assert_eq!(bank(banks.pick(2, &clock)), b0);
        assert!(put(&banks, &clock, 2, 2, b0, |_| {}));
        // A release of the old generation finds nothing to do.
        assert!(!release(&banks, &clock, 2, Some(1), |_| panic!("stored")));
        assert_eq!(gen_of(banks.published(2)), 2);
        // Entries past each other in one shard keep their own state.
        assert_eq!(banks.published(2 + 64), 0);
    }

    #[test]
    fn a_publish_after_the_release_is_refused() {
        let banks = Banks::new();
        let clock = Fake::new();
        let b = bank(banks.pick(4, &clock));
        // `live` says the entry's generation went (a release ran between the
        // write and the publish): nothing is stored.
        assert_eq!(banks.publish(4, 3, b, || false, |_| panic!("stored")), None);
        assert_eq!(banks.published(4), 0);
        // Generation 0 is never published.
        assert_eq!(banks.publish(4, 0, b, || true, |_| panic!("stored")), None);
    }

    #[test]
    fn both_banks_busy_defers() {
        let banks = Banks::new();
        let clock = Fake::new();
        let b0 = bank(banks.pick(0, &clock));
        assert!(put(&banks, &clock, 0, 1, b0, |_| {}));
        clock.submit();
        clock.finish_all();
        let b1 = bank(banks.pick(0, &clock));
        clock.submit();
        assert!(put(&banks, &clock, 0, 1, b1, |_| {}));
        // The card has not passed the flip: the other bank (b0) is busy.
        let Pick::Busy(until) = banks.pick(0, &clock) else {
            panic!("expected busy");
        };
        assert_eq!(until, GpuEpoch([2, 0, 0]));
        clock.finish_all();
        assert_eq!(bank(banks.pick(0, &clock)), b0);
    }

    #[test]
    fn generation_mismatch_and_wrap_read_null() {
        let banks = Banks::new();
        let clock = Fake::new();
        let b = bank(banks.pick(8, &clock));
        assert!(put(&banks, &clock, 8, GEN_MASK, b, |_| {}));
        let pubd = |i: u32| if i == 8 { banks.published(8) } else { 0 };
        // The record's generation matches: live.
        assert_eq!(
            decide([VIEW_TAG, 8, GEN_MASK], pubd),
            Decision::Live(vt_slot(8, b))
        );
        // The wrapped next generation (`forget`: `(g + 1) & GENERATIONS`,
        // at least 1) is another generation: a stale record reads null.
        let wrapped = (GEN_MASK + 1) & GEN_MASK;
        let next = if wrapped == 0 { 1 } else { wrapped };
        assert_eq!(next, 1);
        assert_eq!(decide([VIEW_TAG, 8, next], pubd), Decision::Null);
        // An entry with nothing published reads null.
        assert_eq!(decide([VIEW_TAG, 9, 1], pubd), Decision::Null);
        // Generation 0 is no table record (W2's `vt_record`): the slot.
        assert_eq!(decide([VIEW_TAG, 8, 0], pubd), Decision::Slot);
        assert!(!vt_record([VIEW_TAG, 8, 0]));
        assert!(vt_record([VIEW_TAG, 8, GEN_MASK]));
        // Constants, placed views, other tags and entries past the cap keep
        // the slot path.
        assert_eq!(decide([VIEW_TAG, 8, 1 << 30], pubd), Decision::Slot);
        assert_eq!(decide([VIEW_TAG, 8, 2 << 30], pubd), Decision::Slot);
        assert_eq!(decide([0, 8, GEN_MASK], pubd), Decision::Slot);
        assert_eq!(decide([VIEW_TAG, VT_CAP, 1], pubd), Decision::Slot);
    }

    #[test]
    fn verify_counters_sum_their_copies_and_wrap() {
        let n = VERIFY_COPIES * VERIFY_CLASSES;
        let mut last = Vec::new();
        // Copy c, class k holds c + k.
        let now: Vec<u32> = (0..n)
            .map(|x| (x / VERIFY_CLASSES + x % VERIFY_CLASSES) as u32)
            .collect();
        let d = sum_copies(&now, &mut last);
        let copies: u64 = (0..VERIFY_COPIES as u64).sum();
        for (k, &v) in d.iter().enumerate() {
            assert_eq!(v, copies + VERIFY_COPIES as u64 * k as u64, "class {k}");
        }
        // Nothing new: zeros. A counter that wrapped counts its delta.
        assert_eq!(sum_copies(&now, &mut last), [0; VERIFY_CLASSES]);
        let mut next = now.clone();
        let mut l2 = now.clone();
        l2[VERIFY_CLASSES + 1] = u32::MAX - 2;
        next[VERIFY_CLASSES + 1] = 1;
        let d = sum_copies(&next, &mut l2);
        assert_eq!(d[1], 4, "u32::MAX - 2 -> 1 is 4 adds");
        assert_eq!(VERIFY_NAMES[1], "wrong");
        assert_eq!(VERIFY_NAMES[2], "missed");
    }

    #[test]
    fn records_store_body_then_genbank() {
        let recs = Records::owned(4);
        recs.store_body(1, 16, 0xAB_CDEF_0123);
        assert_eq!(recs.read(1), Some([0, 16, 0xCDEF_0123, 0xAB]));
        recs.store_genbank(1, genbank(3, 1));
        assert_eq!(recs.read(1).map(|r| r[0]), Some(genbank(3, 1)));
        // Past the cap: nothing stored, nothing read.
        recs.store_body(4, 1, 1);
        assert_eq!(recs.read(4), None);
    }
}
