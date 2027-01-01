//! True Architecture A (`VICTORY_VK_GPU_DESC_XLAT`, on unless `=0` / `off`):
//! the view heap's plain buffer descriptors **decoded on the card** from the
//! title's own 32-byte records, not by the CPU sync. The sync copies each
//! dirty 4 KiB page of records (one 128-slot *group*) into a staging run and
//! runs a one-load-per-record pre-filter; the card's program ([`spv`],
//! `xlat.comp`) does what the CPU did for every slot the pre-filter left to
//! it: the unchanged-slot skip (its own `gstate` copy of each slot's last
//! words), the decode, the placed-buffer shape and view-dictionary lookups,
//! the arena resolve (a sorted table, class B sections included: the sparse
//! pool maps them linearly) and the verified `FastBufDesc` packing of binding
//! 0 and the strides entry (H19's 16-byte rows for constant buffer views:
//! [`cbv_rows`]). V3: a typed buffer view's dictionary entry carries its texel
//! descriptor (packed by the CPU for the card address it resolves to), which
//! the card puts in binding 1 (the texel array) beside binding 0's storage
//! descriptor; binding 1 gets the texel null under any other record once it
//! held one (`ST_TEXEL`); a null plan's entry is binding 0's null. Everything
//! else (textures, TLAS, samplers, a slot whose CPU state must be torn down)
//! stays on the CPU path. The CPU's own writes of binding 1 of a slot the card
//! may have written ([`XCore::tx`]) go behind the card's (TEXEL ops).
//!
//! **Ownership.** Each slot is the CPU's or the card's ([`XCore::gpu`]). A
//! card slot's CPU shadows (binding 0, the strides entry, the sync's kind and
//! fingerprint) are stale; the card's `gstate` is the truth. The pre-filter
//! hands a CPU slot to the card (seeding its state) when its record is plain
//! and the slot holds nothing the CPU must undo; any CPU write of a card slot
//! takes it back (`stale_b0` / `stale_st`: the next write of that part is
//! made whatever the shadow says).
//!
//! **One writer per slot per batch.** A group has at most one live run per
//! batch: a second staging of the group merges the first into it and cancels
//! it. A CPU write of a slot whose group has a run in the open batch that
//! covers the slot masks the slot in that run and goes into its lane (binding
//! 0's bytes, the strides entry: [`XCore::take_slot_lit`]); the card makes it
//! in the translate, behind every earlier run of the group. One whose group's
//! run is in a sealed batch the card has not finished (or does not cover the
//! slot) goes into the batch as an op (LITERAL for binding 0, STRIDE for the
//! strides entry, the B4 ring), so it lands after the run in queue order; else
//! it is made in place. So in a batch a slot is written by the translate (its
//! record or its lane's CPU writes) or by its ops, never both, and the two
//! dispatches need no barrier between them.
//!
//! **Deferred.** A record whose address lies in an arena with no Vulkan object
//! yet (lazy class A) cannot be resolved on the card: the program writes the
//! storage null and flags the slot; once the batch is done the CPU collects
//! the flags ([`XCore::take_deferred`]) and syncs those slots itself (binding
//! the arena), as the CPU path does at once.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};

#[path = "xlat_spv.rs"]
pub mod spv;

/// Slots of a group (a 4 KiB page of 32-byte records).
pub const GROUP_SLOTS: u32 = 128;
/// A run's header (bytes): see [`hdr`].
pub const RUN_HDR: usize = 128;
/// A run: its header, then a record (32 bytes) per slot of its group.
pub const RUN_BYTES: usize = RUN_HDR + GROUP_SLOTS as usize * 32;
/// Runs of the staging ring (~138 MiB of host memory: at ~4.4k runs a
/// flush and ~1.4 GiB / 10 s, 6144 ran out on ~15k pages / 10 s with the
/// card a few batches behind; V4: 16384 still ran out 1,669 times / 10 s
/// at 4K, `fallback=213k`).
pub const STAGE_RUNS: usize = 32768;
/// The smallest region of runs a batch opens with.
const MIN_XREGION: usize = 256;
/// The least and the most runs that a batch wants in one piece before it takes
/// the ring's end ([`pick_region`]); between them, twice the largest recent
/// batch.
const WANT_LEAST: usize = STAGE_RUNS / 8;
const WANT_MOST: usize = STAGE_RUNS / 2;
/// Entries of one arena table version.
pub const ARENA_CAP: usize = 1 << 16;
/// Arena table versions (a version is rewritten only after the last batch
/// that read it is done).
pub const ARENA_VERSIONS: usize = 3;
/// Placed-buffer shapes the card's table holds (16 bytes each). Five minutes
/// of driving made 80,000; the views of any past the table are the CPU's.
pub const SHAPE_CAP: usize = 1 << 18;
/// View-dictionary entries (two ways each, by generation parity).
pub const DICT_CAP: usize = 1 << 18;
/// Bytes of one dictionary way ([`DictEntry`]: three `uvec4`s).
pub const DICT_ENTRY: usize = 48;
/// The program's statistics words.
pub const STATS_WORDS: usize = 32;
/// The program's parameters (bytes; 184 used).
const PARAMS_BYTES: usize = 256;
/// V4: bytes of one image table entry (`xlat.comp` `IMG_ENTRY`: the
/// version, the flags, the descriptor).
pub const IMG_ENTRY: usize = 32;
/// V4: an image table entry's flag: it names a live image's view.
pub const IMG_LIVE: u32 = 1;
/// V4: image table versions are 16 bits (`gstate.w >> 16`), never 0.
pub const IMG_VER_MASK: u32 = 0xffff;

/// Header words of a run (`u32`s).
pub mod hdr {
    pub const GROUP: usize = 0;
    pub const LO: usize = 1;
    pub const HI: usize = 2;
    /// Set by the card in a batch's first run when any run of it deferred.
    pub const ANY_DEFERRED: usize = 3;
    pub const SKIP: usize = 4;
    pub const SEED: usize = 8;
    pub const SEED_KIND: usize = 12;
    pub const DEFERRED: usize = 16;
    /// The lane carries a CPU write of binding 0 (its bytes 0..16) for the
    /// card to make in place of a translate ([`super::XCore::take_slot_lit`]).
    pub const LIT_B0: usize = 20;
    /// The lane carries a CPU write of the strides entry (its bytes 16..20:
    /// the stride, 20..28: the title address).
    pub const LIT_ST: usize = 24;
    /// V3: a seeded lane's binding 1 (the texel array) may hold a texel
    /// descriptor the CPU wrote (its kind byte had `HAS_TEXEL`): the card
    /// nulls it when the slot's record is not a typed buffer view.
    pub const SEED_TEXEL: usize = 28;
    /// Header words a run's reservation clears.
    pub const USED: usize = 32;
}

/// The program's statistic words (`xlat.comp` `S_*`).
pub const STAT_NAMES: [&str; 26] = [
    "scanned",
    "unchanged",
    "cbv",
    "placed",
    "dict",
    "null",
    "keep",
    "fail",
    "deferred",
    "dict_bad",
    "literal",
    "stride",
    "masked",
    "empty",
    "lane",
    // V3: a typed buffer view's binding 0 and binding 1 (its texel
    // descriptor), a null entry of the dictionary, binding 1 nulled under a
    // record that is not a typed view, a TEXEL op, a typed view whose card
    // address moved since its descriptor was packed (deferred).
    "texel",
    "dict_null",
    "texel_null",
    "texel_op",
    "texel_moved",
    // V4: a texture view (binding 0 and binding 2), a dead image entry's
    // slot (the image nulls; deferred), binding 2 nulled under a record that
    // is not a texture view, an IMG op, the sweep's slots re-pointed and
    // nulled.
    "img",
    "img_dead",
    "img_null",
    "img_op",
    "sweep_fixed",
    "sweep_null",
];

/// `VICTORY_VK_CBV_ALIGN_PROBE=1` (`cbv_vec4::align_probe`): the card's
/// counts of the constant buffer views it resolved, in the statistic words
/// from [`PROBE_STAT_AT`] (`xlat.comp` `S_CBVP_*`, `Params.cbv_probe`): all
/// of them, bases 16 / 32 / 48 bytes past a 64-byte line (on 16), bases off
/// 16, ranges over 64 KiB.
pub const PROBE_STAT_AT: usize = 26;
pub const PROBE_STAT_NAMES: [&str; 6] =
    ["n", "mod64_16", "mod64_32", "mod64_48", "off16", "big64k"];

/// The card's per-slot state bits (`gstate[slot].w`).
pub const ST_VALID: u32 = 1;
pub const ST_KIND: u32 = 2;
/// V3: binding 1 (the texel array) holds a texel descriptor the card or the
/// seeding CPU wrote.
pub const ST_TEXEL: u32 = 4;
/// V4: binding 0 and binding 2 (the image array) hold an image descriptor
/// the card wrote: `gstate.xyz` is its dictionary record, `gstate.w >> 16`
/// the image table entry's version.
pub const ST_IMG: u32 = 8;

/// The op type of a strides entry write (`xlat.comp` `OP_STRIDE`).
pub const OP_STRIDE: u32 = 8;
/// V3: the op type of a binding 1 write (`xlat.comp` `OP_TEXEL`, two
/// entries as a LITERAL: the descriptor's 16 bytes).
pub const OP_TEXEL: u32 = 9;
/// V4: the op type of a binding 2 write (`xlat.comp` `OP_IMG`, two entries
/// as a LITERAL: the image descriptor's 16 bytes).
pub const OP_IMG: u32 = 10;

/// V3: a dictionary way's flags ([`DictEntry::flags`]).
/// A constant buffer view (no strides entry; H19's 16-byte rows).
pub const DF_CBV: u32 = 1;
/// A typed buffer view: binding 0 a storage descriptor, binding 1 the
/// entry's packed texel descriptor (valid while the view resolves to
/// [`DictEntry::card`]; else the slot is deferred to the CPU).
pub const DF_TEXEL: u32 = 2;
/// Binding 0 gets the entry's bytes as they are (a null of the plan's
/// kind); no resolve.
pub const DF_NULL: u32 = 4;
/// With [`DF_NULL`]: the strides entry is `(stride, va)` (a zero-length
/// buffer view), else cleared.
pub const DF_STRIDES: u32 = 8;
/// V4: a texture view: binding 0 and binding 2 get the image table's entry
/// of the same index ([`ImgOp::Set`]). With [`DF_NULL`]: an image null
/// (binding 2 gets it too where the slot held an image).
pub const DF_IMG: u32 = 16;

/// `VICTORY_VK_GPU_DESC_XLAT_IMG` (V4; on unless `0` / `off` / `false`;
/// read once): texture views of the dictionary on the card.
pub fn img_requested() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        switch_on(
            std::env::var("VICTORY_VK_GPU_DESC_XLAT_IMG")
                .ok()
                .as_deref(),
        )
    })
}

/// H25 `VICTORY_VK_XLAT_STATS_DIRECT` (on unless `0` / `off` / `false`;
/// read once per [`XlatGpu`]): the program's statistics live in
/// host-visible memory (card memory the host maps where there is some) and
/// the host reads them there, so a prelude no longer ends its work with a
/// compute-to-transfer barrier and a copy of them (one wait of the card on
/// its own work less per batch: ~5-6 a frame). `=0`: card memory and the
/// copy, as before.
pub fn stats_direct_requested() -> bool {
    #[cfg(test)]
    {
        let o = STATS_DIRECT_TEST.load(Ordering::Relaxed);
        if o != 0 {
            return o == 1;
        }
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        switch_on(
            std::env::var("VICTORY_VK_XLAT_STATS_DIRECT")
                .ok()
                .as_deref(),
        )
    })
}

/// Tests: [`stats_direct_requested`] forced (1 on, 2 off, 0 the switch).
#[cfg(test)]
pub(crate) static STATS_DIRECT_TEST: AtomicU8 = AtomicU8::new(0);

/// H25 bench (`H25_SPLIT=1`): timestamps 2 and 3 of this pool around the
/// translate dispatch (what of a prelude's card time is the dispatch).
#[cfg(test)]
pub(crate) static H25_SPLIT_TEST: Mutex<Option<vk::QueryPool>> = Mutex::new(None);

/// V4: the image table's owner (victory-gpu), told of images about to retire
/// before `ViewCache::forget_images_held` takes their views (its entries
/// showing one die in queue order, as the CPU path nulls the slots the view
/// index lists). Called with no lock of the cache held.
pub static IMG_DEAD: std::sync::OnceLock<fn(&[(vk::Image, victory_mem::GpuEpoch)])> =
    std::sync::OnceLock::new();

/// V4: one change of the card's image table or slot state, made in the
/// prelude of the batch that seals next (queue order, before the translate).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImgOp {
    /// Image table entry `i`: its version, whether it names a live image's
    /// view, the view's descriptor.
    Set {
        i: u32,
        ver: u32,
        live: bool,
        bytes: [u8; 16],
    },
    /// The card's state of `slot` cleared (the CPU took it back from an
    /// image: the sweep leaves it alone from here). `u32::MAX`: cancelled.
    Drop { slot: u32 },
}

impl ImgOp {
    /// The 32 bytes of an image table entry (`xlat.comp` `img_entry`).
    pub fn entry_bytes(ver: u32, live: bool, bytes: &[u8; 16]) -> [u8; IMG_ENTRY] {
        let mut out = [0u8; IMG_ENTRY];
        out[0..4].copy_from_slice(&(ver & IMG_VER_MASK).to_le_bytes());
        out[4..8].copy_from_slice(&(if live { IMG_LIVE } else { 0 }).to_le_bytes());
        out[16..32].copy_from_slice(bytes);
        out
    }
}

/// V3: one way of the view dictionary as the card reads it (`xlat.comp`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DictEntry {
    pub va: u64,
    pub len: u32,
    pub stride: u32,
    pub flags: u32,
    /// [`DF_TEXEL`]: the card address `bytes` were packed for.
    pub card: u64,
    /// [`DF_TEXEL`]: the texel descriptor; [`DF_NULL`]: binding 0's bytes.
    pub bytes: [u8; 16],
}

impl DictEntry {
    /// A plain buffer view of `len` bytes at title `va` (a constant buffer
    /// view, or a storage one with `stride`).
    pub fn plain(va: u64, len: u32, stride: u32, cbv: bool) -> DictEntry {
        DictEntry {
            va,
            len,
            stride,
            flags: if cbv { DF_CBV } else { 0 },
            ..Default::default()
        }
    }
}

/// H19 (`cbv_vec4::cbv_range`) as the card makes it for a resolved constant
/// buffer view: on 16 bytes and whole rows when `on`.
pub fn cbv_rows(on: bool, card: u64, len: u32) -> (u64, u32) {
    if !on || len == 0 || (card | u64::from(len)) & 15 == 0 {
        return (card, len);
    }
    let off = (card & 15) as u32;
    // (u32 as the card's; a length within 30 bytes of 4 GiB, which no
    // constant buffer view has, wraps there too)
    (card - u64::from(off), len.wrapping_add(off + 15) & !15)
}

/// `VICTORY_VK_GPU_DESC_XLAT` (on unless `0` / `off` / `false`; read once).
pub fn requested() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| switch_on(std::env::var("VICTORY_VK_GPU_DESC_XLAT").ok().as_deref()))
}

/// `VICTORY_VK_GPU_DESC_XLAT=force` (diagnostics and tests): on even with
/// the view heap in host memory (no ReBAR: the card's stores cross the
/// bus, slower, the same bytes).
pub fn forced() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_GPU_DESC_XLAT")
            .is_ok_and(|v| v.trim().eq_ignore_ascii_case("force"))
    })
}

/// The switch's value: on unless `0` / `off` / `false`.
pub fn switch_on(v: Option<&str>) -> bool {
    v.is_none_or(|v| {
        let v = v.trim();
        !(v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false"))
    })
}

/// `VICTORY_VK_GPU_DESC_XLAT_VERIFY=<n>` (default off): the shadow oracle
/// (victory-gpu `vkdesc::arch_a`), for one slot in `n`. `1` checks them all, at
/// a frame every few seconds (the heap's memory is uncached); a few hundred
/// keep the game's own timing.
pub fn verify_requested() -> bool {
    verify_every() != 0
}

/// The `n` of [`verify_requested`]; 0: off.
pub fn verify_every() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_VK_GPU_DESC_XLAT_VERIFY")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0)
    })
}

/// Whether the oracle checks `slot` in batch `serial`: one in `every`, other
/// ones each batch.
#[inline]
pub fn verify_picks(slot: u32, serial: u64, every: u32) -> bool {
    let h = (u64::from(slot) ^ serial.rotate_left(32)).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32;
    every <= 1 || (h * u64::from(every)) >> 32 == 0
}

// ---- bit sets ----------------------------------------------------------------

/// One atomic bit a slot.
pub struct Bits(Box<[AtomicU64]>);

impl Bits {
    pub fn new(n: usize, set: bool) -> Bits {
        let v = if set { u64::MAX } else { 0 };
        Bits((0..n.div_ceil(64)).map(|_| AtomicU64::new(v)).collect())
    }

    #[inline(always)]
    pub fn get(&self, i: u32) -> bool {
        self.0
            .get(i as usize >> 6)
            .is_some_and(|w| w.load(Ordering::Acquire) >> (i & 63) & 1 != 0)
    }

    /// The 64 bits holding `i` (its word).
    #[inline(always)]
    pub fn word(&self, i: u32) -> u64 {
        self.0
            .get(i as usize >> 6)
            .map_or(0, |w| w.load(Ordering::Acquire))
    }

    /// Sets bit `i`; whether it was clear.
    #[inline]
    pub fn set(&self, i: u32) -> bool {
        self.0.get(i as usize >> 6).is_some_and(|w| {
            let m = 1u64 << (i & 63);
            w.fetch_or(m, Ordering::AcqRel) & m == 0
        })
    }

    /// Clears bit `i`; whether it was set.
    #[inline]
    pub fn clear(&self, i: u32) -> bool {
        self.0.get(i as usize >> 6).is_some_and(|w| {
            let m = 1u64 << (i & 63);
            w.fetch_and(!m, Ordering::AcqRel) & m != 0
        })
    }
}

// ---- the CPU side of the batches ---------------------------------------------

/// A group's live run: `serial` (low 31 bits) `<< 32 | run index`, and
/// [`G_LOCK`]. 0: none.
const G_LOCK: u64 = 1 << 63;
const G_SERIAL_MASK: u64 = (1 << 31) - 1;

/// The staging ring's batches in flight: (serial, first run, runs).
struct XRing {
    head: usize,
    inflight: VecDeque<(u64, usize, usize)>,
    /// The largest recent batch: the runs it asked for, those that found no
    /// room too. It falls by a 64th a batch.
    peak: usize,
    /// [`wrap_early_env`].
    wrap_early: bool,
}

/// `VICTORY_VK_XLAT_WRAP_EARLY` (on; `=0` off): a batch does not open on what is
/// left at the ring's end when that is less than it may need and there is more
/// at the front.
///
/// Before, any 256 runs were enough. A batch's region is fixed when it opens,
/// so the one at the end of each lap had 256 to some thousands, and what it
/// staged past them went the CPU's way with the whole ring free: 568 pages in
/// 10 s of run 2944 (`x_no_room`, `fallback=72704`), about 0.7 ms each.
fn wrap_early_env() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| switch_on(std::env::var("VICTORY_VK_XLAT_WRAP_EARLY").ok().as_deref()))
}

/// The free region `[start, limit)` that a batch opens with, of the ring's `n`
/// runs. `head`: behind the newest batch in flight; `tail`: the first run of the
/// oldest. The end of the ring if it has `want` runs, else the larger of the
/// end and the front; an empty one when neither has [`MIN_XREGION`].
fn pick_region(n: usize, head: usize, tail: usize, want: usize) -> (usize, usize) {
    let (end, front) = if head > tail {
        (n - head, tail)
    } else {
        (tail - head, 0)
    };
    if end >= MIN_XREGION && (end >= want || end >= front) {
        (head, head + end)
    } else if front >= MIN_XREGION {
        (0, front)
    } else {
        (head, head)
    }
}

/// True Architecture A's batch state beside B4's [`super::gpu::Core`].
pub struct XCore {
    /// The staging ring (mapped, `STAGE_RUNS * RUN_BYTES` bytes).
    stage: *mut u8,
    /// The CPU edits headers with atomic RMWs. For a write-combined ring
    /// edit cached memory and publish each sealed region in one copy.
    shadow: Option<Box<[std::cell::UnsafeCell<u128>]>>,
    card_stage: *mut u8,
    /// The card owns the slot (its shadows are stale).
    pub gpu: Bits,
    /// The CPU owns the slot but its binding 0 shadow is stale.
    pub stale_b0: Bits,
    /// The CPU owns the slot but its strides shadow is stale.
    pub stale_st: Bits,
    /// V3: the card may have written the slot's binding 1 (the texel
    /// array) since the CPU last did: its texel shadow is stale, and the
    /// CPU's next write of binding 1 is made behind the card's
    /// ([`super::gpu::Core::cpu_write_texel`]).
    pub tx: Bits,
    /// V3: per slot, the last TEXEL op (an `OpRef`).
    pub tx_at: Box<[AtomicU64]>,
    /// Per group: its live run ([`G_LOCK`] etc.).
    groups: Box<[AtomicU64]>,
    /// Per slot: the last STRIDE op (an `OpRef`, as B4's `op_at`).
    pub st_at: Box<[AtomicU64]>,
    ring: Mutex<XRing>,
    /// Slots the card could not resolve (unbound arenas), for the CPU.
    deferred: Mutex<Vec<u32>>,
    pub deferred_n: AtomicU64,
    /// Per dictionary way: the last batch serial a record named it in.
    pub dict_use: Box<[AtomicU64]>,
    /// Per shape: 0 unknown, 1 on the card, 2 the CPU's.
    pub shape_state: Box<[AtomicU8]>,
    /// Per dictionary entry: `generation << 2 | state` (1: on the card in
    /// way `generation & 1`, 2: the CPU's).
    pub dict_state: Box<[AtomicU64]>,
    pub slots: u32,
    /// V4: the card may hold an image in the slot (binding 0 and binding 2
    /// its, the sweep following it): a CPU write of either goes behind the
    /// card's, and taking the slot back clears the card's state in queue
    /// order ([`ImgOp::Drop`]).
    pub img: Bits,
    /// V4: per slot, the batch serial whose prelude drops the card's state
    /// of it (an [`ImgOp::Drop`]; 0: none pending). Until that batch is
    /// done a sweep may still write binding 0 and binding 2.
    pub img_at: Box<[AtomicU64]>,
    /// V4: per slot, the last IMG op (an `OpRef`, as `tx_at`).
    pub i2_at: Box<[AtomicU64]>,
    /// V4: image table changes and slot drops for the next sealed batch.
    img_ops: Mutex<Vec<ImgOp>>,
    /// V4: the next sealed batch sweeps (an entry moved on or died).
    sweep: std::sync::atomic::AtomicBool,
}

// SAFETY: the staging ring is shared memory written through atomics or by
// the one thread holding its group's lock; the rest is atomics and locks.
unsafe impl Send for XCore {}
// SAFETY: as above.
unsafe impl Sync for XCore {}

/// The open batch's staging region (part of B4's `Open`).
#[derive(Default)]
pub struct XOpen {
    pub start: usize,
    pub limit: usize,
    pub cursor: AtomicUsize,
}

/// A sealed batch's runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XSealed {
    pub start: usize,
    pub count: usize,
}

/// V4: a sealed batch's image work: the image table's changes and slot
/// drops ([`ImgOp`]), whether it sweeps, and its IMG ops that found no room
/// in the op ring (`(slot, words)`: binding 2's bytes).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct XImg {
    pub ops: Vec<ImgOp>,
    pub sweep: bool,
    pub overflow: Vec<(u32, [u32; 4])>,
}

impl XImg {
    /// Whether the batch has image work.
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty() && !self.sweep && self.overflow.is_empty()
    }
}

impl XCore {
    /// # Safety
    /// `stage` points at `STAGE_RUNS * RUN_BYTES` mapped, 16-aligned bytes
    /// that outlive the core; only the card (after a seal) and this core
    /// touch them.
    pub unsafe fn new(stage: *mut u8, slots: u32) -> XCore {
        XCore {
            stage,
            shadow: None,
            card_stage: stage,
            // Every slot starts as the CPU's.
            gpu: Bits::new(slots as usize, false),
            stale_b0: Bits::new(slots as usize, false),
            stale_st: Bits::new(slots as usize, false),
            tx: Bits::new(slots as usize, false),
            tx_at: (0..slots).map(|_| AtomicU64::new(0)).collect(),
            groups: (0..slots.div_ceil(GROUP_SLOTS))
                .map(|_| AtomicU64::new(0))
                .collect(),
            st_at: (0..slots).map(|_| AtomicU64::new(0)).collect(),
            ring: Mutex::new(XRing {
                head: 0,
                inflight: VecDeque::new(),
                peak: 0,
                wrap_early: wrap_early_env(),
            }),
            deferred: Mutex::new(Vec::new()),
            deferred_n: AtomicU64::new(0),
            dict_use: (0..DICT_CAP * 2).map(|_| AtomicU64::new(0)).collect(),
            shape_state: (0..SHAPE_CAP).map(|_| AtomicU8::new(0)).collect(),
            dict_state: (0..DICT_CAP).map(|_| AtomicU64::new(0)).collect(),
            slots,
            img: Bits::new(slots as usize, false),
            img_at: (0..slots).map(|_| AtomicU64::new(0)).collect(),
            i2_at: (0..slots).map(|_| AtomicU64::new(0)).collect(),
            img_ops: Mutex::new(Vec::new()),
            sweep: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// V4: `op` goes into the prelude of the batch that seals next (one a
    /// writer holds open, if the caller holds one); `sweep`: the batch also
    /// sweeps (an entry moved on or died). The op's index in the list.
    pub fn push_img(&self, op: ImgOp, sweep: bool) -> usize {
        if sweep {
            self.sweep.store(true, Ordering::Release);
        }
        let mut v = self.img_ops.lock().unwrap_or_else(|e| e.into_inner());
        v.push(op);
        v.len() - 1
    }

    /// V4: the image changes for a sealed batch, and whether it sweeps.
    /// Under B4's open write lock (no writer holds the batch).
    pub fn take_img(&self) -> (Vec<ImgOp>, bool) {
        let ops = std::mem::take(&mut *self.img_ops.lock().unwrap_or_else(|e| e.into_inner()));
        let sweep = self.sweep.swap(false, Ordering::AcqRel);
        (ops, sweep)
    }

    /// V4: whether changes are waiting for the next batch.
    pub fn img_pending(&self) -> bool {
        self.sweep.load(Ordering::Acquire)
            || !self
                .img_ops
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_empty()
    }

    /// V4: whether a batch the card has not finished may still write
    /// `slot`'s binding 0 or binding 2 outside its group's runs (a sweep
    /// before its drop, an IMG op): the slot is not handed to the card
    /// again until then.
    pub fn img_busy(&self, slot: u32, done: impl Fn(u64) -> bool) -> bool {
        // Both hold `serial << 32 | ...` (an `OpRef`'s layout).
        let busy = |cell: Option<&AtomicU64>| {
            cell.is_some_and(|c| {
                let v = c.load(Ordering::Acquire);
                v != 0 && !done(v >> 32)
            })
        };
        busy(self.img_at.get(slot as usize)) || busy(self.i2_at.get(slot as usize))
    }

    /// Called before the first reservation, while the core is private.
    pub(super) fn cache_stage(&mut self) {
        let shadow: Box<[_]> = (0..STAGE_RUNS * RUN_BYTES / 16)
            .map(|_| std::cell::UnsafeCell::new(0u128))
            .collect();
        self.stage = shadow.as_ptr().cast_mut().cast();
        self.shadow = Some(shadow);
    }

    /// Run `idx`'s header word `w`.
    #[inline(always)]
    pub fn hdr(&self, idx: usize, w: usize) -> &AtomicU32 {
        debug_assert!(idx < STAGE_RUNS && w < RUN_HDR / 4);
        // SAFETY: inside the ring (`new`'s contract); 4-aligned.
        unsafe { AtomicU32::from_ptr(self.stage.add(idx * RUN_BYTES + w * 4).cast::<u32>()) }
    }

    /// Run `idx`'s record bytes (`GROUP_SLOTS * 32`).
    ///
    /// # Safety
    /// The caller holds the run's group lock (or the run is not live yet).
    #[allow(clippy::mut_from_ref)]
    #[inline(always)]
    pub unsafe fn records(&self, idx: usize) -> &mut [u8] {
        // SAFETY: inside the ring; the caller's contract.
        unsafe {
            std::slice::from_raw_parts_mut(
                self.stage.add(idx * RUN_BYTES + RUN_HDR),
                GROUP_SLOTS as usize * 32,
            )
        }
    }

    /// Whether `slot`'s binding 0 shadow cannot be trusted.
    #[inline(always)]
    pub fn b0_stale(&self, slot: u32) -> bool {
        self.gpu.get(slot) || self.stale_b0.get(slot) || self.img.get(slot)
    }

    /// Whether `slot`'s strides shadow cannot be trusted.
    #[inline(always)]
    pub fn st_stale(&self, slot: u32) -> bool {
        self.gpu.get(slot) || self.stale_st.get(slot)
    }

    /// Whether any shadow of `slot` cannot be trusted (a copy's source or
    /// destination: victory-gpu's `copy_views` stages those instead).
    #[inline]
    pub fn owned(&self, slot: u32) -> bool {
        self.gpu.get(slot)
            || self.stale_b0.get(slot)
            || self.stale_st.get(slot)
            || self.tx.get(slot)
            || self.img.get(slot)
    }

    fn group_lock(&self, g: usize) -> u64 {
        let cell = &self.groups[g];
        loop {
            let v = cell.load(Ordering::Acquire);
            if v & G_LOCK == 0
                && cell
                    .compare_exchange_weak(v, v | G_LOCK, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
            {
                return v;
            }
            std::hint::spin_loop();
        }
    }

    fn group_unlock(&self, g: usize, v: u64) {
        self.groups[g].store(v & !G_LOCK, Ordering::Release);
    }

    /// The full serial of a group word's low 31 bits, as of `open`.
    fn serial_of(v: u64, open: u64) -> u64 {
        let low = (v >> 32) & G_SERIAL_MASK;
        let back = (open & G_SERIAL_MASK).wrapping_sub(low) & G_SERIAL_MASK;
        open.saturating_sub(back)
    }

    /// The CPU is to write `slot` (its card write, if any, may be pending):
    /// masks the slot in its group's open run; returns whether a run of the
    /// group may still write it (`done` judges sealed serials).
    pub fn take_slot(&self, slot: u32, open: u64, done: impl Fn(u64) -> bool) -> bool {
        let g = (slot / GROUP_SLOTS) as usize;
        if g >= self.groups.len() {
            return false;
        }
        let v = self.group_lock(g);
        let pending = if v == 0 {
            false
        } else {
            let ser = Self::serial_of(v, open);
            if ser == open {
                let idx = (v & 0xffff_ffff) as usize;
                let lane = slot % GROUP_SLOTS;
                self.hdr(idx, hdr::SKIP + (lane >> 5) as usize)
                    .fetch_or(1 << (lane & 31), Ordering::AcqRel);
                true
            } else {
                !done(ser)
            }
        };
        self.group_unlock(g, v);
        pending
    }

    /// [`Self::take_slot`] for a CPU write `lit` of `slot` (binding 0 or the
    /// strides entry): when its group's run is in the open batch and covers
    /// the slot, the write goes into the slot's lane (masked: no translate)
    /// and the card makes it in that run, in single-writer order behind
    /// every earlier run of the group ([`Taken::Lane`]); else as
    /// `take_slot` says ([`Taken::Pending`]: behind a run the card has not
    /// finished, as an op; [`Taken::Free`]: in place). The caller holds the
    /// open batch (a writer) for `open`.
    pub fn take_slot_lit(
        &self,
        slot: u32,
        open: u64,
        done: impl Fn(u64) -> bool,
        lit: Lit,
    ) -> Taken {
        let g = (slot / GROUP_SLOTS) as usize;
        if g >= self.groups.len() {
            return Taken::Free;
        }
        let v = self.group_lock(g);
        let out = if v == 0 {
            Taken::Free
        } else {
            let ser = Self::serial_of(v, open);
            if ser == open {
                let idx = (v & 0xffff_ffff) as usize;
                let lane = slot % GROUP_SLOTS;
                let (w, bit) = ((lane >> 5) as usize, 1u32 << (lane & 31));
                self.hdr(idx, hdr::SKIP + w).fetch_or(bit, Ordering::AcqRel);
                let lo = self.hdr(idx, hdr::LO).load(Ordering::Relaxed);
                let hi = self.hdr(idx, hdr::HI).load(Ordering::Relaxed);
                if lane >= lo && lane < hi {
                    // SAFETY: under the group's lock; the open batch's run
                    // (the card reads it only once sealed).
                    let r = unsafe { self.records(idx) };
                    let at = lane as usize * 32;
                    match lit {
                        Lit::B0(x) => {
                            for (k, word) in x.iter().enumerate() {
                                r[at + k * 4..at + k * 4 + 4].copy_from_slice(&word.to_le_bytes());
                            }
                            self.hdr(idx, hdr::LIT_B0 + w)
                                .fetch_or(bit, Ordering::AcqRel);
                        }
                        Lit::St(stride, address) => {
                            r[at + 16..at + 20].copy_from_slice(&stride.to_le_bytes());
                            r[at + 20..at + 28].copy_from_slice(&address.to_le_bytes());
                            self.hdr(idx, hdr::LIT_ST + w)
                                .fetch_or(bit, Ordering::AcqRel);
                        }
                    }
                    Taken::Lane
                } else {
                    Taken::Pending
                }
            } else if done(ser) {
                Taken::Free
            } else {
                Taken::Pending
            }
        };
        self.group_unlock(g, v);
        out
    }

    /// Reserves a run of the open batch for group `g`, slots `[lo, hi)` of
    /// it, merging the group's earlier run of the batch (which is cancelled)
    /// and holding the group's lock until [`Run`] drops. `None`: no room.
    pub fn stage(&self, o: &XOpen, open: u64, g: u32, lo: u32, hi: u32) -> Option<Run<'_>> {
        if o.limit <= o.start || g as usize >= self.groups.len() || lo >= hi || hi > GROUP_SLOTS {
            return None;
        }
        let n = o.cursor.fetch_add(1, Ordering::AcqRel);
        if o.start + n >= o.limit {
            return None;
        }
        let idx = o.start + n;
        for w in 0..hdr::USED {
            self.hdr(idx, w).store(0, Ordering::Relaxed);
        }
        let v = self.group_lock(g as usize);
        let (mut rlo, mut rhi) = (lo, hi);
        if v != 0 && Self::serial_of(v, open) == open {
            // Merge the group's earlier run of this batch into this one.
            let old = (v & 0xffff_ffff) as usize;
            let (olo, ohi) = (
                self.hdr(old, hdr::LO).load(Ordering::Relaxed),
                self.hdr(old, hdr::HI).load(Ordering::Relaxed),
            );
            // SAFETY: both runs are under this group's lock.
            let (src, dst) = unsafe { (self.records(old), self.records(idx)) };
            let old_lit: [u32; 4] = std::array::from_fn(|w| {
                self.hdr(old, hdr::LIT_B0 + w).load(Ordering::Relaxed)
                    | self.hdr(old, hdr::LIT_ST + w).load(Ordering::Relaxed)
            });
            for lane in olo..ohi {
                // A lane the new run covers is its own, but for the CPU's
                // writes the old run carried (the caller keeps them unless
                // it hands the slot to the card).
                if lane >= lo && lane < hi && old_lit[(lane >> 5) as usize] >> (lane & 31) & 1 == 0
                {
                    continue;
                }
                let at = lane as usize * 32;
                dst[at..at + 32].copy_from_slice(&src[at..at + 32]);
            }
            for w in 0..4 {
                for which in [hdr::LIT_B0, hdr::LIT_ST] {
                    let lit = self.hdr(old, which + w).load(Ordering::Relaxed);
                    self.hdr(idx, which + w).fetch_or(lit, Ordering::Relaxed);
                }
            }
            for w in 0..4 {
                let lane_mask = |l: u32, h: u32| -> u32 {
                    let mut m = 0u32;
                    for b in 0..32 {
                        let lane = w as u32 * 32 + b;
                        if lane >= l && lane < h {
                            m |= 1 << b;
                        }
                    }
                    m
                };
                let outside = lane_mask(olo, ohi) & !lane_mask(lo, hi);
                let skip = self.hdr(old, hdr::SKIP + w).load(Ordering::Relaxed) & outside;
                self.hdr(idx, hdr::SKIP + w)
                    .fetch_or(skip, Ordering::Relaxed);
                // Every lane's seed goes on (the card's state of a slot handed
                // over in the old run must still be reset).
                let seed = self.hdr(old, hdr::SEED + w).load(Ordering::Relaxed);
                let kind = self.hdr(old, hdr::SEED_KIND + w).load(Ordering::Relaxed);
                let texel = self.hdr(old, hdr::SEED_TEXEL + w).load(Ordering::Relaxed);
                self.hdr(idx, hdr::SEED + w)
                    .fetch_or(seed, Ordering::Relaxed);
                self.hdr(idx, hdr::SEED_KIND + w)
                    .fetch_or(kind & seed, Ordering::Relaxed);
                self.hdr(idx, hdr::SEED_TEXEL + w)
                    .fetch_or(texel & seed, Ordering::Relaxed);
                // The old run is cancelled whole.
                self.hdr(old, hdr::SKIP + w)
                    .store(u32::MAX, Ordering::Release);
            }
            // ... and empty: its workgroup reads nothing (no lane live, no
            // seed: this run took them).
            self.hdr(old, hdr::HI).store(olo, Ordering::Release);
            rlo = rlo.min(olo);
            rhi = rhi.max(ohi);
            // Lanes of the union neither run covers: left alone.
            for lane in rlo..rhi {
                let in_new = lane >= lo && lane < hi;
                let in_old = lane >= olo && lane < ohi;
                if !in_new && !in_old {
                    self.hdr(idx, hdr::SKIP + (lane >> 5) as usize)
                        .fetch_or(1 << (lane & 31), Ordering::Relaxed);
                }
            }
        }
        self.hdr(idx, hdr::GROUP).store(g, Ordering::Relaxed);
        self.hdr(idx, hdr::LO).store(rlo, Ordering::Relaxed);
        self.hdr(idx, hdr::HI).store(rhi, Ordering::Relaxed);
        let mine = ((open & G_SERIAL_MASK) << 32) | idx as u64;
        Some(Run {
            x: self,
            g,
            idx,
            word: mine,
        })
    }

    /// The staging region the next batch takes: `(start, limit)`. Under
    /// the ring's lock; pops the batches `done` says passed, collecting
    /// their deferred slots.
    fn region(&self, r: &mut XRing, done: &dyn Fn(u64) -> bool) -> (usize, usize) {
        while let Some(&(s, start, count)) = r.inflight.front() {
            if !done(s) {
                break;
            }
            r.inflight.pop_front();
            if count > 0 && self.feedback(start, hdr::ANY_DEFERRED) != 0 {
                self.collect_deferred(start, count);
            }
        }
        let n = STAGE_RUNS;
        let Some(&(_, tail, _)) = r.inflight.front() else {
            r.head = 0;
            return (0, n);
        };
        let want = if r.wrap_early {
            (r.peak * 2).clamp(WANT_LEAST, WANT_MOST)
        } else {
            MIN_XREGION
        };
        let (start, limit) = pick_region(n, r.head, tail, want);
        r.head = start;
        (start, limit)
    }

    /// Read only after the batch's timeline has passed. The GPU reports
    /// deferred slots in its own mapping, never in the CPU shadow.
    fn feedback(&self, idx: usize, w: usize) -> u32 {
        debug_assert!(idx < STAGE_RUNS && w < RUN_HDR / 4);
        // SAFETY: a completed, still reserved run in the mapped ring.
        unsafe {
            AtomicU32::from_ptr(self.card_stage.add(idx * RUN_BYTES + w * 4).cast())
                .load(Ordering::Acquire)
        }
    }

    fn collect_deferred(&self, start: usize, count: usize) {
        let mut out = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        for idx in start..start + count {
            let g = self.hdr(idx, hdr::GROUP).load(Ordering::Relaxed);
            for w in 0..4 {
                let mut m = self.feedback(idx, hdr::DEFERRED + w);
                while m != 0 {
                    let b = m.trailing_zeros();
                    m &= m - 1;
                    let slot = g * GROUP_SLOTS + w as u32 * 32 + b;
                    if out.len() < 1 << 20 {
                        out.push(slot);
                    }
                    self.deferred_n.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }

    /// Seals the open staging region (`o`) of batch `serial`; opens the
    /// next one. Under B4's open write lock.
    pub fn seal(&self, o: &mut XOpen, serial: u64, done: &dyn Fn(u64) -> bool) -> XSealed {
        let reserved = o.cursor.load(Ordering::Acquire);
        let count = reserved.min(o.limit.saturating_sub(o.start));
        let start = o.start;
        let mut r = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        r.peak = (r.peak - r.peak.div_ceil(64)).max(reserved);
        if count > 0 {
            if self.shadow.is_some() {
                // The card reads a run's header and its live lanes
                // `[LO, HI)` only (`xlat.comp` `main`): just those cross
                // the bus (a cancelled run is its header alone).
                for idx in start..start + count {
                    let lo = self.hdr(idx, hdr::LO).load(Ordering::Relaxed) as usize;
                    let hi = self.hdr(idx, hdr::HI).load(Ordering::Relaxed) as usize;
                    let hi = hi.min(GROUP_SLOTS as usize);
                    let lo = lo.min(hi);
                    let off = idx * RUN_BYTES;
                    // SAFETY: the open write lock excludes every writer. Runs
                    // are inside the ring, disjoint from all in-flight
                    // regions, and the coherent mapping is published by the
                    // following submit.
                    unsafe {
                        if lo == 0 && hi > 0 {
                            victory_mem::fast_copy::copy_fast_wc_nt(
                                self.card_stage.add(off),
                                self.stage.add(off),
                                RUN_HDR + hi * 32,
                            );
                        } else {
                            std::ptr::copy_nonoverlapping(
                                self.stage.add(off),
                                self.card_stage.add(off),
                                RUN_HDR,
                            );
                            if hi > lo {
                                let r = off + RUN_HDR + lo * 32;
                                victory_mem::fast_copy::copy_fast_wc_nt(
                                    self.card_stage.add(r),
                                    self.stage.add(r),
                                    (hi - lo) * 32,
                                );
                            }
                        }
                    }
                }
            }
            r.inflight.push_back((serial, start, count));
            r.head = start + count;
        }
        (o.start, o.limit) = self.region(&mut r, done);
        o.cursor.store(0, Ordering::Release);
        XSealed { start, count }
    }

    /// The first region (at start-up) or a retry on a full ring.
    pub fn reopen(&self, o: &mut XOpen, done: &dyn Fn(u64) -> bool) {
        if o.limit > o.start || o.cursor.load(Ordering::Acquire) != 0 {
            return;
        }
        let mut r = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        (o.start, o.limit) = self.region(&mut r, done);
    }

    /// Takes the slots the card deferred (their batches are done).
    pub fn take_deferred(&self) -> Vec<u32> {
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *d)
    }
}

/// A CPU write carried in a run's lane ([`XCore::take_slot_lit`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lit {
    /// Binding 0's 16 bytes (as four little-endian words).
    B0([u32; 4]),
    /// The strides entry: (stride, title address).
    St(u32, u64),
}

/// Where a CPU write of a slot goes ([`XCore::take_slot_lit`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Taken {
    /// No run of the slot's group may still write it: in place.
    Free,
    /// A run the card has not finished may: as an op of the open batch
    /// (lands behind it in queue order).
    Pending,
    /// Into the slot's lane of the open batch's run (the card makes it).
    Lane,
}

/// A staged run, holding its group's lock.
pub struct Run<'a> {
    x: &'a XCore,
    g: u32,
    idx: usize,
    word: u64,
}

impl Run<'_> {
    /// The group's first slot.
    pub fn first_slot(&self) -> u32 {
        self.g * GROUP_SLOTS
    }

    /// The run's index in the staging ring.
    pub fn index(&self) -> usize {
        self.idx
    }

    /// The run's record bytes (a record per lane, 32 bytes each).
    pub fn records(&mut self) -> &mut [u8] {
        // SAFETY: this run holds its group's lock.
        unsafe { self.x.records(self.idx) }
    }

    /// The card leaves `lane` alone (the CPU writes it).
    #[inline]
    pub fn mask(&self, lane: u32) {
        self.x
            .hdr(self.idx, hdr::SKIP + (lane >> 5) as usize)
            .fetch_or(1 << (lane & 31), Ordering::Relaxed);
    }

    /// The card's state of `lane`'s slot starts over (handed to the card
    /// now): no last words, `kind` whether it holds a buffer descriptor,
    /// `texel` whether binding 1 may hold a texel descriptor (the card nulls
    /// it under a record that is not a typed view).
    #[inline]
    pub fn seed(&self, lane: u32, kind: bool, texel: bool) {
        let w = (lane >> 5) as usize;
        let b = 1 << (lane & 31);
        self.x
            .hdr(self.idx, hdr::SEED + w)
            .fetch_or(b, Ordering::Relaxed);
        for (word, on) in [(hdr::SEED_KIND, kind), (hdr::SEED_TEXEL, texel)] {
            let h = self.x.hdr(self.idx, word + w);
            if on {
                h.fetch_or(b, Ordering::Relaxed);
            } else {
                h.fetch_and(!b, Ordering::Relaxed);
            }
        }
    }

    /// Lanes `32 * w..32 * w + 32` carrying a CPU write (a bit a lane).
    #[inline]
    pub fn lit_word(&self, w: usize) -> u32 {
        self.x
            .hdr(self.idx, hdr::LIT_B0 + w)
            .load(Ordering::Relaxed)
            | self
                .x
                .hdr(self.idx, hdr::LIT_ST + w)
                .load(Ordering::Relaxed)
    }

    /// `lane` carries no CPU write any more (its slot is handed to the card:
    /// the caller copies its record in and seeds it).
    #[inline]
    pub fn unlit(&self, lane: u32) {
        let (w, b) = ((lane >> 5) as usize, !(1u32 << (lane & 31)));
        self.x
            .hdr(self.idx, hdr::LIT_B0 + w)
            .fetch_and(b, Ordering::Relaxed);
        self.x
            .hdr(self.idx, hdr::LIT_ST + w)
            .fetch_and(b, Ordering::Relaxed);
    }

    /// Whether `lane` is masked.
    pub fn masked(&self, lane: u32) -> bool {
        self.x
            .hdr(self.idx, hdr::SKIP + (lane >> 5) as usize)
            .load(Ordering::Relaxed)
            >> (lane & 31)
            & 1
            != 0
    }
}

impl Drop for Run<'_> {
    fn drop(&mut self) {
        // The group's live run is this one from here on.
        self.x.group_unlock(self.g as usize, self.word);
    }
}

// ---- the arena table ---------------------------------------------------------

/// One entry of the card's arena table (`xlat.comp` `Arena`): title
/// `[start, end)` resolves to `card + (va - start)`; `flags` 1: no Vulkan
/// object yet (deferred).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArenaEntry {
    pub start: u64,
    pub end: u64,
    pub card: u64,
    pub flags: u32,
    pub pad: u32,
}

pub const A_UNBOUND: u32 = 1;

/// The arena table of an address table (`AddrTable::homes` and its
/// arenas), sorted, as `AddrTable::resolve` resolves: a bound home is
/// valid up to the end of its home or of its arena's object, whichever is
/// first. Adjacent homes of one arena at contiguous offsets are one entry
/// (the sparse pool's class B sections: one linear map).
pub fn arena_entries(t: &crate::addr::AddrTable, out: &mut Vec<ArenaEntry>) {
    out.clear();
    for (r, arena, offset) in t.homes() {
        let e = match t.arena_vk(arena) {
            Some(a) => {
                let Some(card) = a.address.checked_add(offset) else {
                    continue;
                };
                let end = r
                    .end
                    .min(r.start.saturating_add(a.size.saturating_sub(offset)));
                if end <= r.start {
                    continue;
                }
                ArenaEntry {
                    start: r.start,
                    end,
                    card,
                    flags: 0,
                    pad: 0,
                }
            }
            None => ArenaEntry {
                start: r.start,
                end: r.end,
                card: 0,
                flags: A_UNBOUND,
                pad: 0,
            },
        };
        out.push(e);
    }
    out.sort_by_key(|e| e.start);
    // Merge what resolves as one linear map.
    let mut merged: Vec<ArenaEntry> = Vec::with_capacity(out.len());
    for e in out.drain(..) {
        if let Some(last) = merged.last_mut()
            && last.flags == 0
            && e.flags == 0
            && last.end == e.start
            && last.card.checked_add(last.end - last.start) == Some(e.card)
        {
            last.end = e.end;
            continue;
        }
        merged.push(e);
    }
    *out = merged;
}

/// [`arena_entries`]'s resolve, in Rust (tests and the oracle): the card
/// address of `[va, va + len)`, `Err(true)` deferred, `Err(false)` failed.
pub fn model_resolve(t: &[ArenaEntry], va: u64, len: u32) -> std::result::Result<u64, bool> {
    if len == 0 {
        return Err(false);
    }
    let first = t.partition_point(|e| e.start <= va);
    if first == 0 {
        return Err(false);
    }
    let e = t[first - 1];
    if va >= e.end || u64::from(len) > e.end - va {
        return Err(false);
    }
    if e.flags & A_UNBOUND != 0 {
        return Err(true);
    }
    Ok(e.card + (va - e.start))
}

// ---- Vulkan ------------------------------------------------------------------

use ash::vk;

use crate::device::{Buf, Device};
use crate::error::{Error, Result};

/// The program's push constants (`xlat.comp` `Push`).
#[repr(C)]
#[derive(Clone, Copy)]
struct Push {
    params: u64,
    work: u64,
    arenas: u64,
    n_arenas: u32,
    n: u32,
    mode: u32,
    pad: u32,
}

/// The arena table versions: which is current and which batches read them.
struct Versions {
    cur: Option<usize>,
    seq: [u64; ARENA_VERSIONS],
    n: [u32; ARENA_VERSIONS],
    /// The last batch serial that dispatched with each.
    last: [u64; ARENA_VERSIONS],
    /// Built on the host, not copied to the card yet.
    dirty: [bool; ARENA_VERSIONS],
    builds: u64,
    full: u64,
    busy: u64,
    scratch: Vec<ArenaEntry>,
}

/// The card side of true Architecture A.
pub struct XlatGpu {
    device: ash::Device,
    pub stage: Buf,
    pub(super) cache_stage: bool,
    params: Buf,
    shapes: Buf,
    dict: Buf,
    /// `dict` is card memory (ReBAR, write-combined): the CPU's reads of it
    /// ([`Self::dict_entry`]) go to this cached copy, which every
    /// [`Self::put_dict`] writes first. `None`: `dict` is host memory.
    dict_shadow: Option<Box<[AtomicU32]>>,
    gstate: Buf,
    /// The program's statistics (host-visible and read there with
    /// [`stats_direct_requested`]).
    stats: Buf,
    /// Without [`stats_direct_requested`]: the host's copy of `stats`, made
    /// at the end of each prelude.
    stats_rb: Option<Buf>,
    arena_host: [Buf; ARENA_VERSIONS],
    arena_dev: [Buf; ARENA_VERSIONS],
    versions: Mutex<Versions>,
    /// The current arena table's sequence number (0: none yet).
    cur_seq: AtomicU64,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    strides_buffer: vk::Buffer,
    /// V3: the heap's buffer, binding 1's offset in it and its stride
    /// (the TEXEL ops that found no room are copies there); stride 0: the
    /// heap has no texel array (no texel entries).
    heap_buffer: vk::Buffer,
    b1_offset: u64,
    b1_stride: u32,
    /// V4: the image table (device memory, `DICT_CAP` entries of
    /// [`IMG_ENTRY`]: written only by the prelude's updates); binding 2's
    /// offset and stride (0: no image array: no texture views on the card).
    img: Buf,
    b2_offset: u64,
    b2_stride: u32,
    /// V4: binding 2's image null (a drop puts it back: the CPU's image
    /// shadow of a slot it hands over holds it).
    image_null: [u8; 16],
    /// V4: the slots the sweep covers (`lo << 32 | hi`; the ring's, where
    /// the pre-filter gives texture views to the card).
    sweep_range: AtomicU64,
    /// H19's `cbv_vec4` as the program was set up with it.
    cbv_vec4: bool,
    last_stats: Mutex<[u32; STATS_WORDS]>,
    /// The card state and statistics were zeroed (the first prelude's
    /// fill: device memory starts undefined).
    zeroed: std::sync::atomic::AtomicBool,
}

fn host_buf(dev: &Device, size: u64, usage: vk::BufferUsageFlags) -> Result<Buf> {
    let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let buf = dev
        .buffer(size, usage, host | vk::MemoryPropertyFlags::HOST_CACHED)
        .or_else(|_| dev.buffer(size, usage, host))
        .map_err(Error::Other)?;
    // SAFETY: mapped, `size` bytes, ours.
    unsafe { std::ptr::write_bytes(buf.mapped, 0, size as usize) };
    Ok(buf)
}

fn dev_buf(dev: &Device, size: u64, usage: vk::BufferUsageFlags) -> Result<Buf> {
    dev.buffer(size, usage, vk::MemoryPropertyFlags::DEVICE_LOCAL)
        .map_err(Error::Other)
}

/// What [`XlatGpu::new`] needs of the heap and the strides table.
pub struct XlatSetup {
    pub b0: u64,
    pub slots: u32,
    pub strides: u64,
    pub strides_buffer: vk::Buffer,
    pub packing: super::gpu::Packing,
    pub null_storage: [u8; 16],
    pub lazy: bool,
    /// H19: heap constant buffer views on 16 bytes and whole rows
    /// (`cbv_vec4::heap_cbv_vec4`), as `cbv_vec4::cbv_range` makes them.
    pub cbv_vec4: bool,
    /// V3: binding 1 (the texel array): the heap's buffer, its device
    /// address (0: no texel array), its offset in the buffer, its stride
    /// (the driver's texel descriptor size, a multiple of 4 up to 16) and
    /// the texel null the CPU writes there.
    pub heap_buffer: vk::Buffer,
    pub b1: u64,
    pub b1_offset: u64,
    pub b1_stride: u32,
    pub texel_null: [u8; 16],
    /// V4: binding 2 (the image array): its device address (0: none), its
    /// offset in the heap's buffer and its stride (the driver's image
    /// descriptor size, a multiple of 4 up to 16), and the (sampled) image
    /// null the CPU writes there for a slot holding no image.
    pub b2: u64,
    pub b2_offset: u64,
    pub b2_stride: u32,
    pub image_null: [u8; 16],
}

impl XlatGpu {
    pub fn new(dev: &Device, s: &XlatSetup) -> Result<XlatGpu> {
        let d = &dev.device;
        let ssbo = vk::BufferUsageFlags::STORAGE_BUFFER;
        let mut made: Vec<Buf> = Vec::new();
        let mut take = |r: Result<Buf>| -> Result<Buf> {
            let b = r?;
            made.push(Buf { ..b });
            Ok(b)
        };
        let res = (|| -> Result<_> {
            let bytes = (STAGE_RUNS * RUN_BYTES) as u64;
            let local = std::env::var("VICTORY_VK_STAGE_VRAM")
                .map_or(true, |v| v != "0")
                .then(|| dev.shader_input(bytes, "desc_stage"))
                .flatten();
            let cache_stage = local.is_some();
            let stage = take(local.map_or_else(|| host_buf(dev, bytes, ssbo), Ok))?;
            let input = |size, site| {
                dev.shader_input(size, site).map_or_else(
                    || host_buf(dev, size, ssbo),
                    |b| {
                        // SAFETY: new coherent mapping of size bytes.
                        unsafe { std::ptr::write_bytes(b.mapped, 0, size as usize) };
                        Ok(b)
                    },
                )
            };
            let params = take(input(PARAMS_BYTES as u64, "desc_params"))?;
            let shapes = take(input((SHAPE_CAP * 16) as u64, "desc_shapes"))?;
            // The card reads an entry per dictionary slot it translates,
            // behind the record's own load: card memory (the CPU reads its
            // shadow, `dict_shadow`).
            let dict_bytes = (DICT_CAP * 2 * DICT_ENTRY) as u64;
            let dict_local = dev.shader_input(dict_bytes, "desc_dict");
            let dict_shadow = dict_local.as_ref().map(|b| {
                // SAFETY: new coherent mapping of `dict_bytes` bytes.
                unsafe { std::ptr::write_bytes(b.mapped, 0, dict_bytes as usize) };
                (0..dict_bytes / 4)
                    .map(|_| AtomicU32::new(0))
                    .collect::<Box<[_]>>()
            });
            let dict = take(dict_local.map_or_else(|| host_buf(dev, dict_bytes, ssbo), Ok))?;
            let img = take(dev_buf(
                dev,
                (DICT_CAP * IMG_ENTRY) as u64,
                ssbo | vk::BufferUsageFlags::TRANSFER_DST,
            ))?;
            let gstate = take(dev_buf(
                dev,
                u64::from(s.slots.max(1)) * 16,
                ssbo | vk::BufferUsageFlags::TRANSFER_DST,
            ))?;
            let stats_bytes = (STATS_WORDS * 4) as u64;
            let (stats, stats_rb) = if stats_direct_requested() {
                // H25: card memory the host maps (ReBAR) where there is
                // some, else host memory; the first prelude's fill zeroes
                // it as before.
                let usage = ssbo | vk::BufferUsageFlags::TRANSFER_DST;
                let mapped_card = vk::MemoryPropertyFlags::DEVICE_LOCAL
                    | vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT;
                let b = match dev.buffer(stats_bytes, usage, mapped_card) {
                    Ok(b) => {
                        // SAFETY: mapped, `stats_bytes` bytes, ours.
                        unsafe { std::ptr::write_bytes(b.mapped, 0, stats_bytes as usize) };
                        Ok(b)
                    }
                    Err(_) => host_buf(dev, stats_bytes, usage),
                };
                (take(b)?, None)
            } else {
                let stats = take(dev_buf(
                    dev,
                    stats_bytes,
                    ssbo | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                ))?;
                let rb = take(host_buf(
                    dev,
                    stats_bytes,
                    vk::BufferUsageFlags::TRANSFER_DST,
                ))?;
                (stats, Some(rb))
            };
            let mut ah = Vec::new();
            let mut ad = Vec::new();
            for _ in 0..ARENA_VERSIONS {
                ah.push(take(host_buf(
                    dev,
                    (ARENA_CAP * 32) as u64,
                    vk::BufferUsageFlags::TRANSFER_SRC,
                ))?);
                ad.push(take(dev_buf(
                    dev,
                    (ARENA_CAP * 32) as u64,
                    ssbo | vk::BufferUsageFlags::TRANSFER_DST,
                ))?);
            }
            Ok((
                stage,
                cache_stage,
                params,
                shapes,
                (dict, dict_shadow),
                img,
                gstate,
                stats,
                stats_rb,
                ah,
                ad,
            ))
        })();
        let free_all = |made: &[Buf]| {
            for b in made {
                dev.free(b);
            }
        };
        let (
            stage,
            cache_stage,
            params,
            shapes,
            (dict, dict_shadow),
            img,
            gstate,
            stats,
            stats_rb,
            ah,
            ad,
        ) = match res {
            Ok(v) => v,
            Err(e) => {
                free_all(&made);
                return Err(e);
            }
        };
        // The parameters (`xlat.comp` `Params`).
        let mut p = [0u8; PARAMS_BYTES];
        let mut at = 0usize;
        let mut put64 = |p: &mut [u8; PARAMS_BYTES], v: u64| {
            p[at..at + 8].copy_from_slice(&v.to_le_bytes());
            at += 8;
        };
        put64(&mut p, gstate.address);
        put64(&mut p, shapes.address);
        put64(&mut p, dict.address);
        put64(&mut p, s.b0);
        put64(&mut p, s.strides);
        put64(&mut p, stats.address);
        put64(&mut p, s.packing.lo_mask);
        put64(&mut p, s.packing.hi_mask);
        put64(&mut p, super::heap::ADDRESSES_AT);
        p[72..88].copy_from_slice(&s.null_storage);
        let b1_stride = if s.b1 != 0 && s.b1_stride % 4 == 0 && s.b1_stride <= 16 {
            s.b1_stride
        } else {
            0
        };
        let words: [u32; 8] = [
            s.packing.len_sub as u32,
            s.slots,
            super::heap::STRIDES_COUNT,
            u32::from(s.lazy),
            SHAPE_CAP as u32,
            DICT_CAP as u32,
            u32::from(s.cbv_vec4),
            b1_stride,
        ];
        for (i, w) in words.iter().enumerate() {
            p[88 + i * 4..92 + i * 4].copy_from_slice(&w.to_le_bytes());
        }
        let b1 = if b1_stride != 0 { s.b1 } else { 0 };
        p[120..128].copy_from_slice(&b1.to_le_bytes());
        p[128..144].copy_from_slice(&s.texel_null);
        // V4: binding 2, its stride, the image null, the image table.
        let b2_stride = if s.b2 != 0 && s.b2_stride % 4 == 0 && s.b2_stride <= 16 && img_requested()
        {
            s.b2_stride
        } else {
            0
        };
        let b2 = if b2_stride != 0 { s.b2 } else { 0 };
        p[144..152].copy_from_slice(&b2.to_le_bytes());
        p[152..156].copy_from_slice(&b2_stride.to_le_bytes());
        // `cbv_probe` (was padding; 0 off).
        let probe = u32::from(super::cbv_vec4::align_probe());
        p[156..160].copy_from_slice(&probe.to_le_bytes());
        p[160..176].copy_from_slice(&s.image_null);
        p[176..184].copy_from_slice(&img.address.to_le_bytes());
        // SAFETY: mapped, `PARAMS_BYTES` bytes.
        unsafe { std::ptr::copy_nonoverlapping(p.as_ptr(), params.mapped, PARAMS_BYTES) };
        // The program.
        let fail = |e: Error| {
            free_all(&made);
            e
        };
        // SAFETY: valid create info; the words are SPIR-V (`spv`).
        let module = unsafe {
            d.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(&spv::SPIRV),
                None,
            )
        }
        .map_err(|r| fail(Error::vk("vkCreateShaderModule (gpu desc xlat)", r)))?;
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(std::mem::size_of::<Push>() as u32)];
        // SAFETY: valid create info.
        let layout = match unsafe {
            d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push),
                None,
            )
        } {
            Ok(l) => l,
            Err(r) => {
                // SAFETY: made above, unused.
                unsafe { d.destroy_shader_module(module, None) };
                return Err(fail(Error::vk("vkCreatePipelineLayout (gpu desc xlat)", r)));
            }
        };
        let stage_ci = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let mut ci = [vk::ComputePipelineCreateInfo::default()
            .stage(stage_ci)
            .layout(layout)];
        let mut rob = crate::shader::pipeline::robustness(false);
        ci[0].stage.p_next = crate::shader::pipeline::robustness_p_next(&mut rob);
        // SAFETY: valid create info.
        let made_p = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &ci, None) };
        // SAFETY: not needed after pipeline creation.
        unsafe { d.destroy_shader_module(module, None) };
        let pipeline = match made_p {
            Ok(p) => p[0],
            Err((_, r)) => {
                // SAFETY: made above, unused.
                unsafe { d.destroy_pipeline_layout(layout, None) };
                return Err(fail(Error::vk(
                    "vkCreateComputePipelines (gpu desc xlat)",
                    r,
                )));
            }
        };
        let mut ah = ah.into_iter();
        let mut ad = ad.into_iter();
        let arena_host: [Buf; ARENA_VERSIONS] = std::array::from_fn(|_| ah.next().unwrap());
        let arena_dev: [Buf; ARENA_VERSIONS] = std::array::from_fn(|_| ad.next().unwrap());
        Ok(XlatGpu {
            device: d.clone(),
            stage,
            cache_stage,
            params,
            shapes,
            dict,
            dict_shadow,
            gstate,
            stats,
            stats_rb,
            arena_host,
            arena_dev,
            versions: Mutex::new(Versions {
                cur: None,
                seq: [0; ARENA_VERSIONS],
                n: [0; ARENA_VERSIONS],
                last: [0; ARENA_VERSIONS],
                dirty: [false; ARENA_VERSIONS],
                builds: 0,
                full: 0,
                busy: 0,
                scratch: Vec::new(),
            }),
            cur_seq: AtomicU64::new(0),
            layout,
            pipeline,
            strides_buffer: s.strides_buffer,
            heap_buffer: s.heap_buffer,
            b1_offset: s.b1_offset,
            b1_stride,
            img,
            b2_offset: s.b2_offset,
            b2_stride,
            image_null: s.image_null,
            // None until the owner says (no slot may hold a card image
            // outside it).
            sweep_range: AtomicU64::new(0),
            cbv_vec4: s.cbv_vec4,
            last_stats: Mutex::new([0; STATS_WORDS]),
            zeroed: std::sync::atomic::AtomicBool::new(false),
        })
    }

    /// Makes the arena table of address table `t` (sequence `seq`) current
    /// if it is not; `false` when it cannot be (too many entries, or every
    /// other version is still read by a batch in flight): the caller leaves
    /// the page to the CPU.
    pub fn set_arenas(
        &self,
        seq: u64,
        t: &crate::addr::AddrTable,
        done: &dyn Fn(u64) -> bool,
    ) -> bool {
        // Only forward: a page synced with an older table (a slower thread)
        // keeps the newer one current (sequence numbers only grow; a batch
        // records with the current table, so the newer one resolves every
        // run of it). Lock-free when current.
        if self.cur_seq.load(Ordering::Acquire) >= seq {
            return true;
        }
        let mut v = self.versions.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(c) = v.cur
            && v.seq[c] >= seq
        {
            return true;
        }
        let free =
            (0..ARENA_VERSIONS).find(|&i| Some(i) != v.cur && (v.last[i] == 0 || done(v.last[i])));
        let Some(i) = free else {
            v.busy += 1;
            return false;
        };
        let mut scratch = std::mem::take(&mut v.scratch);
        arena_entries(t, &mut scratch);
        if scratch.len() > ARENA_CAP {
            v.full += 1;
            v.scratch = scratch;
            return false;
        }
        // SAFETY: mapped, `ARENA_CAP * 32` bytes; `ArenaEntry` is plain data
        // of 32 bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(
                scratch.as_ptr().cast::<u8>(),
                self.arena_host[i].mapped,
                scratch.len() * 32,
            )
        };
        v.n[i] = scratch.len() as u32;
        v.seq[i] = seq;
        v.dirty[i] = true;
        v.last[i] = 0;
        v.cur = Some(i);
        v.builds += 1;
        v.scratch = scratch;
        self.cur_seq.store(seq, Ordering::Release);
        true
    }

    /// The current arena table's entries (tests, the oracle).
    pub fn arena_snapshot(&self) -> Vec<ArenaEntry> {
        let v = self.versions.lock().unwrap_or_else(|e| e.into_inner());
        let Some(c) = v.cur else { return Vec::new() };
        let n = v.n[c] as usize;
        let mut out = vec![ArenaEntry::default(); n];
        // SAFETY: mapped; `n <= ARENA_CAP` entries written by `set_arenas`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.arena_host[c].mapped,
                out.as_mut_ptr().cast::<u8>(),
                n * 32,
            )
        };
        out
    }

    /// `[builds, full, busy, entries]` of the arena table.
    pub fn arena_counts(&self) -> [u64; 4] {
        let v = self.versions.lock().unwrap_or_else(|e| e.into_inner());
        [
            v.builds,
            v.full,
            v.busy,
            v.cur.map_or(0, |c| u64::from(v.n[c])),
        ]
    }

    /// Placed-buffer shape `n` on the card: the view's offset from the
    /// record's base, its length and strides-table stride.
    pub fn put_shape(&self, n: usize, offset: u64, len: u32, stride: u32) -> bool {
        if n >= SHAPE_CAP {
            return false;
        }
        let w = [offset as u32, (offset >> 32) as u32, len, stride];
        // SAFETY: mapped, `SHAPE_CAP * 16` bytes; 16-aligned.
        unsafe {
            std::ptr::copy_nonoverlapping(
                w.as_ptr().cast::<u8>(),
                self.shapes.mapped.add(n * 16),
                16,
            )
        };
        true
    }

    /// View-dictionary entry `i` (way `generation & 1`): `e` (a plain
    /// buffer view, a typed one with its packed texel descriptor, or a null).
    pub fn put_dict(&self, i: u32, generation: u32, e: &DictEntry) {
        let at = (i as usize * 2 + (generation & 1) as usize) * DICT_ENTRY;
        if at + DICT_ENTRY > DICT_CAP * 2 * DICT_ENTRY {
            return;
        }
        let mut w = [0u32; DICT_ENTRY / 4];
        w[1] = e.va as u32;
        w[2] = (e.va >> 32) as u32;
        w[3] = e.len;
        w[4] = e.stride;
        w[5] = e.flags;
        w[6] = e.card as u32;
        w[7] = (e.card >> 32) as u32;
        for k in 0..4 {
            w[8 + k] = u32::from_le_bytes(e.bytes[k * 4..k * 4 + 4].try_into().unwrap());
        }
        if let Some(sh) = &self.dict_shadow {
            let base = at / 4;
            for (k, &x) in w.iter().enumerate().skip(1) {
                sh[base + k].store(x, Ordering::Relaxed);
            }
            sh[base].store(generation, Ordering::Release);
        }
        // SAFETY: mapped, inside the table; the generation word is stored
        // last (a batch only names this way once it is done being written).
        unsafe {
            let p = self.dict.mapped.add(at);
            std::ptr::copy_nonoverlapping(w.as_ptr().cast::<u8>(), p, DICT_ENTRY);
            AtomicU32::from_ptr(p.cast::<u32>()).store(generation, Ordering::Release);
        }
    }

    /// The dictionary way entry `i`, `generation` names, as written
    /// (`None`: the way holds another generation).
    pub fn dict_entry(&self, i: u32, generation: u32) -> Option<DictEntry> {
        let at = (i as usize * 2 + (generation & 1) as usize) * DICT_ENTRY;
        if at + DICT_ENTRY > DICT_CAP * 2 * DICT_ENTRY {
            return None;
        }
        let mut w = [0u32; DICT_ENTRY / 4];
        if let Some(sh) = &self.dict_shadow {
            let base = at / 4;
            w[0] = sh[base].load(Ordering::Acquire);
            for (k, x) in w.iter_mut().enumerate().skip(1) {
                *x = sh[base + k].load(Ordering::Relaxed);
            }
        } else {
            // SAFETY: mapped, inside the table (host memory, cached).
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.dict.mapped.add(at),
                    w.as_mut_ptr().cast::<u8>(),
                    DICT_ENTRY,
                )
            };
        }
        if w[0] != generation {
            return None;
        }
        let mut bytes = [0u8; 16];
        for k in 0..4 {
            bytes[k * 4..k * 4 + 4].copy_from_slice(&w[8 + k].to_le_bytes());
        }
        Some(DictEntry {
            va: u64::from(w[1]) | u64::from(w[2]) << 32,
            len: w[3],
            stride: w[4],
            flags: w[5],
            card: u64::from(w[6]) | u64::from(w[7]) << 32,
            bytes,
        })
    }

    /// V3: whether the program writes binding 1 (the heap has a texel array
    /// of a stride it handles): typed buffer views may go to the card.
    pub fn has_texel(&self) -> bool {
        self.b1_stride != 0
    }

    /// H19: whether the program puts constant buffer views on 16-byte rows.
    pub fn cbv_vec4(&self) -> bool {
        self.cbv_vec4
    }

    /// V4: whether the program writes binding 2 (the heap has an image
    /// array of a stride it handles, and `VICTORY_VK_GPU_DESC_XLAT_IMG` is
    /// on): texture views of the dictionary may go to the card.
    pub fn has_img(&self) -> bool {
        self.b2_stride != 0
    }

    /// V4: binding 2's stride (0: none).
    pub fn b2_stride(&self) -> u32 {
        self.b2_stride
    }

    /// V4: the sweep covers slots `[lo, hi)` (the only ones that may hold
    /// a card image).
    pub fn set_sweep_range(&self, lo: u32, hi: u32) {
        self.sweep_range.store(
            u64::from(lo) << 32 | u64::from(hi.max(lo)),
            Ordering::Release,
        );
    }

    /// V4: the slots the sweep covers.
    pub fn sweep_range(&self) -> (u32, u32) {
        let v = self.sweep_range.load(Ordering::Acquire);
        ((v >> 32) as u32, v as u32)
    }

    /// The card's statistics since the last call (wrapping differences of
    /// the counters as the host sees them: the card's own, or its last copy
    /// without [`stats_direct_requested`]).
    pub fn take_stats(&self) -> [u64; STATS_WORDS] {
        let src = self.stats_rb.as_ref().unwrap_or(&self.stats);
        let mut now = [0u32; STATS_WORDS];
        for (i, w) in now.iter_mut().enumerate() {
            // SAFETY: mapped, `STATS_WORDS * 4` bytes; each word is 4-aligned
            // (read one at a time: the card may be adding to it).
            *w = unsafe { std::ptr::read_volatile(src.mapped.cast::<u32>().add(i)) };
        }
        let mut last = self.last_stats.lock().unwrap_or_else(|e| e.into_inner());
        let out = std::array::from_fn(|i| u64::from(now[i].wrapping_sub(last[i])));
        *last = now;
        out
    }

    /// The card's state of `slot` (tests: a read of device memory needs a
    /// copy; this reads nothing and is for the CPU model only).
    pub fn gstate_buffer(&self) -> (vk::Buffer, u64) {
        (self.gstate.buffer, self.gstate.address)
    }

    /// Records the batch's work into `cb` (the prelude): the arena table's
    /// upload if it changed, the translate dispatch over `runs`, the ops
    /// dispatch over B4's `ops` region, the strides ops that found no room,
    /// the statistics copy. The caller's barriers surround it.
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &self,
        cb: vk::CommandBuffer,
        serial: u64,
        runs: XSealed,
        ops_addr: u64,
        ops: usize,
        st_overflow: &[(u32, u32, u64)],
        tx_overflow: &[(u32, [u32; 4])],
        img: &XImg,
    ) {
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        let d = &self.device;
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
        if !self.zeroed.swap(true, Ordering::AcqRel) {
            // SAFETY: both ours, TRANSFER_DST; outside a render pass.
            unsafe {
                d.cmd_fill_buffer(cb, self.gstate.buffer, 0, vk::WHOLE_SIZE, 0);
                d.cmd_fill_buffer(cb, self.stats.buffer, 0, vk::WHOLE_SIZE, 0);
                // V4: every image table entry dead (version 0).
                d.cmd_fill_buffer(cb, self.img.buffer, 0, vk::WHOLE_SIZE, 0);
            }
            barrier(
                (S::ALL_TRANSFER, A::TRANSFER_WRITE),
                (
                    S::COMPUTE_SHADER | S::ALL_TRANSFER,
                    // V4: TRANSFER_WRITE too (the image table's and gstate's
                    // updates below write what the fills wrote).
                    A::SHADER_STORAGE_READ
                        | A::SHADER_STORAGE_WRITE
                        | A::TRANSFER_READ
                        | A::TRANSFER_WRITE,
                ),
            );
        }
        // V4: the image table's changes and the slot drops, in queue order
        // before the translate reads them (and after every earlier batch).
        let mut img_writes = 0usize;
        for op in &img.ops {
            match *op {
                ImgOp::Set {
                    i,
                    ver,
                    live,
                    bytes,
                } if (i as usize) < DICT_CAP => {
                    let e = ImgOp::entry_bytes(ver, live, &bytes);
                    // SAFETY: the table has TRANSFER_DST; 32 bytes at a
                    // 32-aligned offset inside it; outside a render pass.
                    unsafe {
                        d.cmd_update_buffer(cb, self.img.buffer, i as u64 * IMG_ENTRY as u64, &e)
                    };
                    img_writes += 1;
                }
                ImgOp::Drop { slot } if (slot as u64) * 16 < self.gstate.size => {
                    // SAFETY: gstate has TRANSFER_DST; 16 bytes, 16-aligned.
                    unsafe {
                        d.cmd_update_buffer(
                            cb,
                            self.gstate.buffer,
                            u64::from(slot) * 16,
                            &[0u8; 16],
                        )
                    };
                    // Binding 2 back to the image null: what the CPU's image
                    // shadow held when it handed the slot over (a slot holds
                    // no image then), so the shadow is right again from here.
                    if self.b2_stride != 0 {
                        // SAFETY: the heap has TRANSFER_DST; `b2_stride` bytes
                        // (a multiple of 4) at a 4-aligned offset in binding 2.
                        unsafe {
                            d.cmd_update_buffer(
                                cb,
                                self.heap_buffer,
                                self.b2_offset + u64::from(slot) * u64::from(self.b2_stride),
                                &self.image_null[..self.b2_stride as usize],
                            )
                        };
                    }
                    img_writes += 1;
                }
                _ => {}
            }
        }
        if img_writes > 0 {
            barrier(
                (S::ALL_TRANSFER, A::TRANSFER_WRITE),
                (
                    S::COMPUTE_SHADER,
                    A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE,
                ),
            );
        }
        let (arenas, n_arenas) = {
            let mut v = self.versions.lock().unwrap_or_else(|e| e.into_inner());
            match v.cur {
                Some(c) => {
                    if v.dirty[c] && v.n[c] > 0 && runs.count > 0 {
                        let r = [vk::BufferCopy::default().size(u64::from(v.n[c]) * 32)];
                        // SAFETY: both buffers ours; outside a render pass.
                        unsafe {
                            d.cmd_copy_buffer(
                                cb,
                                self.arena_host[c].buffer,
                                self.arena_dev[c].buffer,
                                &r,
                            )
                        };
                        barrier(
                            (S::ALL_TRANSFER, A::TRANSFER_WRITE),
                            (S::COMPUTE_SHADER, A::SHADER_STORAGE_READ),
                        );
                        v.dirty[c] = false;
                    }
                    if runs.count > 0 {
                        v.last[c] = serial;
                    }
                    (self.arena_dev[c].address, v.n[c])
                }
                None => (0, 0),
            }
        };
        let push = |p: Push| {
            // SAFETY: `Push` is plain data.
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    (&p as *const Push).cast::<u8>(),
                    std::mem::size_of::<Push>(),
                )
            };
            // SAFETY: recording; the layout is ours.
            unsafe {
                d.cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::COMPUTE, 0, bytes)
            };
        };
        let sweep = img.sweep && self.b2_stride != 0;
        if runs.count > 0 || ops > 0 || sweep {
            // SAFETY: recording outside a render pass; the pipeline is ours.
            unsafe { d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipeline) };
        }
        if runs.count > 0 {
            push(Push {
                params: self.params.address,
                work: self.stage.address + (runs.start * RUN_BYTES) as u64,
                arenas,
                n_arenas,
                n: runs.count as u32,
                mode: 0,
                pad: 0,
            });
            #[cfg(test)]
            let split = *H25_SPLIT_TEST.lock().unwrap_or_else(|e| e.into_inner());
            #[cfg(test)]
            if let Some(q) = split {
                // SAFETY: the bench's pool, reset by it.
                unsafe { d.cmd_write_timestamp2(cb, S::ALL_COMMANDS, q, 2) };
            }
            // SAFETY: as above.
            unsafe { d.cmd_dispatch(cb, runs.count as u32, 1, 1) };
            #[cfg(test)]
            if let Some(q) = split {
                // SAFETY: as above.
                unsafe { d.cmd_write_timestamp2(cb, S::ALL_COMMANDS, q, 3) };
            }
        }
        if ops > 0 {
            push(Push {
                params: self.params.address,
                work: ops_addr,
                arenas,
                n_arenas,
                n: ops as u32,
                mode: 1,
                pad: 0,
            });
            // SAFETY: as above.
            unsafe { d.cmd_dispatch(cb, (ops as u32).div_ceil(128), 1, 1) };
        }
        let im_overflow = !img.overflow.is_empty() && self.b2_stride != 0;
        if !st_overflow.is_empty()
            || (!tx_overflow.is_empty() && self.b1_stride != 0)
            || im_overflow
        {
            barrier(
                (S::COMPUTE_SHADER, A::SHADER_STORAGE_WRITE),
                (S::ALL_TRANSFER, A::TRANSFER_WRITE),
            );
        }
        if im_overflow {
            for &(slot, w) in &img.overflow {
                let mut b = [0u8; 16];
                for (k, x) in w.iter().enumerate() {
                    b[k * 4..k * 4 + 4].copy_from_slice(&x.to_le_bytes());
                }
                // SAFETY: the heap has TRANSFER_DST; `b2_stride` bytes (a
                // multiple of 4) at a 4-aligned offset inside binding 2.
                unsafe {
                    d.cmd_update_buffer(
                        cb,
                        self.heap_buffer,
                        self.b2_offset + u64::from(slot) * u64::from(self.b2_stride),
                        &b[..self.b2_stride as usize],
                    )
                };
            }
        }
        if self.b1_stride != 0 {
            for &(slot, w) in tx_overflow {
                let mut b = [0u8; 16];
                for (k, x) in w.iter().enumerate() {
                    b[k * 4..k * 4 + 4].copy_from_slice(&x.to_le_bytes());
                }
                // SAFETY: the heap has TRANSFER_DST; `b1_stride` bytes (a
                // multiple of 4) at a 4-aligned offset inside binding 1.
                unsafe {
                    d.cmd_update_buffer(
                        cb,
                        self.heap_buffer,
                        self.b1_offset + u64::from(slot) * u64::from(self.b1_stride),
                        &b[..self.b1_stride as usize],
                    )
                };
            }
        }
        if !st_overflow.is_empty() {
            for &(slot, stride, addr) in st_overflow {
                if slot >= super::heap::STRIDES_COUNT {
                    continue;
                }
                // SAFETY: the strides table has TRANSFER_DST; 4-aligned.
                unsafe {
                    d.cmd_update_buffer(
                        cb,
                        self.strides_buffer,
                        u64::from(slot) * 4,
                        &stride.to_le_bytes(),
                    );
                    d.cmd_update_buffer(
                        cb,
                        self.strides_buffer,
                        super::heap::ADDRESSES_AT + u64::from(slot) * 8,
                        &addr.to_le_bytes(),
                    );
                }
            }
        }
        if sweep {
            // V4: after the translate, the ops and their overflow (a slot the
            // CPU took back was dropped before the translate).
            barrier(
                (
                    S::COMPUTE_SHADER | S::ALL_TRANSFER,
                    A::SHADER_STORAGE_WRITE | A::TRANSFER_WRITE,
                ),
                (
                    S::COMPUTE_SHADER,
                    A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE,
                ),
            );
            let (lo, hi) = self.sweep_range();
            let n = hi.saturating_sub(lo);
            if n > 0 {
                push(Push {
                    params: self.params.address,
                    work: u64::from(lo),
                    arenas,
                    n_arenas,
                    n,
                    mode: 2,
                    pad: 0,
                });
                // SAFETY: as above.
                unsafe { d.cmd_dispatch(cb, n.div_ceil(128), 1, 1) };
            }
        }
        // H25: with the statistics in host-visible memory the caller's
        // closing barrier (to `HOST_READ`) is all the host needs.
        if let Some(rb) = &self.stats_rb
            && (runs.count > 0 || ops > 0 || sweep)
        {
            barrier(
                (S::COMPUTE_SHADER, A::SHADER_STORAGE_WRITE),
                (S::ALL_TRANSFER, A::TRANSFER_READ),
            );
            let r = [vk::BufferCopy::default().size((STATS_WORDS * 4) as u64)];
            // SAFETY: both ours; outside a render pass.
            unsafe { d.cmd_copy_buffer(cb, self.stats.buffer, rb.buffer, &r) };
        }
    }

    /// Whether the statistics are read where the card writes them
    /// ([`stats_direct_requested`] when this was made).
    pub fn stats_direct(&self) -> bool {
        self.stats_rb.is_none()
    }

    /// Frees the objects (no work may use them any more).
    pub fn destroy(&self, dev: &Device) {
        // SAFETY: the caller's contract.
        unsafe {
            dev.device.destroy_pipeline(self.pipeline, None);
            dev.device.destroy_pipeline_layout(self.layout, None);
        }
        for b in [
            &self.stage,
            &self.params,
            &self.shapes,
            &self.dict,
            &self.img,
            &self.gstate,
            &self.stats,
        ] {
            dev.free(b);
        }
        if let Some(b) = &self.stats_rb {
            dev.free(b);
        }
        for b in self.arena_host.iter().chain(&self.arena_dev) {
            dev.free(b);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The oracle's sample: about one slot in `n`, others in each batch, and
    /// every slot at 1.
    #[test]
    fn vk_cpu_verify_picks_one_slot_in_n() {
        assert!((0..4_096).all(|s| verify_picks(s, 7, 1)));
        let picked = |serial| -> Vec<u32> {
            (0..100_000)
                .filter(|&s| verify_picks(s, serial, 256))
                .collect()
        };
        let (a, b) = (picked(1), picked(2));
        for v in [&a, &b] {
            assert!((300..=500).contains(&v.len()), "{} slots", v.len());
        }
        let same = a.iter().filter(|s| b.contains(s)).count();
        assert!(same < 40, "{same} slots in both batches");
    }

    struct Mem(Vec<u128>);

    fn core(slots: u32) -> (Mem, XCore) {
        let mut m = Mem(vec![0u128; STAGE_RUNS * RUN_BYTES / 16]);
        // SAFETY: the memory outlives the core in each test (returned with it).
        let x = unsafe { XCore::new(m.0.as_mut_ptr().cast::<u8>(), slots) };
        (m, x)
    }

    #[test]
    fn vk_cpu_xlat_spirv_is_from_this_glsl() {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in spv::GLSL.bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        assert_eq!(h, spv::GLSL_HASH, "regenerate xlat_spv.rs from its GLSL");
        assert_eq!(spv::SPIRV[0], 0x0723_0203);
        assert!(spv::GLSL.contains("const uint RUN_BYTES = 4224u;"));
        assert_eq!(RUN_BYTES, 4224);
        assert!(spv::GLSL.contains("const uint RUN_HDR = 128u;"));
        assert!(spv::GLSL.contains("const uint OP_STRIDE = 8u;"));
        assert_eq!(std::mem::size_of::<Push>(), 40);
        assert_eq!(std::mem::size_of::<ArenaEntry>(), 32);
        assert_eq!(STAT_NAMES.len(), 26);
        assert!(STAT_NAMES.len() <= STATS_WORDS);
        assert!(spv::GLSL.contains("const uint S_LANE = 14u;"));
        assert!(spv::GLSL.contains("const uint S_MOVED = 19u;"));
        assert!(spv::GLSL.contains("const uint S_IMG = 20u;"));
        assert!(spv::GLSL.contains("const uint S_SWEEP_NULL = 25u;"));
        assert!(spv::GLSL.contains("const uint S_COUNT = 26u;"));
        assert!(spv::GLSL.contains("h.v[20u + word]") && spv::GLSL.contains("h.v[24u + word]"));
        assert!(spv::GLSL.contains("h.v[28u + word]"));
        assert_eq!((hdr::LIT_B0, hdr::LIT_ST, hdr::SEED_TEXEL), (20, 24, 28));
        const {
            assert!(hdr::USED * 4 <= RUN_HDR);
        }
        // V3's dictionary ways, flags, state bits and op type.
        assert!(spv::GLSL.contains("const uint DICT_ENTRY = 48u;"));
        assert_eq!(DICT_ENTRY, 48);
        for (name, v) in [
            ("DF_CBV", DF_CBV),
            ("DF_TEXEL", DF_TEXEL),
            ("DF_NULL", DF_NULL),
            ("DF_STRIDES", DF_STRIDES),
            ("ST_TEXEL", ST_TEXEL),
            ("OP_TEXEL", OP_TEXEL),
            ("DF_IMG", DF_IMG),
            ("ST_IMG", ST_IMG),
            ("OP_IMG", OP_IMG),
            ("IMG_LIVE", IMG_LIVE),
            ("IMG_ENTRY", IMG_ENTRY as u32),
        ] {
            assert!(
                spv::GLSL.contains(&format!("const uint {name} = {v}u;")),
                "{name}"
            );
        }
        // The parameters: `cbv_vec4`, binding 1's stride and address, the
        // texel null, after the first 112 bytes.
        assert!(spv::GLSL.contains("uint cbv_vec4;\n    uint b1_stride;\n    uint64_t b1;"));
        // V4: binding 2, its stride, the image null and the image table at
        // 144..184 (`XlatGpu::new`'s bytes).
        assert!(spv::GLSL.contains(
            "uvec4 texel_null;\n    uint64_t b2;\n    uint b2_stride;\n    uint cbv_probe;\n    uvec4 image_null;\n    uint64_t img;\n};"
        ));
        // The probe's words follow the categories.
        assert_eq!(PROBE_STAT_AT, STAT_NAMES.len());
        assert!(PROBE_STAT_AT + PROBE_STAT_NAMES.len() <= STATS_WORDS);
        assert!(spv::GLSL.contains("const uint S_CBVP = 26u;"));
        const {
            assert!(PARAMS_BYTES >= 184);
        }
        // The image table's entry: the version (16 bits), the flags, the
        // descriptor at 16.
        let e = ImgOp::entry_bytes(0x1_0005, true, &[7; 16]);
        assert_eq!(&e[0..4], &5u32.to_le_bytes());
        assert_eq!(&e[4..8], &IMG_LIVE.to_le_bytes());
        assert_eq!(&e[16..32], &[7u8; 16]);
        assert_eq!(&ImgOp::entry_bytes(3, false, &[1; 16])[4..8], &[0; 4]);
    }

    #[test]
    fn vk_cpu_xlat_image_ops_go_to_the_next_sealed_batch_and_busy_slots_wait() {
        let (_m, x) = core(1024);
        assert!(!x.img_pending());
        let set = ImgOp::Set {
            i: 3,
            ver: 1,
            live: true,
            bytes: [5; 16],
        };
        assert_eq!(x.push_img(set, false), 0);
        assert_eq!(x.push_img(ImgOp::Drop { slot: 9 }, true), 1);
        assert!(x.img_pending());
        let (ops, sweep) = x.take_img();
        assert_eq!(ops, vec![set, ImgOp::Drop { slot: 9 }]);
        assert!(sweep);
        assert!(!x.img_pending());
        assert_eq!(x.take_img(), (Vec::new(), false));
        // A drop pending in batch 4 (`serial << 32`), an IMG op in batch 6.
        x.img_at[9].store(4 << 32, Ordering::Release);
        x.i2_at[10].store(6 << 32 | 1 << 30 | 12, Ordering::Release);
        assert!(x.img_busy(9, |s| s < 4));
        assert!(!x.img_busy(9, |s| s <= 4));
        assert!(x.img_busy(10, |s| s <= 5));
        assert!(!x.img_busy(10, |s| s <= 6));
        assert!(!x.img_busy(11, |_| false), "nothing pending");
        // The image bit counts as the card's for copies.
        assert!(!x.owned(12));
        x.img.set(12);
        assert!(x.owned(12));
        assert!(XImg::default().is_empty());
    }

    #[test]
    fn vk_cpu_xlat_cbv_rows_are_h19s_cbv_range() {
        // The card's 16-byte rows of a resolved constant buffer view are
        // `cbv_vec4::on_rows` bit for bit, and as given with the switch off.
        for card in [
            0x1_0000_0100u64,
            0x1_0000_0104,
            0x1_0000_0108,
            0x1_0000_010c,
        ] {
            for len in [0u32, 4, 12, 16, 20, 252, 256, 0x1_0000] {
                let want = crate::desc::cbv_vec4::on_rows(card, u64::from(len));
                let got = cbv_rows(true, card, len);
                assert_eq!((got.0, u64::from(got.1)), want, "{card:#x} {len}");
                assert_eq!(cbv_rows(false, card, len), (card, len));
            }
        }
    }

    #[test]
    fn vk_cpu_xlat_seeds_carry_the_texel_bit_through_a_merge() {
        let (_m, x) = core(1024);
        let mut o = XOpen::default();
        x.reopen(&mut o, &|_| true);
        {
            let r = x.stage(&o, 1, 2, 0, 64).expect("room");
            r.seed(3, true, true);
            r.seed(4, true, false);
            r.seed(5, false, true);
            r.seed(5, true, false);
        }
        let second = x.stage(&o, 1, 2, 32, 96).expect("room").index();
        assert_eq!(
            x.hdr(second, hdr::SEED).load(Ordering::Relaxed),
            1 << 3 | 1 << 4 | 1 << 5
        );
        assert_eq!(
            x.hdr(second, hdr::SEED_TEXEL).load(Ordering::Relaxed),
            1 << 3,
            "a reseed clears the texel bit"
        );
        // A run's reservation clears the texel seeds with the rest.
        let third = x.stage(&o, 1, 5, 0, 8).expect("room").index();
        assert_eq!(x.hdr(third, hdr::SEED_TEXEL).load(Ordering::Relaxed), 0);
        // The texel shadow's ownership counts as the card's for copies.
        assert!(!x.owned(9));
        x.tx.set(9);
        assert!(x.owned(9));
    }

    #[test]
    fn vk_cpu_xlat_cpu_writes_go_into_the_open_runs_lane_and_survive_a_merge() {
        let (_m, x) = core(1024);
        let mut o = XOpen::default();
        x.reopen(&mut o, &|_| true);
        let open = 1;
        let g = 2u32;
        let slot = |lane: u32| g * GROUP_SLOTS + lane;
        // No run of the group: in place.
        assert_eq!(
            x.take_slot_lit(slot(5), open, |_| true, Lit::B0([1, 2, 3, 4])),
            Taken::Free
        );
        let first = {
            let mut r = x.stage(&o, open, g, 0, 64).expect("room");
            r.records()[5 * 32..5 * 32 + 32].fill(0xee);
            r.records()[40 * 32..40 * 32 + 32].fill(0xdd);
            r.index()
        };
        // Covered by the open run: the lane (masked) carries the writes.
        assert_eq!(
            x.take_slot_lit(slot(5), open, |_| false, Lit::B0([1, 2, 3, 4])),
            Taken::Lane
        );
        assert_eq!(
            x.take_slot_lit(slot(5), open, |_| false, Lit::St(16, 0x1234_5678_9abc)),
            Taken::Lane
        );
        assert_eq!(
            x.take_slot_lit(slot(40), open, |_| false, Lit::St(4, 0x40)),
            Taken::Lane
        );
        // Outside the run's lanes: behind it, as an op.
        assert_eq!(
            x.take_slot_lit(slot(100), open, |_| false, Lit::B0([9; 4])),
            Taken::Pending
        );
        let lane_bytes = |idx: usize, lane: usize| -> [u8; 32] {
            // SAFETY: the test's own runs, no other thread.
            let r = unsafe { x.records(idx) };
            r[lane * 32..lane * 32 + 32].try_into().unwrap()
        };
        let b5 = lane_bytes(first, 5);
        assert_eq!(&b5[0..4], &1u32.to_le_bytes());
        assert_eq!(&b5[12..16], &4u32.to_le_bytes());
        assert_eq!(&b5[16..20], &16u32.to_le_bytes());
        assert_eq!(&b5[20..28], &0x1234_5678_9abcu64.to_le_bytes());
        assert_eq!(x.hdr(first, hdr::LIT_B0).load(Ordering::Relaxed), 1 << 5);
        assert_eq!(
            x.hdr(first, hdr::LIT_ST).load(Ordering::Relaxed),
            1 << 5,
            "lane 5's strides entry"
        );
        assert_eq!(
            x.hdr(first, hdr::LIT_ST + 1).load(Ordering::Relaxed),
            1 << 8
        );
        assert!(x.hdr(first, hdr::SKIP).load(Ordering::Relaxed) & 1 << 5 != 0);
        // A second run of the group covering lane 5 but not lane 40: both
        // literals carried (lane 5's bytes too, though the new run covers it).
        let second = {
            let r = x.stage(&o, open, g, 0, 32).expect("room");
            assert_eq!(r.lit_word(0), 1 << 5);
            assert_eq!(r.lit_word(1), 1 << 8);
            r.unlit(7);
            assert_eq!(r.lit_word(0), 1 << 5, "unlit of a lane without one");
            r.index()
        };
        assert_eq!(lane_bytes(second, 5), b5);
        assert_eq!(lane_bytes(second, 40)[16..20], 4u32.to_le_bytes());
        assert_eq!(x.hdr(second, hdr::HI).load(Ordering::Relaxed), 64);
        // A third run hands lane 5 to the card: its literal goes.
        {
            let r = x.stage(&o, open, g, 0, 8).expect("room");
            r.unlit(5);
            assert_eq!(r.lit_word(0), 0);
            assert_eq!(r.lit_word(1), 1 << 8);
        }
        // Sealed and pending: ops again; done: in place.
        let _ = x.seal(&mut o, open, &|_| false);
        assert_eq!(
            x.take_slot_lit(slot(5), 2, |_| false, Lit::B0([0; 4])),
            Taken::Pending
        );
        assert_eq!(
            x.take_slot_lit(slot(5), 2, |_| true, Lit::B0([0; 4])),
            Taken::Free
        );
        // A new run's header starts without literals.
        let third = x.stage(&o, 2, g, 0, 8).expect("room").index();
        assert_eq!(x.hdr(third, hdr::LIT_B0).load(Ordering::Relaxed), 0);
        assert_eq!(x.hdr(third, hdr::LIT_ST + 1).load(Ordering::Relaxed), 0);
    }

    #[test]
    fn vk_cpu_xlat_bits_set_and_clear() {
        let b = Bits::new(200, false);
        assert!(!b.get(130));
        assert!(b.set(130));
        assert!(!b.set(130));
        assert!(b.get(130));
        assert!(b.clear(130));
        assert!(!b.clear(130));
        let s = Bits::new(70, true);
        assert!(s.get(69));
    }

    #[test]
    fn vk_cpu_xlat_a_second_run_of_a_group_merges_the_first_and_cancels_it() {
        let (_m, x) = core(1024);
        let mut o = XOpen::default();
        x.reopen(&mut o, &|_| true);
        assert_eq!((o.start, o.limit), (0, STAGE_RUNS));
        let open = 1;
        let first = {
            let mut r = x.stage(&o, open, 3, 0, 64).expect("room");
            r.records()[5 * 32] = 0xaa;
            r.records()[40 * 32] = 0xbb;
            r.mask(5);
            r.seed(40, true, false);
            r.index()
        };
        // A slot write masks the slot in the group's open run.
        assert!(x.take_slot(3 * 128 + 7, open, |_| false));
        assert!(x.hdr(first, hdr::SKIP).load(Ordering::Relaxed) & (1 << 7) != 0);
        // The second run: lanes 32..96; the first's lanes 0..32 carried over.
        let second = {
            let mut r = x.stage(&o, open, 3, 32, 96).expect("room");
            assert_eq!(r.records()[5 * 32], 0xaa, "a lane only the first run had");
            assert_eq!(
                r.records()[40 * 32],
                0,
                "a lane the new run covers: its own"
            );
            assert!(r.masked(5) && r.masked(7), "the first run's masks outside");
            assert!(!r.masked(40));
            r.index()
        };
        assert_eq!(x.hdr(second, hdr::LO).load(Ordering::Relaxed), 0);
        assert_eq!(x.hdr(second, hdr::HI).load(Ordering::Relaxed), 96);
        assert_eq!(
            x.hdr(second, hdr::SEED + 1).load(Ordering::Relaxed),
            1 << 8,
            "seed of 40"
        );
        for w in 0..4 {
            assert_eq!(
                x.hdr(first, hdr::SKIP + w).load(Ordering::Relaxed),
                u32::MAX
            );
        }
        assert_eq!(
            x.hdr(first, hdr::HI).load(Ordering::Relaxed),
            x.hdr(first, hdr::LO).load(Ordering::Relaxed),
            "the cancelled run is empty"
        );
        // Sealed and not done: a write is pending behind it, not masked.
        let s = x.seal(&mut o, open, &|_| false);
        assert_eq!(s, XSealed { start: 0, count: 2 });
        assert!(x.take_slot(3 * 128 + 50, 2, |ser| ser != 1));
        assert!(!x.take_slot(3 * 128 + 50, 2, |_| true), "done: in place");
        assert!(!x.take_slot(4 * 128, 2, |_| false), "a group never staged");
    }

    #[test]
    fn vk_cpu_xlat_cached_stage_publishes_runs_and_reads_back_only_after_retire() {
        let (_m, mut x) = core(1024);
        x.cache_stage();
        let mut o = XOpen::default();
        x.reopen(&mut o, &|_| true);
        for g in [2, 3] {
            let mut run = x.stage(&o, 1, g, 0, 128).unwrap();
            run.records().fill(g as u8);
        }
        let batch = x.seal(&mut o, 1, &|_| false);
        assert_eq!((batch.start, batch.count), (0, 2));
        // SAFETY: stand in for the card between submission and retirement.
        unsafe {
            let second = x.card_stage.add(RUN_BYTES);
            assert_eq!(*second.add(RUN_BYTES - 1), 3);
            *second.cast::<u32>().add(hdr::DEFERRED + 1) = 1 << 5;
            *x.card_stage.cast::<u32>().add(hdr::ANY_DEFERRED) = 1;
        }
        x.seal(&mut o, 2, &|_| false);
        assert!(x.take_deferred().is_empty());
        x.seal(&mut o, 3, &|s| s == 1);
        assert_eq!(x.take_deferred(), vec![3 * GROUP_SLOTS + 37]);
        drop(x.stage(&o, 4, 7, 0, 128).unwrap());
        x.seal(&mut o, 4, &|_| true);
        assert!(x.take_deferred().is_empty());
    }

    #[test]
    fn vk_cpu_xlat_cached_stage_publishes_the_header_and_live_lanes_only() {
        let (_m, mut x) = core(1024);
        x.cache_stage();
        let mut o = XOpen::default();
        x.reopen(&mut o, &|_| true);
        {
            let mut run = x.stage(&o, 1, 2, 4, 8).unwrap();
            run.records().fill(0xab);
        }
        let batch = x.seal(&mut o, 1, &|_| false);
        assert_eq!((batch.start, batch.count), (0, 1));
        // SAFETY: the card's copy of run 0, read where the card would.
        unsafe {
            let card = x.card_stage;
            assert_eq!(*card.cast::<u32>().add(hdr::GROUP), 2);
            assert_eq!(*card.cast::<u32>().add(hdr::LO), 4);
            assert_eq!(*card.cast::<u32>().add(hdr::HI), 8);
            let rec = card.add(RUN_HDR);
            assert_eq!(*rec.add(4 * 32), 0xab, "first live lane");
            assert_eq!(*rec.add(8 * 32 - 1), 0xab, "last live lane");
            assert_eq!(*rec.add(3 * 32 + 31), 0, "below LO: not sent");
            assert_eq!(*rec.add(8 * 32), 0, "from HI: not sent");
        }
    }

    #[test]
    fn vk_cpu_xlat_regions_wrap_and_collect_deferred_slots() {
        let (_m, x) = core(1 << 16);
        let mut o = XOpen::default();
        x.reopen(&mut o, &|_| true);
        let mut done_up_to = 0u64;
        for serial in 1..40u64 {
            for k in 0..300u32 {
                let g = (serial as u32 * 300 + k) % 512;
                if let Some(r) = x.stage(&o, serial, g, 0, 128) {
                    if serial == 3 && k == 0 {
                        x.hdr(r.index(), hdr::DEFERRED + 2)
                            .store(1 << 4, Ordering::Relaxed);
                        x.hdr(r.index(), hdr::ANY_DEFERRED)
                            .store(1, Ordering::Relaxed);
                    }
                }
            }
            if serial > 4 {
                done_up_to = serial - 4;
            }
            let d = done_up_to;
            let s = x.seal(&mut o, serial, &|ser| ser <= d);
            assert!(s.start + s.count <= STAGE_RUNS);
        }
        let got = x.take_deferred();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0] % 128, 64 + 4);
    }

    #[test]
    fn vk_cpu_xlat_a_batch_takes_the_larger_part_of_the_ring_unless_the_end_will_do() {
        let n = STAGE_RUNS;
        // The end has what it wants.
        assert_eq!(pick_region(n, 1000, 500, 4096), (1000, n));
        // Not enough there, and more at the front.
        assert_eq!(pick_region(n, n - 300, 9000, 4096), (0, 9000));
        // Not enough anywhere: the larger.
        assert_eq!(pick_region(n, n - 3000, 2000, 4096), (n - 3000, n));
        assert_eq!(pick_region(n, n - 300, 200, 4096), (n - 300, n));
        assert_eq!(pick_region(n, n - 200, 300, 4096), (0, 300));
        assert_eq!(pick_region(n, n - 200, 200, 4096), (n - 200, n - 200));
        // Behind the oldest batch: what there is.
        assert_eq!(pick_region(n, 100, 700, 4096), (100, 700));
        assert_eq!(pick_region(n, 100, 300, 4096), (100, 100));
        // Full.
        assert_eq!(pick_region(n, 500, 500, 4096), (500, 500));
        // As before the switch: any `MIN_XREGION`.
        assert_eq!(pick_region(n, n - 256, 9000, MIN_XREGION), (n - 256, n));
        assert_eq!(pick_region(n, n - 255, 9000, MIN_XREGION), (0, 9000));
    }

    /// Laps of uneven batches with the card three behind: no page is refused,
    /// and no region holds a run of a batch in flight. Before, each lap refused
    /// what its last batch had past the end.
    #[test]
    fn vk_cpu_xlat_no_page_is_refused_at_the_rings_end() {
        for early in [false, true] {
            let (_m, x) = core(1 << 20);
            x.ring.lock().unwrap().wrap_early = early;
            let mut o = XOpen::default();
            x.reopen(&mut o, &|_| true);
            let mut inflight: VecDeque<(u64, usize, usize)> = VecDeque::new();
            let (mut refused, mut staged, mut seed) = (0u64, 0u64, 9u64);
            for serial in 1..400u64 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                // Mostly small ones, now and then a scene's worth.
                let runs = match seed >> 60 {
                    0..3 => 3000 + (seed >> 40) as u32 % 1400,
                    _ => (seed >> 40) as u32 % 700,
                };
                for g in 0..runs {
                    match x.stage(&o, serial, g, 0, 1) {
                        Some(_) => staged += 1,
                        None => refused += 1,
                    }
                }
                let done = serial.saturating_sub(3);
                inflight.retain(|b| b.0 > done);
                let s = x.seal(&mut o, serial, &|s| s <= done);
                for &(_, start, count) in &inflight {
                    assert!(s.start + s.count <= start || start + count <= s.start);
                }
                if s.count > 0 {
                    inflight.push_back((serial, s.start, s.count));
                }
            }
            eprintln!("wrap_early={early}: {staged} pages staged, {refused} refused");
            assert_eq!(refused == 0, early, "{refused} of {staged}");
        }
    }

    #[test]
    fn vk_cpu_xlat_model_resolve_is_addr_tables() {
        let t = vec![
            ArenaEntry {
                start: 0x1000,
                end: 0x3000,
                card: 0x10_0000,
                flags: 0,
                pad: 0,
            },
            ArenaEntry {
                start: 0x8000,
                end: 0x9000,
                card: 0,
                flags: A_UNBOUND,
                pad: 0,
            },
        ];
        assert_eq!(model_resolve(&t, 0x1000, 16), Ok(0x10_0000));
        assert_eq!(model_resolve(&t, 0x2ff0, 16), Ok(0x10_1ff0));
        assert_eq!(model_resolve(&t, 0x2ff0, 17), Err(false), "past the end");
        assert_eq!(model_resolve(&t, 0x800, 4), Err(false), "homeless");
        assert_eq!(model_resolve(&t, 0x8100, 4), Err(true), "unbound");
        assert_eq!(model_resolve(&t, 0x1000, 0), Err(false));
    }
}
