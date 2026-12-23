//! Streamed textures under handles (engine hooks): the title's mip
//! streaming and its loaded textures, through whole-function replacements
//! ([`front`]) for the build in [`table`] (`VICTORY_VK_MIPS_HOOKS`, default
//! on for `b99f876b74d4a77f…` under vk; `=0`, or `VICTORY_VK_TEX_EVENTS=0`:
//! the generic guarded path, as before).
//!
//! Ported from larpcity/larp (GPL-3.0): `crates/larp-gpu/src/mips.rs` (this
//! layer), `apps/larp/src/mips.rs` ([`front`]) and
//! `crates/larp-game/src/mips.rs` ([`table`]). The title-facing half is
//! LARP's; the card half is vk_tex's.
//!
//! **Handles.** As LARP's: bit 62, a generation of 16 bits at bit 24, an
//! index of 24 bits. The title keeps a handle where it kept a texture's
//! memory address; its views of the texture are views at the handle
//! (vkdesc's key [`TexKey::Handle`]), which name the handle's `VkTexture`
//! once it has one.
//!
//! **Changes.** As LARP's: a handle's level set changes only through a
//! change (the hand-out's, or one [`set_levels`] opens), complete once it
//! was [`issued`] and every read of it landed, in the order opened. A
//! change's reads land in a region of ours ([`Memory`]: the range's image,
//! offsets from the value of the memory field; the system commits pages as
//! they are written), told by DirectStorage at each request's end
//! ([`landed`]). A complete change goes to the `vk-mips` worker: a new image
//! of its levels (`tex::create_levels`: no guard, watch or policy), one
//! residency item for a batch of them (the levels it keeps copied on the
//! card from the image the handle shows, the new ones uploaded from the
//! region), then, once the card has reached the item's epoch, the image is
//! the handle's: its `VkTexture` is made or swapped and the slots naming the
//! handle are re-pointed. No slot names an image before its item has run,
//! so no list in flight reads texels not yet written. An image a swap
//! replaces retires by the dead queue (as replaced; the drain reads
//! `submitted()`).
//!
//! **Kept textures.** As LARP's store: complete images by name (the mip
//! file's path hash, the texinfo's index in it, the first level); a change
//! whose name is found reads nothing and shows that image. The kept side
//! (images no handle shows) is capped (`VICTORY_VK_KEPT_MIPS_MB`, 512).
//!
//! **Loaded handles.** A loaded texture's (`tex_init_loaded_q`): its image
//! is made at once, its source the placement memory (title memory, alive
//! while the texture is), every subresource pending for the next release
//! hook (any new texture's upload, ahead of that submission's lists). No
//! guard, watch, policy, staleness or re-upload hashing. The CPU readers'
//! images of its levels are detiled from the placement memory.

mod fast;
pub(crate) mod front;
mod latency;
mod prio;
pub(crate) mod table;

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, RwLock, RwLockWriteGuard};
use std::time::{Duration, Instant};

use ash::vk;
use victory_mem::{GpuEpoch, TextureId};
use victory_vk::mem::residency::{Prepared, Swap};
use victory_vk::tex;

use super::{TexImage, TexKey, Textures, VkTexture};

// ---- the switch -------------------------------------------------------------

/// The build the table is for (its BLAKE3, first 16 hex digits).
pub(crate) const BUILD: &str = "b99f876b74d4a77f";

/// Whether the hooks are wanted for the image of hash `blake3_hex`: under
/// vk, for the table's build, unless `VICTORY_VK_MIPS_HOOKS=0` or
/// `VICTORY_VK_TEX_EVENTS=0`.
pub(crate) fn wanted(blake3_hex: &str) -> bool {
    let off = |name: &str| std::env::var(name).is_ok_and(|v| v.trim() == "0");
    crate::backend::selected() == crate::backend::Backend::Vk
        && blake3_hex.starts_with(BUILD)
        && table::mips(blake3_hex).is_some()
        && !off("VICTORY_VK_MIPS_HOOKS")
        && !off("VICTORY_VK_TEX_EVENTS")
}

/// Set once the replacements are in: from then on the title's streamed
/// textures are handles.
static INSTALLED: AtomicBool = AtomicBool::new(false);

pub(crate) fn installed() -> bool {
    INSTALLED.load(Relaxed)
}

/// The replacements went in (`front::installed`).
pub(crate) fn set_installed() {
    INSTALLED.store(true, Relaxed);
    tracing::info!(
        kept_mb = kept_cap() >> 20,
        "mips: the title's mip streaming and loaded textures are served under handles \
         (VICTORY_VK_MIPS_HOOKS; ported from larp, GPL-3.0)"
    );
}

// ---- handles ---------------------------------------------------------------

/// The bit every handle has set and no address has.
pub const HANDLE: u64 = 1 << 62;

/// Whether `value`, read where the title keeps a texture's memory, is a
/// handle.
pub const fn is_handle(value: u64) -> bool {
    value & HANDLE != 0
}

const INDEX_BITS: u32 = 24;
const RECORD_MASK: u64 = (1 << (INDEX_BITS + 16)) - 1;

fn handle_of(index: u32, generation: u16) -> u64 {
    HANDLE | u64::from(generation) << INDEX_BITS | u64::from(index)
}

/// The index and generation of `value`, if it has a handle's shape.
fn parts(value: u64) -> Option<(u32, u16)> {
    if !is_handle(value) || value & !(HANDLE | RECORD_MASK) != 0 {
        return None;
    }
    Some((
        (value & ((1 << INDEX_BITS) - 1)) as u32,
        (value >> INDEX_BITS) as u16,
    ))
}

/// What a handle stands for (LARP's kinds).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A level set read whole into a range of its own.
    Whole,
    /// A texture's in-place memory: every level at its place in the full
    /// layout, of which the levels from `first` on are resident.
    InPlace,
}

/// A range the title asks for (LARP's `Range`).
#[derive(Clone, Copy, Debug)]
pub struct Range {
    pub kind: Kind,
    /// The title's texinfo (its address: a name for the diagnostics).
    pub texinfo: usize,
    /// The class's key.
    pub class: u64,
    /// The console description of the class's full texture, as the title's
    /// views carry it (device 0x230's resource words).
    pub desc: [u32; 14],
    /// The first title level the range holds once its reads have landed.
    pub first: u32,
    /// The bytes the title asked its allocator for.
    pub size: u64,
    /// The title's CPU reads this texture's finest level ([`cpu_image`]).
    pub cpu_read: bool,
    /// A whole range whose bytes are the image of the description shifted to
    /// start at `first` (the title's cube view of a whole range).
    pub shifted: bool,
    /// What names its content but the first level ([`Name`]).
    pub content: Option<Content>,
}

/// A mip texture's content but its first level: the hash of its mip file's
/// path and the texinfo's index in that file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Content {
    pub path: u32,
    pub index: u32,
}

/// What names a mip handle's image: its content and its first level.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Name {
    path: u32,
    index: u32,
    first: u32,
}

/// A loaded texture at its place (LARP's `Loaded`).
#[derive(Clone, Copy, Debug)]
pub struct Loaded {
    /// The title's texture object (a name for the diagnostics).
    pub texture: usize,
    /// The console description as it stands when the title creates the
    /// texture's resource (the level count cut to what its bytes hold).
    pub desc: [u32; 14],
    /// The texture's bytes in title memory, and their size.
    pub memory: usize,
    pub size: u64,
    /// The prefix the title's CPU row reader can address.
    pub row_prefix_len: usize,
}

/// A plain image of a texture's level: tight rows (of blocks for a block
/// compressed format), slices in order (LARP's `CpuImage`).
#[derive(Clone, Debug)]
pub struct CpuImage {
    pub bytes: Arc<[u8]>,
    /// The level's width and height in texels, and its depth (a volume's) or
    /// slices.
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    /// The bytes of one row (of blocks), and the rows of a slice.
    pub row_bytes: u32,
    pub rows: u32,
}

// ---- the regions reads land in ------------------------------------------------

/// A change's region: zeroed memory of ours, committed by the system page by
/// page as it is written. Freed with its last reference: the change's (until
/// its image has its bytes) and the region index's (until every read into
/// it has landed or failed).
pub(crate) struct Memory {
    at: usize,
    len: usize,
    /// The allocation's size: `len`'s size class ([`class_size`]), or the
    /// larger class of the block a fit took ([`Pool::take`]).
    cap: usize,
}

/// Regions let go, kept for the next of their size class: a change's region
/// is made and let go about a thousand times a second while the camera
/// moves (run 1999: 380k changes, 20 GB read). A fresh commit per change
/// faulted in every page, each free shot down the process's TLBs, and
/// `read_into` made it under the handles' lock, which the title's hooks
/// and every storage completion take. LARP lands reads in its heap's
/// buffers, which its allocator reuses; ours must be above the page window
/// ([`Memory::new`]), so they are reused here. The bytes are not zeroed
/// again: a level is uploaded or read only once landed whole.
///
/// W40-1 (run 2339: `residency_update` 1,542 ms/10 s on the title's thread,
/// single calls to 351 ms, +222 misses at 6.3 ms each once the pool was full
/// of early classes): a miss takes a block of a slightly larger class
/// ([`pool_fit_on`]); a full pool lets its oldest blocks of its largest class
/// go to the worker to free instead of freeing the new one here
/// ([`pool_evict_on`]); and the worker makes blocks ahead for the classes
/// that missed ([`pool_prefill_on`]). Every block still comes from
/// [`os_alloc`] (above the page window).
#[derive(Default)]
struct Pool {
    /// Per size class, its blocks, oldest first.
    free: HashMap<usize, VecDeque<usize>>,
    bytes: u64,
    /// Blocks let go to make room, `(at, class)`, for the worker to free.
    evicted: Vec<(usize, usize)>,
    evicted_bytes: u64,
    /// The size classes that missed since the worker last looked, and how
    /// often (at most [`MISSED_MAX`] classes).
    missed: Vec<(usize, u32)>,
}

/// Classes [`Pool::note_miss`] keeps.
const MISSED_MAX: usize = 16;
/// The most bytes the evicted list holds: past it a give is refused (and
/// its block freed where it was let go, as before).
const EVICTED_MAX: u64 = 256 << 20;
/// The classes above an exact class a fit looks at (each at most twice the
/// size asked for).
const FIT_CLASSES: usize = 4;
/// The most blocks the prefill makes for a class at a look, and in all.
const PREFILL_PER_CLASS: u32 = 4;
const PREFILL_MAX_BYTES: u64 = 64 << 20;

impl Pool {
    /// A block of class `cap`; on a miss, with `fit`, the smallest block of
    /// the next [`FIT_CLASSES`] classes up to twice `cap`. `(at, its class,
    /// whether it was fitted)`.
    fn take(&mut self, cap: usize, fit: bool) -> Option<(usize, usize, bool)> {
        if let Some(at) = self.free.get_mut(&cap).and_then(VecDeque::pop_back) {
            self.bytes -= cap as u64;
            return Some((at, cap, false));
        }
        if !fit {
            return None;
        }
        let mut c = cap;
        for _ in 0..FIT_CLASSES {
            c = class_size(c + 1);
            if c > cap.saturating_mul(2) {
                break;
            }
            if let Some(at) = self.free.get_mut(&c).and_then(VecDeque::pop_back) {
                self.bytes -= c as u64;
                return Some((at, c, true));
            }
        }
        None
    }

    /// The oldest block of the class holding the most bytes (not `spare`),
    /// moved to the evicted list; false: none.
    fn evict_one(&mut self, spare: Option<usize>) -> bool {
        let Some(class) = self
            .free
            .iter()
            .filter(|&(&c, q)| !q.is_empty() && Some(c) != spare)
            .max_by_key(|&(&c, q)| (c as u64 * q.len() as u64, c))
            .map(|(&c, _)| c)
        else {
            return false;
        };
        let Some(at) = self.free.get_mut(&class).and_then(VecDeque::pop_front) else {
            return false;
        };
        self.bytes -= class as u64;
        self.evicted.push((at, class));
        self.evicted_bytes += class as u64;
        true
    }

    /// Keeps `[at, at + cap)` for reuse. Past `limit`, with `evict`, the
    /// oldest blocks of the fullest classes go to the evicted list first;
    /// [`Given::Full`]: refused (the caller frees it).
    fn give(&mut self, at: usize, cap: usize, limit: u64, evict: bool) -> Given {
        let need = cap as u64;
        if self.bytes + need > limit {
            if !evict || need > limit || self.evicted_bytes >= EVICTED_MAX {
                return Given::Full;
            }
            while self.bytes + need > limit {
                if !self.evict_one(None) {
                    return Given::Full;
                }
            }
        }
        self.bytes += need;
        self.free.entry(cap).or_default().push_back(at);
        Given::Kept
    }

    /// H35a: the oldest blocks of the fullest classes go to the evicted list
    /// until the pool holds at most `limit`; how many went.
    fn trim_to(&mut self, limit: u64) -> u64 {
        let mut n = 0;
        while self.bytes > limit && self.evict_one(None) {
            n += 1;
        }
        n
    }

    /// The evicted blocks, to free.
    fn take_evicted(&mut self) -> Vec<(usize, usize)> {
        self.evicted_bytes = 0;
        std::mem::take(&mut self.evicted)
    }

    /// Class `cap` missed.
    fn note_miss(&mut self, cap: usize) {
        if let Some(e) = self.missed.iter_mut().find(|e| e.0 == cap) {
            e.1 = e.1.saturating_add(1);
        } else if self.missed.len() < MISSED_MAX {
            self.missed.push((cap, 1));
        }
    }

    /// The blocks the prefill makes now, one class each, for the classes
    /// that missed (as often as each missed, at most [`PREFILL_PER_CLASS`],
    /// less the blocks it holds; at most [`PREFILL_MAX_BYTES`] in all).
    /// Room under `limit` is made by evicting other classes' oldest blocks;
    /// a class there is no room for is skipped. The missed list empties.
    fn prefill_plan(&mut self, limit: u64) -> Vec<usize> {
        let missed = std::mem::take(&mut self.missed);
        let mut plan = Vec::new();
        let mut planned = 0u64;
        for (class, n) in missed {
            let held = self.free.get(&class).map_or(0, VecDeque::len) as u32;
            let want = n.min(PREFILL_PER_CLASS).saturating_sub(held);
            for _ in 0..want {
                let c = class as u64;
                if planned + c > PREFILL_MAX_BYTES || c > limit {
                    return plan;
                }
                while self.bytes + planned + c > limit {
                    if !self.evict_one(Some(class)) {
                        return plan;
                    }
                }
                planned += c;
                plan.push(class);
            }
        }
        plan
    }
}

/// What [`Pool::give`] did with a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Given {
    Kept,
    Full,
}

static POOL: Mutex<Option<Pool>> = Mutex::new(None);
/// Allocations taken from the pool, and made new.
static POOL_HITS: AtomicU64 = AtomicU64::new(0);
static POOL_MISSES: AtomicU64 = AtomicU64::new(0);
/// W40-1 totals: hits a fit served, blocks evicted, blocks the prefill made.
static POOL_FIT_HITS: AtomicU64 = AtomicU64::new(0);
static POOL_EVICTED: AtomicU64 = AtomicU64::new(0);
static POOL_PREFILLED: AtomicU64 = AtomicU64::new(0);
/// W40-1, per 10 s line ([`pool_times`]): misses (count, ns of their
/// allocation, the longest), frees where a region was let go (count, ns),
/// and the worker's frees and allocations (count, ns each).
static POOL_WINDOW: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
const PW_MISS: usize = 0;
const PW_MISS_NS: usize = 1;
const PW_MISS_MAX: usize = 2;
const PW_FREE: usize = 3;
const PW_FREE_NS: usize = 4;
const PW_WORKER_FREE: usize = 5;
const PW_WORKER_FREE_NS: usize = 6;
const PW_PREFILL: usize = 7;
const PW_PREFILL_NS: usize = 8;

/// `VICTORY_VK_MIPS_POOL_FIT` (on; `=0`: exact classes only, as before).
fn pool_fit_on() -> bool {
    crate::toggled!("VICTORY_VK_MIPS_POOL_FIT", on)
}

/// `VICTORY_VK_MIPS_POOL_EVICT` (on; `=0`: a full pool refuses the block
/// and it is freed where it was let go, as before).
fn pool_evict_on() -> bool {
    crate::toggled!("VICTORY_VK_MIPS_POOL_EVICT", on)
}

/// `VICTORY_VK_MIPS_POOL_PREFILL` (on; `=0`: no blocks made ahead).
fn pool_prefill_on() -> bool {
    crate::toggled!("VICTORY_VK_MIPS_POOL_PREFILL", on)
}

/// The most the pool keeps (`VICTORY_VK_MIPS_POOL_MB`, default 1024).
fn pool_cap() -> u64 {
    static CAP: OnceLock<u64> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("VICTORY_VK_MIPS_POOL_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(1024)
            << 20
    })
}

/// H35a (`VICTORY_VK_MIPS_POOL_PRESSURE`, on; `=0`: the pool keeps up to
/// [`pool_cap`] whatever the PC's memory): while the PC's free physical
/// memory is under [`PRESSURE_LOW_MB`] (until it is back over
/// [`PRESSURE_HIGH_MB`]) the pool keeps at most [`pressure_cap`]
/// (`VICTORY_VK_MIPS_POOL_PRESSURE_MB`, 512), and the worker frees the rest
/// of its idle blocks, oldest of the fullest classes first.
///
/// **Why.** Every 4K `city-drive` run on a69f0f0ee had 2.9-3.1 GB free, the
/// process at 29.2-30.7 GB commit, memory compression on 0.3-0.8 of a core
/// and 13-27 k hard faults a second, while the pool held 559-995 MB of
/// blocks no read was using (`pooled_mb`). Idle pages of ours are what the
/// working-set trimmer compresses first, and a pooled block taken again is
/// only overwritten (a level lands whole before it is read): each of its
/// compressed pages costs a decompressing fault for bytes nobody reads, as
/// well as the compression. A freed block costs a `VirtualAlloc2` at the
/// next miss of its class and zero-fill faults where its reads land, which
/// the prefill moves off the title's threads for the classes that miss. With
/// memory to spare nothing changes.
/// `VICTORY_VK_MIPS_POOL_PRESSURE` (on by default; `=0` off): while the PC's
/// free physical memory is under [`PRESSURE_LOW_MB`] (2048 MiB, until back
/// over [`PRESSURE_HIGH_MB`] = 3072 MiB) the pool trims idle blocks down to
/// [`pressure_cap`] (`VICTORY_VK_MIPS_POOL_PRESSURE_MB`, default 512 MiB).
/// Tighter than the original 4096 / 256 MiB H35a thresholds (which caused
/// `pool_miss` stalls at 3 GB free), so normal 4K runs keep the full 1024 MiB
/// pool while acute RAM pressure (< 2 GB free, before Windows paging hits)
/// hands 512 MiB back immediately.
fn pool_pressure_on() -> bool {
    crate::toggled!("VICTORY_VK_MIPS_POOL_PRESSURE", on)
}

/// Free physical memory (MiB) under which the pool is held to
/// [`pressure_cap`], and over which it is let go again.
const PRESSURE_LOW_MB: u64 = 2048;
const PRESSURE_HIGH_MB: u64 = 3072;

/// W4 (`VICTORY_VK_HOST_TRIM_EARLY`, on; `=0`: the
/// [`PRESSURE_LOW_MB`] / [`PRESSURE_HIGH_MB`] marks, as before): the
/// pressure starts under [`EARLY_LOW_MB`] free and ends only over
/// [`EARLY_HIGH_MB`].
///
/// **Why.** 4K `dock-walk` on 33df421ed (run 2420 w4-base): the PC sat at
/// 2.4-2.6 GB free from the first lap on, with 15 k hard faults a second
/// and the slowest scored lap where the title's commit peaked, while ours
/// held 512 MB of up staging slabs with 0-15 MB in use (mapped host
/// memory the card can read: never paged, so the title's pages go
/// instead) and a 1 GB pool of idle blocks with no misses. Under 2 GB the
/// title is already paging; from 3 GB the trims (the staging ring's idle
/// trailing slabs, the pool down to [`pressure_cap`]) give that memory
/// back first. Neither trim touches anything a read is using: the slabs go
/// only when no piece is in them and idle for 10 s, the pool's blocks are
/// idle by definition, and a class that misses afterwards is made ahead
/// again by the prefill, off the title's threads.
const EARLY_LOW_MB: u64 = 3072;
const EARLY_HIGH_MB: u64 = 4096;

fn early_trim_on() -> bool {
    crate::toggled!("VICTORY_VK_HOST_TRIM_EARLY", on)
}

/// The `(low, high)` marks in use ([`early_trim_on`]).
fn pressure_marks() -> (u64, u64) {
    if early_trim_on() {
        (EARLY_LOW_MB, EARLY_HIGH_MB)
    } else {
        (PRESSURE_LOW_MB, PRESSURE_HIGH_MB)
    }
}
/// How often the worker looks at the PC's free memory (ms).
const PRESSURE_LOOK_MS: u64 = 500;

/// The pool's most under memory pressure (`VICTORY_VK_MIPS_POOL_PRESSURE_MB`,
/// default 512).
fn pressure_cap() -> u64 {
    static CAP: OnceLock<u64> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("VICTORY_VK_MIPS_POOL_PRESSURE_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(512)
            << 20
    })
}

/// Whether the PC is short of memory (the last look), the last look (ms on
/// [`victory_vk::pace::now_ns`]'s clock), and blocks the pressure let go.
static POOL_PRESSED: AtomicBool = AtomicBool::new(false);
static POOL_PRESSURE_LAST_MS: AtomicU64 = AtomicU64::new(0);
static POOL_PRESSURE_TRIMMED: AtomicU64 = AtomicU64::new(0);
static POOL_PRESSURE_AVAIL_MB: AtomicU64 = AtomicU64::new(0);

/// The pool's limit now: [`pool_cap`], or [`pressure_cap`] under memory
/// pressure ([`pool_pressure_on`]).
fn pool_limit() -> u64 {
    pool_limit_of(
        pool_cap(),
        pressure_cap(),
        pool_pressure_on() && POOL_PRESSED.load(Relaxed),
    )
}

fn pool_limit_of(cap: u64, pressure_cap: u64, pressed: bool) -> u64 {
    if pressed { cap.min(pressure_cap) } else { cap }
}

/// Pressure with hysteresis: on under `low` MiB free, off again only over
/// `high` ([`pressure_marks`]).
fn pressed_next(pressed: bool, avail_mb: u64, (low, high): (u64, u64)) -> bool {
    if pressed {
        avail_mb < high
    } else {
        avail_mb < low
    }
}

/// The worker's look at the PC's free memory, at most every
/// [`PRESSURE_LOOK_MS`].
fn look_pressure() {
    // Looked at whatever the pool's switch: the staging ring's trim reads it
    // too ([`pool_limit`] applies the pool's switch).
    let now_ms = victory_vk::pace::now_ns() / 1_000_000 + 1;
    let last = POOL_PRESSURE_LAST_MS.load(Relaxed);
    if last != 0 && now_ms.saturating_sub(last) < PRESSURE_LOOK_MS {
        return;
    }
    POOL_PRESSURE_LAST_MS.store(now_ms, Relaxed);
    let Some(avail_mb) = avail_phys_mb() else {
        return;
    };
    POOL_PRESSURE_AVAIL_MB.store(avail_mb, Relaxed);
    let was = POOL_PRESSED.load(Relaxed);
    let pressed = pressed_next(was, avail_mb, pressure_marks());
    POOL_PRESSED.store(pressed, Relaxed);
    // The staging ring's idle-slab trim reads the same look
    // (`VICTORY_VK_STAGING_TRIM`).
    victory_vk::mem::staging::set_host_pressure(pressed);
}

/// The PC's free physical memory (MiB).
fn avail_phys_mb() -> Option<u64> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        // SAFETY: plain data the call fills in.
        let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
        // SAFETY: a sized structure.
        let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
        ok.then_some(m.ullAvailPhys >> 20)
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// The pressure's part of the 10 s line.
fn pressure_line() -> String {
    format!(
        "pool_pressure={} pressure_low_mb={} pool_limit_mb={} avail_mb={} pressure_trimmed={}",
        u8::from(pool_pressure_on() && POOL_PRESSED.load(Relaxed)),
        pressure_marks().0,
        pool_limit() >> 20,
        POOL_PRESSURE_AVAIL_MB.load(Relaxed),
        POOL_PRESSURE_TRIMMED.swap(0, Relaxed)
    )
}

/// `len`'s size class: 64 KiB at least, then quarter steps between powers
/// of two (at most a quarter more than asked).
fn class_size(len: usize) -> usize {
    const MIN: usize = 64 << 10;
    if len <= MIN {
        return MIN;
    }
    let k = usize::BITS - 1 - (len - 1).leading_zeros();
    let base = 1usize << k;
    let quarter = base / 4;
    base + (len - base).div_ceil(quarter) * quarter
}

fn lock_pool() -> MutexGuard<'static, Option<Pool>> {
    POOL.lock().unwrap_or_else(|e| e.into_inner())
}

/// [`Pool::take`] of the pool; a miss is noted for the prefill (which is
/// woken).
fn pool_take(cap: usize) -> Option<(usize, usize, bool)> {
    let prefill = pool_prefill_on();
    let got = {
        let mut g = lock_pool();
        let p = g.get_or_insert_with(Pool::default);
        let got = p.take(cap, pool_fit_on());
        if got.is_none() && prefill {
            p.note_miss(cap);
        }
        got
    };
    if got.is_none() && prefill {
        wake();
    }
    got
}

/// Keeps `[at, at + cap)` for reuse; false: the pool is full (the caller
/// frees it).
fn pool_give(at: usize, cap: usize) -> bool {
    let (given, evicted) = {
        let mut g = lock_pool();
        let p = g.get_or_insert_with(Pool::default);
        let before = p.evicted.len();
        let given = p.give(at, cap, pool_limit(), pool_evict_on());
        (given, p.evicted.len() - before)
    };
    if evicted > 0 {
        POOL_EVICTED.fetch_add(evicted as u64, Relaxed);
        wake();
    }
    given == Given::Kept
}

fn pooled_bytes() -> u64 {
    lock_pool().as_ref().map_or(0, |p| p.bytes)
}

/// The worker's part of the pool (each round, off the title's threads): the
/// evicted blocks are freed, and blocks made ahead for the classes that
/// missed ([`pool_prefill_on`]).
fn pool_service() {
    look_pressure();
    let limit = pool_limit();
    let (plan, evicted) = {
        let mut g = lock_pool();
        let Some(p) = g.as_mut() else { return };
        // H35a: a limit lowered by memory pressure lets the oldest blocks of
        // the fullest classes go now (freed below, on this thread).
        let trimmed = p.trim_to(limit);
        if trimmed > 0 {
            POOL_PRESSURE_TRIMMED.fetch_add(trimmed, Relaxed);
        }
        let plan = if pool_prefill_on() {
            p.prefill_plan(limit)
        } else {
            p.missed.clear();
            Vec::new()
        };
        (plan, p.take_evicted())
    };
    if !evicted.is_empty() {
        let t = Instant::now();
        for &(at, cap) in &evicted {
            os_free(at, cap);
        }
        POOL_WINDOW[PW_WORKER_FREE].fetch_add(evicted.len() as u64, Relaxed);
        POOL_WINDOW[PW_WORKER_FREE_NS].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
    }
    if plan.is_empty() {
        return;
    }
    let t = Instant::now();
    let made: Vec<(usize, usize)> = plan
        .into_iter()
        .filter_map(|cap| {
            let at = os_alloc(cap)?;
            // The pages committed here, not at the first read's landing: a
            // block of the pool was written once already.
            for page in (0..cap).step_by(4096) {
                // SAFETY: ours, `cap` bytes, zeroed; nothing else has it.
                unsafe { std::ptr::write_volatile((at + page) as *mut u8, 0) };
            }
            Some((at, cap))
        })
        .collect();
    POOL_WINDOW[PW_PREFILL].fetch_add(made.len() as u64, Relaxed);
    POOL_WINDOW[PW_PREFILL_NS].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
    POOL_PREFILLED.fetch_add(made.len() as u64, Relaxed);
    let refused: Vec<(usize, usize)> = {
        let mut g = lock_pool();
        let p = g.get_or_insert_with(Pool::default);
        // No eviction for a block made ahead: room was made for it.
        made.into_iter()
            .filter(|&(at, cap)| p.give(at, cap, pool_limit(), false) == Given::Full)
            .collect()
    };
    for (at, cap) in refused {
        os_free(at, cap);
    }
}

/// The pool's 10 s figures (and zeroed), for [`times_line`].
fn pool_times() -> String {
    let w: [u64; 9] = std::array::from_fn(|i| POOL_WINDOW[i].swap(0, Relaxed));
    format!(
        "pool_miss={}/{:.1}/{:.2} pool_free_here={}/{:.1} pool_worker_free={}/{:.1} pool_prefill={}/{:.1}",
        w[PW_MISS],
        w[PW_MISS_NS] as f64 / 1e6,
        w[PW_MISS_MAX] as f64 / 1e6,
        w[PW_FREE],
        w[PW_FREE_NS] as f64 / 1e6,
        w[PW_WORKER_FREE],
        w[PW_WORKER_FREE_NS] as f64 / 1e6,
        w[PW_PREFILL],
        w[PW_PREFILL_NS] as f64 / 1e6,
    )
}

/// `VICTORY_VK_MIPS_SPACE` (default on; `0`: every block its own OS
/// allocation, as before): the read blocks come out of one address range
/// reserved once above the page window ([`Space`]).
fn space_on() -> bool {
    crate::toggled!("VICTORY_VK_MIPS_SPACE", on)
}

/// Address space reserved for the read blocks (`VICTORY_VK_MIPS_SPACE_GB`,
/// 4-1024, default 64). Reserved only: it costs no memory.
fn space_bytes() -> usize {
    std::env::var("VICTORY_VK_MIPS_SPACE_GB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(64, |gb| gb.clamp(4, 1024))
        << 30
}

/// Where the read blocks are in one reserved range: the next address never
/// given out, the given-back addresses by size, and each live block's size.
///
/// **Why.** A block must be above the memory engine's page window
/// ([`os_alloc`]), and the OS's own choice of address is below it, so every
/// pool miss paid a `VirtualAlloc2` search from that bound through an
/// address space of ~125,000 allocations: 7-25 ms a miss (4K city drive,
/// 12-19: 300 misses took 2.2 s of one 10 s window on the title's streaming
/// thread, 557 took 5.9 s; single `residency_update` calls of 1-4 s). Inside
/// a range reserved once, a block is a commit at a known address.
///
/// Address bookkeeping only (no OS call here), so it is tested as it is.
#[derive(Default)]
struct Space {
    base: usize,
    len: usize,
    /// Offset of the first byte never given out.
    next: usize,
    /// Given-back offsets by block size.
    free: HashMap<usize, Vec<usize>>,
    /// Live blocks: offset to size.
    live: HashMap<usize, usize>,
}

/// The granularity of the space's blocks (the OS's allocation granularity).
const SPACE_STEP: usize = 64 << 10;

impl Space {
    fn new(base: usize, len: usize) -> Space {
        Space {
            base,
            len,
            ..Space::default()
        }
    }

    /// An address for a block of `cap` bytes; none when the range is used up.
    fn take(&mut self, cap: usize) -> Option<usize> {
        let cap = cap.max(1).next_multiple_of(SPACE_STEP);
        let off = match self.free.get_mut(&cap).and_then(Vec::pop) {
            Some(off) => off,
            None => {
                let off = self.next;
                if cap > self.len - off {
                    return None;
                }
                self.next = off + cap;
                off
            }
        };
        self.live.insert(off, cap);
        Some(self.base + off)
    }

    /// The block at `at` is given back: its size, or none when `at` is no
    /// live block of the space.
    fn give(&mut self, at: usize) -> Option<usize> {
        let off = at.checked_sub(self.base).filter(|&o| o < self.len)?;
        let cap = self.live.remove(&off)?;
        self.free.entry(cap).or_default().push(off);
        Some(cap)
    }

    fn holds(&self, at: usize) -> bool {
        at >= self.base && at - self.base < self.len
    }
}

/// Blocks committed in the space and commits that failed, in all.
static SPACE_BLOCKS: AtomicU64 = AtomicU64::new(0);
static SPACE_REFUSED: AtomicU64 = AtomicU64::new(0);

#[cfg(windows)]
fn space() -> Option<&'static Mutex<Space>> {
    static SPACE: OnceLock<Option<Mutex<Space>>> = OnceLock::new();
    SPACE
        .get_or_init(|| {
            use windows_sys::Win32::System::Memory as mem;
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
            if !space_on() {
                return None;
            }
            let len = space_bytes();
            let lowest = victory_vk::mem::sparse::POOL_BASE + victory_vk::mem::sparse::POOL_SIZE;
            let mut requirements = mem::MEM_ADDRESS_REQUIREMENTS {
                LowestStartingAddress: lowest as *mut std::ffi::c_void,
                HighestEndingAddress: std::ptr::null_mut(),
                Alignment: 0,
            };
            let mut parameter = mem::MEM_EXTENDED_PARAMETER::default();
            parameter.Anonymous1._bitfield = mem::MemExtendedParameterAddressRequirements as u64;
            parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
            // SAFETY: a reservation of ours at an address of the OS's choice
            // above `lowest`; the parameter points at `requirements`, which
            // outlives the call.
            let p = unsafe {
                mem::VirtualAlloc2(
                    GetCurrentProcess(),
                    std::ptr::null(),
                    len,
                    mem::MEM_RESERVE,
                    mem::PAGE_NOACCESS,
                    &mut parameter,
                    1,
                )
            };
            if p.is_null() {
                tracing::warn!(
                    gb = len >> 30,
                    "mips: no address range for the read blocks (VICTORY_VK_MIPS_SPACE); each block is its own allocation"
                );
                return None;
            }
            tracing::info!(
                base = format_args!("{:#x}", p as usize),
                gb = len >> 30,
                "mips: read blocks come out of one reserved address range (VICTORY_VK_MIPS_SPACE=0: each its own allocation)"
            );
            Some(Mutex::new(Space::new(p as usize, len)))
        })
        .as_ref()
}

/// A block of `cap` bytes committed in the space (zeroed: its pages are
/// fresh or were decommitted); none with no space, or when it is used up.
#[cfg(windows)]
fn space_alloc(cap: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory as mem;
    let space = space()?;
    let at = space.lock().unwrap_or_else(|e| e.into_inner()).take(cap)?;
    // SAFETY: `at..at + cap` is inside our reservation and no live block.
    let p = unsafe { mem::VirtualAlloc(at as *const _, cap, mem::MEM_COMMIT, mem::PAGE_READWRITE) };
    if p.is_null() {
        SPACE_REFUSED.fetch_add(1, Relaxed);
        space.lock().unwrap_or_else(|e| e.into_inner()).give(at);
        return None;
    }
    SPACE_BLOCKS.fetch_add(1, Relaxed);
    Some(at)
}

/// Gives a block of the space back (its pages decommitted); false when `at`
/// is not in the space.
#[cfg(windows)]
fn space_free(at: usize) -> bool {
    use windows_sys::Win32::System::Memory as mem;
    let Some(space) = space() else {
        return false;
    };
    let mut g = space.lock().unwrap_or_else(|e| e.into_inner());
    if !g.holds(at) {
        return false;
    }
    // Decommitted under the lock: the address is given out again only after.
    if let Some(cap) = g.live.get(&(at - g.base)).copied() {
        // SAFETY: a live block of ours, freed only once.
        unsafe { mem::VirtualFree(at as *mut _, cap, mem::MEM_DECOMMIT) };
        g.give(at);
    }
    true
}

/// A fresh block of `cap` bytes, zeroed, above the memory engine's page
/// window.
fn os_alloc(cap: usize) -> Option<usize> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory as mem;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        if let Some(at) = space_alloc(cap) {
            return Some(at);
        }
        // Above the memory engine's page window: an address inside it
        // that no home names is "homeless" to the upload path, which
        // leaves every subresource not done (run 1997: 316903 homeless
        // uploads, no level of any handle ever uploaded). Outside it a
        // source is read in place.
        let lowest = victory_vk::mem::sparse::POOL_BASE + victory_vk::mem::sparse::POOL_SIZE;
        // A bounded VirtualAlloc2 search for every miss can cost 10-30 ms
        // per call in a busy address space. Try the OS's ordinary allocation
        // hint first. Never publish a pointer in the engine's page window.
        if crate::toggled!("VICTORY_VK_MIPS_FAST_ALLOC", on) {
            // SAFETY: Windows chooses a fresh private range. Successful
            // allocations have the same VirtualFree contract as below.
            let p = unsafe {
                mem::VirtualAlloc(
                    std::ptr::null(),
                    cap,
                    mem::MEM_COMMIT | mem::MEM_RESERVE,
                    mem::PAGE_READWRITE,
                )
            };
            if !p.is_null() && p as u64 >= lowest {
                return Some(p as usize);
            }
            if !p.is_null() {
                os_free(p as usize, cap);
            }
        }
        let mut requirements = mem::MEM_ADDRESS_REQUIREMENTS {
            LowestStartingAddress: lowest as *mut std::ffi::c_void,
            HighestEndingAddress: std::ptr::null_mut(),
            Alignment: 0,
        };
        let mut parameter = mem::MEM_EXTENDED_PARAMETER::default();
        parameter.Anonymous1._bitfield = mem::MemExtendedParameterAddressRequirements as u64;
        parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
        // SAFETY: a fresh allocation of ours at an address of the OS's
        // choice; the parameter points at `requirements`, which outlives
        // the call.
        let p = unsafe {
            mem::VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                cap,
                mem::MEM_COMMIT | mem::MEM_RESERVE,
                mem::PAGE_READWRITE,
                &mut parameter,
                1,
            )
        };
        (!p.is_null()).then_some(p as usize)
    }
    #[cfg(not(windows))]
    {
        let layout = std::alloc::Layout::from_size_align(cap, 4096).ok()?;
        // SAFETY: a non-zero size.
        let p = unsafe { std::alloc::alloc_zeroed(layout) };
        (!p.is_null()).then_some(p as usize)
    }
}

/// Frees [`os_alloc`]'s block.
fn os_free(at: usize, cap: usize) {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        let _ = cap;
        if space_free(at) {
            return;
        }
        // SAFETY: `os_alloc`'s allocation, freed only once.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }
    #[cfg(not(windows))]
    {
        if let Ok(layout) = std::alloc::Layout::from_size_align(cap, 4096) {
            // SAFETY: `os_alloc`'s allocation, freed only once.
            unsafe { std::alloc::dealloc(at as *mut u8, layout) };
        }
    }
}

impl Memory {
    fn new(len: usize) -> Option<Arc<Memory>> {
        let len = len.max(1).next_multiple_of(4096);
        let cap = class_size(len);
        if let Some((at, real, fitted)) = pool_take(cap) {
            POOL_HITS.fetch_add(1, Relaxed);
            if fitted {
                POOL_FIT_HITS.fetch_add(1, Relaxed);
            }
            REGION_BYTES.fetch_add(real as u64, Relaxed);
            return Some(Arc::new(Memory { at, len, cap: real }));
        }
        POOL_MISSES.fetch_add(1, Relaxed);
        let t = Instant::now();
        let at = os_alloc(cap);
        let ns = t.elapsed().as_nanos() as u64;
        POOL_WINDOW[PW_MISS].fetch_add(1, Relaxed);
        POOL_WINDOW[PW_MISS_NS].fetch_add(ns, Relaxed);
        POOL_WINDOW[PW_MISS_MAX].fetch_max(ns, Relaxed);
        let at = at?;
        REGION_BYTES.fetch_add(cap as u64, Relaxed);
        Some(Arc::new(Memory { at, len, cap }))
    }

    /// The bytes.
    ///
    /// # Safety
    /// No request writes the bytes read meanwhile.
    unsafe fn bytes(&self) -> &[u8] {
        // SAFETY: ours, `len` bytes, live while `self` is.
        unsafe { std::slice::from_raw_parts(self.at as *const u8, self.len) }
    }

    /// The bytes, to write.
    ///
    /// # Safety
    /// Nothing else reads or writes them meanwhile.
    #[allow(clippy::mut_from_ref)]
    unsafe fn bytes_mut(&self) -> &mut [u8] {
        // SAFETY: the caller's.
        unsafe { std::slice::from_raw_parts_mut(self.at as *mut u8, self.len) }
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        REGION_BYTES.fetch_sub(self.cap as u64, Relaxed);
        if pool_give(self.at, self.cap) {
            return;
        }
        let t = Instant::now();
        os_free(self.at, self.cap);
        POOL_WINDOW[PW_FREE].fetch_add(1, Relaxed);
        POOL_WINDOW[PW_FREE_NS].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
    }
}

/// A region in the index: its reads and what of it has landed.
struct Landing {
    memory: Arc<Memory>,
    handle: u64,
    change: u64,
    /// Its reads, `[offset, end)` from its start, and whether each has
    /// landed whole.
    reads: Vec<(usize, usize, bool)>,
    /// What has landed: disjoint ranges, start to end, those that touch
    /// joined.
    landed: BTreeMap<usize, usize>,
    failed: bool,
}

/// Adds `[from, to)` to `landed` (disjoint, start to end), joined with those
/// it meets or touches; whether it met bytes landed already.
fn cover(landed: &mut BTreeMap<usize, usize>, from: usize, to: usize) -> bool {
    let joined: Vec<(usize, usize)> = landed
        .range(..=to)
        .rev()
        .take_while(|&(_, &end)| end >= from)
        .map(|(&s, &e)| (s, e))
        .collect();
    let (mut start, mut end, mut twice) = (from, to, false);
    for (s, e) in joined {
        landed.remove(&s);
        twice |= s < to && e > from;
        start = start.min(s);
        end = end.max(e);
    }
    landed.insert(start, end);
    twice
}

/// Whether `landed` covers `[from, to)` whole.
fn covers(landed: &BTreeMap<usize, usize>, from: usize, to: usize) -> bool {
    from >= to
        || landed
            .range(..=from)
            .next_back()
            .is_some_and(|(_, &end)| end >= to)
}

// ---- the records -----------------------------------------------------------

/// A change of a handle's level set.
struct Change {
    id: u64,
    /// The first title level the handle holds once it is complete.
    first: u32,
    /// The title levels it brings, `[from, to)`.
    new: (u32, u32),
    /// Its region, made at its first read.
    region: Option<Arc<Memory>>,
    /// Reads not landed yet; whether one failed.
    open: u32,
    failed: bool,
    issued: bool,
    name: Option<Name>,
    /// Its image was found in the store: it reads nothing.
    found: Option<Arc<TexImage>>,
    /// What of its region has landed, when its last read did.
    landed: BTreeMap<usize, usize>,
    /// When the title asked for it ([`latency`]).
    asked: Instant,
}

/// A complete change, for the worker, in order.
struct Done {
    id: u64,
    /// When the title asked, and when the change was complete ([`latency`]).
    asked: Instant,
    completed: Instant,
    first: u32,
    new: (u32, u32),
    region: Option<Arc<Memory>>,
    /// Subresources (title numbering) whose bytes landed whole in the region.
    upload: Vec<u32>,
    /// Pieces of the new levels that no read brought whole.
    missing: u32,
    found: Option<Arc<TexImage>>,
    name: Option<Name>,
    /// Retries of its item (the staging ring was full).
    tries: u32,
}

/// The image a handle shows.
struct Shown {
    first: u32,
    image: Arc<TexImage>,
    /// The store's name for it, if the handle is one of its users.
    name: Option<Name>,
    /// It holds every piece of its levels.
    whole: bool,
}

/// What the description of a handle gives, once.
struct Shape {
    /// The full texture: its host description (the source's offsets from 0).
    td: tex::TextureDesc,
    /// Its console layout (the CPU images).
    layout: Option<victory_formats::texture::Layout>,
    /// A shifted whole range: the description from `first` on, its layout
    /// and its source's subresources (offsets from 0).
    shifted: Option<(victory_formats::texture::Layout, Vec<(u64, u64)>)>,
}

/// A loaded handle's own part.
struct Loading {
    /// The texture's memory field names the handle, and whether the front
    /// end said so once.
    field: bool,
    told: bool,
    /// Resource objects at the handle that live.
    objects: u32,
    /// The placement memory and its bytes.
    memory: usize,
    size: u64,
    /// The original bytes the CPU row reader can address.
    row_prefix: Option<Arc<[u8]>>,
}

struct Record {
    range: Range,
    key: [u32; 14],
    shape: Option<Arc<Shape>>,
    shown: Option<Shown>,
    /// The handle's `VkTexture`, made with its first image.
    vk: Option<Arc<VkTexture>>,
    /// The first level of the last change opened.
    target: u32,
    /// Changes not complete, oldest first.
    changes: VecDeque<Change>,
    next_change: u64,
    /// Complete changes the worker has not shown, oldest first; whether it
    /// holds the front one, and since when it began on it (its item out).
    ready: VecDeque<Done>,
    busy: bool,
    begun: bool,
    cpu_image: Option<CpuImage>,
    loaded: Option<Box<Loading>>,
    /// W40-1: the handle the title's texture moved to from this one
    /// ([`succeed`]; 0: none), for [`release`]'s hand-off of the slots that
    /// still name this one.
    successor: u64,
    /// Reverse link of `successor`: the handle this one succeeded (0: none),
    /// so `vkdesc`'s w20a young-view guard treats `Handle(old) -> Handle(new)`
    /// as the same live texture even after `old` has been released.
    predecessor: u64,
}

struct Entry {
    generation: u16,
    record: Option<Record>,
}

#[derive(Default)]
struct Mips {
    entries: Vec<Entry>,
    free: VecDeque<u32>,
    store: Store,
    /// Handles with a complete change for the worker.
    work: VecDeque<u64>,
}

/// The handles' records, the store and the worker's queue. Run 2002's pans
/// timed every hook at 10-73 ms worst cases with one plain lock over all of
/// it (the title's view and residency hooks, every storage completion and
/// the worker), so with [`split`] on: the hooks that only look (views,
/// textures, `reads_pending`, `wants_reads`, the loaded handles' readers)
/// share it; the landing index has its own lock ([`LANDINGS`]); and region
/// allocation, image swaps, the table work of a new loaded handle and the
/// store's dropped images are done outside it.
static MIPS: RwLock<Option<Mips>> = RwLock::new(None);

/// Regions with reads to land, by their start (LARP keeps its landing
/// bookkeeping apart from its handles too). Lock order: [`MIPS`], then
/// this; with [`split`] on, [`landed`] holds only this one for its
/// bookkeeping and takes [`MIPS`] after it let this go.
static LANDINGS: Mutex<BTreeMap<usize, Landing>> = Mutex::new(BTreeMap::new());

/// The worker's wake-up: work was queued since it last looked.
static WORK_FLAG: Mutex<bool> = Mutex::new(false);
static WORK: Condvar = Condvar::new();

/// Regions with reads to land: with none, [`landed`] takes no lock.
static REGIONS: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_VK_MIPS_SPLIT` (on; `=0`: one exclusive lock over everything,
/// as run 2002; flips by bench lap).
fn split() -> bool {
    crate::toggled!("VICTORY_VK_MIPS_SPLIT", on)
}

/// Wakes the worker.
fn wake() {
    *WORK_FLAG.lock().unwrap_or_else(|e| e.into_inner()) = true;
    WORK.notify_one();
}

/// H34: the finisher ended a round: a worker waiting in [`coalesce`] looks
/// again (no work is flagged; a worker waiting for work waits on).
fn finisher_done() {
    let _g = WORK_FLAG.lock().unwrap_or_else(|e| e.into_inner());
    WORK.notify_one();
}

fn write_mips() -> RwLockWriteGuard<'static, Option<Mips>> {
    let _t = timed(Spot::lock_write);
    MIPS.write().unwrap_or_else(|e| e.into_inner())
}

/// The records, to change. What the store let go is dropped after the lock
/// (with [`split`] on).
fn with_mips<R>(f: impl FnOnce(&mut Mips) -> R) -> R {
    let mut g = write_mips();
    let held = Instant::now();
    let m = g.get_or_insert_with(Mips::default);
    let out = f(m);
    let dropped = if split() {
        std::mem::take(&mut m.store.dropped)
    } else {
        m.store.dropped.clear();
        Vec::new()
    };
    drop(g);
    spot_add(Spot::lock_held, held.elapsed().as_nanos() as u64);
    drop(dropped);
    out
}

/// The records, to look at: shared with other lookers (with [`split`] on).
fn with_mips_ref<R>(f: impl FnOnce(&Mips) -> R) -> R {
    if split() {
        let g = {
            let _t = timed(Spot::lock_read);
            MIPS.read().unwrap_or_else(|e| e.into_inner())
        };
        if let Some(m) = g.as_ref() {
            return f(m);
        }
    }
    with_mips(|m| f(m))
}

fn lock_landings() -> MutexGuard<'static, BTreeMap<usize, Landing>> {
    let _t = timed(Spot::lock_landings);
    LANDINGS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Why a handle's use was refused (counted, said once a kind).
#[derive(Clone, Copy)]
enum Premise {
    /// Not of a handle's shape, or never handed out.
    Unknown,
    /// Released.
    Stale,
    /// A mip call of a loaded handle, or the other way.
    OtherKind,
    /// A read or issue with no change open.
    NoChange,
    /// A level's bytes in no read whole, or a read past its range.
    Place,
    /// A read that failed, or a handle released with reads to land.
    Unlanded,
    /// A landing past its region, or of bytes landed already.
    Outside,
    /// An image the card did not make, or an item that failed.
    Card,
    /// A view or object of another description than the handle's.
    OtherDesc,
    /// A CPU reader's level not to be had.
    NotRead,
}

const PREMISES: usize = 10;
static PREMISE_COUNT: [AtomicU64; PREMISES] = [const { AtomicU64::new(0) }; PREMISES];
static PREMISE_SAID: [AtomicBool; PREMISES] = [const { AtomicBool::new(false) }; PREMISES];

fn premise(kind: Premise, what: impl FnOnce() -> String) {
    let i = kind as usize;
    PREMISE_COUNT[i].fetch_add(1, Relaxed);
    if !PREMISE_SAID[i].swap(true, Relaxed) {
        tracing::warn!("mips: {}", what());
    }
}

// The counters of the periodic line.
static HANDED: AtomicU64 = AtomicU64::new(0);
static HANDED_LOADED: AtomicU64 = AtomicU64::new(0);
static RELEASED: AtomicU64 = AtomicU64::new(0);
static CHANGES: AtomicU64 = AtomicU64::new(0);
static READS: AtomicU64 = AtomicU64::new(0);
static READ_BYTES: AtomicU64 = AtomicU64::new(0);
static READS_SAVED: AtomicU64 = AtomicU64::new(0);
static READ_BYTES_SAVED: AtomicU64 = AtomicU64::new(0);
static FOUND: AtomicU64 = AtomicU64::new(0);
static KEPT_DROPPED: AtomicU64 = AtomicU64::new(0);
static SHOWS: AtomicU64 = AtomicU64::new(0);
static ITEMS: AtomicU64 = AtomicU64::new(0);
static UPLOADED_SUBS: AtomicU64 = AtomicU64::new(0);
static RETRIES: AtomicU64 = AtomicU64::new(0);
/// Uses of a handle with no image yet ([`texture`]).
static NULLS: AtomicU64 = AtomicU64::new(0);
/// Handles that took the image of the handle before them ([`succeed`]).
static INHERITED: AtomicU64 = AtomicU64::new(0);
/// Brand-new handles shown immediately from the kept store at `hand_out`.
static FOUND_IMMEDIATE: AtomicU64 = AtomicU64::new(0);
/// `swap_levels` calls whose handle still had no shown image at swap-in.
static SWAP_UNSHOWN: AtomicU64 = AtomicU64::new(0);

/// Bytes of streamed texture levels the title has had read into our memory
/// so far (`read_mb` of the periodic line, exact): the stats overlay's `TEX`
/// rate is the difference of two looks. One load.
pub(crate) fn read_bytes_total() -> u64 {
    READ_BYTES.load(Relaxed)
}

// ---- where the time goes ------------------------------------------------------

macro_rules! spots {
    ($($s:ident),* $(,)?) => {
        /// A place whose calls are timed ([`timed`]): the title's replaced
        /// functions (on its threads), the layer's entries from other
        /// threads, and the worker's phases.
        #[allow(non_camel_case_types)]
        #[derive(Clone, Copy)]
        pub(crate) enum Spot { $($s),* }
        const SPOT_NAMES: &[&str] = &[$(stringify!($s)),*];
    };
}
spots!(
    residency_update,
    release_levels,
    release_ready,
    drop_ready,
    swap_in,
    slot_free_memory,
    gpu_address,
    write_view,
    rewrite_view,
    readback_once,
    init_loaded,
    release,
    ramp_address,
    ramp_layout,
    rows_from_memory,
    fill,
    bc_level0,
    wind_levels,
    hand_out,
    hand_out_loaded,
    read_into,
    landed,
    texture,
    view,
    let_go,
    worker_images,
    worker_begin,
    worker_wait,
    worker_finish,
    worker_repoint,
    // The locks (not hooks): waits for the records' lock to change them, to
    // look at them, for the landing index, and the records' lock held.
    lock_write,
    lock_read,
    lock_landings,
    lock_held,
);
const SPOTS: usize = SPOT_NAMES.len();
/// Per spot: calls, ns, the longest call's ns (since the last line).
static SPOT_TIME: [[AtomicU64; 3]; SPOTS] = [const { [const { AtomicU64::new(0) }; 3] }; SPOTS];

/// Times the call it lives through, with the calling thread at the locks'
/// ceiling: the title calls the hooks on its streaming thread, below its job
/// threads, and they take locks the recording threads want (the records',
/// the textures', the view caches').
pub(crate) struct Timed(
    Spot,
    Instant,
    #[allow(dead_code)] victory_mem::ceiling::Ceiling,
);

pub(crate) fn timed(spot: Spot) -> Timed {
    let up = victory_mem::ceiling::raise();
    Timed(spot, Instant::now(), up)
}

impl Drop for Timed {
    fn drop(&mut self) {
        spot_add(self.0, self.1.elapsed().as_nanos() as u64);
    }
}

fn spot_add(spot: Spot, ns: u64) {
    let c = &SPOT_TIME[spot as usize];
    c[0].fetch_add(1, Relaxed);
    c[1].fetch_add(ns, Relaxed);
    c[2].fetch_max(ns, Relaxed);
}

/// The spots of the last 10 s, most time first: `name=calls/ms/max_ms`.
fn times_line() -> String {
    let mut all: Vec<(u64, String)> = SPOT_TIME
        .iter()
        .zip(SPOT_NAMES)
        .filter_map(|(c, name)| {
            let (n, ns, max) = (
                c[0].swap(0, Relaxed),
                c[1].swap(0, Relaxed),
                c[2].swap(0, Relaxed),
            );
            (n > 0).then(|| {
                (
                    ns,
                    format!("{name}={n}/{:.1}/{:.2}", ns as f64 / 1e6, max as f64 / 1e6),
                )
            })
        })
        .collect();
    all.sort_by_key(|b| std::cmp::Reverse(b.0));
    let parts: Vec<String> = all.into_iter().map(|(_, s)| s).collect();
    format!(
        "mips times (10 s; calls/ms/max ms): {} {} {}",
        parts.join(" "),
        pool_times(),
        pressure_line()
    )
}
static VIEWS: AtomicU64 = AtomicU64::new(0);
static LEVEL_IMAGES: AtomicU64 = AtomicU64::new(0);
static REGION_BYTES: AtomicU64 = AtomicU64::new(0);
static OBJECTS: AtomicU64 = AtomicU64::new(0);
static LIVE: AtomicU32 = AtomicU32::new(0);

fn record(m: &mut Mips, handle: u64) -> Result<&mut Record, Premise> {
    record_in(&mut m.entries, handle)
}

fn record_in(entries: &mut [Entry], handle: u64) -> Result<&mut Record, Premise> {
    let (index, generation) = parts(handle).ok_or(Premise::Unknown)?;
    let e = entries.get_mut(index as usize).ok_or(Premise::Unknown)?;
    if generation == 0 {
        return Err(Premise::Unknown);
    }
    if e.generation != generation {
        return Err(Premise::Stale);
    }
    e.record.as_mut().ok_or(Premise::Stale)
}

/// [`record`], to look at.
fn record_ref(m: &Mips, handle: u64) -> Result<&Record, Premise> {
    let (index, generation) = parts(handle).ok_or(Premise::Unknown)?;
    let e = m.entries.get(index as usize).ok_or(Premise::Unknown)?;
    if generation == 0 {
        return Err(Premise::Unknown);
    }
    if e.generation != generation {
        return Err(Premise::Stale);
    }
    e.record.as_ref().ok_or(Premise::Stale)
}

/// [`mip_record`], to look at.
fn mip_record_ref(m: &Mips, handle: u64) -> Result<&Record, Premise> {
    record_ref(m, handle).and_then(|r| {
        if r.loaded.is_some() {
            Err(Premise::OtherKind)
        } else {
            Ok(r)
        }
    })
}

fn mip_record(m: &mut Mips, handle: u64) -> Result<&mut Record, Premise> {
    record(m, handle).and_then(|r| {
        if r.loaded.is_some() {
            Err(Premise::OtherKind)
        } else {
            Ok(r)
        }
    })
}

/// `record` under a handle of its own: [`HANDLE`] (no record's) when every
/// index is in use.
fn insert(m: &mut Mips, record: Record) -> u64 {
    let index = match m.free.pop_front() {
        Some(i) => i,
        None if m.entries.len() < 1 << INDEX_BITS => {
            m.entries.push(Entry {
                generation: 1,
                record: None,
            });
            m.entries.len() as u32 - 1
        }
        None => {
            premise(Premise::Unknown, || {
                "every handle index is in use: a handle of no record is handed out".into()
            });
            return HANDLE;
        }
    };
    let e = &mut m.entries[index as usize];
    e.record = Some(record);
    LIVE.fetch_add(1, Relaxed);
    handle_of(index, e.generation)
}

/// The handle's record goes and its index is free; what it held is
/// returned, to be let go outside the lock ([`let_go`]).
fn free(m: &mut Mips, handle: u64) -> Option<Record> {
    let (index, _) = parts(handle)?;
    let e = m.entries.get_mut(index as usize)?;
    let r = e.record.take()?;
    e.generation = e.generation.wrapping_add(1).max(1);
    m.free.push_back(index);
    LIVE.fetch_sub(1, Relaxed);
    // The store's images it used.
    for c in r.changes.iter() {
        if let (Some(name), Some(image)) = (c.name, &c.found) {
            m.store.release(name, image);
        }
    }
    for d in r.ready.iter() {
        if let (Some(name), Some(image)) = (d.name, &d.found) {
            m.store.release(name, image);
        }
    }
    if let Some(s) = &r.shown
        && let Some(name) = s.name
    {
        m.store.release(name, &s.image);
    }
    Some(r)
}

/// A freed record's texture leaves the table (under the handles' lock: no
/// worker shows anything at the handle after this) and the rest is returned.
fn unlist(handle: u64, r: &Record) {
    if r.vk.is_some() {
        super::global().handle_remove(TexKey::Handle(handle));
    }
}

/// After [`unlist`], outside the handles' lock: the slots naming the handle
/// are nulled, then its texture and images let go.
fn let_go(handle: u64, r: Record) {
    let _t = timed(Spot::let_go);
    if r.vk.is_some() {
        crate::vkdesc::forget_key(TexKey::Handle(handle));
    }
    crate::descriptor::handle_gone(handle);
    drop(r);
    super::global().drain_dead();
}

/// The description's shape: the host description, the console layout and,
/// for a shifted whole range from `first`, the shifted one.
fn shape_of(key: &[u32; 14], shifted_from: Option<u32>) -> Option<Shape> {
    let plain = plain_of(key);
    let (td, _) = super::texture_desc(&plain, 0).ok()?;
    td.source.as_ref()?;
    let layout = console_layout(key);
    let shifted = shifted_from.filter(|&f| f > 0).and_then(|first| {
        let k = shifted_key(key, first);
        let (std, _) = super::texture_desc(&plain_of(&k), 0).ok()?;
        Some((console_layout(&k)?, std.source?.subresources))
    });
    if shifted_from.is_some_and(|f| f > 0) && shifted.is_none() {
        premise(Premise::Place, || {
            format!(
                "no console layout of {key:x?} shifted to level {shifted_from:?}: its levels are not uploaded"
            )
        });
    }
    Some(Shape {
        td,
        layout,
        shifted,
    })
}

/// The plain fields of a console description's words.
pub(crate) fn plain_of(w: &[u32; 14]) -> victory_decode::texture::Desc {
    victory_decode::texture::Desc {
        dimension: w[0],
        alignment: u64::from(w[2]) | u64::from(w[3]) << 32,
        width: u64::from(w[4]) | u64::from(w[5]) << 32,
        height: w[6],
        depth_or_array_size: w[7] as u16,
        mip_levels: (w[7] >> 16) as u16,
        format: w[8],
        sample_count: w[9],
        layout: w[11],
        flags: w[12],
    }
}

/// The console layout of a description (one plane).
fn console_layout(w: &[u32; 14]) -> Option<victory_formats::texture::Layout> {
    let t = victory_decode::texture::layout(&plain_of(w))?;
    let [plane] = &t.planes[..] else { return None };
    Some(plane.layout.clone())
}

/// The description shifted to start at level `first`, as the title shifts
/// it (width and height right by `first`, `first` levels fewer).
fn shifted_key(key: &[u32; 14], first: u32) -> [u32; 14] {
    let mut k = *key;
    let width = ((u64::from(k[5]) << 32) | u64::from(k[4])) >> (first & 0x3F);
    k[4] = width as u32;
    k[5] = (width >> 32) as u32;
    k[6] >>= first & 0x1F;
    let levels = ((k[7] >> 16) as u16).wrapping_sub(first as u16);
    k[7] = (k[7] & 0xFFFF) | (u32::from(levels) << 16);
    k
}

/// The description as views and objects are compared: the filler words 1
/// and 13 zeroed.
fn desc_key(w: &[u32; 14]) -> [u32; 14] {
    let mut k = *w;
    k[1] = 0;
    k[13] = 0;
    k
}

/// The levels of a shape's description and its slices (one for a volume).
fn levels_slices(s: &Shape) -> (u32, u32) {
    let slices = if s.td.image_type == vk::ImageType::TYPE_3D {
        1
    } else {
        s.td.layers.max(1)
    };
    (s.td.mips.max(1), slices)
}

// ---- the title's mip calls ---------------------------------------------------

/// Tight-VRAM mip dimension cap (`VICTORY_VK_MIPS_MAX_DIM`, default 1024 on
/// cards with <= 13 GiB effective VRAM, 0 = off on 16 GB+ cards). Multi-mip
/// sampled 2D textures larger than this drop their finest mip(s) so 2K/4K
/// world textures use 75–94% less VRAM and bandwidth; `vkdesc::resident`
/// clamps sampled views to `image.first_level` automatically.
static CLAMPED_STREAMED: AtomicU64 = AtomicU64::new(0);
static CLAMPED_LOADED: AtomicU64 = AtomicU64::new(0);

fn mips_max_dim() -> u32 {
    static ENV: OnceLock<Option<u32>> = OnceLock::new();
    let env = *ENV.get_or_init(|| {
        std::env::var("VICTORY_VK_MIPS_MAX_DIM")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
    });
    env.unwrap_or_else(|| {
        if victory_vk::mem::tight_vram() {
            512
        } else {
            0
        }
    })
}

fn is_bc_dxgi(dxgi: u32) -> bool {
    matches!(dxgi, 70..=84 | 94..=99)
}

/// Returns the effective first resident mip level for `td` when clamping
/// multi-mip sampled 2D textures to at most `max_dim` on each axis (`0`: no
/// clamp). Never clamps non-2D, MSAA, non-residency-eligible (RT/UAV), 1-mip
/// textures, or non-BC textures with < 4 mips (such as UI atlases and LUTs).
fn clamped_first(td: &tex::TextureDesc, req_first: u32, max_dim: u32) -> u32 {
    let min_mips = if is_bc_dxgi(td.dxgi) { 2 } else { 4 };
    if max_dim == 0
        || td.image_type != vk::ImageType::TYPE_2D
        || td.samples != vk::SampleCountFlags::TYPE_1
        || td.mips < min_mips
        || !tex::residency_eligible(td.usage)
    {
        return req_first;
    }
    let mut first = req_first.min(td.mips.saturating_sub(1));
    while first + 1 < td.mips {
        let w = (td.extent.width >> first).max(1);
        let h = (td.extent.height >> first).max(1);
        if w <= max_dim && h <= max_dim {
            break;
        }
        first += 1;
    }
    first
}

/// Opens a change of `r` to the levels from `first` on, bringing `new`.
fn open_change(store: &mut Store, r: &mut Record, first: u32, new: (u32, u32)) {
    CHANGES.fetch_add(1, Relaxed);
    let max_dim = mips_max_dim();
    let (first, new) = if max_dim > 0 && !r.range.cpu_read && !r.range.shifted {
        if let Some(shape) = r.shape.as_ref() {
            let eff = clamped_first(&shape.td, first, max_dim);
            if eff > first {
                CLAMPED_STREAMED.fetch_add(1, Relaxed);
            }
            (eff, (new.0.max(eff), new.1.max(eff)))
        } else {
            (first, new)
        }
    } else {
        (first, new)
    };
    let name = r
        .range
        .content
        .filter(|_| !r.range.cpu_read && r.shape.is_some())
        .map(|c| Name {
            path: c.path,
            index: c.index,
            first,
        });
    let found = name.and_then(|n| store.find(n, &r.key, r.range.texinfo));
    if found.is_some() {
        FOUND.fetch_add(1, Relaxed);
    }
    let id = r.next_change;
    r.next_change += 1;
    r.target = first;
    r.changes.push_back(Change {
        id,
        first,
        new,
        region: None,
        open: 0,
        failed: false,
        issued: false,
        name,
        found,
        landed: BTreeMap::new(),
        asked: Instant::now(),
    });
}

/// A handle for `range`, its first change open until [`issued`]. Never 0.
pub fn hand_out(range: &Range) -> u64 {
    let _t = timed(Spot::hand_out);
    HANDED.fetch_add(1, Relaxed);
    let key = desc_key(&range.desc);
    let shape = shape_of(
        &key,
        (range.kind == Kind::Whole && range.shifted).then_some(range.first),
    )
    .map(Arc::new);
    if shape.is_none() {
        let (texinfo, class) = (range.texinfo, range.class);
        premise(Premise::Place, || {
            format!(
                "no host description of texinfo {texinfo:#x}'s (class {class:#x}) {key:x?}: its levels are not uploaded"
            )
        });
    }
    let mips = shape.as_ref().map_or(0, |s| s.td.mips);
    let mut record = Record {
        range: *range,
        key,
        shape,
        shown: None,
        vk: None,
        target: range.first,
        changes: VecDeque::new(),
        next_change: 0,
        ready: VecDeque::new(),
        busy: false,
        begun: false,
        cpu_image: None,
        loaded: None,
        successor: 0,
        predecessor: 0,
    };
    with_mips(|m| {
        open_change(
            &mut m.store,
            &mut record,
            range.first,
            (range.first, mips.max(range.first)),
        );
        let handle = insert(m, record);
        // Immediate show of store-found image on a brand-new handle:
        // no descriptor slot names `handle` yet, so no view-gate is needed and
        // create_texture's first write_view + swap_levels never hit null/black.
        if let Ok(r) = record_in(&mut m.entries, handle)
            && r.vk.is_none()
            && r.shown.is_none()
            && let Some(c) = r.changes.front_mut()
            && let Some(image) = c.found.clone()
        {
            let name = c.name.take();
            let first = c.first;
            let vk = handle_texture(TexKey::Handle(handle), image.clone());
            super::global().handle_insert(TexKey::Handle(handle), &vk);
            r.vk = Some(vk);
            r.shown = Some(Shown {
                first,
                image,
                name,
                whole: true,
            });
            SHOWS.fetch_add(1, Relaxed);
            FOUND_IMMEDIATE.fetch_add(1, Relaxed);
        }
        handle
    })
}

/// The in-place handle's level set becomes the levels from `first` on.
pub fn set_levels(handle: u64, first: u32) {
    with_mips(|m| {
        let Mips { entries, store, .. } = m;
        let r = match record_in(entries, handle) {
            Ok(r) if r.loaded.is_none() => r,
            Ok(_) => {
                return premise(Premise::OtherKind, || {
                    format!("set_levels({handle:#x}, {first}) of a loaded handle")
                });
            }
            Err(kind) => return premise(kind, || format!("set_levels({handle:#x}, {first})")),
        };
        let before = r.target;
        open_change(store, r, first, (first, before.max(first)));
    });
}

/// Whether the front end makes the storage reads of the handle's open
/// change: not for one whose image was found in the store.
pub fn wants_reads(handle: u64) -> bool {
    with_mips_ref(|m| match mip_record_ref(m, handle) {
        Ok(r) => !r
            .changes
            .back()
            .is_some_and(|c| !c.issued && c.found.is_some()),
        Err(_) => true,
    })
}

/// The front end made no read of `len` bytes for a change answered from
/// the store.
pub fn not_read(len: u64) {
    READS_SAVED.fetch_add(1, Relaxed);
    READ_BYTES_SAVED.fetch_add(len, Relaxed);
}

/// Bytes of a handle's region: the range's image, at least the layouts'.
fn region_len(r: &Record) -> usize {
    let layout = r.shape.as_ref().map_or(0, |s| {
        let full = s.layout.as_ref().map_or(0, |l| l.size);
        let shifted = s.shifted.as_ref().map_or(0, |(l, _)| l.size);
        let source = s.td.source.as_ref().map_or(0, |src| {
            src.subresources
                .iter()
                .map(|&(o, l)| o + l)
                .max()
                .unwrap_or(0)
        });
        full.max(shifted).max(source)
    });
    r.range.size.max(layout) as usize
}

/// The destination of one read of the handle's open change: memory of ours
/// for the bytes the title's memory held from `offset` (from the value of
/// the memory field) on. Never null: for a handle not known, or with no
/// change open, the bytes land in memory of their own and are dropped.
pub fn read_into(handle: u64, offset: u64, len: u64) -> *mut u8 {
    let _t = timed(Spot::read_into);
    if len == 0 {
        return std::ptr::NonNull::<u8>::dangling().as_ptr();
    }
    READS.fetch_add(1, Relaxed);
    READ_BYTES.fetch_add(len, Relaxed);
    if !split() {
        // As run 2002: the region made and the read entered under the
        // records' lock.
        return with_mips(|m| {
            let target = match read_target(m, handle, offset, len, None) {
                Target::Make(size, id) => {
                    let made = Memory::new(size);
                    match read_target(m, handle, offset, len, Some((id, made))) {
                        Target::Have(mem, id) => Some((mem, id)),
                        _ => None,
                    }
                }
                Target::Have(mem, id) => Some((mem, id)),
                Target::Nothing => None,
            };
            enter_read(handle, offset, len, target)
        });
    }
    let target = match with_mips(|m| read_target(m, handle, offset, len, None)) {
        Target::Have(mem, id) => Some((mem, id)),
        Target::Nothing => None,
        // The region made outside the lock (a miss of the pool commits
        // fresh memory), then given to the change if it still has none.
        Target::Make(size, id) => {
            let made = Memory::new(size);
            match with_mips(|m| read_target(m, handle, offset, len, Some((id, made)))) {
                Target::Have(mem, id) => Some((mem, id)),
                _ => None,
            }
        }
    };
    enter_read(handle, offset, len, target)
}

/// Where a read lands ([`read_target`]).
enum Target {
    /// The open change's region and the change.
    Have(Arc<Memory>, u64),
    /// The open change (by id) has no region yet: one of this size first.
    Make(usize, u64),
    /// Nowhere of a change (said): memory of its own.
    Nothing,
}

/// The open change of `handle` that a read of `[offset, offset + len)` goes
/// into, counted open (once it has a region; `made` is the region made for
/// change `id`, given to it if it still has none).
fn read_target(
    m: &mut Mips,
    handle: u64,
    offset: u64,
    len: u64,
    made: Option<(u64, Option<Arc<Memory>>)>,
) -> Target {
    let r = match record_in(&mut m.entries, handle) {
        Err(kind) => {
            premise(kind, || {
                format!("read_into({handle:#x}, {offset:#x}, {len:#x})")
            });
            return Target::Nothing;
        }
        Ok(r) if r.loaded.is_some() => {
            premise(Premise::OtherKind, || {
                format!("read_into({handle:#x}) of a loaded handle")
            });
            return Target::Nothing;
        }
        Ok(r) => r,
    };
    let size = region_len(r);
    if made.is_none() && offset.saturating_add(len) > size as u64 {
        premise(Premise::Place, || {
            format!(
                "a read {offset:#x}+{len:#x} of handle {handle:#x} runs past its range of {size:#x} bytes"
            )
        });
    }
    let c = match r.changes.back_mut().filter(|c| !c.issued) {
        Some(c) if c.found.is_some() => {
            premise(Premise::NoChange, || {
                format!("read_into({handle:#x}) of a change answered from the store")
            });
            return Target::Nothing;
        }
        Some(c) => c,
        None => {
            premise(Premise::NoChange, || {
                format!("read_into({handle:#x}, {offset:#x}, {len:#x}) with no change open")
            });
            return Target::Nothing;
        }
    };
    match made {
        None if c.region.is_none() => return Target::Make(size.max((offset + len) as usize), c.id),
        None => {}
        Some((id, made)) => {
            if c.id != id {
                premise(Premise::NoChange, || {
                    format!(
                        "read_into({handle:#x}, {offset:#x}, {len:#x}): its change was issued while its region was made"
                    )
                });
                return Target::Nothing;
            }
            if c.region.is_none() {
                c.region = made;
            }
        }
    }
    match c.region.clone() {
        Some(mem) if (offset + len) as usize <= mem.len => {
            c.open += 1;
            Target::Have(mem, c.id)
        }
        _ => {
            premise(Premise::Place, || {
                format!("read_into({handle:#x}, {offset:#x}, {len:#x}): no region for it")
            });
            Target::Nothing
        }
    }
}

/// The read enters the landing index (its region's entry, made at its first
/// read); its destination is returned. No target: a region of its own whose
/// bytes nothing takes.
fn enter_read(handle: u64, offset: u64, len: u64, target: Option<(Arc<Memory>, u64)>) -> *mut u8 {
    let (mem, change, from) = match target {
        Some((mem, change)) => (mem, change, offset as usize),
        None => match Memory::new(len as usize) {
            Some(mem) => (mem, u64::MAX, 0),
            None => return std::ptr::NonNull::<u8>::dangling().as_ptr(),
        },
    };
    let at = mem.at + from;
    let mut regions = lock_landings();
    let l = regions.entry(mem.at).or_insert_with(|| {
        REGIONS.fetch_add(1, Relaxed);
        Landing {
            memory: mem.clone(),
            handle,
            change,
            reads: Vec::new(),
            landed: BTreeMap::new(),
            failed: false,
        }
    });
    l.reads.push((from, from + len as usize, false));
    drop(regions);
    at as *mut u8
}

/// Every read of the handle's open change has been asked for: the change is
/// complete when they have all landed, at once if there is none.
pub fn issued(handle: u64) {
    with_mips(|m| {
        let Mips {
            entries,
            store,
            work,
            ..
        } = m;
        let r = match record_in(entries, handle) {
            Ok(r) if r.loaded.is_none() => r,
            Ok(_) => {
                return premise(Premise::OtherKind, || {
                    format!("issued({handle:#x}) of a loaded handle")
                });
            }
            Err(kind) => return premise(kind, || format!("issued({handle:#x})")),
        };
        match r.changes.iter_mut().rev().find(|c| !c.issued) {
            Some(c) => c.issued = true,
            None => {
                return premise(Premise::NoChange, || {
                    format!("issued({handle:#x}) with no change open")
                });
            }
        }
        advance(store, work, handle, r);
    });
    wake();
}

/// Whether a read into the handle is still to land.
pub fn reads_pending(handle: u64) -> bool {
    with_mips_ref(|m| match mip_record_ref(m, handle) {
        Ok(r) => r.changes.iter().any(|c| c.open > 0),
        Err(kind) => {
            premise(kind, || format!("reads_pending({handle:#x})"));
            false
        }
    })
}

/// `VICTORY_VK_MIPS_SUCCEED` (on; `=0`: a new handle shows nothing until
/// the worker shows its own first image, as before).
fn succeed_on() -> bool {
    crate::toggled!("VICTORY_VK_MIPS_SUCCEED", on)
}

/// The title's texture moves from handle `old` to handle `new` (the swap-in
/// of a job's levels, before its memory field names `new`). Until the
/// worker shows `new`'s own first image, `new` shows `old`'s: the view the
/// title writes next names `new`, and with no texture at `new` its slot was
/// a null for the ~16 ms until `finish` re-pointed it (the one-frame black
/// textures of mip promotion).
///
/// Only between handles of one description (same key and texinfo): both
/// images are of the same full texture (`Shape::td`), so the worker's copy
/// of kept levels from the shown image into `new`'s next one (residency
/// `record_batch` uses the old image's extents for both) stays in range,
/// and a view's levels clamp to what the lent image holds
/// (`vkdesc::resident`). The lent image is shown under no store name, so
/// `new` never releases a store hold it did not take; `finish` replaces it
/// as any shown image (the swap branch: `new` has a texture).
pub fn succeed(old: u64, new: u64) {
    succeed_with(succeed_on(), handoff_on(), old, new);
}

/// `VICTORY_VK_MIPS_FORGET_HANDOFF` (on; `=0`: a released handle's slots
/// are nulled even when its successor has a texture, as before; the
/// successors are still counted).
fn handoff_on() -> bool {
    crate::toggled!("VICTORY_VK_MIPS_FORGET_HANDOFF", on)
}

/// W40-1: why [`succeed_with`] lent nothing (totals): `old` or `new` is no
/// live mip record, `old` shows no image, `new` has a texture or an image,
/// another key, another texinfo.
static INHERIT_NO: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const INHERIT_STALE: usize = 0;
const INHERIT_OLD_UNSHOWN: usize = 1;
const INHERIT_NEW_HAS_VK: usize = 2;
const INHERIT_KEY_MISMATCH: usize = 3;
const INHERIT_TEXINFO_MISMATCH: usize = 4;

/// [`INHERIT_NO`], for the 10 s line.
fn inherit_refusals() -> String {
    let n: [u64; 5] = std::array::from_fn(|i| INHERIT_NO[i].load(Relaxed));
    format!(
        "stale:{},old_unshown:{},new_has_vk:{},key_mismatch:{},texinfo_mismatch:{}",
        n[INHERIT_STALE],
        n[INHERIT_OLD_UNSHOWN],
        n[INHERIT_NEW_HAS_VK],
        n[INHERIT_KEY_MISMATCH],
        n[INHERIT_TEXINFO_MISMATCH]
    )
}

/// W40-1 totals of [`release`]'s hand-off: releases of a handle with a
/// successor; of those, successors live with a texture; hand-offs done;
/// slots handed on; slots nulled (the successor went meanwhile).
static FORGET_SUCCESSOR: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

fn forget_successor_line() -> String {
    let n: [u64; 5] = std::array::from_fn(|i| FORGET_SUCCESSOR[i].load(Relaxed));
    format!(
        "with:{},heir_vk:{},handed:{},slots:{},nulled:{}",
        n[0], n[1], n[2], n[3], n[4]
    )
}

/// [`succeed`] with its switch given; whether `new` took `old`'s image.
#[cfg(test)]
fn inherit_if(on: bool, old: u64, new: u64) -> bool {
    succeed_with(on, false, old, new)
}

/// [`succeed`] with its switches given: with `lend`, `new` takes `old`'s
/// image if it can (whether it did is returned; why not is counted in
/// [`INHERIT_NO`]); with `link`, `old` names `new` as its successor (same
/// key and texinfo only) for [`release`]'s hand-off.
fn succeed_with(lend: bool, link: bool, old: u64, new: u64) -> bool {
    if !(lend || link) || old == 0 || new == 0 || old == new {
        return false;
    }
    // Lock order as `finish`'s first image: the records, then the table.
    let took = with_mips(|m| {
        let (key, texinfo, shown) = {
            let Ok(o) = mip_record_ref(m, old) else {
                INHERIT_NO[INHERIT_STALE].fetch_add(1, Relaxed);
                return false;
            };
            (
                o.key,
                o.range.texinfo,
                o.shown.as_ref().map(|s| (s.first, s.image.clone())),
            )
        };
        let Ok(n) = mip_record(m, new) else {
            INHERIT_NO[INHERIT_STALE].fetch_add(1, Relaxed);
            return false;
        };
        let has_vk = n.vk.is_some() || n.shown.is_some();
        let (same_key, same_texinfo) = (n.key == key, n.range.texinfo == texinfo);
        // The old order of the checks: the first that fails is counted.
        let refused = if shown.is_none() {
            Some(INHERIT_OLD_UNSHOWN)
        } else if has_vk {
            Some(INHERIT_NEW_HAS_VK)
        } else if !same_key {
            Some(INHERIT_KEY_MISMATCH)
        } else if !same_texinfo {
            Some(INHERIT_TEXINFO_MISMATCH)
        } else {
            None
        };
        let took = match (lend, refused, shown) {
            (true, None, Some((first, image))) => {
                let vk = handle_texture(TexKey::Handle(new), image.clone());
                super::global().handle_insert(TexKey::Handle(new), &vk);
                n.vk = Some(vk);
                n.shown = Some(Shown {
                    first,
                    image,
                    name: None,
                    whole: false,
                });
                true
            }
            (true, Some(why), _) => {
                INHERIT_NO[why].fetch_add(1, Relaxed);
                false
            }
            _ => false,
        };
        if link && same_key && same_texinfo {
            n.predecessor = old;
            if let Ok(o) = mip_record(m, old) {
                o.successor = new;
            }
        }
        took
    });
    if took {
        INHERITED.fetch_add(1, Relaxed);
    }
    took
}

/// Whether `old` is a mip-promotion predecessor of `new` (up to 2 hops),
/// checked by `vkdesc`'s w20a guard on young views so replacing `Handle(old)`
/// with `Handle(new)` on a live slot defers the young view instead of
/// overwriting a slot in-flight command buffers are sampling.
pub(crate) fn is_predecessor(old: u64, new: u64) -> bool {
    if old == 0 || new == 0 || old == new {
        return false;
    }
    with_mips_ref(|m| {
        let Ok(n) = mip_record_ref(m, new) else {
            return false;
        };
        let p = n.predecessor;
        if p == old {
            return true;
        }
        p != 0 && mip_record_ref(m, p).is_ok_and(|r| r.predecessor == old)
    })
}

/// Counts `swap_levels` calls whose handle still has no shown `VkTexture`.
pub(crate) fn note_swap_unshown(handle: u64) {
    if handle == 0 || !is_handle(handle) {
        return;
    }
    if super::global().lookup(&TexKey::Handle(handle)).is_none() {
        SWAP_UNSHOWN.fetch_add(1, Relaxed);
    }
}

/// The successor [`release`] hands `handle`'s slots to: its handle and
/// texture, if it is a live mip record with one (or if `old` has a shown
/// image that can be lent to `next` right before `old` leaves).
fn heir(m: &mut Mips, handle: u64) -> Option<(u64, Arc<VkTexture>)> {
    let (next, key, texinfo, shown) = {
        let o = mip_record_ref(m, handle).ok()?;
        (
            o.successor,
            o.key,
            o.range.texinfo,
            o.shown.as_ref().map(|s| (s.first, s.image.clone())),
        )
    };
    if next == 0 {
        return None;
    }
    FORGET_SUCCESSOR[0].fetch_add(1, Relaxed);
    let n = mip_record(m, next).ok()?;
    if let Some(vk) = n.vk.clone() {
        FORGET_SUCCESSOR[1].fetch_add(1, Relaxed);
        return Some((next, vk));
    }
    if succeed_on()
        && n.shown.is_none()
        && n.key == key
        && n.range.texinfo == texinfo
        && let Some((first, image)) = shown
    {
        let vk = handle_texture(TexKey::Handle(next), image.clone());
        super::global().handle_insert(TexKey::Handle(next), &vk);
        n.vk = Some(vk.clone());
        n.shown = Some(Shown {
            first,
            image,
            name: None,
            whole: false,
        });
        INHERITED.fetch_add(1, Relaxed);
        FORGET_SUCCESSOR[1].fetch_add(1, Relaxed);
        return Some((next, vk));
    }
    None
}

/// The handle is the title's no longer: its record goes, its texture leaves
/// the table and its slots are nulled; its images retire once no list or
/// store holds them. Regions with reads to land stay until they land.
pub fn release(handle: u64) {
    let freed = with_mips(|m| {
        match mip_record(m, handle) {
            Ok(r) => {
                if r.changes.iter().any(|c| c.open > 0) {
                    premise(Premise::Unlanded, || {
                        format!(
                            "handle {handle:#x} released with reads still to land (dropped as they land)"
                        )
                    });
                }
            }
            Err(kind) => {
                premise(kind, || format!("release({handle:#x})"));
                return None;
            }
        }
        RELEASED.fetch_add(1, Relaxed);
        let heir = heir(m, handle);
        let r = free(m, handle)?;
        unlist(handle, &r);
        Some((r, heir))
    });
    if let Some((r, heir)) = freed {
        match heir {
            Some((next, vk)) if handoff_on() => let_go_to(handle, r, next, &vk),
            _ => let_go(handle, r),
        }
    }
}

/// [`let_go`], but the slots naming `handle` are handed to its successor
/// `next` (of texture `vk`) instead of nulled ([`crate::vkdesc::forget_key_to`]).
fn let_go_to(handle: u64, r: Record, next: u64, vk: &Arc<VkTexture>) {
    let _t = timed(Spot::let_go);
    let (handed, nulled) =
        crate::vkdesc::forget_key_to(TexKey::Handle(handle), TexKey::Handle(next), vk);
    FORGET_SUCCESSOR[2].fetch_add(1, Relaxed);
    FORGET_SUCCESSOR[3].fetch_add(handed, Relaxed);
    FORGET_SUCCESSOR[4].fetch_add(nulled, Relaxed);
    crate::descriptor::handle_gone(handle);
    drop(r);
    super::global().drain_dead();
}

/// Completes `r`'s changes that are complete, oldest first, each only once
/// the one before it is: each becomes a [`Done`] for the worker.
fn advance(store: &mut Store, work: &mut VecDeque<u64>, handle: u64, r: &mut Record) {
    let mut any = false;
    while r.changes.front().is_some_and(|c| c.issued && c.open == 0) {
        let Some(c) = r.changes.pop_front() else {
            break;
        };
        if let Some(d) = complete(store, handle, r, c) {
            r.ready.push_back(d);
            any = true;
        }
    }
    if any && !r.busy {
        work.push_back(handle);
    }
}

/// What the worker does for a complete change: the subresources of its new
/// levels whose bytes landed whole.
fn complete(store: &mut Store, handle: u64, r: &mut Record, c: Change) -> Option<Done> {
    let Some(shape) = r.shape.clone() else {
        if let (Some(name), Some(image)) = (c.name, &c.found) {
            store.release(name, image);
        }
        return None;
    };
    if let Some(found) = &c.found {
        // Already shown immediately at `hand_out`: its store hold moved into
        // `r.shown.name`, so skip the redundant worker job + gate wait.
        if c.name.is_none()
            && r.shown
                .as_ref()
                .is_some_and(|s| Arc::ptr_eq(&s.image, found))
        {
            return None;
        }
        return Some(Done {
            id: c.id,
            asked: c.asked,
            completed: Instant::now(),
            first: c.first,
            new: c.new,
            region: None,
            upload: Vec::new(),
            missing: 0,
            found: c.found,
            name: c.name,
            tries: 0,
        });
    }
    let (mips, slices) = levels_slices(&shape);
    // Where each title subresource's bytes are in the region.
    let at = |sub: u32| -> Option<(u64, u64)> {
        match (&shape.shifted, r.range.shifted) {
            (Some((_, subs)), true) => {
                let (slice, level) = (sub / mips, sub % mips);
                let first = r.range.first;
                let shifted_mips = mips.checked_sub(first)?;
                subs.get((slice * shifted_mips + level.checked_sub(first)?) as usize)
                    .copied()
            }
            (None, true) if r.range.first > 0 => None,
            _ => shape
                .td
                .source
                .as_ref()?
                .subresources
                .get(sub as usize)
                .copied(),
        }
    };
    let mut upload = Vec::new();
    let mut missing = 0;
    for level in c.new.0..c.new.1.min(mips) {
        for slice in 0..slices {
            let sub = slice * mips + level;
            let ok = !c.failed
                && c.region.as_ref().is_some_and(|mem| {
                    at(sub).is_some_and(|(o, l)| {
                        l > 0
                            && (o + l) as usize <= mem.len
                            && covers(&c.landed, o as usize, (o + l) as usize)
                    })
                });
            if ok {
                upload.push(sub);
            } else {
                missing += 1;
            }
        }
    }
    if missing > 0 {
        let (new, failed) = (c.new, c.failed);
        premise(
            if failed {
                Premise::Unlanded
            } else {
                Premise::Place
            },
            || {
                format!(
                    "handle {handle:#x}: {missing} pieces of levels {}..{} it brings landed in no read whole{}: not uploaded",
                    new.0,
                    new.1,
                    if failed { " (a read failed)" } else { "" }
                )
            },
        );
    }
    // The levels it holds already, with nothing brought: no change.
    if c.new.0 == c.new.1 && r.shown.as_ref().is_some_and(|s| s.first == c.first) {
        return None;
    }
    Some(Done {
        id: c.id,
        asked: c.asked,
        completed: Instant::now(),
        first: c.first,
        new: c.new,
        region: c.region,
        upload,
        missing,
        found: None,
        name: c.name,
        tries: 0,
    })
}

// ---- landing ------------------------------------------------------------------

/// Whether any region waits for bytes (DirectStorage asks before [`landed`]).
pub(crate) fn regions_live() -> bool {
    REGIONS.load(Relaxed) != 0
}

/// A storage request into `[at, at + len)` ended, `ok` or failed
/// (DirectStorage, on its worker, before the request's status entry is
/// written; also for a request dropped unrun). If it lies in a region, its
/// bytes have landed: a read whose bytes all have is done, and the changes
/// that completes go to the worker, so a change is complete before the
/// title's poll can see its reads done.
pub(crate) fn landed(at: usize, len: usize, ok: bool) {
    if len == 0 || REGIONS.load(Relaxed) == 0 {
        return;
    }
    let _t = timed(Spot::landed);
    let woke = if split() {
        // The index alone, then (a read done) the records: a completion
        // that ends no read takes only the index's lock.
        let (done, gone) = {
            let mut regions = lock_landings();
            land(&mut regions, at, len, ok)
        };
        // A region whose reads all landed may hold its memory's last
        // reference: let go outside both locks.
        drop(gone);
        done.is_some_and(|d| with_mips(|m| apply(m, d)))
    } else {
        // As run 2002: all of it under the records' lock.
        with_mips(|m| {
            let (done, gone) = {
                let mut regions = lock_landings();
                land(&mut regions, at, len, ok)
            };
            drop(gone);
            done.is_some_and(|d| apply(m, d))
        })
    };
    if woke {
        wake();
    }
}

/// Reads that a completion ended, for their change ([`apply`]).
struct Landed {
    handle: u64,
    change: u64,
    done: u32,
    failed: bool,
    /// What of the region has landed so far.
    ranges: BTreeMap<usize, usize>,
}

/// A completion into `[at, at + len)` in the landing index: the reads it
/// ended (none: nothing more to do), and the region's entry if every read
/// of it has landed (out of the index).
fn land(
    regions: &mut BTreeMap<usize, Landing>,
    at: usize,
    len: usize,
    ok: bool,
) -> (Option<Landed>, Option<Landing>) {
    let Some((&start, l)) = regions.range_mut(..=at).next_back() else {
        return (None, None);
    };
    if at >= start + l.memory.len {
        return (None, None);
    }
    let from = at - start;
    let to = (from + len).min(l.memory.len);
    if from + len > l.memory.len {
        let handle = l.handle;
        premise(Premise::Outside, || {
            format!(
                "a request of {len:#x} bytes at {from:#x} of handle {handle:#x}'s region runs past it"
            )
        });
    }
    if cover(&mut l.landed, from, to) {
        let handle = l.handle;
        premise(Premise::Outside, || {
            format!(
                "a request into handle {handle:#x}'s region brings bytes that had landed (counted once)"
            )
        });
    }
    l.failed |= !ok;
    let mut done = 0u32;
    for read in l.reads.iter_mut().filter(|r| !r.2) {
        if covers(&l.landed, read.0, read.1) {
            read.2 = true;
            done += 1;
        }
    }
    if done == 0 {
        return (None, None);
    }
    let (handle, change, failed) = (l.handle, l.change, l.failed);
    let all = l.reads.iter().all(|r| r.2);
    let ranges = if change == u64::MAX {
        BTreeMap::new()
    } else if all {
        std::mem::take(&mut l.landed)
    } else {
        l.landed.clone()
    };
    let gone = all.then(|| {
        REGIONS.fetch_sub(1, Relaxed);
        regions.remove(&start)
    });
    let landed = (change != u64::MAX).then_some(Landed {
        handle,
        change,
        done,
        failed,
        ranges,
    });
    (landed, gone.flatten())
}

/// The ended reads count for their change (in any order: what landed only
/// adds up, and the count only falls), and the changes that completes go to
/// the worker; whether any did.
fn apply(m: &mut Mips, d: Landed) -> bool {
    let Mips {
        entries,
        store,
        work,
        ..
    } = m;
    let handle = d.handle;
    let Ok(r) = record_in(entries, handle) else {
        return false;
    };
    let Some(c) = r.changes.iter_mut().find(|c| c.id == d.change) else {
        return false;
    };
    c.open = c.open.saturating_sub(d.done);
    c.failed |= d.failed;
    // (A change's region may have had an index entry before this one, for
    // reads that landed before the next was asked: what each brought adds
    // up.)
    for (s, e) in d.ranges {
        cover(&mut c.landed, s, e);
    }
    if d.failed {
        premise(Premise::Unlanded, || {
            format!("a read into handle {handle:#x}'s region failed: its levels are not uploaded")
        });
    }
    advance(store, work, handle, r);
    true
}

// ---- views and objects --------------------------------------------------------

/// The title's view write for a texture whose memory field is a handle: the
/// arguments of device method 0x230 as the title's view writer built them
/// (the handle where the address was: words 10 and 11), and the slot. Waits
/// a little for the handle's image if a complete change of it is with the
/// worker, then records the view as the device would.
///
/// # Safety
/// `resource` and `desc` are readable for the call; `slot` is a descriptor
/// slot the title owns, or 0.
pub unsafe fn view(resource: *const [u32; 14], desc: *const [u32; 16], slot: u64) {
    let _t = timed(Spot::view);
    if resource.is_null() || desc.is_null() {
        premise(Premise::Unknown, || {
            "a view of a handle with no description".into()
        });
        return;
    }
    VIEWS.fetch_add(1, Relaxed);
    // SAFETY: the caller's descriptions.
    let (words, view_words) = unsafe { (resource.read_unaligned(), desc.read_unaligned()) };
    let handle = u64::from(view_words[10]) | u64::from(view_words[11]) << 32;
    let _known = with_mips_ref(|m| match record_ref(m, handle) {
        Err(kind) => {
            premise(kind, || format!("a view of {handle:#x} at slot {slot:#x}"));
            false
        }
        Ok(r) => {
            if desc_key(&words) != r.key {
                let (texinfo, key) = (r.range.texinfo, r.key);
                premise(Premise::OtherDesc, || {
                    format!(
                        "a view of handle {handle:#x} (texinfo {texinfo:#x}) with description {words:x?}, not the \
                         handle's {key:x?}"
                    )
                });
            }
            true
        }
    });
    if slot != 0 {
        crate::descriptor::create_placed_srv(std::ptr::null_mut(), resource, desc, slot);
    }
}

/// The texture of `handle`; none for a handle with no image yet, whose
/// slots are null until it gets one (the worker's `finish` re-points the
/// handle's key, which fills the slots that waited). Never waits, as LARP's
/// layer never does at a use: run 1997 waited 4-50 ms per use of a handle
/// the worker had not shown yet and drew at 0 fps (118 s of waits in 3
/// minutes).
pub(crate) fn texture(handle: u64) -> Option<Arc<VkTexture>> {
    let _t = timed(Spot::texture);
    if let Some(t) = super::global().lookup(&TexKey::Handle(handle)) {
        return Some(t);
    }
    let vk = with_mips_ref(|m| record_ref(m, handle).ok().and_then(|r| r.vk.clone()));
    if vk.is_none() {
        NULLS.fetch_add(1, Relaxed);
    }
    vk
}

/// The answer to a resource object asked for at a handle (device 0x428).
pub(crate) enum AtHandle {
    /// A mip handle, or one not known: success with no object.
    Mip,
    /// A loaded handle: an object that names it until its last Release
    /// ([`object_gone`]).
    Loaded,
}

/// An object of description `words` asked for at `handle`.
pub(crate) fn object_asked(handle: u64, words: &[u32; 14]) -> AtHandle {
    with_mips(|m| {
        let r = match record(m, handle) {
            Ok(r) => r,
            Err(kind) => {
                premise(kind, || {
                    format!("a resource object asked for at {handle:#x}")
                });
                return AtHandle::Mip;
            }
        };
        let key = r.key;
        let texinfo = r.range.texinfo;
        let Some(l) = r.loaded.as_mut() else {
            return AtHandle::Mip;
        };
        let mut asked = desc_key(words);
        if asked[11] == 0 {
            asked[11] = key[11];
        }
        if asked != key {
            premise(Premise::OtherDesc, || {
                format!(
                    "a resource object asked for at loaded handle {handle:#x} (texture {texinfo:#x}) with description \
                     {words:x?}, not the handle's {key:x?}"
                )
            });
        }
        l.objects += 1;
        OBJECTS.fetch_add(1, Relaxed);
        AtHandle::Loaded
    })
}

/// The object at loaded handle `handle` is gone: it names the handle no
/// more.
pub(crate) fn object_gone(handle: u64) {
    let freed = with_mips(|m| {
        let r = record(m, handle).ok()?;
        let l = r.loaded.as_mut()?;
        l.objects = l.objects.saturating_sub(1);
        if !l.told || l.field || l.objects > 0 {
            return None;
        }
        RELEASED.fetch_add(1, Relaxed);
        let r = free(m, handle)?;
        unlist(handle, &r);
        Some(r)
    });
    if let Some(r) = freed {
        let_go(handle, r);
    }
}

// ---- the worker -------------------------------------------------------------

/// Starts the worker once.
fn worker() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let _ = std::thread::Builder::new()
            .name("vk-mips".into())
            .spawn(run_worker);
    });
}

/// A job of a round: one handle's front `Done`, and what its item needs.
struct Job {
    handle: u64,
    done: Done,
    shape: Arc<Shape>,
    old: Option<Arc<TexImage>>,
    id: TextureId,
    cpu_read: bool,
    shifted: bool,
    range_first: u32,
}

fn run_worker() {
    let mut last_line = Instant::now();
    loop {
        victory_mem::ceiling::helper(0);
        // Until work was queued (the flag: set after the queue, under the
        // records' lock, so none is missed), or the line is due.
        {
            let mut flag = WORK_FLAG.lock().unwrap_or_else(|e| e.into_inner());
            while !*flag && last_line.elapsed() < Duration::from_secs(10) {
                flag = WORK
                    .wait_timeout(flag, Duration::from_secs(2))
                    .unwrap_or_else(|e| e.into_inner())
                    .0;
            }
            *flag = false;
        }
        // W40-1: the pool's evicted blocks freed and its misses' classes
        // made ahead, here rather than on the title's threads.
        pool_service();
        let prio_on = prio::on();
        // H34: a round worth making while the finisher is busy.
        if prio_on {
            coalesce();
        }
        // H34: which handles go first when more wait than a round takes.
        let ranked = if prio_on { rank_queue() } else { None };
        // The round: every handle's front complete change, at most
        // ROUND_CAP (by [`prio::order`] when ranked, else first come).
        let jobs: Vec<Job> = with_mips(|m| take_round(m, prio_on, ranked.as_ref()));
        if last_line.elapsed() >= Duration::from_secs(10) {
            last_line = Instant::now();
            tracing::info!("{}", line());
            tracing::info!("{}", times_line());
            if latency::on() {
                tracing::info!("{}", latency::line());
            }
        }
        if jobs.is_empty() {
            continue;
        }
        round(jobs);
    }
}

/// The most jobs a round takes.
const ROUND_CAP: usize = 128;

/// H34 ([`prio`]): the queued handles' tiers, when more wait than a round
/// takes and the card (its residency policy's use stamps) is there: each
/// ready handle's [`prio::Cand`] by handle, and the frame now. Read under
/// the records' shared lock, the stamps after it (the policy's lock is
/// never taken under the records').
fn rank_queue() -> Option<(HashMap<u64, prio::Cand>, u32)> {
    /// A queued handle: its texture (if made), and its [`prio::Cand`]
    /// without the use stamp.
    type Snap = (u64, Option<TextureId>, prio::Cand);
    let snap: Vec<Snap> = with_mips_ref(|m| {
        if m.work.len() <= ROUND_CAP {
            return Vec::new();
        }
        m.work
            .iter()
            .filter_map(|&h| {
                let r = record_ref(m, h).ok()?;
                if r.busy {
                    return None;
                }
                let d = r.ready.front()?;
                let id = r.vk.as_ref().map(|v| v.texture_id());
                Some((
                    h,
                    id,
                    prio::Cand {
                        unshown: id.is_none(),
                        last_use: None,
                        completed: d.completed,
                        cur_first: r.shown.as_ref().map(|s| s.first),
                        target_first: d.first,
                    },
                ))
            })
            .collect()
    });
    if snap.len() <= ROUND_CAP {
        return None;
    }
    let card = super::global().card.get()?.clone();
    let ids: Vec<TextureId> = snap.iter().filter_map(|s| s.1).collect();
    let mut uses = card.policy().last_uses(&ids).into_iter();
    let now = card.frame();
    let (mut hot, mut stale, mut none) = (0, 0, 0);
    let ranks = snap
        .into_iter()
        .map(|(h, id, mut c)| {
            c.last_use = id.and_then(|_| uses.next().flatten());
            if id.is_some() {
                match c.last_use {
                    Some(f) if now.wrapping_sub(f) <= prio::HOT_FRAMES => hot += 1,
                    Some(_) => stale += 1,
                    None => none += 1,
                }
            }
            (h, c)
        })
        .collect();
    prio::note_uses(hot, stale, none);
    Some((ranks, now))
}

/// H34 ([`prio::wait_for`]): waits for more complete changes while the
/// finisher is busy and few wait, or for the finisher's room while its
/// channel is full. Woken by [`wake`] (work queued) and by the finisher at
/// each round's end.
fn coalesce() {
    let Some(pipe) = fast::finisher() else {
        return;
    };
    let start = Instant::now();
    let mut waited = false;
    let mut full = false;
    loop {
        let queued = with_mips_ref(|m| m.work.len());
        let flight = pipe.in_flight();
        let depth = fast::pipe_depth();
        let Some(left) = prio::wait_for(queued, flight, depth, start.elapsed()) else {
            break;
        };
        waited = true;
        full |= flight > depth;
        // The flag is left as it is: set, the next look takes the round.
        let flag = WORK_FLAG.lock().unwrap_or_else(|e| e.into_inner());
        let _ = WORK
            .wait_timeout(flag, left.min(Duration::from_millis(2)))
            .unwrap_or_else(|e| e.into_inner());
    }
    if waited {
        prio::note_coalesced(start.elapsed(), full);
    }
}

/// H34 ([`prio::superseded`]): drops every queued change of `handle` (not
/// busy) when its live successor asks for at least each one's levels, its
/// store holds given back; how many were dropped (0: none, all kept).
fn prune_superseded(m: &mut Mips, handle: u64) -> usize {
    let Ok(r) = record_ref(m, handle) else {
        return 0;
    };
    if r.busy || r.successor == 0 {
        return 0;
    }
    let succ = mip_record_ref(m, r.successor).ok().map(|s| s.target);
    if !prio::superseded(succ, r.ready.iter().map(|d| d.first)) {
        return 0;
    }
    let Ok(r) = record(m, handle) else {
        return 0;
    };
    let dropped: Vec<Done> = r.ready.drain(..).collect();
    for d in &dropped {
        if let (Some(name), Some(image)) = (d.name, &d.found) {
            m.store.release(name, image);
        }
    }
    dropped.len()
}

/// The round's jobs, taken from `m.work` (the rest stay queued, in order):
/// with `ranked`, those [`prio::order`] puts first; else first come. With
/// `prio_on`, a superseded handle's changes are dropped ([`prio::superseded`]).
fn take_round(
    m: &mut Mips,
    prio_on: bool,
    ranked: Option<&(HashMap<u64, prio::Cand>, u32)>,
) -> Vec<Job> {
    // The queue's live handles with a change to take, in order.
    let mut queue: Vec<u64> = Vec::with_capacity(m.work.len());
    let mut seen = std::collections::HashSet::with_capacity(m.work.len());
    while let Some(handle) = m.work.pop_front() {
        let Ok(r) = record_ref(m, handle) else {
            if prio_on {
                prio::note_gone_queued();
            }
            continue;
        };
        if r.ready.is_empty() {
            continue;
        }
        if r.busy {
            // Its `finish` queues it again.
            continue;
        }
        if prio_on && !seen.insert(handle) {
            continue;
        }
        if prio_on && r.successor != 0 {
            let n = prune_superseded(m, handle);
            prio::note_successor(n == 0);
            if n > 0 {
                prio::note_pruned(n);
                continue;
            }
        }
        queue.push(handle);
    }
    let take: Vec<usize> = match ranked {
        Some((ranks, now)) if queue.len() > ROUND_CAP => {
            let at = Instant::now();
            let cands: Vec<prio::Cand> = queue
                .iter()
                .map(|h| {
                    ranks.get(h).copied().unwrap_or_else(|| {
                        // Queued since the ranks were read: as new.
                        let r = record_ref(m, *h).ok();
                        prio::Cand {
                            unshown: r.is_some_and(|r| r.vk.is_none()),
                            last_use: None,
                            completed: at,
                            cur_first: r.and_then(|r| r.shown.as_ref().map(|s| s.first)),
                            target_first: r
                                .and_then(|r| r.ready.front().map(|d| d.first))
                                .unwrap_or(u32::MAX),
                        }
                    })
                })
                .collect();
            let o = prio::order(&cands, ROUND_CAP, *now, at);
            prio::note_order(&o);
            o.take
        }
        _ => (0..queue.len().min(ROUND_CAP)).collect(),
    };
    let mut jobs = Vec::with_capacity(take.len());
    let mut taken = take.iter().copied().peekable();
    for (i, &handle) in queue.iter().enumerate() {
        if taken.peek() != Some(&i) {
            m.work.push_back(handle);
            continue;
        }
        taken.next();
        let Ok(r) = record(m, handle) else { continue };
        if r.busy {
            // Queued twice and taken already this round.
            continue;
        }
        let Some(shape) = r.shape.clone() else {
            r.ready.clear();
            continue;
        };
        let Some(done) = r.ready.pop_front() else {
            continue;
        };
        r.busy = true;
        r.begun = false;
        let id =
            r.vk.as_ref()
                .map(|v| v.texture_id())
                .unwrap_or_else(|| TextureId(next_id()));
        jobs.push(Job {
            handle,
            done,
            old: r.shown.as_ref().map(|s| s.image.clone()),
            shape,
            id,
            cpu_read: r.range.cpu_read,
            shifted: r.range.shifted,
            range_first: r.range.first,
        });
    }
    latency::round(jobs.len(), ROUND_CAP, m.work.len());
    if !m.work.is_empty() {
        // More than a round's worth: the next round at once.
        *WORK_FLAG.lock().unwrap_or_else(|e| e.into_inner()) = true;
    }
    jobs
}

/// A fresh texture id (vk_tex's counter, never reused).
fn next_id() -> u32 {
    (super::global().next_id.fetch_add(1, Relaxed) + 1) as u32
}

/// One round: the images made, one item for all, its epoch waited for, then
/// each shown.
fn round(jobs: Vec<Job>) {
    // No card yet (the backend attaches it at its start): the jobs wait.
    let Some(card) = super::global().card.get().cloned() else {
        for j in jobs {
            requeue(j, false);
        }
        std::thread::sleep(Duration::from_millis(20));
        return;
    };
    let mut direct: Vec<(Job, Option<Arc<TexImage>>)> = Vec::new();
    let mut begun: Vec<Job> = Vec::new();
    let mut fakes: Vec<tex::Texture> = Vec::new();
    let mut preps: Vec<Prepared> = Vec::new();
    // vk-w16b: views this round made ahead of its re-points.
    let mut made = 0usize;
    let images_t = timed(Spot::worker_images);
    for mut j in jobs {
        if let Some(found) = j.done.found.clone() {
            direct.push((j, Some(found)));
            continue;
        }
        // A growth none of whose new levels landed whole: the handle keeps
        // showing what it shows (its view clamps to the levels held).
        if j.old.is_some() && j.done.new.0 < j.done.new.1 && j.done.upload.is_empty() {
            direct.push((j, None));
            continue;
        }
        // The source: the region, or for a shifted range its levels put
        // where the full layout has them.
        let source = match (&j.done.region, j.shifted && j.range_first > 0) {
            (Some(mem), true) => retile(&j, mem),
            (Some(mem), false) => Some(mem.clone()),
            (None, _) => None,
        };
        let mut td = j.shape.td.clone();
        if let (Some(src), Some(mem)) = (td.source.as_mut(), &source) {
            src.address = mem.at as u64;
        }
        if source.is_none() {
            j.done.upload.clear();
        }
        let first = {
            let req = j.done.first.min(td.mips.saturating_sub(1));
            if !j.cpu_read && !j.shifted {
                clamped_first(&td, req, mips_max_dim())
            } else {
                req
            }
        };
        if j.old.as_ref().is_some_and(|o| o.first_level == first) && j.done.upload.is_empty() {
            direct.push((j, None));
            continue;
        }
        let new = match card.handle_image(j.id, &td, first, false) {
            Ok(t) => t,
            Err(e) => {
                let handle = j.handle;
                premise(Premise::Card, || {
                    format!("no image for handle {handle:#x}: {e}")
                });
                direct.push((j, None));
                continue;
            }
        };
        // vk-w16b: the views the show's re-point writes, made now (no
        // texel is read through them before the item has run).
        made += views_first(&*card, j.handle, &new);
        // What the job's item reads from its old image: the levels the new
        // one keeps. With no old image, this one, which holds none (its
        // first level is past the last: no copy names it).
        let mut fake = placeholder();
        fake.id = j.id;
        fake.format = new.format;
        fake.desc = td.clone();
        fake.first_level = td.mips;
        let wanted = j.done.upload.clone();
        j.done.region = source;
        fakes.push(fake);
        preps.push(Prepared { new, wanted });
        begun.push(j);
    }
    drop(images_t);
    // The images found in the store: shown at once (they are whole and
    // their items ran before they were stored), once the lists in flight
    // when their views were made are done (vk-w16b: [`views_first`]).
    let mut found_made = 0usize;
    for (j, image) in &direct {
        if let Some(i) = image {
            found_made += views_first(&*card, j.handle, i);
        }
    }
    // H36 ([`fast::early_gate_on`]): the round's gate read here, right
    // after its views were made (sound: every list submitted before them is
    // before it), not when the finisher comes to the round; and the found
    // images whose views were made wait for it on the finisher, not here.
    let early = fast::early_gate_on() && fast::finisher().is_some();
    let gate = (early && made + found_made > 0).then(|| card.submitted());
    let mut gated: Vec<(Job, Arc<TexImage>)> = Vec::new();
    if found_made > 0 {
        if early {
            MIPS_GATE_WAITS.fetch_add(1, Relaxed);
            MIPS_LATE_VIEWS.fetch_add(found_made as u64, Relaxed);
            let mut rest = Vec::with_capacity(direct.len());
            for (j, image) in direct {
                match image {
                    Some(i) => gated.push((j, i)),
                    None => rest.push((j, None)),
                }
            }
            direct = rest;
        } else {
            let wait_t = timed(Spot::worker_wait);
            gate_wait(&*card, &direct_keys(&direct), found_made);
            drop(wait_t);
        }
    }
    let finish_t = timed(Spot::worker_finish);
    for (j, image) in direct {
        let image = image.map(|i| (i, true));
        finish(j.handle, image, j.done, None);
    }
    drop(finish_t);
    if begun.is_empty() && gated.is_empty() {
        return;
    }
    with_mips(|m| {
        for j in &begun {
            if let Ok(r) = record(m, j.handle) {
                r.begun = true;
            }
        }
    });
    let results = if begun.is_empty() {
        // Only found images to show once the gate is reached: no item.
        Vec::new()
    } else {
        let olds: Vec<Option<Arc<TexImage>>> = begun.iter().map(|j| j.old.clone()).collect();
        let items: Vec<(&tex::Texture, Prepared)> = olds
            .iter()
            .zip(fakes.iter())
            .zip(preps)
            .map(|((old, fake), p)| {
                let old: &tex::Texture = match old {
                    Some(o) => o,
                    None => fake,
                };
                (old, p)
            })
            .collect();
        ITEMS.fetch_add(1, Relaxed);
        let _t = timed(Spot::worker_begin);
        card.swaps_begin_mips(items)
    };
    drop(fakes);
    // The round's second half (the card's epoch, the views' gate, the shows)
    // runs on the finisher while this thread takes the next round
    // ([`fast`]); with `VICTORY_VK_MIPS_FAST_PROMOTE=0`, right here.
    let flight = InFlight {
        begun,
        results,
        made,
        gate,
        gated,
    };
    match fast::finisher() {
        Some(pipe) => {
            if let Some(back) = pipe.send(flight) {
                finish_round(back);
            }
        }
        None => finish_round(flight),
    }
}

/// A round whose item went out: its jobs, the item's results (one a job) and
/// the views made ahead of the re-points.
struct InFlight {
    begun: Vec<Job>,
    results: Vec<Result<Swap, String>>,
    made: usize,
    /// H36 ([`fast::early_gate_on`]): the gate read on the worker right
    /// after the round's views were made; `None`: read here (or no views).
    gate: Option<GpuEpoch>,
    /// H36: found images whose views the round made, shown once `gate` is
    /// reached (before the item's epoch).
    gated: Vec<(Job, Arc<TexImage>)>,
}

/// The round's second half: waits for the item's epoch (and the views' gate),
/// then shows each job's image. Jobs of a round are shown together, in the
/// order the rounds went out.
fn finish_round(flight: InFlight) {
    let InFlight {
        begun,
        results,
        made,
        gate: early,
        gated,
    } = flight;
    let Some(card) = super::global().card.get().cloned() else {
        // Not reachable (the first half ran with the card): shown as nothing.
        for j in begun.into_iter().chain(gated.into_iter().map(|g| g.0)) {
            finish(j.handle, None, j.done, None);
        }
        return;
    };
    if !gated.is_empty() {
        // H36: the found images first, at the gate read after their views.
        let wait_t = timed(Spot::worker_wait);
        if let Some(g) = early {
            wait_gate(&*card, g, gated.len());
        }
        // A slot that named one of them meanwhile may want a view made now
        // (as for the item's jobs below).
        let late: usize = gated
            .iter()
            .map(|(j, i)| views_first(&*card, j.handle, i))
            .sum();
        if late > 0 {
            let keys: Vec<u64> = gated.iter().map(|(j, _)| j.handle).collect();
            gate_wait(&*card, &keys, late);
        }
        drop(wait_t);
        let _finish_t = timed(Spot::worker_finish);
        for (j, image) in gated {
            finish(j.handle, Some((image, true)), j.done, None);
        }
    }
    if begun.is_empty() {
        return;
    }
    let wait_t = timed(Spot::worker_wait);
    // The latest epoch of the round: every image of it is written once the
    // card has reached it. vk-w16b: and, when the round made views for its
    // re-points, every list submitted before they were made is done
    // ([`views_first`]: read after them; no wait of its own). H36: read on
    // the worker right after the views (`early`), else here.
    let gate = (made > 0).then(|| {
        MIPS_VIEWS_GATED.fetch_add(begun.len() as u64, Relaxed);
        MIPS_VIEWS_MADE.fetch_add(made as u64, Relaxed);
        early.unwrap_or_else(|| card.submitted())
    });
    let until: Option<GpuEpoch> = results
        .iter()
        .flatten()
        .map(|s| s.e_copy)
        .chain(gate)
        .reduce(|a, b| a.max(&b));
    if let Some(e) = until {
        let start = Instant::now();
        while !card.wait_reached(e, 100_000_000) {
            if start.elapsed() > Duration::from_secs(10) {
                premise(Premise::Card, || {
                    "the card did not reach a mip item's epoch in 10 s: its images are shown anyway"
                        .into()
                });
                break;
            }
        }
    }
    drop(wait_t);
    // vk-w16b: a slot that named a handle while the round waited may want a
    // view made now; if so, one more gate before any of the shows.
    let late: usize = begun
        .iter()
        .zip(&results)
        .filter_map(|(j, r)| {
            r.as_ref()
                .ok()
                .map(|s| views_first(&*card, j.handle, &s.new))
        })
        .sum();
    if late > 0 {
        let wait_t = timed(Spot::worker_wait);
        let keys: Vec<u64> = begun.iter().map(|j| j.handle).collect();
        gate_wait(&*card, &keys, late);
        drop(wait_t);
    }
    let _finish_t = timed(Spot::worker_finish);
    for (j, result) in begun.into_iter().zip(results) {
        match result {
            Ok(swap) => {
                UPLOADED_SUBS.fetch_add(swap.uploaded.len() as u64, Relaxed);
                if !swap.not_done.is_empty() && j.done.tries < 8 {
                    // The ring was full: the item again, later.
                    RETRIES.fetch_add(1, Relaxed);
                    retire_now(swap.new);
                    requeue(j, true);
                    std::thread::sleep(Duration::from_millis(2));
                    continue;
                }
                let whole = swap.not_done.is_empty() && j.done.missing == 0;
                let cpu = (j.cpu_read && j.done.new.0 == 0)
                    .then(|| {
                        j.done
                            .region
                            .as_ref()
                            .and_then(|mem| level0_image(&j.shape, mem))
                    })
                    .flatten();
                let mut image = swap.new;
                image.desc.source = None;
                let image = TexImage::new(image, super::global().dead.clone());
                image.replace_later();
                finish(j.handle, Some((image, whole)), j.done, cpu);
            }
            Err(e) => {
                let (handle, change) = (j.handle, j.done.id);
                premise(Premise::Card, || {
                    format!("the item of handle {handle:#x}'s change {change} failed: {e}")
                });
                finish(j.handle, None, j.done, None);
            }
        }
    }
}

/// A texture to stand in a moved-out job (never used).
fn placeholder() -> tex::Texture {
    tex::Texture {
        id: TextureId(0),
        image: vk::Image::null(),
        format: vk::Format::UNDEFINED,
        desc: tex::TextureDesc {
            dxgi: 0,
            image_type: vk::ImageType::TYPE_2D,
            extent: vk::Extent3D::default(),
            mips: 1,
            layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            usage: vk::ImageUsageFlags::empty(),
            source: None,
        },
        place: victory_vk::mem::image_arena::ImagePlace {
            memory: vk::DeviceMemory::null(),
            offset: 0,
            size: 0,
            block: 0,
        },
        first_level: 0,
    }
}

// ---- views first (vk-w16b) ---------------------------------------------------

/// Jobs whose show's re-point waited for a gate read after its views were
/// made, and those views (the round's gate; no wait of its own beside the
/// item's epoch).
pub(crate) static MIPS_VIEWS_GATED: AtomicU64 = AtomicU64::new(0);
pub(crate) static MIPS_VIEWS_MADE: AtomicU64 = AtomicU64::new(0);
/// Waits on a gate of their own: views of found images, or views a slot
/// that named a handle during the round's wait needed (`late`), and the
/// views they covered.
pub(crate) static MIPS_GATE_WAITS: AtomicU64 = AtomicU64::new(0);
pub(crate) static MIPS_LATE_VIEWS: AtomicU64 = AtomicU64::new(0);
/// Gates the card did not reach in [`GATE_WAIT_MAX`] (the shows go ahead).
pub(crate) static MIPS_GATE_TIMEOUTS: AtomicU64 = AtomicU64::new(0);

/// The longest [`gate_wait`] waits (the item's wait has its own 10 s).
const GATE_WAIT_MAX: Duration = Duration::from_secs(10);

/// vk-w16b (runs 2047/2048/2060: device lost reading a 4 MiB arena block
/// freed 5 s after its last image; the mips worker re-points ~3k slots a
/// second): makes now every view the re-point of `handle`'s slots onto `t`
/// will write, and returns how many it made (0: each existed, or no slot
/// names the handle). On NVIDIA an image descriptor is an index into the
/// driver's texture-header pool, reused once its view is destroyed: a list
/// in flight that reads a slot just given a view made after the list was
/// submitted can read the index's previous header, a view of an image long
/// retired whose block may be freed (`vkdesc::prepare_views`). The show
/// re-points only once everything submitted before the views were made is
/// done. Off with `VICTORY_VK_SWAP_VIEWS_FIRST=0`.
pub(super) fn views_first(card: &dyn super::TexCard, handle: u64, t: &tex::Texture) -> usize {
    if !super::swap_views_first_on() {
        return 0;
    }
    card.prepare_views(
        super::TexKey::Handle(handle),
        t.image,
        &t.desc,
        t.first_level,
        false,
    )
}

/// The handles of the found images among `direct`.
fn direct_keys(direct: &[(Job, Option<Arc<TexImage>>)]) -> Vec<u64> {
    direct
        .iter()
        .filter(|(_, i)| i.is_some())
        .map(|(j, _)| j.handle)
        .collect()
}

/// Reads a gate after `made` views of the re-points of `handles` and waits
/// until the card has reached it (bounded).
pub(super) fn gate_wait(card: &dyn super::TexCard, handles: &[u64], made: usize) {
    MIPS_GATE_WAITS.fetch_add(1, Relaxed);
    MIPS_LATE_VIEWS.fetch_add(made as u64, Relaxed);
    let g = card.submitted();
    wait_gate(card, g, handles.len());
}

/// Waits until the card has reached gate `g` (read after the views of `n`
/// handles' re-points were made), bounded by [`GATE_WAIT_MAX`].
fn wait_gate(card: &dyn super::TexCard, g: GpuEpoch, n: usize) {
    let start = Instant::now();
    while !card.wait_reached(g, 100_000_000) {
        if start.elapsed() > GATE_WAIT_MAX {
            MIPS_GATE_TIMEOUTS.fetch_add(1, Relaxed);
            premise(Premise::Card, || {
                format!(
                    "the card did not reach the views' gate of {n} handles in 10 s: re-pointed anyway"
                )
            });
            break;
        }
    }
}

/// An image of ours no item names: to the dead queue as a replaced one.
fn retire_now(t: tex::Texture) {
    let image = TexImage::new(t, super::global().dead.clone());
    image.replace_later();
    drop(image);
}

/// The job's change goes back to the front of its handle's queue (`tried`:
/// its item ran and is to run again). Released meanwhile: a found image's
/// hold goes.
fn requeue(mut j: Job, tried: bool) {
    if tried {
        j.done.tries += 1;
    }
    with_mips(|m| {
        let Mips {
            entries,
            store,
            work,
            ..
        } = m;
        match record_in(entries, j.handle) {
            Ok(r) => {
                r.busy = false;
                r.begun = false;
                r.ready.push_front(j.done);
                work.push_back(j.handle);
            }
            Err(_) => {
                if let (Some(name), Some(found)) = (j.done.name, &j.done.found) {
                    store.release(name, found);
                }
            }
        }
    });
    wake();
}

/// A shifted range's levels detiled by the shifted layout and put back by
/// the full one into a region of their own.
fn retile(j: &Job, mem: &Arc<Memory>) -> Option<Arc<Memory>> {
    let (Some((shifted, _)), Some(full)) = (&j.shape.shifted, &j.shape.layout) else {
        return None;
    };
    let out = Memory::new(full.size as usize)?;
    let (mips, _) = levels_slices(&j.shape);
    let first = j.range_first;
    let eb = full.desc.element_bytes as usize;
    // SAFETY: every read into `mem` has landed (the change is complete) and
    // `out` is ours alone.
    let (src, dst) = unsafe { (mem.bytes(), out.bytes_mut()) };
    if src.len() < shifted.size as usize {
        return None;
    }
    for &sub in &j.done.upload {
        let (slice, level) = (sub / mips, sub % mips);
        let Some(m) = full.mips.get(level as usize) else {
            continue;
        };
        let row = m.width as usize * eb;
        let depth_pitch = row * m.height as usize;
        let mut linear = vec![0u8; depth_pitch * m.depth.max(1) as usize];
        let from = shifted.detile(src, level - first, slice, &mut linear, row, depth_pitch);
        let to = from.and_then(|()| full.tile(dst, level, slice, &linear, row, depth_pitch));
        if let Err(e) = to {
            let handle = j.handle;
            premise(Premise::Place, || {
                format!(
                    "handle {handle:#x}: level {level} of slice {slice} not put back from its shifted range: {e:?}"
                )
            });
        }
    }
    Some(out)
}

/// Level 0 of the range's image as a plain image, slices in order.
fn level0_image(shape: &Shape, mem: &Memory) -> Option<CpuImage> {
    let layout = shape.layout.as_ref()?;
    // SAFETY: every read into `mem` has landed.
    let bytes = unsafe { mem.bytes() };
    image_of(layout, bytes, 0)
}

/// Level `level` of a console image `bytes` (laid out by `layout`) as a
/// plain image: tight rows of elements, slices (or a volume's depth) in
/// order.
fn image_of(
    layout: &victory_formats::texture::Layout,
    bytes: &[u8],
    level: u32,
) -> Option<CpuImage> {
    let m = layout.mips.get(level as usize)?;
    let eb = layout.desc.element_bytes as usize;
    let row = m.width as usize * eb;
    let three_d = layout.desc.dimension == victory_formats::texture::Dimension::Tex3d;
    let depth = if three_d {
        m.depth.max(1)
    } else {
        layout.slices.max(1)
    };
    let slice_bytes = row * m.height as usize;
    let mut out = vec![0u8; slice_bytes * depth as usize];
    if three_d {
        layout
            .detile(bytes, level, 0, &mut out, row, slice_bytes)
            .ok()?;
    } else {
        for slice in 0..depth {
            let at = slice as usize * slice_bytes;
            layout
                .detile(
                    bytes,
                    level,
                    slice,
                    &mut out[at..at + slice_bytes],
                    row,
                    slice_bytes,
                )
                .ok()?;
        }
    }
    Some(CpuImage {
        bytes: out.into(),
        width: (layout.desc.width >> level).max(1),
        height: (layout.desc.height >> level).max(1),
        depth,
        row_bytes: row as u32,
        rows: m.height,
    })
}

/// The worker's end of a job: `image` (and whether it is whole) is the
/// handle's from now on, its `VkTexture` made or swapped under the handles'
/// lock, its slots re-pointed after. With no image the change is dropped
/// (the handle shows what it showed).
fn finish(handle: u64, image: Option<(Arc<TexImage>, bool)>, done: Done, cpu: Option<CpuImage>) {
    let mut repoint: Option<Arc<VkTexture>> = None;
    let mut old: Option<Arc<TexImage>> = None;
    // With [`split`] on, the swap of an existing texture's image is made
    // after the records' lock (its `cur` lock waits for the lists that read
    // it). The worker alone shows images, one job a handle at a time, and
    // a released handle's texture is let go as the re-point after it.
    let mut swap: Option<(Arc<VkTexture>, Arc<TexImage>)> = None;
    let mut more = false;
    let split = split();
    with_mips(|m| {
        let Mips {
            entries,
            store,
            work,
            ..
        } = m;
        let Ok(r) = record_in(entries, handle) else {
            // Released meanwhile: a found image's hold goes.
            if let (Some(name), Some(found)) = (done.name, &done.found) {
                store.release(name, found);
            }
            return;
        };
        r.busy = false;
        r.begun = false;
        if !r.ready.is_empty() {
            work.push_back(handle);
            more = true;
        }
        if let Some(cpu) = cpu {
            r.cpu_image = Some(cpu);
        }
        let Some((image, whole)) = image else {
            if let (Some(name), Some(found)) = (done.name, &done.found) {
                store.release(name, found);
            }
            return;
        };
        let found = done.found.is_some();
        // A found image the handle shows already: the change's hold goes,
        // unless the handle shows it under no name (lent by [`succeed`]):
        // then the hold is the handle's from now on.
        if found
            && let Some(s) = r.shown.as_mut()
            && Arc::ptr_eq(&s.image, &image)
        {
            match (s.name, done.name) {
                (None, Some(name)) => {
                    s.name = Some(name);
                    s.whole = true;
                }
                (_, Some(name)) => store.release(name, &image),
                (_, None) => {}
            }
            return;
        }
        let whole = whole
            && (found
                || done.new.0 <= done.first
                    && (done.new.1 >= r.shape.as_ref().map_or(0, |s| s.td.mips)
                        || r.shown.as_ref().is_some_and(|s| s.whole)));
        let name = if found {
            done.name
        } else {
            match done.name {
                Some(n) if whole => {
                    let bytes = image.place.size;
                    store.enter(n, r.key, &image, bytes).then_some(n)
                }
                _ => None,
            }
        };
        let before = r.shown.replace(Shown {
            first: done.first,
            image: image.clone(),
            name,
            whole,
        });
        if let Some(b) = before {
            if let Some(n) = b.name {
                store.release(n, &b.image);
            }
            old = Some(b.image);
        }
        SHOWS.fetch_add(1, Relaxed);
        match &r.vk {
            Some(vk) if split => {
                swap = Some((vk.clone(), image));
                repoint = Some(vk.clone());
            }
            Some(vk) => {
                old = Some(vk.show(image));
                repoint = Some(vk.clone());
            }
            None => {
                // The first image: the texture enters the table under the
                // lock, so a release ([`unlist`]) after it takes it out.
                let vk = handle_texture(TexKey::Handle(handle), image);
                super::global().handle_insert(TexKey::Handle(handle), &vk);
                r.vk = Some(vk.clone());
                repoint = Some(vk);
            }
        }
    });
    if more {
        wake();
    }
    let replaced = swap.map(|(vk, image)| vk.show(image));
    if let Some(vk) = repoint
        && let Some(card) = super::global().card.get()
    {
        let _t = timed(Spot::worker_repoint);
        card.repoint(TexKey::Handle(handle), &vk);
        if let Some(ref old_img) = replaced {
            super::adopt_keep_if_queued(TexKey::Handle(handle), old_img);
        }
    }
    drop(replaced);
    drop(old);
    latency::note(done.asked, done.completed);
    drop(done);
}

// ---- the kept textures --------------------------------------------------------

/// The kept side's cap (`VICTORY_VK_KEPT_MIPS_MB`, default 1536; 256 on
/// tight-VRAM cards <= 13 GiB).
fn kept_cap() -> u64 {
    static ENV: OnceLock<Option<u64>> = OnceLock::new();
    let env = *ENV.get_or_init(|| {
        std::env::var("VICTORY_VK_KEPT_MIPS_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
    });
    let default_mb = if victory_vk::mem::tight_vram() {
        256
    } else {
        1536
    };
    env.unwrap_or(default_mb) << 20
}

/// Auto-trim kept textures when VRAM residency pressure fires
/// (`VICTORY_VK_KEPT_MIPS_AUTO_TRIM`, default on; `=0` off).
fn auto_trim_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("VICTORY_VK_KEPT_MIPS_AUTO_TRIM").is_ok_and(|v| v.trim() == "0")
    })
}

/// Dynamic effective cap lowered under VRAM pressure (bounded by `kept_cap()`).
static KEPT_DYNAMIC_CAP: AtomicU64 = AtomicU64::new(u64::MAX);
static KEPT_TRIM_LAST_MS: AtomicU64 = AtomicU64::new(0);

const KEPT_TRIM_FLOOR_BYTES: u64 = 512 << 20;
const KEPT_TRIM_STEP_DOWN: u64 = 256 << 20;
const KEPT_TRIM_STEP_UP: u64 = 64 << 20;
const KEPT_TRIM_INTERVAL_MS: u64 = 500;

/// Before allocating RR history, drop only unused handles. Their images
/// still pass through normal retirement and quarantine. The pressure policy
/// can regrow the cache after the switch.
pub(crate) fn reserve_rr() {
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| {
        if !auto_trim_on()
            || std::env::var("VICTORY_DLSS_RR_PRETRIM").is_ok_and(|v| v.trim() == "0")
        {
            return;
        }
        with_mips(|m| {
            let before = m.store.kept_bytes;
            let cap = effective_kept_cap().min(256 << 20);
            KEPT_DYNAMIC_CAP.fetch_min(cap, Relaxed);
            m.store.trim(cap);
            tracing::info!(
                before_mb = before >> 20,
                after_mb = m.store.kept_bytes >> 20,
                "DLSS RR: trimmed idle mip handles before initialization"
            );
        });
    });
}

fn effective_kept_cap() -> u64 {
    let max_cap = kept_cap();
    if auto_trim_on() {
        max_cap.min(KEPT_DYNAMIC_CAP.load(Relaxed))
    } else {
        max_cap
    }
}

/// Wave 11B: `VICTORY_VK_KEPT_TRIM_GENTLE` (default on; `0`: the trim of
/// fd3c13797, [`next_kept_cap`]). Run 2034 (house pan): one tick under
/// pressure took `pressure.max(256 MiB)` off (~917 MiB at once, the whole gap
/// between the residency watermarks), kept fell 1536 -> 571 MB, the title
/// read its levels again (disk 1.9 -> 3.8 GB a segment) and `dstorage` took
/// 11-26 ms a frame more. Gentle: [`KEPT_TRIM_GENTLE_STEP`] a tick, not
/// under [`KEPT_TRIM_GENTLE_FLOOR`] unless the pressure has held for
/// [`KEPT_TRIM_PERSIST_TICKS`] ticks in a row (then [`KEPT_TRIM_FLOOR_BYTES`]).
/// Lap-flippable.
fn kept_trim_gentle_on() -> bool {
    crate::toggled!("VICTORY_VK_KEPT_TRIM_GENTLE", on)
}

/// The gentle trim's step down a tick under pressure.
const KEPT_TRIM_GENTLE_STEP: u64 = 128 << 20;
/// The gentle trim's floor while the pressure is a blip.
const KEPT_TRIM_GENTLE_FLOOR: u64 = 768 << 20;
/// Ticks under pressure in a row (500 ms each) before the gentle trim may go
/// under [`KEPT_TRIM_GENTLE_FLOOR`].
const KEPT_TRIM_PERSIST_TICKS: u32 = 6;
/// Ticks under pressure in a row so far (0 after a tick without).
static KEPT_TRIM_PRESSURED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// [`next_kept_cap`] with the gentle trim: `pressured` is the number of
/// ticks in a row under pressure, this one included.
fn next_kept_cap_gentle(
    cur_cap: u64,
    max_cap: u64,
    kept_bytes: u64,
    pressure_bytes: u64,
    pressured: u32,
) -> u64 {
    if pressure_bytes == 0 {
        return next_kept_cap(cur_cap, max_cap, kept_bytes, 0);
    }
    let floor = max_cap.min(if pressured >= KEPT_TRIM_PERSIST_TICKS {
        KEPT_TRIM_FLOOR_BYTES
    } else {
        KEPT_TRIM_GENTLE_FLOOR
    });
    let base = cur_cap.min(max_cap).min(kept_bytes);
    base.saturating_sub(KEPT_TRIM_GENTLE_STEP).max(floor)
}

/// Wave 27B (`VICTORY_VK_W27B_DS_OPT`, default on; `=0`: c516f87a4's trim):
/// the kept side under pressure that is not acute. Runs 2106/2110/2116
/// (house-pan, Series X): usage sat just over the high watermark (~13.55 of
/// a 15.0 GB budget) for minutes, so the residency step's eviction ran dry
/// again and again and each time trimmed the kept side; the gentle trim's
/// "pressure held for 6 ticks in a row" counted triggers since the last tick
/// with no pressure at all, which never came, so the cap reached 512 MiB and
/// stayed there. Usage did not fall (residency grows took the bytes), but
/// the title read its levels again: mip reads 0.2-0.45 -> 2.1-2.6 GB a 10 s,
/// `dstorage` +27 thread-ms a frame, house-fast p50 +3-4 ms. Here: a trim
/// while usage is under the acute line (94% of the budget) stops at
/// [`W27B_HELD_FLOOR`] (never under the cap it found), which fits in the
/// band between the high watermark and the acute line; acute pressure trims
/// as before; and "in a row" means triggers less than [`W27B_ROW_GAP_MS`]
/// apart. Read once at start, not by lap: the cap's state carries across
/// laps.
fn w27b_trim_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_VK_W27B_DS_OPT").is_none_or(|v| v != "0");
        tracing::info!(
            on,
            "mips: W27B kept trim (non-acute pressure holds the kept cap at 1 GiB)"
        );
        on
    })
}

/// The kept cap a non-acute trim stops at (bounded by `kept_cap()`).
const W27B_HELD_FLOOR: u64 = 1024 << 20;
/// Triggers further apart than this are not "in a row".
const W27B_ROW_GAP_MS: u64 = 2 * KEPT_TRIM_INTERVAL_MS;
/// The last trim trigger (ms, the card clock's), for [`W27B_ROW_GAP_MS`].
static KEPT_TRIM_LAST_TRIGGER_MS: AtomicU64 = AtomicU64::new(0);
/// Since start: trims the held floor stopped short, and acute trims.
static W27B_HELD: AtomicU64 = AtomicU64::new(0);
static W27B_ACUTE: AtomicU64 = AtomicU64::new(0);

/// [`next_kept_cap_gentle`] with Wave 27B's held floor: under pressure that
/// is not `acute`, the cap does not go under `min(W27B_HELD_FLOOR, cur_cap)`.
/// Returns the cap and whether the floor held it up.
fn next_kept_cap_w27b(
    cur_cap: u64,
    max_cap: u64,
    kept_bytes: u64,
    pressure_bytes: u64,
    pressured: u32,
    acute: bool,
) -> (u64, bool) {
    let gentle = next_kept_cap_gentle(cur_cap, max_cap, kept_bytes, pressure_bytes, pressured);
    if pressure_bytes == 0 || acute {
        return (gentle, false);
    }
    let held = max_cap.min(W27B_HELD_FLOOR).min(cur_cap.min(max_cap));
    (gentle.max(held), gentle < held)
}

/// W4 (`VICTORY_VK_KEPT_GROW_HOLD`, on; `=0`: the cap grows back to
/// [`kept_cap`] after every trim, as before): once VRAM pressure has
/// trimmed the kept side, the cap grows back only to
/// [`kept_ceiling_after_pressure`] (Wave 27B's held floor), never to the
/// full cap again.
///
/// **Why.** 4K `dock-walk` (runs 2420 / 2423, 33df421ed / 955908b8a): the
/// cap saw-toothed 1024 -> 1536 -> 1024 MiB all run. Each climb (64 MiB a
/// 500 ms tick with no pressure) filled the card to the residency high
/// watermark (13.85 of 15.1 GB); the title's own allocations then pushed
/// WDDM to page, the process committed +1.2 GB and took 21-23 k page
/// faults a second (4-6 k otherwise), the card idled 4.1 ms a frame behind
/// the starved CPU (1.8-1.9 otherwise), and that lap's seg1 ran 34.2-35.1
/// ms against 32.5-33.0 for a lap the cap stayed at 1 GiB; then the
/// pressure trimmed it back to 1 GiB, which is what the kept side holds
/// between climbs anyway. A card that never feels pressure keeps the
/// full cap.
fn kept_grow_hold_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_VK_KEPT_GROW_HOLD").is_none_or(|v| v != "0");
        tracing::info!(
            on,
            "mips: W4 kept grow hold (after VRAM pressure the kept cap regrows to 1 GiB at most)"
        );
        on
    })
}

/// The most the kept cap grows back to (bytes; `u64::MAX` until the first
/// pressure under [`kept_grow_hold_on`]).
static KEPT_CEILING: AtomicU64 = AtomicU64::new(u64::MAX);

/// [`KEPT_CEILING`] once the pressure has come: the held floor (never over
/// the cap).
fn kept_ceiling_after_pressure(max_cap: u64) -> u64 {
    max_cap.min(W27B_HELD_FLOOR)
}

fn next_kept_cap(cur_cap: u64, max_cap: u64, kept_bytes: u64, pressure_bytes: u64) -> u64 {
    let floor = max_cap.min(KEPT_TRIM_FLOOR_BYTES);
    if pressure_bytes > 0 {
        let base = cur_cap.min(max_cap).min(kept_bytes);
        base.saturating_sub(pressure_bytes.max(KEPT_TRIM_STEP_DOWN))
            .max(floor)
    } else {
        cur_cap
            .min(max_cap)
            .saturating_add(KEPT_TRIM_STEP_UP)
            .min(max_cap)
    }
}

/// VRAM reclaim #2 (`VICTORY_VK_KEPT_PEAK_TRIM`, default on; `=0` off;
/// lap-flippable): the 12-18 playtest peaked at 104.5 % of its budget in
/// cutscenes with the kept side held at its 512 MiB-1 GiB floor (W27B: a
/// lower floor in steady play made the title read its levels again). Only
/// at the peak, at or over [`PEAK_FILL_PM`] of the budget (or
/// [`PEAK_EXHAUSTED_FILL_PM`] with the pressure shrinks run dry), the trim
/// may take the kept cap down to [`PEAK_FLOOR`], and to 0 once it is there
/// and the card is still over. Below those lines nothing changes.
fn peak_trim_on() -> bool {
    crate::toggled!("VICTORY_VK_KEPT_PEAK_TRIM", on)
}

/// The fill (per mille of the budget) of #2's peak.
pub(crate) const PEAK_FILL_PM: u64 = 1000;
/// The fill of #2's peak when the pressure shrinks ran dry.
pub(crate) const PEAK_EXHAUSTED_FILL_PM: u64 = 980;
/// The kept cap a peak trim stops at first.
pub(crate) const PEAK_FLOOR: u64 = 64 << 20;
/// Peak trims since the start.
static PEAK_TRIMS: AtomicU64 = AtomicU64::new(0);

/// #2: the kept cap after a tick at the peak (`None`: not at the peak; the
/// usual trim decides). `fill_pm` is the card's fill, `exhausted` whether
/// the pressure shrinks ran dry. Never above `cur_cap`.
fn next_kept_cap_peak(
    cur_cap: u64,
    max_cap: u64,
    kept_bytes: u64,
    pressure_bytes: u64,
    fill_pm: u64,
    exhausted: bool,
) -> Option<u64> {
    if pressure_bytes == 0 {
        return None;
    }
    let over = fill_pm >= PEAK_FILL_PM;
    if !over && !(exhausted && fill_pm >= PEAK_EXHAUSTED_FILL_PM) {
        return None;
    }
    let cur = cur_cap.min(max_cap);
    let floor = if over && cur <= PEAK_FLOOR {
        0
    } else {
        PEAK_FLOOR.min(max_cap)
    };
    let base = cur.min(kept_bytes);
    Some(
        base.saturating_sub(pressure_bytes.max(KEPT_TRIM_STEP_DOWN))
            .max(floor)
            .min(cur),
    )
}

/// Called from `residency_step` with current VRAM pressure: sheds cold LRU kept
/// textures when VRAM crosses `RES_HIGH` so `canal-fast` teleports don't stall
/// in panic reclaim, then recovers back toward `kept_cap()` once pressure clears.
/// `fill_pm` is the card's fill (per mille of its budget) and `exhausted`
/// whether the pressure shrinks ran dry, for #2's peak trim.
pub(crate) fn note_vram_pressure_at(
    pressure_bytes: u64,
    now_ms: u64,
    acute: bool,
    fill_pm: u64,
    exhausted: bool,
) {
    if !auto_trim_on() {
        return;
    }
    let w27b = w27b_trim_on();
    let last = KEPT_TRIM_LAST_MS.load(Relaxed);
    if last != 0 && now_ms.saturating_sub(last) < KEPT_TRIM_INTERVAL_MS {
        return;
    }
    if KEPT_TRIM_LAST_MS
        .compare_exchange(last, now_ms.max(1), Relaxed, Relaxed)
        .is_err()
    {
        return;
    }
    let max_cap = kept_cap();
    let cur = KEPT_DYNAMIC_CAP.load(Relaxed).min(max_cap);
    if pressure_bytes == 0 {
        KEPT_TRIM_PRESSURED.store(0, Relaxed);
        let grow_to = max_cap.min(KEPT_CEILING.load(Relaxed));
        if cur < grow_to {
            let next = next_kept_cap(cur, grow_to, 0, 0);
            KEPT_DYNAMIC_CAP.store(next, Relaxed);
        }
        return;
    }
    if w27b && kept_grow_hold_on() {
        // W4: past the first pressure the cap grows back to the held floor
        // at most (see `kept_grow_hold_on`).
        KEPT_CEILING.fetch_min(kept_ceiling_after_pressure(max_cap), Relaxed);
    }
    // W27B: a trigger long after the last one starts a new row.
    let last_trigger = KEPT_TRIM_LAST_TRIGGER_MS.swap(now_ms.max(1), Relaxed);
    if w27b && last_trigger != 0 && now_ms.saturating_sub(last_trigger) > W27B_ROW_GAP_MS {
        KEPT_TRIM_PRESSURED.store(0, Relaxed);
    }
    let pressured = KEPT_TRIM_PRESSURED.fetch_add(1, Relaxed).saturating_add(1);
    let gentle = kept_trim_gentle_on();
    if w27b && acute {
        W27B_ACUTE.fetch_add(1, Relaxed);
    }
    with_mips(|m| {
        let peak = if peak_trim_on() {
            next_kept_cap_peak(
                cur,
                max_cap,
                m.store.kept_bytes,
                pressure_bytes,
                fill_pm,
                exhausted,
            )
        } else {
            None
        };
        let next = if let Some(next) = peak {
            PEAK_TRIMS.fetch_add(1, Relaxed);
            next
        } else if w27b {
            let (next, held) = next_kept_cap_w27b(
                cur,
                max_cap,
                m.store.kept_bytes,
                pressure_bytes,
                pressured,
                acute,
            );
            if held {
                W27B_HELD.fetch_add(1, Relaxed);
            }
            next
        } else if gentle {
            next_kept_cap_gentle(cur, max_cap, m.store.kept_bytes, pressure_bytes, pressured)
        } else {
            next_kept_cap(cur, max_cap, m.store.kept_bytes, pressure_bytes)
        };
        KEPT_DYNAMIC_CAP.store(next, Relaxed);
        m.store.trim(next);
    });
}

struct Stored {
    image: Arc<TexImage>,
    key: [u32; 14],
    /// The handles that show it and the open changes that took it; none:
    /// kept, at `since`.
    users: u32,
    since: u64,
    bytes: u64,
    /// Times this name came back: found while kept, or entered again after
    /// the trim dropped it ([`KeptOrder`]).
    back: u32,
    /// Kept in the protected segment (set at each release).
    hot: bool,
}

/// `VICTORY_VK_KEPT_SMART` (default on; `0`: one least-recently-kept order,
/// as before): the kept side in two segments ([`KeptOrder`]).
fn kept_smart_on() -> bool {
    crate::toggled!("VICTORY_VK_KEPT_SMART", on)
}

/// Names the trim dropped that [`KeptOrder`] remembers, to know one that is
/// read again.
const KEPT_GHOSTS: usize = 65536;
/// The protected segment's share of the cap, in 1/4: over it, the trim takes
/// from the protected segment too, so it cannot fill with names that stopped
/// coming back.
const KEPT_HOT_QUARTERS: u64 = 3;

/// Names that came back after a drop (read from the disk again), in all.
static KEPT_BACK: AtomicU64 = AtomicU64::new(0);

/// The order the kept side is trimmed in.
///
/// One least-recently-kept order (before 12-19) drops a texture the title
/// asks for every lap as soon as one it will never ask for again: a 4K city
/// drive read 11 GB in two laps with the kept side at its cap and 132,000
/// drops. Two segments instead: a name that has come back at least once
/// (found while kept, or entered again after a drop, which cost a disk read)
/// is kept in the *protected* segment, the rest in the *plain* one. The
/// trim takes the oldest of the plain segment first, and of the protected
/// one only when the plain one is empty or the protected one is over
/// [`KEPT_HOT_QUARTERS`]/4 of the cap. Dropped names are remembered
/// ([`KEPT_GHOSTS`] of them, oldest forgotten first) with their count.
#[derive(Default)]
struct KeptOrder {
    plain: BTreeMap<u64, (Name, u64)>,
    hot: BTreeMap<u64, (Name, u64)>,
    hot_bytes: u64,
    ghosts: HashMap<Name, u32>,
    ghost_fifo: VecDeque<Name>,
}

impl KeptOrder {
    fn len(&self) -> usize {
        self.plain.len() + self.hot.len()
    }

    /// `name` is kept from `tick`, in the protected segment when `hot`.
    fn insert(&mut self, tick: u64, name: Name, bytes: u64, hot: bool) {
        if hot {
            self.hot.insert(tick, (name, bytes));
            self.hot_bytes += bytes;
        } else {
            self.plain.insert(tick, (name, bytes));
        }
    }

    /// The entry kept at `tick` is in use again.
    fn remove(&mut self, tick: u64, hot: bool) {
        if hot {
            if let Some((_, bytes)) = self.hot.remove(&tick) {
                self.hot_bytes -= bytes;
            }
        } else {
            self.plain.remove(&tick);
        }
    }

    /// The next name to drop under `cap`: taken out of its segment.
    fn pop(&mut self, cap: u64) -> Option<Name> {
        let hot_over = self.hot_bytes > cap / 4 * KEPT_HOT_QUARTERS;
        if (self.plain.is_empty() || hot_over)
            && let Some((_, (name, bytes))) = self.hot.pop_first()
        {
            self.hot_bytes -= bytes;
            return Some(name);
        }
        self.plain.pop_first().map(|(_, (name, _))| name)
    }

    /// `name` was dropped having come back `back` times.
    fn dropped(&mut self, name: Name, back: u32) {
        if self.ghosts.insert(name, back).is_none() {
            self.ghost_fifo.push_back(name);
        }
        while self.ghost_fifo.len() > KEPT_GHOSTS {
            if let Some(old) = self.ghost_fifo.pop_front() {
                self.ghosts.remove(&old);
            }
        }
    }

    /// `name` enters: how often it has come back, this time included when
    /// it was dropped before.
    fn entered(&mut self, name: Name) -> u32 {
        // Its fifo entry stays and forgets a later drop of the name early:
        // harmless, the name is then plain once.
        self.ghosts
            .remove(&name)
            .map_or(0, |back| back.saturating_add(1))
    }
}

#[derive(Default)]
struct Store {
    by_name: HashMap<Name, Stored>,
    /// The kept side, in its trim order.
    kept: KeptOrder,
    tick: u64,
    kept_bytes: u64,
    /// Images the trim let go, dropped after the records' lock
    /// ([`with_mips`]): a last reference retires its image.
    dropped: Vec<Arc<TexImage>>,
}

impl Store {
    /// The image of `name` for a change of description `key`, now one of its
    /// users.
    fn find(&mut self, name: Name, key: &[u32; 14], texinfo: usize) -> Option<Arc<TexImage>> {
        let s = self.by_name.get_mut(&name)?;
        if s.key != *key {
            premise(Premise::OtherDesc, || {
                format!(
                    "texinfo {texinfo:#x}'s name {name:?} found with another description: not taken"
                )
            });
            return None;
        }
        if s.users == 0 {
            self.kept.remove(s.since, s.hot);
            self.kept_bytes -= s.bytes;
            s.back = s.back.saturating_add(1);
        }
        s.users += 1;
        Some(s.image.clone())
    }

    /// `image` enters under `name` with one user; false when the name has
    /// an image already.
    fn enter(&mut self, name: Name, key: [u32; 14], image: &Arc<TexImage>, bytes: u64) -> bool {
        if self.by_name.contains_key(&name) {
            return false;
        }
        let back = self.kept.entered(name);
        if back > 0 {
            KEPT_BACK.fetch_add(1, Relaxed);
        }
        self.by_name.insert(
            name,
            Stored {
                image: image.clone(),
                key,
                users: 1,
                since: 0,
                bytes,
                back,
                hot: false,
            },
        );
        true
    }

    /// A user of `name`'s image lets it go: with none left it is kept, and
    /// the kept side trimmed to its cap.
    fn release(&mut self, name: Name, image: &Arc<TexImage>) {
        let Some(s) = self.by_name.get_mut(&name) else {
            return;
        };
        if !Arc::ptr_eq(&s.image, image) || s.users == 0 {
            return;
        }
        s.users -= 1;
        if s.users > 0 {
            return;
        }
        self.tick += 1;
        s.since = self.tick;
        s.hot = s.back > 0 && kept_smart_on();
        self.kept.insert(self.tick, name, s.bytes, s.hot);
        self.kept_bytes += s.bytes;
        self.trim(effective_kept_cap());
    }

    fn trim(&mut self, cap: u64) {
        while self.kept_bytes > cap {
            let Some(name) = self.kept.pop(cap) else {
                break;
            };
            if let Some(s) = self.by_name.remove(&name) {
                self.kept_bytes -= s.bytes;
                KEPT_DROPPED.fetch_add(1, Relaxed);
                self.kept.dropped(name, s.back);
                self.dropped.push(s.image);
            }
        }
    }
}

// ---- loaded handles ------------------------------------------------------------

/// A handle for loaded texture `l`: its image made now, its source the
/// placement memory, every subresource pending for the next release hook.
/// Never 0.
pub fn hand_out_loaded(l: &Loaded) -> u64 {
    let _t = timed(Spot::hand_out_loaded);
    HANDED_LOADED.fetch_add(1, Relaxed);
    let key = desc_key(&l.desc);
    let bytes: &[u8] = if l.memory == 0 || l.size == 0 {
        &[]
    } else {
        // SAFETY: the title's storage read filled the range before the place.
        unsafe { std::slice::from_raw_parts(l.memory as *const u8, l.size as usize) }
    };
    let prefix = l.row_prefix_len.min(bytes.len());
    let row_prefix = (prefix != 0).then(|| Arc::from(&bytes[..prefix]));
    let range = Range {
        kind: Kind::Whole,
        texinfo: l.texture,
        class: 0,
        desc: l.desc,
        first: 0,
        size: l.size,
        cpu_read: false,
        shifted: false,
        content: None,
    };
    let shape = shape_of(&key, None).map(Arc::new);
    // The image, made outside the handles' lock.
    let made = shape.as_ref().and_then(|s| {
        let card = super::global().card.get()?;
        let mut td = s.td.clone();
        let src = td.source.as_mut()?;
        let extent = src.subresources.iter().map(|&(o, n)| o + n).max().unwrap_or(0);
        if bytes.is_empty() || extent > l.size {
            let texture = l.texture;
            premise(Premise::Place, || {
                format!(
                    "loaded texture {texture:#x}: its {:#x} bytes do not hold its levels ({extent:#x}): not uploaded",
                    l.size
                )
            });
            return None;
        }
        src.address = l.memory as u64;
        // `row_prefix` and `level_image` read from CPU placement memory, not
        // the Vulkan image, so loaded textures can safely clamp `first_level`.
        let first = clamped_first(&td, 0, mips_max_dim());
        if first > 0 {
            CLAMPED_LOADED.fetch_add(1, Relaxed);
        }
        let id = TextureId(next_id());
        match card.handle_image(id, &td, first, true) {
            Ok(t) => Some(t),
            Err(e) => {
                premise(Premise::Card, || format!("no image for a loaded texture: {e}"));
                None
            }
        }
    });
    if shape.is_none() {
        let texture = l.texture;
        premise(Premise::Place, || {
            format!(
                "no host description of loaded texture {texture:#x}'s {key:x?}: it is not uploaded"
            )
        });
    }
    let loaded_first = made.as_ref().map_or(0, |t| t.first_level);
    let image = made.map(|t| {
        let image = TexImage::new(t, super::global().dead.clone());
        image.replace_later();
        image
    });
    let rec = Record {
        range,
        key,
        shape,
        shown: image.as_ref().map(|i| Shown {
            first: loaded_first,
            image: i.clone(),
            name: None,
            whole: true,
        }),
        vk: None,
        target: loaded_first,
        changes: VecDeque::new(),
        next_change: 0,
        ready: VecDeque::new(),
        busy: false,
        begun: false,
        cpu_image: None,
        loaded: Some(Box::new(Loading {
            field: false,
            told: false,
            objects: 0,
            memory: l.memory,
            size: l.size,
            row_prefix,
        })),
        successor: 0,
        predecessor: 0,
    };
    // Its texture enters the table and its subresources are pending: under
    // the records' lock as run 2002, or (with [`split`] on) after it: no one
    // knows the handle before it is returned, so no release can come first.
    let enter = |handle: u64, vk: &Arc<VkTexture>, n: u32, mips: u32, first: u32| {
        let t = super::global();
        t.handle_insert(TexKey::Handle(handle), vk);
        if n > 0 {
            let mut table = super::lock(&t.table);
            table
                .pending
                .entry(vk.texture_id())
                .or_default()
                .extend((0..n).filter(|&sub| mips == 0 || sub % mips >= first));
        }
    };
    let split = split();
    let (handle, later) = with_mips(|m| {
        let handle = insert(m, rec);
        if handle == HANDLE {
            return (handle, None);
        }
        let mut later = None;
        if let (Ok(r), Some(image)) = (record(m, handle), image) {
            let n = image
                .desc
                .source
                .as_ref()
                .map_or(0, |s| s.subresources.len() as u32);
            let mips = image.desc.mips;
            let first = image.first_level;
            let vk = handle_texture(TexKey::Handle(handle), image);
            if split {
                later = Some((vk.clone(), n, mips, first));
            } else {
                enter(handle, &vk, n, mips, first);
            }
            r.vk = Some(vk);
        }
        (handle, later)
    });
    if let Some((vk, n, mips, first)) = later {
        enter(handle, &vk, n, mips, first);
    }
    handle
}

/// Whether `handle` is a loaded handle that lives.
pub fn is_loaded(handle: u64) -> bool {
    is_handle(handle) && with_mips_ref(|m| record_ref(m, handle).is_ok_and(|r| r.loaded.is_some()))
}

/// Whether the texture's memory field names loaded handle `handle` (LARP's
/// `field_names`): released when neither the field nor an object names it.
pub fn field_names(handle: u64, names: bool) {
    let freed = with_mips(|m| {
        let r = record(m, handle).ok()?;
        let l = r.loaded.as_mut()?;
        l.told = true;
        l.field = names;
        if l.field || l.objects > 0 {
            return None;
        }
        RELEASED.fetch_add(1, Relaxed);
        let r = free(m, handle)?;
        unlist(handle, &r);
        Some(r)
    });
    if let Some(r) = freed {
        let_go(handle, r);
    }
}

/// The plain image of level 0 kept for a handle handed out with
/// [`Range::cpu_read`]; none while level 0 has not landed.
pub fn cpu_image(handle: u64) -> Option<CpuImage> {
    with_mips_ref(|m| match mip_record_ref(m, handle) {
        Ok(r) => r.cpu_image.clone(),
        Err(kind) => {
            premise(kind, || format!("cpu_image({handle:#x})"));
            None
        }
    })
}

/// A reader's plain image of title level `level` of loaded handle
/// `handle`'s texture, detiled from its placement memory (the title read
/// its texels there).
pub fn level_image(handle: u64, level: u32) -> Option<CpuImage> {
    let got = with_mips_ref(|m| {
        let r = match record_ref(m, handle) {
            Ok(r) => r,
            Err(kind) => {
                premise(kind, || format!("level_image({handle:#x}, {level})"));
                return None;
            }
        };
        let Some(l) = r.loaded.as_ref() else {
            premise(Premise::OtherKind, || {
                format!("level_image({handle:#x}, {level}) of a mip handle")
            });
            return None;
        };
        let layout = r.shape.as_ref().and_then(|s| s.layout.clone());
        Some((layout, l.memory, l.size))
    })?;
    let (Some(layout), memory, size) = got else {
        premise(Premise::NotRead, || {
            format!("level {level} of loaded handle {handle:#x}: no console layout")
        });
        return None;
    };
    if memory == 0 || size < layout.size {
        premise(Premise::NotRead, || {
            format!(
                "level {level} of loaded handle {handle:#x}: its {size:#x} bytes are not its layout's"
            )
        });
        return None;
    }
    // SAFETY: the placement memory, alive while the texture is (the reader's
    // texture).
    let bytes = unsafe { std::slice::from_raw_parts(memory as *const u8, layout.size as usize) };
    let image = image_of(&layout, bytes, level);
    if image.is_none() {
        premise(Premise::NotRead, || {
            format!("level {level} of loaded handle {handle:#x} not detiled")
        });
    } else {
        LEVEL_IMAGES.fetch_add(1, Relaxed);
    }
    image
}

/// The original row prefix, if it covers the request (or the whole
/// placement, for a short texture).
pub fn placed_row_prefix(handle: u64, len: usize) -> Option<Arc<[u8]>> {
    with_mips_ref(|m| {
        let r = record_ref(m, handle).ok()?;
        let l = r.loaded.as_ref()?;
        let bytes = l.row_prefix.as_ref()?;
        (bytes.len() >= len.min(l.size as usize)).then(|| bytes.clone())
    })
}

/// The first `len` bytes of loaded handle `handle`'s memory as the title
/// placed them (fewer where the texture is smaller): the placement memory
/// itself, for a texture whose layout is known.
pub fn memory_start(handle: u64, len: usize) -> Option<Vec<u8>> {
    let got = with_mips_ref(|m| {
        let r = record_ref(m, handle).ok()?;
        let l = r.loaded.as_ref()?;
        let known = r.shape.as_ref().is_some_and(|s| s.layout.is_some());
        known.then_some((l.memory, l.size))
    });
    let Some((memory, size)) = got.filter(|&(m, _)| m != 0) else {
        premise(Premise::NotRead, || {
            format!("the memory of loaded handle {handle:#x} asked for: no layout")
        });
        return None;
    };
    let len = len.min(size as usize);
    // SAFETY: the placement memory, alive while the texture is.
    Some(unsafe { std::slice::from_raw_parts(memory as *const u8, len) }.to_vec())
}

// ---- the handles' textures in vk_tex ------------------------------------------

/// A `VkTexture` of a handle: no guard, watch, policy, audit, staleness or
/// re-upload hashing (`VkTexture::handle`).
fn handle_texture(key: TexKey, image: Arc<TexImage>) -> Arc<VkTexture> {
    use std::sync::atomic::AtomicU8;
    let t = super::global();
    // Its own id (an image found in the store has another handle's).
    let id = u64::from(next_id());
    let first = image.first_level;
    let raw = vk::Handle::as_raw(image.image);
    Arc::new(VkTexture {
        id,
        key,
        first: AtomicU32::new(first),
        cur_image: AtomicU64::new(raw),
        swaps: AtomicU32::new(0),
        queued: AtomicBool::new(false),
        cur: RwLock::new(image),
        last: OnceLock::new(),
        dead: t.dead.clone(),
        class: crate::vk_heap::SourceClass::NoSource,
        uploaded: Mutex::new(Default::default()),
        reup_count: AtomicU32::new(0),
        last_upload_frame: AtomicU32::new(u32::MAX),
        needs_rearm: AtomicBool::new(false),
        hash_misses: AtomicU32::new(0),
        stream_write: AtomicU32::new(0),
        partial_dense: AtomicU32::new(0),
        superseded: AtomicBool::new(false),
        superseded_unslotted: AtomicBool::new(false),
        eager_gen: AtomicU32::new(0),
        eager_queued: AtomicBool::new(false),
        eager_asked: AtomicU32::new(0),
        covered_whole: AtomicBool::new(false),
        born: crate::frame::current() as u32,
        sup_same: AtomicBool::new(false),
        swap_maybe: AtomicBool::new(false),
        held_small: AtomicBool::new(false),
        sampled_only: true,
        copy_src: AtomicBool::new(false),
        stale: Mutex::new(false),
        twin: None,
        back_kind: false,
        back: AtomicU8::new(0),
        back_seq: AtomicU64::new(0),
        handle: true,
    })
}

impl VkTexture {
    /// The worker's swap: `image` becomes the image lists name; the one it
    /// replaces is returned (it retires when its last holder drops it: it is
    /// a replaced image, so the drain reads `submitted()` then).
    fn show(&self, image: Arc<TexImage>) -> Arc<TexImage> {
        let first = image.first_level;
        let raw = vk::Handle::as_raw(image.image);
        self.swaps.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        let old = std::mem::replace(
            &mut *self.cur.write().unwrap_or_else(|e| e.into_inner()),
            image,
        );
        self.cur_image
            .store(raw, std::sync::atomic::Ordering::SeqCst);
        self.first.store(first, Relaxed);
        old
    }
}

impl Textures {
    /// A handle's texture enters the lookups (under the handles' lock).
    fn handle_insert(&self, key: TexKey, t: &Arc<VkTexture>) {
        let mut table = super::lock(&self.table);
        table.slots.insert(key, super::Slot::Ready(t.clone()));
        table.by_id.insert(t.texture_id(), Arc::downgrade(t));
        drop(table);
        self.fast_shard(&key)
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, t.clone());
    }

    /// A handle's texture leaves the lookups (under the handles' lock).
    fn handle_remove(&self, key: TexKey) -> Option<Arc<VkTexture>> {
        let mut table = super::lock(&self.table);
        let slot = table.slots.remove(&key);
        self.fast_shard(&key)
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&key);
        match slot {
            Some(super::Slot::Ready(a)) => {
                let id = a.texture_id();
                table.by_id.remove(&id);
                table.pending.remove(&id);
                table.held.remove(&id);
                Some(a)
            }
            _ => None,
        }
    }
}

// ---- the periodic line ---------------------------------------------------------

/// The counters, for the 10 s line.
pub(crate) fn line() -> String {
    let p: Vec<u64> = PREMISE_COUNT.iter().map(|c| c.load(Relaxed)).collect();
    let (kept, kept_mb, stored, kept_hot, kept_hot_mb) = with_mips_ref(|m| {
        (
            m.store.kept.len(),
            m.store.kept_bytes >> 20,
            m.store.by_name.len(),
            m.store.kept.hot.len(),
            m.store.kept.hot_bytes >> 20,
        )
    });
    format!(
        "mips: live={} handed={} loaded={} released={} changes={} reads={} read_mb={} saved={} saved_mb={} \
         found={} stored={} kept={} kept_mb={} kept_hot={} kept_hot_mb={} kept_back={} space_blocks={} space_refused={} kept_cap_mb={} kept_dropped={} items={} shows={} uploaded={} \
         retries={} views={} objects={} nulls={} inherited={} level_images={} regions={} region_mb={} pool_hits={} \
         pool_misses={} pool_fit={} pool_evicted={} pool_prefilled={} pooled_mb={} premises={:?} w27b_trim={} \
         w27b_held={} w27b_acute={} peak_trims={} inherit_no={} forget_successor={} found_imm={} swap_unshown={} clamped={}/{}(max={})",
        LIVE.load(Relaxed),
        HANDED.load(Relaxed),
        HANDED_LOADED.load(Relaxed),
        RELEASED.load(Relaxed),
        CHANGES.load(Relaxed),
        READS.load(Relaxed),
        READ_BYTES.load(Relaxed) >> 20,
        READS_SAVED.load(Relaxed),
        READ_BYTES_SAVED.load(Relaxed) >> 20,
        FOUND.load(Relaxed),
        stored,
        kept,
        kept_mb,
        kept_hot,
        kept_hot_mb,
        KEPT_BACK.load(Relaxed),
        SPACE_BLOCKS.load(Relaxed),
        SPACE_REFUSED.load(Relaxed),
        effective_kept_cap() >> 20,
        KEPT_DROPPED.load(Relaxed),
        ITEMS.load(Relaxed),
        SHOWS.load(Relaxed),
        UPLOADED_SUBS.load(Relaxed),
        RETRIES.load(Relaxed),
        VIEWS.load(Relaxed),
        OBJECTS.load(Relaxed),
        NULLS.load(Relaxed),
        INHERITED.load(Relaxed),
        LEVEL_IMAGES.load(Relaxed),
        REGIONS.load(Relaxed),
        REGION_BYTES.load(Relaxed) >> 20,
        POOL_HITS.load(Relaxed),
        POOL_MISSES.load(Relaxed),
        POOL_FIT_HITS.load(Relaxed),
        POOL_EVICTED.load(Relaxed),
        POOL_PREFILLED.load(Relaxed),
        pooled_bytes() >> 20,
        p,
        u8::from(w27b_trim_on()),
        W27B_HELD.load(Relaxed),
        W27B_ACUTE.load(Relaxed),
        PEAK_TRIMS.load(Relaxed),
        inherit_refusals(),
        forget_successor_line(),
        FOUND_IMMEDIATE.load(Relaxed),
        SWAP_UNSHOWN.load(Relaxed),
        CLAMPED_STREAMED.load(Relaxed),
        CLAMPED_LOADED.load(Relaxed),
        mips_max_dim(),
    )
}

/// Starts what the layer runs (the worker): at the install.
pub(crate) fn start() {
    worker();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(windows)]
    fn mip_allocations_are_zeroed_and_outside_the_title_window() {
        let end = victory_vk::mem::sparse::POOL_BASE + victory_vk::mem::sparse::POOL_SIZE;
        for cap in [4096, 65536, 2 << 20] {
            let at = os_alloc(cap).expect("allocate a mip block");
            assert!(at as u64 >= end);
            assert_eq!(at % 4096, 0);
            // SAFETY: os_alloc committed this whole private block.
            let bytes = unsafe { std::slice::from_raw_parts_mut(at as *mut u8, cap) };
            assert!(bytes.iter().all(|&b| b == 0));
            bytes.fill(0xa5);
            os_free(at, cap);
        }
    }

    #[test]
    fn handles_have_their_shape_and_generations_move_on() {
        let h = handle_of(5, 3);
        assert!(is_handle(h));
        assert_eq!(parts(h), Some((5, 3)));
        assert_eq!(parts(h | 1 << 50), None);
        assert!(!is_handle(0x1_4000_0000));
    }

    #[test]
    fn size_classes_waste_at_most_a_quarter() {
        assert_eq!(class_size(1), 64 << 10);
        assert_eq!(class_size(64 << 10), 64 << 10);
        assert_eq!(class_size((64 << 10) + 1), 80 << 10);
        assert_eq!(class_size(1 << 20), 1 << 20);
        assert_eq!(class_size((1 << 20) + 4096), 1280 << 10);
        assert_eq!(class_size(3 << 20), 3 << 20);
        for len in [70_000usize, 300_000, 5 << 20, (7 << 20) + 1, 100 << 20] {
            let c = class_size(len);
            assert!(c >= len && c - len <= len / 4 + 1, "{len} -> {c}");
        }
    }

    #[test]
    fn regions_are_above_the_page_window_and_reused() {
        let window_end = victory_vk::mem::sparse::POOL_BASE + victory_vk::mem::sparse::POOL_SIZE;
        let a = Memory::new(200_000).unwrap();
        assert!(cfg!(not(windows)) || a.at as u64 >= window_end);
        assert_eq!((a.len, a.cap), (200_704, class_size(200_704)));
        let at = a.at;
        drop(a);
        let b = Memory::new(class_size(200_704)).unwrap();
        assert_eq!(b.at, at, "a region of the same class is reused");
    }

    #[test]
    fn landed_bytes_join_and_cover() {
        let mut l = BTreeMap::new();
        assert!(!cover(&mut l, 0, 10));
        assert!(!cover(&mut l, 20, 30));
        assert!(!covers(&l, 0, 30));
        assert!(!cover(&mut l, 10, 20));
        assert!(covers(&l, 0, 30));
        assert_eq!(l.len(), 1);
        assert!(cover(&mut l, 5, 25), "bytes landed twice are said");
        assert!(covers(&l, 3, 3));
    }

    #[test]
    fn the_shifted_description_halves_and_drops_levels() {
        let mut k = [0u32; 14];
        k[4] = 1024;
        k[6] = 512;
        k[7] = 6 | 11 << 16;
        let s = shifted_key(&k, 2);
        assert_eq!((s[4], s[6], s[7] & 0xFFFF, s[7] >> 16), (256, 128, 6, 9));
    }

    #[test]
    fn the_store_keeps_released_images_under_its_cap_only() {
        // An image is needed for the store; its bookkeeping is tested with
        // names alone through `kept_bytes` (no card in the CPU tests).
        let mut s = Store::default();
        s.trim(0);
        assert_eq!(s.kept_bytes, 0);
    }

    /// The read blocks' address range: addresses step through it, a given
    /// back address is given out again for its size only, and an address
    /// that is no live block of it is refused.
    #[test]
    fn space_gives_addresses_out_and_takes_them_back_by_size() {
        let base = 0x40_0000_0000usize;
        let mut s = Space::new(base, 1 << 20);
        let a = s.take(64 << 10).unwrap();
        let b = s.take(100 << 10).unwrap(); // rounds to 128 KiB
        let c = s.take(64 << 10).unwrap();
        assert_eq!((a, b, c), (base, base + (64 << 10), base + (192 << 10)));
        assert!(s.holds(a) && s.holds(base + (1 << 20) - 1));
        assert!(!s.holds(base - 1) && !s.holds(base + (1 << 20)));
        // Given back with its own size; a second time, or no block: refused.
        assert_eq!(s.give(b), Some(128 << 10));
        assert_eq!(s.give(b), None);
        assert_eq!(s.give(a + 4096), None);
        assert_eq!(s.give(base - (64 << 10)), None);
        // Its address serves its size again, not another size.
        assert_eq!(s.take(64 << 10), Some(base + (256 << 10)));
        assert_eq!(s.take(128 << 10), Some(b));
        // Used up: none, and nothing changes.
        assert_eq!(s.take(1 << 20), None);
        assert_eq!(s.take(704 << 10), Some(base + (320 << 10)));
        assert_eq!(s.take(64 << 10), None);
        assert_eq!(s.give(a), Some(64 << 10));
        assert_eq!(s.take(64 << 10), Some(a));
    }

    /// The trim order: plain names go first, oldest first; a name that came
    /// back is protected until the plain segment is empty or the protected
    /// one is over its share; a dropped name is known when it enters again.
    #[test]
    fn kept_order_protects_names_that_came_back() {
        let n = |i: u32| Name {
            path: 7,
            index: i,
            first: 0,
        };
        let mut k = KeptOrder::default();
        // 1 (hot, oldest), then 2 and 3 plain, then 4 hot: 10 bytes each.
        k.insert(1, n(1), 10, true);
        k.insert(2, n(2), 10, false);
        k.insert(3, n(3), 10, false);
        k.insert(4, n(4), 10, true);
        assert_eq!((k.len(), k.hot_bytes), (4, 20));
        // A wide cap (protected under 3/4 of it): the plain ones, oldest first.
        assert_eq!(k.pop(1000), Some(n(2)));
        assert_eq!(k.pop(1000), Some(n(3)));
        // The plain segment is empty: the protected one, oldest first.
        assert_eq!(k.pop(1000), Some(n(1)));
        assert_eq!(k.hot_bytes, 10);
        // Protected over its share of the cap goes before a plain name.
        k.insert(5, n(5), 10, false);
        k.insert(6, n(6), 30, true);
        assert_eq!(k.pop(40), Some(n(4)), "40 hot bytes of a 40 byte cap");
        assert_eq!(k.pop(40), Some(n(5)), "30 hot bytes: within 3/4 of 40");
        // In use again: out of its segment.
        k.remove(6, true);
        assert_eq!((k.len(), k.hot_bytes), (0, 0));
        assert_eq!(k.pop(0), None);
        // A dropped name that enters again has come back once more.
        assert_eq!(k.entered(n(9)), 0);
        k.dropped(n(9), 0);
        assert_eq!(k.entered(n(9)), 1);
        assert_eq!(k.entered(n(9)), 0, "known once");
        k.dropped(n(9), 4);
        assert_eq!(k.entered(n(9)), 5);
        // The memory of dropped names is bounded.
        for i in 0..(KEPT_GHOSTS as u32 + 10) {
            k.dropped(n(1000 + i), 0);
        }
        assert!(k.ghosts.len() <= KEPT_GHOSTS && k.ghost_fifo.len() <= KEPT_GHOSTS);
        assert_eq!(k.entered(n(1000)), 0, "the oldest was forgotten");
        assert_eq!(k.entered(n(1000 + KEPT_GHOSTS as u32)), 1);
    }

    #[test]
    fn kept_cap_sheds_under_vram_pressure_and_recovers() {
        let max = 1536 << 20;
        let floor = 512 << 20;
        // 300 MiB pressure with 1340 MiB kept -> drops by 300 MiB to 1040 MiB.
        let c1 = next_kept_cap(max, max, 1340 << 20, 300 << 20);
        assert_eq!(c1, 1040 << 20);
        // 900 MiB pressure -> clamps at 512 MiB floor.
        let c2 = next_kept_cap(c1, max, 1040 << 20, 900 << 20);
        assert_eq!(c2, floor);
        // Pressure clears -> gently recovers +64 MiB per step up to max.
        let c3 = next_kept_cap(c2, max, 512 << 20, 0);
        assert_eq!(c3, (512 + 64) << 20);
        assert_eq!(next_kept_cap(max, max, max, 0), max);
    }

    // W4: after pressure the cap regrows to the held floor at most; a cap
    // under it still recovers to it.
    #[test]
    fn kept_cap_regrows_only_to_the_held_floor_after_pressure() {
        let max: u64 = 1536 << 20;
        let ceiling = kept_ceiling_after_pressure(max);
        assert_eq!(ceiling, 1024 << 20);
        // A small cap is never raised by the ceiling.
        assert_eq!(kept_ceiling_after_pressure(512 << 20), 512 << 20);
        let grow_to = max.min(ceiling);
        let mut c: u64 = 768 << 20;
        for _ in 0..64 {
            c = next_kept_cap(c, grow_to, 0, 0);
        }
        assert_eq!(c, ceiling);
        // Without a pressure seen (ceiling u64::MAX) the full cap comes back.
        let mut c: u64 = 768 << 20;
        let ceiling_none = u64::MAX;
        for _ in 0..64 {
            c = next_kept_cap(c, max.min(ceiling_none), 0, 0);
        }
        assert_eq!(c, max);
    }

    // Wave 11B: the gentle trim steps 128 MiB a tick whatever the pressure,
    // holds 768 MiB while the pressure is a blip and goes to 512 MiB only
    // after it has held for the persist ticks; recovery is as before.
    #[test]
    fn kept_cap_gentle_trim_steps_and_holds_its_floor() {
        let max: u64 = 1536 << 20;
        // Run 2034's tick: ~917 MiB pressure, 1536 MiB kept: one step only.
        let c1 = next_kept_cap_gentle(max, max, max, 917 << 20, 1);
        assert_eq!(c1, (1536 - 128) << 20);
        // Kept under the cap: the step is from what is kept.
        assert_eq!(
            next_kept_cap_gentle(max, max, 1200 << 20, 917 << 20, 2),
            (1200 - 128) << 20
        );
        // A blip never goes under 768 MiB...
        let mut c = max;
        for tick in 1..KEPT_TRIM_PERSIST_TICKS {
            c = next_kept_cap_gentle(c, max, c, 917 << 20, tick);
        }
        assert!(c >= 768 << 20);
        assert_eq!(
            next_kept_cap_gentle(800 << 20, max, 800 << 20, 917 << 20, 1),
            768 << 20
        );
        // ...held pressure may reach 512 MiB, never less.
        assert_eq!(
            next_kept_cap_gentle(
                768 << 20,
                max,
                768 << 20,
                917 << 20,
                KEPT_TRIM_PERSIST_TICKS
            ),
            640 << 20
        );
        assert_eq!(
            next_kept_cap_gentle(
                600 << 20,
                max,
                600 << 20,
                917 << 20,
                KEPT_TRIM_PERSIST_TICKS + 3
            ),
            512 << 20
        );
        // No pressure: +64 MiB a tick, as before.
        assert_eq!(
            next_kept_cap_gentle(768 << 20, max, 0, 0, 0),
            (768 + 64) << 20
        );
        // A cap under the floor (a small VICTORY_VK_KEPT_MIPS_MB) is the floor.
        let small: u64 = 256 << 20;
        assert_eq!(
            next_kept_cap_gentle(small, small, small, 917 << 20, 1),
            small
        );
    }

    // Wave 27B: pressure that is not acute never takes the kept cap under
    // 1 GiB (nor under the cap it found), however long it holds; acute
    // pressure trims as the gentle trim does; no pressure recovers as before.
    #[test]
    fn w27b_non_acute_pressure_holds_the_kept_cap_at_its_floor() {
        let max: u64 = 1536 << 20;
        let held = W27B_HELD_FLOOR;
        // Runs 2110/2116: usage just over the high watermark for minutes,
        // eviction dry: hundreds of triggers in a row.
        let mut c = max;
        let mut held_count = 0;
        for tick in 1..400 {
            let (next, h) = next_kept_cap_w27b(c, max, c, 950 << 20, tick, false);
            held_count += u32::from(h);
            assert!(next >= held, "tick {tick}: {} MiB", next >> 20);
            assert!(next <= c, "a trim never raises the cap");
            c = next;
        }
        assert_eq!(c, held);
        assert!(held_count > 0);
        // Gentle steps above the floor are unchanged.
        assert_eq!(
            next_kept_cap_w27b(max, max, max, 917 << 20, 1, false),
            ((1536 - 128) << 20, false)
        );
        // A cap already under the floor (an acute trim before) stays put.
        assert_eq!(
            next_kept_cap_w27b(600 << 20, max, 600 << 20, 917 << 20, 9, false),
            (600 << 20, true)
        );
        // Acute pressure: the gentle trim, down to 512 MiB once held.
        let mut c = max;
        for tick in 1..40 {
            c = next_kept_cap_w27b(c, max, c, 950 << 20, tick, true).0;
        }
        assert_eq!(c, KEPT_TRIM_FLOOR_BYTES);
        // No pressure: +64 MiB a tick.
        assert_eq!(
            next_kept_cap_w27b(held, max, 0, 0, 0, false),
            (held + (64 << 20), false)
        );
        // A small VICTORY_VK_KEPT_MIPS_MB is its own floor.
        let small: u64 = 256 << 20;
        assert_eq!(
            next_kept_cap_w27b(small, small, small, 917 << 20, 50, false),
            (small, false)
        );
    }

    /// VRAM reclaim #2: under the peak nothing changes (W27B's floors hold);
    /// at or over 100 % of the budget (98 % with the shrinks dry) the kept
    /// cap goes down to 64 MiB, then to 0 while the card stays over; a peak
    /// trim never raises the cap.
    #[test]
    fn vk_cpu_reclaim_peak_kept_trim_only_at_the_peak() {
        let max: u64 = 1536 << 20;
        let held = W27B_HELD_FLOOR;
        let p = 950u64 << 20;
        // Steady state under the peak: not the peak trim's.
        assert_eq!(next_kept_cap_peak(held, max, held, p, 960, false), None);
        assert_eq!(next_kept_cap_peak(held, max, held, p, 979, true), None);
        assert_eq!(next_kept_cap_peak(held, max, held, p, 985, false), None);
        // No pressure: never.
        assert_eq!(next_kept_cap_peak(held, max, held, 0, 1100, true), None);
        // 98 % with the shrinks dry: down to the 64 MiB floor, not 0.
        let mut c = held;
        for _ in 0..20 {
            let n = next_kept_cap_peak(c, max, c, p, 985, true).unwrap();
            assert!(n <= c);
            c = n;
        }
        assert_eq!(c, PEAK_FLOOR);
        // Over 100 %: from the held floor in large steps to 64 MiB...
        let mut c = held;
        let mut ticks = 0;
        while c > PEAK_FLOOR {
            c = next_kept_cap_peak(c, max, c, p, 1045, false).unwrap();
            ticks += 1;
        }
        assert_eq!(c, PEAK_FLOOR);
        assert!(ticks <= 2, "{ticks} ticks from 1 GiB");
        // ...then 0 if the card is still over.
        assert_eq!(next_kept_cap_peak(c, max, c, p, 1045, false), Some(0));
        assert_eq!(next_kept_cap_peak(0, max, 0, p, 1045, false), Some(0));
        // Back under 100 % with the shrinks dry: it stays where it is.
        assert_eq!(next_kept_cap_peak(0, max, 0, p, 985, true), Some(0));
        // The kept side holds less than the cap: the cap follows it down.
        assert_eq!(
            next_kept_cap_peak(held, max, 200 << 20, 64 << 20, 1010, false),
            Some(PEAK_FLOOR)
        );
        // A small VICTORY_VK_KEPT_MIPS_MB.
        let small: u64 = 32 << 20;
        assert_eq!(
            next_kept_cap_peak(small, small, small, p, 1010, false),
            Some(0)
        );
    }

    #[test]
    fn a_change_completes_once_issued_and_landed_in_order() {
        let range = Range {
            kind: Kind::InPlace,
            texinfo: 1,
            class: 0,
            desc: [0; 14],
            first: 2,
            size: 0x4000,
            cpu_read: false,
            shifted: false,
            content: None,
        };
        let h = hand_out(&range);
        assert!(is_handle(h));
        assert!(wants_reads(h));
        let at = read_into(h, 0x1000, 0x800) as usize;
        assert!(reads_pending(h));
        issued(h);
        assert!(reads_pending(h), "issued, its read still to land");
        landed(at, 0x400, true);
        assert!(reads_pending(h));
        landed(at + 0x400, 0x400, true);
        assert!(!reads_pending(h), "every byte landed");
        set_levels(h, 1);
        issued(h);
        assert!(!reads_pending(h));
        release(h);
        assert!(!reads_pending(h), "a released handle reads nothing");
        assert!(!is_loaded(h));
    }

    /// With the split, two completions may reach the records in the other
    /// order than the index saw them: the change completes once both did,
    /// with every byte counted.
    #[test]
    fn landings_applied_out_of_order_complete_the_change() {
        let range = Range {
            kind: Kind::InPlace,
            texinfo: 2,
            class: 0,
            desc: [0; 14],
            first: 1,
            size: 0x4000,
            cpu_read: false,
            shifted: false,
            content: None,
        };
        let h = hand_out(&range);
        let a = read_into(h, 0, 0x1000) as usize;
        let b = read_into(h, 0x1000, 0x1000) as usize;
        assert_eq!(b, a + 0x1000, "one region for the change");
        issued(h);
        let (first, gone_first) = land(&mut lock_landings(), a, 0x1000, true);
        assert!(gone_first.is_none(), "a read still to land");
        let (second, gone_second) = land(&mut lock_landings(), b, 0x1000, true);
        assert!(gone_second.is_some(), "every read landed: out of the index");
        let (first, second) = (first.unwrap(), second.unwrap());
        assert_eq!(second.ranges.get(&0), Some(&0x2000));
        with_mips(|m| apply(m, second));
        assert!(reads_pending(h), "the first read is not counted yet");
        with_mips(|m| apply(m, first));
        assert!(!reads_pending(h));
        let (open, covered) = with_mips_ref(|m| {
            let Ok(r) = record_ref(m, h) else {
                panic!("the handle lives")
            };
            (
                r.changes.len(),
                r.changes.front().map(|c| covers(&c.landed, 0, 0x2000)),
            )
        });
        // No shape (an empty description): the complete change is dropped.
        assert_eq!((open, covered), (0, None));
        release(h);
    }

    // ---- `succeed`: a new handle shows the old one's image until its own --

    /// A whole range of texinfo `texinfo` from level `first`; `width` tells
    /// descriptions apart. No shape: the worker is driven by hand
    /// ([`finish`]).
    fn mip_range(texinfo: usize, first: u32, width: u32) -> Range {
        let mut desc = [0u32; 14];
        desc[4] = width;
        Range {
            kind: Kind::Whole,
            texinfo,
            class: 0,
            desc,
            first,
            size: 0x4000,
            cpu_read: false,
            shifted: false,
            content: None,
        }
    }

    static NEXT_IMAGE: AtomicU64 = AtomicU64::new(0x5ecc_0000);

    /// A stand-in image (no card) of an 11-level texture holding the title
    /// levels from `first` on, retired as a replaced image.
    fn fake_image(first: u32) -> Arc<TexImage> {
        let mut t = placeholder();
        t.image = <vk::Image as vk::Handle>::from_raw(NEXT_IMAGE.fetch_add(1, Relaxed));
        t.desc.mips = 11;
        t.first_level = first;
        let i = TexImage::new(t, super::super::global().dead.clone());
        i.replace_later();
        i
    }

    /// A change to the levels from `first` on that brings nothing.
    fn done(first: u32) -> Done {
        Done {
            id: 0,
            asked: Instant::now(),
            completed: Instant::now(),
            first,
            new: (first, first),
            region: None,
            upload: Vec::new(),
            missing: 0,
            found: None,
            name: None,
            tries: 0,
        }
    }

    /// The image the table's texture of `h` shows (no use counted).
    fn shown_image(h: u64) -> Option<vk::Image> {
        super::super::global()
            .lookup(&TexKey::Handle(h))
            .map(|t| t.texture().image)
    }

    fn users(name: Name) -> Option<u32> {
        with_mips_ref(|m| m.store.by_name.get(&name).map(|s| s.users))
    }

    /// `h`'s shown image's first level, store name and whole flag.
    fn shown_of(h: u64) -> Option<(u32, Option<Name>, bool)> {
        with_mips_ref(|m| {
            record_ref(m, h)
                .ok()
                .and_then(|r| r.shown.as_ref().map(|s| (s.first, s.name, s.whole)))
        })
    }

    /// `h` holds `image` under the store's `name` (as an image it entered).
    fn hold_in_store(h: u64, name: Name, image: &Arc<TexImage>) {
        with_mips(|m| {
            assert!(m.store.enter(name, [0; 14], image, 4096));
            let Ok(r) = mip_record(m, h) else {
                panic!("the handle lives")
            };
            r.shown.as_mut().expect("an image").name = Some(name);
        });
    }

    /// The swap-in moved the texture from A to B: B shows A's image at once
    /// (no null at a use), A's release leaves it, and B's own image is a
    /// swap of the same texture, named by no store hold of B's.
    #[test]
    fn succeed_lends_the_old_image_until_the_new_one_shows() {
        let a = hand_out(&mip_range(0x5ecc_0001, 3, 0));
        let b = hand_out(&mip_range(0x5ecc_0001, 1, 0));
        let i1 = fake_image(3);
        finish(a, Some((i1.clone(), true)), done(3), None);
        assert_eq!(shown_image(a), Some(i1.image));
        assert_eq!(shown_image(b), None, "no image of its own yet");
        let name = Name {
            path: 0x5ecc_0001,
            index: 1,
            first: 3,
        };
        hold_in_store(a, name, &i1);
        let inherited = INHERITED.load(Relaxed);
        assert!(inherit_if(true, a, b));
        assert!(INHERITED.load(Relaxed) > inherited);
        let nulls = NULLS.load(Relaxed);
        let vk_b = texture(b).expect("B shows A's image");
        assert_eq!(NULLS.load(Relaxed), nulls, "a use of B is no null");
        assert_eq!(vk_b.texture().image, i1.image);
        assert_eq!(shown_of(b), Some((3, None, false)));
        assert_eq!(users(name), Some(1), "B takes no store hold");
        release(a);
        assert_eq!(shown_image(a), None);
        assert_eq!(shown_image(b), Some(i1.image), "A's release leaves B");
        assert_eq!(users(name), Some(0), "A's hold went, once");
        // B's own image: `finish`'s swap of the texture B has.
        let swaps = vk_b.swaps.load(Relaxed);
        let i2 = fake_image(1);
        finish(b, Some((i2.clone(), true)), done(1), None);
        let now = texture(b).expect("B shows");
        assert!(Arc::ptr_eq(&now, &vk_b), "the same texture, swapped");
        assert_eq!(now.texture().image, i2.image);
        assert_eq!(vk_b.swaps.load(Relaxed), swaps + 1);
        assert_eq!(shown_of(b).map(|s| (s.0, s.1)), Some((1, None)));
        assert_eq!(users(name), Some(0), "B's swap releases no hold");
        release(b);
        assert_eq!(shown_image(b), None);
        assert_eq!(users(name), Some(0));
    }

    /// B released before the worker shows its own image: its texture
    /// leaves the table, no store hold moves, and the job's late end is
    /// dropped; A still shows its image.
    #[test]
    fn a_new_handle_released_before_its_own_image_goes_cleanly() {
        let a = hand_out(&mip_range(0x5ecc_0002, 2, 0));
        let b = hand_out(&mip_range(0x5ecc_0002, 2, 0));
        let i1 = fake_image(2);
        finish(a, Some((i1.clone(), true)), done(2), None);
        let name = Name {
            path: 0x5ecc_0002,
            index: 1,
            first: 2,
        };
        hold_in_store(a, name, &i1);
        assert!(inherit_if(true, a, b));
        release(b);
        assert_eq!(shown_image(b), None);
        assert_eq!(users(name), Some(1), "B's release lets go of no hold");
        finish(b, Some((fake_image(2), true)), done(2), None);
        assert_eq!(shown_image(b), None, "the late job is dropped");
        assert_eq!(shown_image(a), Some(i1.image));
        assert_eq!(shown_of(a), Some((2, Some(name), true)));
        release(a);
        assert_eq!(users(name), Some(0));
    }

    /// B's change found in the store the very image B was lent: the
    /// change's hold becomes B's (released once, at B's release).
    #[test]
    fn a_found_image_the_new_handle_was_lent_gives_it_the_hold() {
        let a = hand_out(&mip_range(0x5ecc_0003, 2, 0));
        let b = hand_out(&mip_range(0x5ecc_0003, 2, 0));
        let i1 = fake_image(2);
        finish(a, Some((i1.clone(), true)), done(2), None);
        let name = Name {
            path: 0x5ecc_0003,
            index: 1,
            first: 2,
        };
        hold_in_store(a, name, &i1);
        assert!(inherit_if(true, a, b));
        let found = with_mips(|m| m.store.find(name, &[0; 14], 0x5ecc_0003));
        assert!(found.as_ref().is_some_and(|f| Arc::ptr_eq(f, &i1)));
        assert_eq!(users(name), Some(2));
        let mut d = done(2);
        d.found = found;
        d.name = Some(name);
        finish(b, Some((i1.clone(), true)), d, None);
        assert_eq!(shown_of(b), Some((2, Some(name), true)));
        assert_eq!(users(name), Some(2), "the change's hold is B's now");
        release(b);
        assert_eq!(users(name), Some(1));
        release(a);
        assert_eq!(users(name), Some(0));
    }

    /// No image is lent where it must not be: the switch off, a handle to
    /// itself or 0, an old handle with no image, another description or
    /// texture, a loaded handle, or a new handle that shows its own.
    #[test]
    fn succeed_lends_nothing_where_it_must_not() {
        let ti = 0x5ecc_0004;
        let a = hand_out(&mip_range(ti, 2, 0));
        let empty = hand_out(&mip_range(ti, 2, 0));
        let b = hand_out(&mip_range(ti, 1, 0));
        assert!(!inherit_if(true, empty, b), "nothing to lend");
        finish(a, Some((fake_image(2), true)), done(2), None);
        assert!(!inherit_if(false, a, b), "VICTORY_VK_MIPS_SUCCEED=0");
        assert!(!inherit_if(true, a, a));
        assert!(!inherit_if(true, 0, b));
        assert!(!inherit_if(true, a, 0));
        assert_eq!(shown_image(b), None);
        let other_desc = hand_out(&mip_range(ti, 1, 64));
        let other_tex = hand_out(&mip_range(ti + 1, 1, 0));
        assert!(!inherit_if(true, a, other_desc));
        assert!(!inherit_if(true, a, other_tex));
        let loaded = hand_out(&mip_range(ti, 1, 0));
        let set_loaded = |on: bool| {
            with_mips(|m| {
                if let Ok(r) = record(m, loaded) {
                    r.loaded = on.then(|| {
                        Box::new(Loading {
                            field: false,
                            told: false,
                            objects: 0,
                            memory: 0,
                            size: 0,
                            row_prefix: None,
                        })
                    });
                }
            })
        };
        set_loaded(true);
        assert!(!inherit_if(true, a, loaded));
        assert!(!inherit_if(true, loaded, b));
        set_loaded(false);
        let i2 = fake_image(1);
        finish(b, Some((i2.clone(), true)), done(1), None);
        assert!(!inherit_if(true, a, b), "B shows its own image");
        assert_eq!(shown_image(b), Some(i2.image));
        for h in [empty, other_desc, other_tex, loaded] {
            assert_eq!(shown_image(h), None);
        }
        release(a);
        assert!(!inherit_if(true, a, empty), "a released old handle");
        for h in [empty, b, other_desc, other_tex, loaded] {
            release(h);
        }
    }

    /// B holds finer levels (from 0) than the lent image (from 3): its
    /// views clamp to the levels the image holds; an unordered view of a
    /// level it lacks is refused (a null), never another level's texels.
    #[test]
    fn a_finer_new_handle_sees_the_lent_images_levels_clamped() {
        let a = hand_out(&mip_range(0x5ecc_0005, 3, 0));
        let b = hand_out(&mip_range(0x5ecc_0005, 0, 0));
        finish(a, Some((fake_image(3), true)), done(3), None);
        assert!(inherit_if(true, a, b));
        let first = texture(b).expect("lent").texture().first_level;
        assert_eq!(first, 3);
        let look = crate::vkdesc::Look {
            view_type: vk::ImageViewType::TYPE_2D,
            format: vk::Format::R8G8B8A8_UNORM,
            components: [vk::ComponentSwizzle::IDENTITY; 4],
            base_mip: 0,
            mips: 11,
            base_layer: 0,
            layers: 1,
            aspect: vk::ImageAspectFlags::COLOR,
            storage: false,
        };
        let at = |base_mip: u32, mips: u32, storage: bool| {
            crate::vkdesc::resident(
                crate::vkdesc::Look {
                    base_mip,
                    mips,
                    storage,
                    ..look
                },
                first,
            )
            .map(|l| (l.base_mip, l.mips))
        };
        // Every title level: the image's 8.
        assert_eq!(at(0, 11, false), Ok((0, 8)));
        // B's finest two only: the image's finest alone.
        assert_eq!(at(0, 2, false), Ok((0, 1)));
        assert_eq!(at(1, 3, false), Ok((0, 1)));
        // Levels the image holds: shifted down.
        assert_eq!(at(5, 3, false), Ok((2, 3)));
        assert!(at(1, 1, true).is_err());
        assert_eq!(at(4, 1, true), Ok((1, 1)));
        release(a);
        release(b);
    }

    /// W40-1 `VICTORY_VK_MIPS_POOL_FIT`: an exact miss takes the smallest
    /// block of the next classes up to twice the size; never one larger,
    /// never with the switch off. The block keeps its own class.
    #[test]
    fn pool_fit_takes_the_smallest_larger_block_up_to_twice() {
        let mut p = Pool::default();
        let c = class_size(1 << 20);
        let up1 = class_size(c + 1);
        let up2 = class_size(up1 + 1);
        let far = class_size(2 * c + 1);
        assert_eq!(p.give(0x10_0000, up2, u64::MAX, false), Given::Kept);
        assert_eq!(p.give(0x20_0000, up1, u64::MAX, false), Given::Kept);
        assert_eq!(p.give(0x30_0000, far, u64::MAX, false), Given::Kept);
        assert_eq!(p.take(c, false), None, "exact classes only when off");
        assert_eq!(
            p.take(c, true),
            Some((0x20_0000, up1, true)),
            "the smallest"
        );
        assert_eq!(p.take(c, true), Some((0x10_0000, up2, true)));
        assert_eq!(p.take(c, true), None, "past twice the size: a miss");
        assert_eq!(p.bytes, far as u64);
        // An exact block first, unfitted.
        p.give(0x40_0000, up1, u64::MAX, false);
        p.give(0x50_0000, c, u64::MAX, false);
        assert_eq!(p.take(c, true), Some((0x50_0000, c, false)));
        assert_eq!(p.bytes, (far + up1) as u64);
    }

    /// W40-1 `VICTORY_VK_MIPS_POOL_EVICT`: a full pool keeps the block given
    /// and lets the oldest blocks of its fullest class go to the evicted
    /// list (the worker's to free); with the switch off it refuses, as
    /// before.
    #[test]
    fn pool_evict_keeps_the_new_block_and_queues_the_oldest() {
        let small = 64 << 10;
        let big = 1 << 20;
        let limit = (2 * big + 2 * small) as u64;
        let mut p = Pool::default();
        for at in [0x1, 0x2] {
            assert_eq!(p.give(at << 32, big, limit, true), Given::Kept);
        }
        for at in [0x3, 0x4] {
            assert_eq!(p.give(at << 32, small, limit, true), Given::Kept);
        }
        assert_eq!(p.bytes, limit);
        let mut off = Pool {
            free: p.free.clone(),
            bytes: p.bytes,
            ..Pool::default()
        };
        assert_eq!(off.give(0x9 << 32, small, limit, false), Given::Full);
        assert!(off.evicted.is_empty());
        // One small block more: the big class holds the most, its oldest goes.
        assert_eq!(p.give(0x5 << 32, small, limit, true), Given::Kept);
        assert_eq!(p.evicted, vec![(0x1 << 32, big)]);
        assert_eq!(p.bytes, (big + 3 * small) as u64);
        assert!(
            p.free[&small].contains(&(0x5 << 32)),
            "the new block is kept"
        );
        assert_eq!(p.take(big, false), Some((0x2 << 32, big, false)));
        // A block over the whole cap is refused.
        assert_eq!(p.give(0x6 << 32, 4 * big, limit, true), Given::Full);
        let freed = p.take_evicted();
        assert_eq!(freed, vec![(0x1 << 32, big)]);
        assert!(p.evicted.is_empty() && p.evicted_bytes == 0);
        // Past the evicted list's cap a give is refused again.
        p.evicted_bytes = EVICTED_MAX;
        p.bytes = limit;
        assert_eq!(p.give(0x7 << 32, small, limit, true), Given::Full);
    }

    /// H35a `VICTORY_VK_MIPS_POOL_PRESSURE`: under memory pressure the
    /// limit is the pressure cap (never over the cap), with hysteresis, and
    /// the trim lets the oldest blocks of the fullest classes go down to it.
    #[test]
    fn pool_pressure_limit_has_hysteresis_and_trims_to_it() {
        assert_eq!(pool_limit_of(1024 << 20, 256 << 20, false), 1024 << 20);
        assert_eq!(pool_limit_of(1024 << 20, 256 << 20, true), 256 << 20);
        assert_eq!(pool_limit_of(128 << 20, 256 << 20, true), 128 << 20);
        // On under the low mark, off only over the high one.
        for marks in [
            (PRESSURE_LOW_MB, PRESSURE_HIGH_MB),
            (EARLY_LOW_MB, EARLY_HIGH_MB),
        ] {
            let (low, high) = marks;
            assert!(!pressed_next(false, low, marks));
            assert!(pressed_next(false, low - 1, marks));
            assert!(pressed_next(true, low + 1, marks));
            assert!(pressed_next(true, high - 1, marks));
            assert!(!pressed_next(true, high, marks));
        }
        // W4: the early marks start the trims before the old ones would.
        assert!(pressed_next(false, 2500, (EARLY_LOW_MB, EARLY_HIGH_MB)));
        assert!(!pressed_next(
            false,
            2500,
            (PRESSURE_LOW_MB, PRESSURE_HIGH_MB)
        ));
        let (small, big) = (64usize << 10, 1usize << 20);
        let mut p = Pool::default();
        let cap = u64::MAX;
        for at in [0x1, 0x2, 0x3] {
            assert_eq!(p.give(at << 32, big, cap, true), Given::Kept);
        }
        for at in [0x4, 0x5] {
            assert_eq!(p.give(at << 32, small, cap, true), Given::Kept);
        }
        assert_eq!(p.trim_to(u64::MAX), 0, "under the limit: nothing goes");
        let limit = (big + 2 * small) as u64;
        assert_eq!(p.trim_to(limit), 2);
        assert_eq!(p.bytes, limit);
        assert_eq!(p.evicted, vec![(0x1 << 32, big), (0x2 << 32, big)]);
        assert_eq!(p.take(big, false), Some((0x3 << 32, big, false)));
        assert_eq!(p.trim_to(0), 2, "an empty limit lets everything go");
        assert_eq!(p.bytes, 0);
    }

    /// W40-1 `VICTORY_VK_MIPS_POOL_PREFILL`: the classes that missed are
    /// made ahead, as often as they missed (at most four, less those held),
    /// room made by evicting other classes, never the class itself.
    #[test]
    fn pool_prefill_plans_the_missed_classes_within_budget() {
        let small = 64 << 10;
        let mid = class_size(300 << 10);
        let big = 1 << 20;
        let mut p = Pool::default();
        for _ in 0..6 {
            p.note_miss(mid);
        }
        p.note_miss(small);
        p.give(0x1 << 32, small, u64::MAX, false);
        let plan = p.prefill_plan(u64::MAX);
        assert_eq!(
            plan,
            vec![mid, mid, mid, mid],
            "four of mid, none of small (held)"
        );
        assert!(p.missed.is_empty(), "the list empties");
        assert!(p.prefill_plan(u64::MAX).is_empty());
        // A full pool: room from the other classes' oldest blocks.
        let limit = (2 * big) as u64;
        let mut q = Pool::default();
        q.give(0x2 << 32, big, limit, false);
        q.give(0x3 << 32, big, limit, false);
        q.note_miss(mid);
        q.note_miss(mid);
        let plan = q.prefill_plan(limit);
        assert_eq!(plan, vec![mid, mid]);
        assert_eq!(q.evicted, vec![(0x2 << 32, big)]);
        assert!(q.bytes + 2 * mid as u64 <= limit);
        // No room but the missed class's own: nothing.
        let mut r = Pool::default();
        r.give(0x4 << 32, mid, mid as u64, false);
        r.note_miss(mid);
        r.note_miss(mid);
        assert!(r.prefill_plan(mid as u64).is_empty());
        assert!(r.evicted.is_empty());
        // At most MISSED_MAX classes are remembered.
        let mut s = Pool::default();
        for i in 0..(MISSED_MAX + 4) {
            s.note_miss((i + 1) << 16);
        }
        assert_eq!(s.missed.len(), MISSED_MAX);
    }

    /// W40-1: each refusal of a lend is counted by its reason, and the
    /// successor link is made for the same description only; a release
    /// finds a live successor with a texture as its heir.
    #[test]
    fn succeed_counts_refusals_and_links_the_successor() {
        let ti = 0x5ecc_0006;
        let count = |i: usize| INHERIT_NO[i].load(Relaxed);
        let a = hand_out(&mip_range(ti, 2, 0));
        let empty = hand_out(&mip_range(ti, 2, 0));
        let b = hand_out(&mip_range(ti, 1, 0));
        let other_desc = hand_out(&mip_range(ti, 1, 64));
        let other_tex = hand_out(&mip_range(ti + 1, 1, 0));
        let before = count(INHERIT_OLD_UNSHOWN);
        assert!(!succeed_with(true, true, empty, b));
        assert!(count(INHERIT_OLD_UNSHOWN) > before);
        finish(a, Some((fake_image(2), true)), done(2), None);
        let before = count(INHERIT_KEY_MISMATCH);
        assert!(!succeed_with(true, true, a, other_desc));
        assert!(count(INHERIT_KEY_MISMATCH) > before);
        let before = count(INHERIT_TEXINFO_MISMATCH);
        assert!(!succeed_with(true, true, a, other_tex));
        assert!(count(INHERIT_TEXINFO_MISMATCH) > before);
        let successor = |h: u64| with_mips_ref(|m| record_ref(m, h).map(|r| r.successor).ok());
        assert_eq!(successor(a), Some(0), "no link to another description");
        // The empty handle's link was made (same description), with no heir:
        // neither empty nor B has a texture.
        assert_eq!(successor(empty), Some(b));
        assert!(with_mips(|m| heir(m, empty)).is_none());
        assert!(succeed_with(true, true, a, b));
        assert_eq!(successor(a), Some(b));
        let heir_of_a = with_mips(|m| heir(m, a)).expect("B has a texture");
        assert_eq!(heir_of_a.0, b);
        assert_eq!(heir_of_a.1.texture().image, shown_image(b).unwrap());
        // B shows an image now: a second lend is refused as such.
        let c = hand_out(&mip_range(ti, 1, 0));
        finish(c, Some((fake_image(1), true)), done(1), None);
        let before = count(INHERIT_NEW_HAS_VK);
        assert!(!succeed_with(true, false, a, c));
        assert!(count(INHERIT_NEW_HAS_VK) > before);
        assert_eq!(successor(a), Some(b), "no link without the switch");
        // A released successor is no heir; a stale old handle is counted.
        release(b);
        assert!(with_mips(|m| heir(m, a)).is_none());
        release(a);
        let before = count(INHERIT_STALE);
        assert!(!succeed_with(true, true, a, c));
        assert!(count(INHERIT_STALE) > before);
        for h in [empty, other_desc, other_tex, c] {
            release(h);
        }
    }

    #[test]
    fn hand_out_shows_store_found_image_immediately() {
        let ti = 0x5ecc_0099;
        let mut r = mip_range(ti, 2, 1024);
        // Valid 2D 1024x1024 11-mip RGBA8 console description so `shape_of` is `Some`.
        r.desc[0] = 3; // TEXTURE2D
        r.desc[4] = 1024;
        r.desc[6] = 1024;
        r.desc[7] = 1 | (11 << 16);
        r.desc[8] = 28; // DXGI_FORMAT_R8G8B8A8_UNORM
        r.desc[9] = 1; // sample_count
        r.content = Some(Content {
            path: 0xbeef_1234,
            index: 7,
        });
        let a = hand_out(&r);
        let img = fake_image(2);
        let img_handle = img.image;
        let name = Name {
            path: 0xbeef_1234,
            index: 7,
            first: 2,
        };
        let mut d = done(2);
        d.new = (2, 11);
        d.name = Some(name);
        finish(a, Some((img, true)), d, None);
        release(a);

        // Now `name` lives in the kept store: a new handle for it must be
        // immediately visible to `texture(b)` without bumping `NULLS`, report
        // `wants_reads == false`, and queue no worker job on `issued`.
        let nulls_before = NULLS.load(Relaxed);
        let imm_before = FOUND_IMMEDIATE.load(Relaxed);
        let b = hand_out(&r);
        assert!(FOUND_IMMEDIATE.load(Relaxed) > imm_before);
        assert!(!wants_reads(b));
        let vk = texture(b).expect("store-found handle shown immediately");
        assert_eq!(vk.texture().image, img_handle);
        assert_eq!(NULLS.load(Relaxed), nulls_before, "no null lookup");
        issued(b);
        assert!(
            with_mips_ref(|m| record_ref(m, b).is_ok_and(|rec| rec.ready.is_empty())),
            "no redundant worker job queued"
        );
        release(b);
        // Hold count returned to 0 (image back in kept, not leaked).
        assert!(with_mips_ref(|m| m
            .store
            .by_name
            .get(&name)
            .is_some_and(|e| e.users == 0)));
    }

    #[test]
    fn is_predecessor_tracks_one_and_two_hop_chains_past_old_release() {
        let ti = 0x5ecc_00aa;
        let a = hand_out(&mip_range(ti, 3, 0));
        let b = hand_out(&mip_range(ti, 2, 0));
        let c = hand_out(&mip_range(ti, 1, 0));
        finish(a, Some((fake_image(3), true)), done(3), None);
        assert!(succeed_with(true, true, a, b));
        assert!(is_predecessor(a, b));
        assert!(!is_predecessor(b, a));
        assert!(succeed_with(true, true, b, c));
        assert!(is_predecessor(b, c));
        assert!(is_predecessor(a, c), "2-hop predecessor chain");
        // Survives release of `a` (the common case when `vkdesc` syncs `b`/`c`).
        release(a);
        assert!(is_predecessor(a, b), "survives old handle release");
        assert!(is_predecessor(a, c), "2-hop survives oldest handle release");
        release(b);
        assert!(is_predecessor(b, c), "1-hop survives middle handle release");
        assert!(!is_predecessor(a, c), "2-hop stops once middle handle gone");
        release(c);
    }

    // ---- H34: the worker's order, prune and rounds (`prio`) ----------------

    /// A record of texinfo `texinfo` asking for levels from `target`, with
    /// no shape (a round takes its change and drops it: no card work), in a
    /// [`Mips`] of the test's own.
    fn local_record(texinfo: usize, target: u32) -> Record {
        Record {
            range: mip_range(texinfo, target, 0),
            key: [0; 14],
            shape: None,
            shown: None,
            vk: None,
            target,
            changes: VecDeque::new(),
            next_change: 0,
            ready: VecDeque::new(),
            busy: false,
            begun: false,
            cpu_image: None,
            loaded: None,
            successor: 0,
            predecessor: 0,
        }
    }

    #[test]
    fn a_superseded_handles_queued_changes_are_all_dropped_or_none() {
        let mut m = Mips::default();
        let old = insert(&mut m, local_record(7, 3));
        let new = insert(&mut m, local_record(7, 1));
        record(&mut m, old).ok().unwrap().successor = new;
        let ready = |m: &mut Mips, firsts: &[u32]| {
            let r = record(m, old).ok().unwrap();
            r.ready = firsts.iter().map(|&f| done(f)).collect();
        };
        // The successor asks for levels 1.. : changes to 3 and 2 superseded.
        ready(&mut m, &[3, 2]);
        assert_eq!(prune_superseded(&mut m, old), 2);
        assert!(record_ref(&m, old).ok().unwrap().ready.is_empty());
        // One change finer than the successor's: all kept.
        ready(&mut m, &[2, 0]);
        assert_eq!(prune_superseded(&mut m, old), 0);
        assert_eq!(record_ref(&m, old).ok().unwrap().ready.len(), 2);
        // A busy handle's queue is not touched (its item is under way).
        ready(&mut m, &[3]);
        record(&mut m, old).ok().unwrap().busy = true;
        assert_eq!(prune_superseded(&mut m, old), 0);
        record(&mut m, old).ok().unwrap().busy = false;
        // The successor gone: nothing is superseded.
        let _ = free(&mut m, new);
        assert_eq!(prune_superseded(&mut m, old), 0);
        // No successor at all.
        let lone = insert(&mut m, local_record(8, 2));
        record(&mut m, lone).ok().unwrap().ready.push_back(done(2));
        assert_eq!(prune_superseded(&mut m, lone), 0);
    }

    /// [`local_record`] with a shape (a 1024x1024 11-level RGBA8 2D
    /// texture): a round makes a job of its change.
    fn shaped_record(texinfo: usize, target: u32) -> Record {
        let mut r = local_record(texinfo, target);
        let mut d = [0u32; 14];
        d[0] = 3; // TEXTURE2D
        d[4] = 1024;
        d[6] = 1024;
        d[7] = 1 | (11 << 16);
        d[8] = 28; // DXGI_FORMAT_R8G8B8A8_UNORM
        d[9] = 1;
        r.key = desc_key(&d);
        r.shape = shape_of(&r.key, None).map(Arc::new);
        assert!(r.shape.is_some(), "a shape for the test description");
        r
    }

    #[test]
    fn a_round_drops_the_superseded_before_taking_them_only_with_prio() {
        for prio_on in [true, false] {
            let mut m = Mips::default();
            let old = insert(&mut m, shaped_record(9, 2));
            let new = insert(&mut m, shaped_record(9, 0));
            record(&mut m, old).ok().unwrap().successor = new;
            record(&mut m, old).ok().unwrap().ready.push_back(done(2));
            m.work.push_back(old);
            let jobs = take_round(&mut m, prio_on, None);
            assert!(m.work.is_empty());
            let r = record_ref(&m, old).ok().unwrap();
            assert!(r.ready.is_empty());
            if prio_on {
                assert!(jobs.is_empty(), "superseded: no image, no item");
                assert!(!r.busy);
            } else {
                assert_eq!(jobs.len(), 1, "H33: the round takes it");
                assert!(r.busy);
            }
        }
    }

    /// 130 handles queued, every one with a change: a round takes 128; the
    /// two left are the FIFO's last without ranks, the two coldest with.
    #[test]
    fn an_over_full_round_leaves_the_coldest_queued_when_ranked() {
        let fill = |m: &mut Mips| -> Vec<u64> {
            (0..ROUND_CAP + 2)
                .map(|i| {
                    let h = insert(m, local_record(0x100 + i, 1));
                    record(m, h).ok().unwrap().ready.push_back(done(1));
                    m.work.push_back(h);
                    h
                })
                .collect()
        };
        // First come without ranks: the last two stay.
        let mut m = Mips::default();
        let hs = fill(&mut m);
        let _ = take_round(&mut m, true, None);
        assert_eq!(
            m.work.iter().copied().collect::<Vec<_>>(),
            vec![hs[ROUND_CAP], hs[ROUND_CAP + 1]]
        );
        // Ranked: the first two are cold (last used long ago), the rest on
        // screen; the first two stay, in their order.
        let mut m = Mips::default();
        let hs = fill(&mut m);
        let now = 1000;
        let at = Instant::now();
        let ranks: HashMap<u64, prio::Cand> = hs
            .iter()
            .enumerate()
            .map(|(i, &h)| {
                (
                    h,
                    prio::Cand {
                        unshown: false,
                        last_use: Some(if i < 2 { 1 } else { now }),
                        completed: at,
                        cur_first: Some(3),
                        target_first: 1,
                    },
                )
            })
            .collect();
        let _ = take_round(&mut m, true, Some(&(ranks, now)));
        assert_eq!(
            m.work.iter().copied().collect::<Vec<_>>(),
            vec![hs[0], hs[1]]
        );
        // Every handle taken lost its change (no shape); the two left keep
        // theirs.
        assert_eq!(record_ref(&m, hs[0]).ok().unwrap().ready.len(), 1);
        assert!(record_ref(&m, hs[2]).ok().unwrap().ready.is_empty());
    }

    #[test]
    fn a_handle_queued_twice_gives_a_round_one_job() {
        for prio_on in [true, false] {
            let mut m = Mips::default();
            let h = insert(&mut m, shaped_record(0x300, 1));
            {
                let r = record(&mut m, h).ok().unwrap();
                r.ready.push_back(done(2));
                r.ready.push_back(done(1));
            }
            m.work.push_back(h);
            m.work.push_back(h);
            let jobs = take_round(&mut m, prio_on, None);
            assert_eq!(jobs.len(), 1, "one job a handle at a time");
            assert_eq!(jobs[0].done.first, 2, "its oldest change first");
            let r = record_ref(&m, h).ok().unwrap();
            assert!(r.busy);
            assert_eq!(r.ready.len(), 1, "its next change waits for `finish`");
            assert!(m.work.is_empty(), "`finish` queues it again");
        }
    }

    #[test]
    fn clamped_first_drops_finest_mips_for_large_sampled_2d_only() {
        let sampled = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
        let mk = |w: u32, h: u32, mips: u32, usage: vk::ImageUsageFlags| tex::TextureDesc {
            dxgi: 98,
            image_type: vk::ImageType::TYPE_2D,
            extent: vk::Extent3D {
                width: w,
                height: h,
                depth: 1,
            },
            mips,
            layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            usage,
            source: None,
        };
        assert_eq!(clamped_first(&mk(4096, 4096, 13, sampled), 0, 0), 0);
        assert_eq!(clamped_first(&mk(4096, 4096, 13, sampled), 0, 1024), 2);
        assert_eq!(clamped_first(&mk(2048, 2048, 12, sampled), 0, 1024), 1);
        assert_eq!(clamped_first(&mk(2048, 1024, 12, sampled), 0, 1024), 1);
        assert_eq!(clamped_first(&mk(1024, 1024, 11, sampled), 0, 1024), 0);
        assert_eq!(clamped_first(&mk(2048, 2048, 12, sampled), 3, 1024), 3);
        // Never clamps render targets, UAVs, or flat (<4 mip) UI textures.
        assert_eq!(
            clamped_first(
                &mk(2048, 2048, 12, sampled | vk::ImageUsageFlags::STORAGE),
                0,
                1024
            ),
            0
        );
        assert_eq!(clamped_first(&mk(2048, 2048, 1, sampled), 0, 1024), 0);
        // BC textures with 2 mips clamp, while uncompressed 2-mip textures do not.
        assert_eq!(clamped_first(&mk(2048, 2048, 2, sampled), 0, 1024), 1);
        let mut rgba = mk(2048, 2048, 2, sampled);
        rgba.dxgi = 28;
        assert_eq!(clamped_first(&rgba, 0, 1024), 0);
    }
}
