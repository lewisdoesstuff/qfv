//! Image memory: 16–32 MiB blocks sub-allocated per memory type, and an
//! aliasing pool for render targets whose lifetimes don't overlap
//! (`VICTORY_ALIAS_TARGETS` saves ~1 GB on D3D12; built after M2's first
//! picture gate, interface now). Package: WP-14 (needs WP-03).

use std::cmp::Reverse;
use std::collections::{BTreeSet, HashMap};

use ash::vk;

use crate::device::Device;
use crate::error::{Error, Result};
use crate::mem::grace;

/// What the quarantine holds: a block's memory (with its bytes), or a
/// retired alias-pool image. An alias-pool image is sparse: its card
/// address is its own and goes back with `vkDestroyImage` (run 1887), while
/// its tiles are the pool's and go back to the pool at once. The image's
/// mask has bit `b` set when a tile of the pool's block `b` was bound to it
/// (VRAM reclaim #4: such a block is not freed while the image is held).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Held {
    Memory(vk::DeviceMemory, u64),
    Image(vk::Image, u64),
}

/// One quarantine entry: what is held, since when, and whether the frame
/// gate has held it past its time (counted once).
#[derive(Clone, Copy, Debug)]
struct Quarantined {
    held: Held,
    stamp: grace::Stamp,
    gated: bool,
}

/// Sentinel `ImagePlace::block` for images backed by [`AliasPool`] via
/// `vkQueueBindSparse` (Wave 10: render-target physical-page aliasing).
pub const ALIAS_BLOCK: u32 = u32::MAX;

/// A place in an image arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImagePlace {
    pub memory: vk::DeviceMemory,
    pub offset: u64,
    pub size: u64,
    pub block: u32,
}

/// One `vkAllocateMemory` block: a standard block of `block_bytes` that is
/// sub-allocated, or a dedicated block for one oversize request.
struct Block {
    memory: vk::DeviceMemory,
    /// Bytes the driver holds for this block.
    bytes: u64,
    /// The memory type index the block was allocated from.
    ty: u32,
    /// An oversize request with its own memory; freed as soon as it is free.
    dedicated: bool,
    /// Free ranges `(offset, len)`, sorted by offset, never touching.
    free: Vec<(u64, u64)>,
    /// Bytes of live places in this block.
    used: u64,
    /// Size class of the places it takes (`class_of`; 12-03).
    class: u8,
    /// The longest range in `free` (0 if none): a block with
    /// `max_free < size` cannot take the place, without a look at `free`.
    max_free: u64,
}

impl Block {
    /// Recomputes `max_free` from `free` (after a take or a give-back).
    fn refresh_max_free(&mut self) {
        self.max_free = self.free.iter().map(|&(_, l)| l).max().unwrap_or(0);
    }

    /// Whether some free range holds `size` bytes at an `align`-aligned
    /// offset (what `take_range` would find).
    fn fits(&self, size: u64, align: u64) -> bool {
        if self.max_free < size {
            return false;
        }
        // The aligned start is at most `align - 1` into a range.
        if self.max_free >= size.saturating_add(align - 1) {
            return true;
        }
        self.free
            .iter()
            .any(|&(off, len)| len >= size && align_up(off, align) + size <= off + len)
    }
}

/// `off` rounded up to a multiple of `align` (a mask for the powers of two
/// Vulkan reports; a division otherwise).
#[inline]
fn align_up(off: u64, align: u64) -> u64 {
    if align.is_power_of_two() {
        (off + align - 1) & !(align - 1)
    } else {
        off.div_ceil(align) * align
    }
}

/// `VICTORY_VK_ARENA_FIT=first`: first fit over every block, as before
/// 12-03. Default: places of one size class share blocks, and the fullest
/// block that fits takes a place, so the emptiest blocks drain and go back
/// to the driver (run 1246: 8704 MB held for 5355 MB in use, the 3.4 GB
/// over budget that held back every texture grow).
fn first_fit() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("VICTORY_VK_ARENA_FIT").as_deref() == Ok("first"))
}

/// Size classes (with `VICTORY_VK_ARENA_FIT=first`, every place is class 0):
/// - 0: tiny / mip-tails (`<= 128 KiB`) — permanent, never shrink, packed
///   together so they never pin shrinkable blocks alive.
/// - 1: shrinkable small (`128 KiB..1 MiB`) — when residency shrinks these to
///   `<= 128 KiB` mip-tails, the new tails land in class 0 and class-1 blocks
///   empty completely and return to WDDM.
/// - 2: mid (`1 MiB..16 MiB`)
/// - 3: big (`>= 16 MiB`)
fn class_of(size: u64) -> u8 {
    if first_fit() {
        0
    } else if size <= (128 << 10) {
        0
    } else if size < (1 << 20) {
        1
    } else if size < (16 << 20) {
        2
    } else {
        3
    }
}

pub struct ImageArena {
    block_bytes: u64,
    /// Slots are reused after their block goes back to the driver, so a
    /// `ImagePlace::block` is an index into this list.
    blocks: Vec<Option<Block>>,
    /// Sum of `Block::bytes` over the live blocks.
    driver_bytes: u64,
    /// Sum of the sizes of the live places.
    in_use: u64,
    /// When the shape was last logged.
    said: Option<std::time::Instant>,
    /// Blocks being drained (`pick_drain`): no new place goes into them.
    draining: Vec<u32>,
    /// Emptied blocks (and dedicated images' memory), and retired alias-pool
    /// images, held before they go back to the driver: `quarantine_ms` and
    /// [`grace::quarantine_frames`] frames the card finished.
    quarantine: Vec<Quarantined>,
    /// `VICTORY_VK_QUARANTINE_REUSE`: the memory type of each held memory
    /// that was a dedicated block's (an emptied shared block's is not here).
    held_dedicated: std::collections::HashMap<vk::DeviceMemory, u32>,
    /// Entries the frame gate held past their time, since the start
    /// (`say_shape`).
    frame_gated: u64,
    /// Wave 10: physical-page aliasing pool for transient render targets.
    alias: AliasPool,
    /// main 12-09 (WPR 1750: `alloc` was the process's top self-time
    /// function, a walk of every block and every free range under the
    /// arena's lock): the standard blocks of each (memory type, size class),
    /// fullest first and then by index, as `alloc` prefers them.
    by_class: HashMap<(u32, u8), BTreeSet<(Reverse<u64>, u32)>>,
    /// The empty standard blocks, by (bytes, index): a warm spare of the
    /// wanted block size takes a place of any class.
    empty: BTreeSet<(u64, u32)>,
    /// Slots of `blocks` that are `None`, lowest first (`insert` reuses the
    /// lowest).
    vacant: BTreeSet<u32>,
    /// `maxMemoryAllocationCount` of the device (read at the first `alloc`;
    /// 4,096 on NVIDIA under Windows), for [`AllocCaps`].
    alloc_limit: u32,
    /// [`full_blocks_at_cap_on`], read once (tests set it).
    full_blocks_at_cap: bool,
    /// Tests: the live allocation count [`alloc_with`](Self::alloc_with)
    /// sees, in place of `vram::live_allocs`.
    #[cfg(test)]
    live_override: Option<u64>,
}

/// VRAM reclaim (12-18 playtest, `victory-latest.log`: 15,552 MB of a
/// 14,883 MB budget in cutscenes, +556 MB held after them, heavy pop-in in
/// dense driving): the arena's figures for the 10 s memory line
/// ([`report`]), kept without the arena's lock.
pub mod stats {
    use std::sync::atomic::{AtomicU32, AtomicU64};
    /// Dedicated blocks (their own `vkAllocateMemory`) alive, and their bytes.
    pub static DEDICATED_LIVE: AtomicU64 = AtomicU64::new(0);
    pub static DEDICATED_BYTES: AtomicU64 = AtomicU64::new(0);
    /// Every block of the arena alive (standard, dedicated and alias-pool).
    pub static BLOCKS_LIVE: AtomicU64 = AtomicU64::new(0);
    /// Requests at or over the dedicated threshold placed in a shared block
    /// because the live allocations were at [`super::AllocCaps`] (#1's guard).
    pub static CAPPED: AtomicU64 = AtomicU64::new(0);
    /// Dedicated allocations the driver refused that a shared block took.
    pub static DEDICATED_FAIL_FALLBACK: AtomicU64 = AtomicU64::new(0);
    /// New small-class blocks made full size because the live allocations
    /// were at the soft cap.
    pub static BIG_FOR_CAP: AtomicU64 = AtomicU64::new(0);
    /// #3: quarantine entries released early under pressure (before the
    /// quarantine's time and full frame gate), and their bytes.
    pub static PRESSURE_RELEASED: AtomicU64 = AtomicU64::new(0);
    pub static PRESSURE_RELEASED_BYTES: AtomicU64 = AtomicU64::new(0);
    /// #3: the card's last fill, per mille of the budget (0: no figure).
    pub static FILL_PM: AtomicU32 = AtomicU32::new(0);
    /// #4: the alias pool's live tiles, its blocks, and blocks freed.
    pub static ALIAS_LIVE_TILES: AtomicU64 = AtomicU64::new(0);
    pub static ALIAS_BLOCKS: AtomicU64 = AtomicU64::new(0);
    pub static ALIAS_SHRUNK: AtomicU64 = AtomicU64::new(0);
    /// `VICTORY_VK_QUARANTINE_REUSE`: dedicated requests served from held
    /// memory of their size (no `vkAllocateMemory`), and their bytes.
    pub static REUSED: AtomicU64 = AtomicU64::new(0);
    pub static REUSED_BYTES: AtomicU64 = AtomicU64::new(0);
    /// Quarantine: entries and bytes of memory held now.
    pub static QUARANTINED: AtomicU64 = AtomicU64::new(0);
    pub static QUARANTINED_BYTES: AtomicU64 = AtomicU64::new(0);

    /// `a -= v`, stopping at 0 (several arenas and the tests share these).
    pub(super) fn sat_sub(a: &AtomicU64, v: u64) {
        let _ = a.fetch_update(
            std::sync::atomic::Ordering::Relaxed,
            std::sync::atomic::Ordering::Relaxed,
            |x| Some(x.saturating_sub(v)),
        );
    }
}

/// The arena's part of the 10 s memory line (`vk card memory by
/// allocator`): dedicated blocks, the live allocation guard, the pressure
/// releases and the alias pool. Lock-free.
pub fn report() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let s = |a: &std::sync::atomic::AtomicU64| a.load(Relaxed);
    let caps = AllocCaps::from_env(DEFAULT_ALLOC_LIMIT);
    format!(
        "ded={} ded_mb={} ded_min_kb={} blocks={} allocs={}/{} soft={} hard={} capped={} big_for_cap={} ded_fail_fb={} \
         q={} q_mb={} q_pressure_rel={} q_pressure_mb={} q_reused={} q_reused_mb={} fill_pm={} \
         alias_live_mb={} alias_mb={} alias_shrunk={}",
        s(&stats::DEDICATED_LIVE),
        s(&stats::DEDICATED_BYTES) >> 20,
        dedicated_min() >> 10,
        s(&stats::BLOCKS_LIVE),
        crate::vram::live_allocs(),
        crate::vram::peak_allocs(),
        caps.soft,
        caps.hard,
        s(&stats::CAPPED),
        s(&stats::BIG_FOR_CAP),
        s(&stats::DEDICATED_FAIL_FALLBACK),
        s(&stats::QUARANTINED),
        s(&stats::QUARANTINED_BYTES) >> 20,
        s(&stats::PRESSURE_RELEASED),
        s(&stats::PRESSURE_RELEASED_BYTES) >> 20,
        s(&stats::REUSED),
        s(&stats::REUSED_BYTES) >> 20,
        stats::FILL_PM.load(Relaxed),
        (s(&stats::ALIAS_LIVE_TILES) * ALIAS_TILE) >> 20,
        (s(&stats::ALIAS_BLOCKS) * ALIAS_BLOCK_BYTES) >> 20,
        s(&stats::ALIAS_SHRUNK),
    )
}

/// `maxMemoryAllocationCount` before the device is known (NVIDIA, Windows).
const DEFAULT_ALLOC_LIMIT: u32 = 4096;

/// Below this size a dedicated request falls back to a shared block once
/// the live allocations reach the soft cap: the threshold before 12-18.
const LEGACY_DEDICATED_MIN: u64 = 4 << 20;

/// VRAM reclaim #1's guard: NVIDIA on Windows allows 4,096 live
/// `vkAllocateMemory` objects; past that an allocation fails
/// (`ERROR_TOO_MANY_OBJECTS` / `ERROR_OUT_OF_HOST_MEMORY`). With the 1 MiB
/// dedicated threshold the arena can make thousands of them, so:
/// - at `soft` live allocations (`VICTORY_VK_ALLOC_SOFT_CAP`, default 2,800,
///   at most 70 % of the device's limit) a 1-4 MiB request goes into a
///   shared block (as before 12-18); 4 MiB and up stay dedicated;
/// - at `hard` (`VICTORY_VK_ALLOC_HARD_CAP`, default 3,400, at most 85 %)
///   every request that fits a block goes into one.
///
/// `VICTORY_VK_ALLOC_CAP=0` turns the guard off (not advised).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllocCaps {
    pub soft: u64,
    pub hard: u64,
}

impl AllocCaps {
    /// The caps for a device that allows `limit` allocations.
    pub fn new(limit: u32, soft: u64, hard: u64) -> AllocCaps {
        let limit = u64::from(limit.max(1));
        let hard = hard.min(limit * 85 / 100);
        AllocCaps {
            soft: soft.min(limit * 70 / 100).min(hard),
            hard,
        }
    }

    /// The caps from the environment, for a device that allows `limit`.
    pub fn from_env(limit: u32) -> AllocCaps {
        static ENV: std::sync::OnceLock<Option<(u64, u64)>> = std::sync::OnceLock::new();
        let env = *ENV.get_or_init(|| {
            if std::env::var("VICTORY_VK_ALLOC_CAP").is_ok_and(|v| v.trim() == "0") {
                return None;
            }
            let num = |k: &str, d: u64| {
                std::env::var(k)
                    .ok()
                    .and_then(|v| v.trim().parse::<u64>().ok())
                    .unwrap_or(d)
            };
            Some((
                num("VICTORY_VK_ALLOC_SOFT_CAP", 2800),
                num("VICTORY_VK_ALLOC_HARD_CAP", 3400),
            ))
        });
        match env {
            Some((soft, hard)) => AllocCaps::new(limit, soft, hard),
            None => AllocCaps {
                soft: u64::MAX,
                hard: u64::MAX,
            },
        }
    }
}

/// Whether a request of `size` at `align` gets its own memory: it does not
/// fit a block with its alignment slack (always), or it meets `ded_min` and
/// the live allocations (`live`) leave room under `caps`. The second value
/// says the guard turned a dedicated request into a shared one.
fn wants_dedicated(
    size: u64,
    align: u64,
    block_bytes: u64,
    ded_min: u64,
    live: u64,
    caps: AllocCaps,
) -> (bool, bool) {
    if size.saturating_add(align - 1) > block_bytes {
        return (true, false);
    }
    if ded_min == 0 || size < ded_min {
        return (false, false);
    }
    if live >= caps.hard || (live >= caps.soft && size < LEGACY_DEDICATED_MIN) {
        return (false, true);
    }
    (true, false)
}

/// #3 (`VICTORY_VK_QUARANTINE_PRESSURE`, default on; `=0` off): at or over
/// [`PRESSURE_FILL_PM`] of the card's budget, the quarantine lets memory go
/// once [`pressure_frames`] frames the card finished have passed since it was
/// let go, without the quarantine's time (1.5 s) or its full 30 frames: in a
/// low-fps cutscene those held 0.1-0.46 GB at the peak. Strictly card-gated:
/// every let-go comes after the place's last epoch (the retire queue), and
/// the frames gate covers work recorded before it; the texture-header hold
/// (`desc::tic_hold`, stale headers of destroyed views) still applies.
fn pressure_release_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_QUARANTINE_PRESSURE").map_or(true, |v| v.trim() != "0")
    })
}

/// The fill (per mille of the budget) from which #3 releases early.
const PRESSURE_FILL_PM: u32 = 950;

/// Frames the card must finish after a let-go under pressure
/// (`VICTORY_VK_QUARANTINE_PRESSURE_FRAMES`, default 4, at least 2): more
/// than the frames in flight, so every list recorded before the let-go has
/// finished on the card.
fn pressure_frames() -> u64 {
    static F: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *F.get_or_init(|| {
        std::env::var("VICTORY_VK_QUARANTINE_PRESSURE_FRAMES")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(4)
            .max(2)
    })
}

/// `VICTORY_VK_QUARANTINE_REUSE` (default on; `=0` off): a dedicated request
/// takes held dedicated memory of exactly its size and memory type instead
/// of a new `vkAllocateMemory`, once [`pressure_frames`] frames the card
/// finished have passed since that memory was let go.
///
/// **Why.** Dedicated memory a retired texture leaves waits in the
/// quarantine (1.5 s and 30 frames) and then for the texture-header hold
/// (`desc::tic_hold`: until its views' header indices are reused, or 30 s
/// under pressure). A 4K city drive (12-19) held 0.3-0.8 GB there on a card
/// whose textures could not grow for want of 1.5-2.4 GB, while the same
/// sizes were being allocated again (2,733 KiB x118, 1,367 KiB x210,
/// 8,640 KiB x45 live at once). What the hold protects is the *mapping*: the
/// card read a destroyed view's header up to ~10 s late, and that is a
/// fault only once the memory under it is back with the driver (runs
/// 1867/1868 and 1321: clean while it stays mapped). Memory bound to a new
/// image is still mapped; places in shared blocks have always been reused
/// this way, at once. The frames gate is #3's: every list recorded before
/// the let-go has finished on the card.
fn quarantine_reuse_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_QUARANTINE_REUSE").map_or(true, |v| v.trim() != "0")
    })
}

/// The card's fill now (`usage` of `budget` bytes), for #3. The residency
/// feed and [`idle_tick`] call it.
pub fn note_fill(usage: u64, budget: u64) {
    let pm = if budget == 0 {
        0
    } else {
        (usage.saturating_mul(1000) / budget).min(u64::from(u32::MAX)) as u32
    };
    stats::FILL_PM.store(pm, std::sync::atomic::Ordering::Relaxed);
}

/// The quarantine's gate at fill `fill_pm`: (time, frames) as before, or #3's
/// frames-only gate under pressure; with the plain gate when they differ.
fn quarantine_gate(
    fill_pm: u32,
) -> (
    (std::time::Duration, u64),
    Option<(std::time::Duration, u64)>,
) {
    let normal = (
        std::time::Duration::from_millis(quarantine_ms()),
        grace::quarantine_frames(),
    );
    if pressure_release_on() && fill_pm >= PRESSURE_FILL_PM {
        let frames = if normal.1 == 0 {
            pressure_frames()
        } else {
            pressure_frames().min(normal.1)
        };
        let early = (std::time::Duration::ZERO, frames);
        if early != normal {
            return (early, Some(normal));
        }
    }
    (normal, None)
}

/// #4 (`VICTORY_VK_ALIAS_SHRINK`, default on; `=0`: the pool only grows):
/// trailing 64 MiB alias-pool blocks whose tiles are all free go back to the
/// driver (through the quarantine), keeping [`ALIAS_SPARE_BLOCKS`] empty
/// ones warm.
fn alias_shrink_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_ALIAS_SHRINK").map_or(true, |v| v.trim() != "0"))
}

/// #1's second half (`VICTORY_VK_ALLOC_CAP_FULL_BLOCKS=1`; default OFF): at
/// the soft allocation cap a new shared block is a full block, whatever its
/// class (small blocks otherwise cost one allocation each). Off because it
/// measured worse (vice-city-drive 12-18, same exe, A/B by env): on, p99
/// 67-78 ms with 345-595 ms title-side hitches (card idle, our phases
/// ~25 ms); off, p99 47-52 ms, max 72-156 ms. On it held 2,950-3,100 live
/// allocations (peak 3,608), off 3,380-3,690 (peak 3,792).
fn full_blocks_at_cap_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_ALLOC_CAP_FULL_BLOCKS").is_ok_and(|v| v.trim() == "1")
    })
}

/// Empty trailing alias blocks kept (no `vkAllocateMemory` churn when the
/// targets of one frame come and go).
const ALIAS_SPARE_BLOCKS: usize = 1;

/// Main 12-04 (Wave 8): block size for `class_small` (`< 1 MiB` textures),
/// `VICTORY_VK_SMALL_BLOCK_MB` (default 4 MiB, clamped to `<= block_bytes`).
/// 32 MiB blocks for `< 1 MiB` textures trapped 1.32 GB of free holes across 68
/// partially-empty blocks after residency shrinks; 4 MiB blocks empty and return
/// to WDDM cleanly.
fn small_block_bytes(block_bytes: u64) -> u64 {
    static SZ: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let want = *SZ.get_or_init(|| {
        let mb: u64 = std::env::var("VICTORY_VK_SMALL_BLOCK_MB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4);
        mb.max(1).saturating_mul(1 << 20)
    });
    want.min(block_bytes)
}

/// Main 12-04 (Wave 7): images at least this large (`VICTORY_VK_DEDICATED_MIN_MB`,
/// default 1 MiB since the 12-18 VRAM reclaim, 4 before; 0 disables) get their
/// own `vkAllocateMemory` block instead of sub-allocating inside 32 MiB arena
/// blocks. When residency shrinks or retires a large texture, 100% of its VRAM
/// returns to WDDM with zero fragmentation slack and zero block-drain moves.
/// The 12-18 playtest held 1-4 MiB textures in shared blocks whose holes
/// never went back; [`AllocCaps`] keeps the allocation count safe.
fn dedicated_min() -> u64 {
    static MIN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        let mb: u64 = std::env::var("VICTORY_VK_DEDICATED_MIN_MB")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(1);
        mb.saturating_mul(1 << 20)
    })
}

/// Main 12-04 (runs 1319/1320: device lost with the drain freeing blocks;
/// 1321 with empty blocks kept: none): an emptied block goes back to the
/// driver this long after (`VICTORY_VK_ARENA_QUARANTINE_MS`, default 1500;
/// 0: at once, as before; still gated by `grace::quarantine_frames` and
/// `tic_hold`).
fn quarantine_ms() -> u64 {
    static Q: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *Q.get_or_init(|| {
        std::env::var("VICTORY_VK_ARENA_QUARANTINE_MS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1500)
    })
}

/// W35: the device and arena [`idle_tick`] judges ([`register_idle`]).
type IdleRef = (
    std::sync::Weak<Device>,
    std::sync::Weak<std::sync::Mutex<ImageArena>>,
);

fn idle_ref() -> &'static std::sync::Mutex<Option<IdleRef>> {
    static R: std::sync::OnceLock<std::sync::Mutex<Option<IdleRef>>> = std::sync::OnceLock::new();
    R.get_or_init(|| std::sync::Mutex::new(None))
}

/// W35: the backend's device and image arena, for [`idle_tick`].
pub fn register_idle(
    dev: &std::sync::Arc<Device>,
    arena: &std::sync::Arc<std::sync::Mutex<ImageArena>>,
) {
    *idle_ref().lock().unwrap_or_else(|e| e.into_inner()) = Some((
        std::sync::Arc::downgrade(dev),
        std::sync::Arc::downgrade(arena),
    ));
}

/// W35 idle ticks that judged the quarantine, and ones that found the arena
/// busy (its owner sweeps it then anyway).
pub static IDLE_TICKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static IDLE_BUSY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How often [`idle_tick`] judges at most.
const IDLE_TICK_MS: u64 = 250;

/// W35 (`VICTORY_VK_W35_VRAM_FIX`, `desc::tic_hold` "W35"): called at each
/// flip the card finished (`Submitter::present`'s retire). At most every
/// [`IDLE_TICK_MS`], without waiting for the arena's lock: reads the card's
/// budget (the cheap figure), and judges the quarantine ([`ImageArena::
/// tick`]) with the excess over the low mark when the fill is over the high
/// mark (`VICTORY_VK_RES_HIGH` / `_LOW`, the residency's marks).
pub fn idle_tick() {
    use std::sync::atomic::Ordering::Relaxed;
    let w35 = crate::desc::tic_hold::w35_on();
    if !w35 && !pressure_release_on() {
        return;
    }
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    static NEXT_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now_ms = START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64
        + 1;
    let next = NEXT_MS.load(Relaxed);
    if now_ms < next
        || NEXT_MS
            .compare_exchange(next, now_ms + IDLE_TICK_MS, Relaxed, Relaxed)
            .is_err()
    {
        return;
    }
    let Some((dev, arena)) = idle_ref()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|(d, a)| Some((d.upgrade()?, a.upgrade()?)))
    else {
        return;
    };
    let b = super::budget_fast(&dev);
    note_fill(b.device_usage, b.device_budget);
    // #3: without W35 the idle tick only judges the quarantine under
    // pressure (W35 off was no tick at all before).
    if !w35 && stats::FILL_PM.load(Relaxed) < PRESSURE_FILL_PM {
        return;
    }
    let over = if w35 && crate::desc::tic_hold::on() {
        static MARKS: std::sync::OnceLock<victory_mem::Watermarks> = std::sync::OnceLock::new();
        let marks = MARKS.get_or_init(|| {
            victory_mem::Watermarks::from_percent(
                std::env::var("VICTORY_VK_RES_HIGH").ok().as_deref(),
                std::env::var("VICTORY_VK_RES_LOW").ok().as_deref(),
            )
        });
        over_low(&b, marks)
    } else {
        0
    };
    let Ok(mut a) = arena.try_lock() else {
        IDLE_BUSY.fetch_add(1, Relaxed);
        return;
    };
    IDLE_TICKS.fetch_add(1, Relaxed);
    a.tick(&dev.device, over);
}

/// The card's bytes over the low mark when its fill is over the high mark
/// (0 otherwise, or with no figure).
fn over_low(b: &victory_mem::Budget, marks: &victory_mem::Watermarks) -> u64 {
    if b.device_budget == 0 || b.device_fill() <= marks.high {
        return 0;
    }
    let low = (b.device_budget as f64 * marks.low) as u64;
    b.device_usage.saturating_sub(low)
}

impl ImageArena {
    pub fn new(block_bytes: u64) -> ImageArena {
        assert!(block_bytes > 0, "ImageArena: zero-byte blocks");
        ImageArena {
            block_bytes,
            blocks: Vec::new(),
            driver_bytes: 0,
            in_use: 0,
            said: None,
            draining: Vec::new(),
            quarantine: Vec::new(),
            held_dedicated: std::collections::HashMap::new(),
            frame_gated: 0,
            alias: AliasPool::new(),
            by_class: HashMap::new(),
            empty: BTreeSet::new(),
            vacant: BTreeSet::new(),
            alloc_limit: DEFAULT_ALLOC_LIMIT,
            full_blocks_at_cap: full_blocks_at_cap_on(),
            #[cfg(test)]
            live_override: None,
        }
    }

    /// Hands an emptied block's memory back, after the quarantine.
    fn let_go(&mut self, dev: &ash::Device, memory: vk::DeviceMemory, bytes: u64) {
        if quarantine_ms() == 0 {
            self.driver_bytes -= bytes;
            release(dev, memory, bytes);
            return;
        }
        self.hold(Held::Memory(memory, bytes));
    }

    /// Releases the quarantined blocks and images whose time is up and
    /// whose frames the card has finished ([`grace`]).
    fn sweep(&mut self, dev: &ash::Device) {
        if self.quarantine.is_empty() {
            return;
        }
        self.sweep_at(dev, std::time::Instant::now(), grace::frames_done());
    }

    /// `sweep` at `now` with `frames_now` frames finished.
    fn sweep_at(&mut self, dev: &ash::Device, now: std::time::Instant, frames_now: u64) {
        let fill = stats::FILL_PM.load(std::sync::atomic::Ordering::Relaxed);
        let (gate, normal) = quarantine_gate(fill);
        let ready = self.take_ready_gated(now, frames_now, gate.0, gate.1, normal);
        self.release_all(dev, ready);
    }

    /// Gives back what the quarantine let go, then the alias pool's empty
    /// trailing blocks no held image names any more (#4).
    fn release_all(&mut self, dev: &ash::Device, ready: Vec<Held>) {
        let any_image = ready.iter().any(|h| matches!(h, Held::Image(..)));
        for h in ready {
            match h {
                Held::Memory(m, bytes) => release(dev, m, bytes),
                // SAFETY: retired at its last epoch (`retire_image`) and held
                // since; no work of ours names it, and the handle is ours.
                Held::Image(image, _) => unsafe { dev.destroy_image(image, None) },
            }
        }
        if any_image {
            self.shrink_alias(dev);
        }
        self.publish();
    }

    /// `sweep` without the driver: takes out what may go back at `now` with
    /// `frames_now` frames finished (the bytes of memory taken leave
    /// `driver_bytes`), and counts what only the frame gate still holds.
    #[cfg(test)]
    fn take_ready(
        &mut self,
        now: std::time::Instant,
        frames_now: u64,
        wait: std::time::Duration,
        frames: u64,
    ) -> Vec<Held> {
        self.take_ready_gated(now, frames_now, wait, frames, None)
    }

    /// [`Self::take_ready`] with `wait` and `frames` the gate in force; with
    /// `normal`, the plain gate (#3 under pressure): what goes before that
    /// one would have let it go is counted as a pressure release.
    fn take_ready_gated(
        &mut self,
        now: std::time::Instant,
        frames_now: u64,
        wait: std::time::Duration,
        frames: u64,
        normal: Option<(std::time::Duration, u64)>,
    ) -> Vec<Held> {
        let mut ready = Vec::new();
        let mut i = 0;
        while i < self.quarantine.len() {
            let q = &mut self.quarantine[i];
            // vk-w24a: past its time, memory an image's stale texture header
            // may still name stays (`desc::tic_hold`).
            let keep = || {
                crate::desc::tic_hold::on()
                    && match q.held {
                        Held::Memory(m, bytes) => {
                            crate::desc::tic_hold::keep_at(vk::Handle::as_raw(m), bytes, now)
                        }
                        Held::Image(img, _) => {
                            crate::desc::tic_hold::keep_at(vk::Handle::as_raw(img), 0, now)
                        }
                    }
            };
            if q.stamp.passed(now, frames_now, wait, frames) && !keep() {
                use std::sync::atomic::Ordering::Relaxed;
                let early = normal.is_some_and(|(w, f)| !q.stamp.passed(now, frames_now, w, f));
                let q = self.quarantine.swap_remove(i);
                stats::sat_sub(&stats::QUARANTINED, 1);
                if early {
                    stats::PRESSURE_RELEASED.fetch_add(1, Relaxed);
                }
                if let Held::Memory(m, bytes) = q.held {
                    self.held_dedicated.remove(&m);
                    self.driver_bytes -= bytes;
                    stats::sat_sub(&stats::QUARANTINED_BYTES, bytes);
                    if early {
                        stats::PRESSURE_RELEASED_BYTES.fetch_add(bytes, Relaxed);
                    }
                }
                ready.push(q.held);
            } else {
                if !q.gated && q.stamp.held_by_frames(now, frames_now, wait, frames) {
                    q.gated = true;
                    self.frame_gated += 1;
                }
                i += 1;
            }
        }
        ready
    }

    /// W35 (`desc::tic_hold`, "W35"): the quarantine judged without an
    /// `alloc` or `free` (the title can go minutes without either, at a hold
    /// screen), with the card's excess over the budget's low mark (`over`,
    /// bytes; 0 under the high mark) handed to the texture-header hold's
    /// [`plan`](crate::desc::tic_hold::plan) first. Called by [`idle_tick`].
    pub fn tick(&mut self, dev: &ash::Device, over: u64) {
        if self.quarantine.is_empty() {
            return;
        }
        let fill = stats::FILL_PM.load(std::sync::atomic::Ordering::Relaxed);
        let ready =
            self.tick_take_fill(std::time::Instant::now(), grace::frames_done(), over, fill);
        self.release_all(dev, ready);
    }

    /// `tick` without the driver, with no pressure: the hold's plan, then
    /// `take_ready`.
    #[cfg(test)]
    fn tick_take(&mut self, now: std::time::Instant, frames_now: u64, over: u64) -> Vec<Held> {
        self.tick_take_fill(now, frames_now, over, 0)
    }

    /// `tick` without the driver at fill `fill_pm` (#3's gate).
    fn tick_take_fill(
        &mut self,
        now: std::time::Instant,
        frames_now: u64,
        over: u64,
        fill_pm: u32,
    ) -> Vec<Held> {
        if crate::desc::tic_hold::on() {
            let keys: Vec<u64> = self
                .quarantine
                .iter()
                .map(|q| match q.held {
                    Held::Memory(m, _) => vk::Handle::as_raw(m),
                    Held::Image(img, _) => vk::Handle::as_raw(img),
                })
                .collect();
            crate::desc::tic_hold::plan(&keys, over, now);
        }
        let (gate, normal) = quarantine_gate(fill_pm);
        self.take_ready_gated(now, frames_now, gate.0, gate.1, normal)
    }

    /// `VICTORY_VK_QUARANTINE_REUSE` ([`quarantine_reuse_on`]): a dedicated
    /// place of `size` bytes of type `ty` in held dedicated memory of that
    /// size and type, if any has passed the frames gate. The memory leaves
    /// the quarantine and is a live dedicated block again (it never left
    /// `driver_bytes`).
    fn reuse_held(&mut self, ty: u32, size: u64) -> Option<ImagePlace> {
        if self.held_dedicated.is_empty() {
            return None;
        }
        self.reuse_held_at(ty, size, std::time::Instant::now(), grace::frames_done())
    }

    /// [`Self::reuse_held`] at `now` with `frames_now` frames finished.
    fn reuse_held_at(
        &mut self,
        ty: u32,
        size: u64,
        now: std::time::Instant,
        frames_now: u64,
    ) -> Option<ImagePlace> {
        use std::sync::atomic::Ordering::Relaxed;
        let frames = pressure_frames();
        let at = self.quarantine.iter().position(|q| match q.held {
            Held::Memory(m, bytes) => {
                bytes == size
                    && self.held_dedicated.get(&m) == Some(&ty)
                    && q.stamp
                        .passed(now, frames_now, std::time::Duration::ZERO, frames)
            }
            Held::Image(..) => false,
        })?;
        let q = self.quarantine.swap_remove(at);
        let Held::Memory(memory, _) = q.held else {
            unreachable!("matched as memory above")
        };
        self.held_dedicated.remove(&memory);
        stats::sat_sub(&stats::QUARANTINED, 1);
        stats::sat_sub(&stats::QUARANTINED_BYTES, size);
        stats::REUSED.fetch_add(1, Relaxed);
        stats::REUSED_BYTES.fetch_add(size, Relaxed);
        let block = self.insert(Block {
            memory,
            bytes: size,
            ty,
            dedicated: true,
            free: Vec::new(),
            used: size,
            class: 3,
            max_free: 0,
        });
        self.in_use += size;
        crate::vram::placed(size as i64);
        Some(ImagePlace {
            memory,
            offset: 0,
            size,
            block: block as u32,
        })
    }

    /// Puts `held` in the quarantine from now.
    fn hold(&mut self, held: Held) {
        use std::sync::atomic::Ordering::Relaxed;
        stats::QUARANTINED.fetch_add(1, Relaxed);
        if let Held::Memory(_, bytes) = held {
            stats::QUARANTINED_BYTES.fetch_add(bytes, Relaxed);
        }
        self.quarantine.push(Quarantined {
            held,
            stamp: grace::Stamp::now(),
            gated: false,
        });
    }

    /// Retires a texture's image and its place once no work of ours uses
    /// them (the retire queue, after the image's last epoch): the image is
    /// destroyed and the place freed. An alias-pool image's tiles go back to
    /// the pool now, but the image (and with it its card address) is held
    /// as a block's memory is (run 1887: a header of its view read the
    /// address after a load stall, once a buffer that took it was freed).
    pub fn retire_image(&mut self, dev: &ash::Device, image: vk::Image, place: ImagePlace) {
        // vk-w24a: the memory the image lived in is held past its
        // quarantine while its views' texture headers may still be served
        // (`desc::tic_hold`; its views are destroyed before this).
        if crate::desc::tic_hold::on() {
            let key = if place.block == ALIAS_BLOCK {
                vk::Handle::as_raw(image)
            } else {
                vk::Handle::as_raw(place.memory)
            };
            crate::desc::tic_hold::lived_in(key, image);
        }
        if place.block == ALIAS_BLOCK && quarantine_ms() > 0 && grace::quarantine_frames() > 0 {
            let mask = self.alias.block_mask(place.offset);
            self.hold(Held::Image(image, mask));
        } else {
            // SAFETY: the caller's contract: no work of ours uses the image.
            unsafe { dev.destroy_image(image, None) };
        }
        self.free(dev, place);
    }

    /// Main 12-04 (run 1317): shrinks free places all over the blocks, and a
    /// block only goes back to the driver when it is empty, so the arena held
    /// 2.1 GB free in 7.4 GB while the heap was over budget. When the free
    /// bytes in standard blocks are at least `min_slack`, the up to `n`
    /// emptiest standard blocks under `max_fill_pct` full become the draining
    /// set (no new place goes into them; their images are moved out by the
    /// caller); otherwise the set is cleared. Returns the set.
    pub fn pick_drain(&mut self, min_slack: u64, max_fill_pct: u64, n: usize) -> Vec<u32> {
        let slack: u64 = self
            .blocks
            .iter()
            .flatten()
            .filter(|b| !b.dedicated)
            .map(|b| b.bytes - b.used)
            .sum();
        self.draining.clear();
        if slack < min_slack {
            return Vec::new();
        }
        let mut c: Vec<(u64, u32)> = self
            .blocks
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.as_ref().map(|b| (i, b)))
            .filter(|(_, b)| !b.dedicated && b.used > 0 && b.used * 100 < b.bytes * max_fill_pct)
            .map(|(i, b)| (b.used, i as u32))
            .collect();
        c.sort_unstable();
        self.draining = c.into_iter().take(n).map(|(_, i)| i).collect();
        self.draining.clone()
    }

    /// Memory for `req` (from `vkGetImageMemoryRequirements`), zero-filled
    /// before first use by the caller's creation prelude.
    pub fn alloc(&mut self, dev: &Device, req: vk::MemoryRequirements) -> Result<ImagePlace> {
        if req.size == 0 {
            return Err(Error::Other("image arena: zero-byte request".into()));
        }
        self.sweep(&dev.device);
        // Prefer a device-local type that isn't host-visible: the ReBAR types
        // are DEVICE_LOCAL too, may come first, and are class C's.
        let ty = (0..dev.mem.memory_type_count)
            .find(|&i| {
                let f = dev.mem.memory_types[i as usize].property_flags;
                req.memory_type_bits & (1 << i) != 0
                    && f.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                    && !f.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
            })
            .or_else(|| {
                dev.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
            .ok_or(Error::Unsupported("no device-local memory for this image"))?;
        self.alloc_limit = dev.props.limits.max_memory_allocation_count;
        self.alloc_with(ty, req.size, req.alignment.max(1), |ty, bytes| {
            allocate(dev, ty, bytes)
        })
    }

    /// The live `vkAllocateMemory` objects the guard counts.
    fn live_allocs(&self) -> u64 {
        #[cfg(test)]
        if let Some(n) = self.live_override {
            return n;
        }
        crate::vram::live_allocs()
    }

    /// Whether freeing `place` gives memory back to the driver: its block is
    /// dedicated, or `place` is the last live place of its standard block
    /// (VRAM reclaim #1: pressure evictions prefer such shrinks, so they
    /// free memory instead of making holes). An alias-pool place: no.
    pub fn frees_memory(&self, place: &ImagePlace) -> bool {
        if place.block == ALIAS_BLOCK {
            return false;
        }
        self.blocks
            .get(place.block as usize)
            .and_then(Option::as_ref)
            .is_some_and(|b| b.memory == place.memory && (b.dedicated || b.used == place.size))
    }

    /// `alloc` for memory type `ty`, with the driver's allocation as
    /// `allocate(ty, bytes)` (a test's fake has no device).
    fn alloc_with(
        &mut self,
        ty: u32,
        size: u64,
        align: u64,
        mut allocate: impl FnMut(u32, u64) -> Result<vk::DeviceMemory>,
    ) -> Result<ImagePlace> {
        // A request that cannot fit in a block with its alignment slack, or
        // meets `dedicated_min()` (Wave 7: large textures return 100% of VRAM
        // on shrink/free with zero arena fragmentation), gets its own memory,
        // while the live allocations leave room (`AllocCaps`).
        let caps = AllocCaps::from_env(self.alloc_limit);
        let live = self.live_allocs();
        let (dedicated, capped) =
            wants_dedicated(size, align, self.block_bytes, dedicated_min(), live, caps);
        if capped {
            stats::CAPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let must = size.saturating_add(align - 1) > self.block_bytes;
        if dedicated && let Some(place) = self.reuse_held(ty, size) {
            return Ok(place);
        }
        let ded_memory = if dedicated {
            match allocate(ty, size) {
                Ok(m) => Some(m),
                // The driver refused (its object limit, or a fragmented
                // heap): a shared block takes a request that fits one.
                Err(e) if !must => {
                    stats::DEDICATED_FAIL_FALLBACK
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    tracing::warn!(
                        size,
                        live = self.live_allocs(),
                        error = %e,
                        "vk image arena: dedicated allocation refused; placed in a shared block"
                    );
                    None
                }
                Err(e) => return Err(e),
            }
        } else {
            None
        };
        if let Some(memory) = ded_memory {
            let block = self.insert(Block {
                memory,
                bytes: size,
                ty,
                dedicated: true,
                free: Vec::new(),
                used: size,
                class: 3,
                max_free: 0,
            });
            self.driver_bytes += size;
            self.in_use += size;
            crate::vram::placed(size as i64);
            return Ok(ImagePlace {
                memory,
                offset: 0,
                size,
                block: block as u32,
            });
        }
        let (class, target_block_bytes) = self.class_and_target(size);
        self.say_shape();
        // The fullest non-draining block of this type and class that fits
        // (or first fit by index with VICTORY_VK_ARENA_FIT=first), else an
        // empty warm block of `target_block_bytes`, else a new block.
        let pick = if first_fit() {
            self.pick_linear(ty, class, size, align, target_block_bytes)
        } else {
            self.pick(ty, class, size, align, target_block_bytes)
        };
        let (bi, offset) =
            match pick.and_then(|bi| Some((bi, self.take_in(bi, class, size, align)?))) {
                Some(hit) => hit,
                None => {
                    // The guard's second half (run vice-city-reclaim, 12-18:
                    // 3,731 live allocations, 1,093 of them 2 MiB small
                    // blocks): at the soft cap a new block is a full one,
                    // whatever the class, so shared places cost far fewer
                    // allocations. Existing blocks are still picked first.
                    let target = if self.full_blocks_at_cap
                        && live >= caps.soft
                        && target_block_bytes < self.block_bytes
                    {
                        stats::BIG_FOR_CAP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        self.block_bytes
                    } else {
                        target_block_bytes
                    };
                    let block_sz = target.max(size.saturating_add(align - 1));
                    let memory = allocate(ty, block_sz)?;
                    let bi = self.insert(Block {
                        memory,
                        bytes: block_sz,
                        ty,
                        dedicated: false,
                        free: vec![(0, block_sz)],
                        used: 0,
                        class,
                        max_free: block_sz,
                    });
                    self.driver_bytes += block_sz;
                    // The block is empty and at least `size + align - 1` bytes,
                    // so the first fit always succeeds.
                    let offset = self
                        .take_in(bi, class, size, align)
                        .expect("fresh block holds a request that fits a block");
                    (bi, offset)
                }
            };
        self.in_use += size;
        crate::vram::placed(size as i64);
        Ok(ImagePlace {
            memory: self.blocks[bi]
                .as_ref()
                .expect("found block is live")
                .memory,
            offset,
            size,
            block: bi as u32,
        })
    }

    /// A standard place's size class and the size of a block made for it.
    fn class_and_target(&self, size: u64) -> (u8, u64) {
        let class = class_of(size);
        let target = if (class == 0 || class == 1) && !first_fit() {
            small_block_bytes(self.block_bytes)
        } else {
            self.block_bytes
        };
        (class, target)
    }

    /// Whether standard block `i` may take a place of `class`: its own class,
    /// or empty and of the block size such a place gets (the warm spare).
    fn admits(b: &Block, class: u8, target: u64) -> bool {
        b.class == class || (b.used == 0 && b.bytes == target)
    }

    fn is_draining(&self, i: usize) -> bool {
        !self.draining.is_empty() && self.draining.contains(&(i as u32))
    }

    /// The block `alloc` puts a place in, through the indexes: the fullest
    /// standard block of `(ty, class)` that fits and is not draining (ties:
    /// the lowest index); if that is an empty one, or none fits, the lowest
    /// index among it and the empty blocks of `target` bytes of `ty`. The
    /// same block as [`Self::pick_linear`].
    fn pick(&self, ty: u32, class: u8, size: u64, align: u64, target: u64) -> Option<usize> {
        let mut best: Option<usize> = None;
        if let Some(set) = self.by_class.get(&(ty, class)) {
            for &(Reverse(used), i) in set {
                let i = i as usize;
                let b = self.blocks[i].as_ref().expect("indexed block is live");
                if b.bytes - b.used < size || self.is_draining(i) || !b.fits(size, align) {
                    continue;
                }
                if used > 0 {
                    // Fuller than any empty spare.
                    return Some(i);
                }
                best = Some(i);
                break;
            }
        }
        // An empty block of `target` bytes takes any class; the lowest index
        // wins among the empty ones.
        for &(_, i) in self.empty.range((target, 0)..=(target, u32::MAX)) {
            let i = i as usize;
            if best.is_some_and(|b| b <= i) {
                break;
            }
            let b = self.blocks[i].as_ref().expect("indexed block is live");
            if b.ty != ty || b.bytes < size || self.is_draining(i) || !b.fits(size, align) {
                continue;
            }
            best = Some(i);
            break;
        }
        best
    }

    /// The walk over every block that `alloc` did before 12-09 (and does
    /// with `VICTORY_VK_ARENA_FIT=first`): the fullest qualifying block, ties
    /// to the lowest index, or the first by index under first fit.
    fn pick_linear(&self, ty: u32, class: u8, size: u64, align: u64, target: u64) -> Option<usize> {
        let use_first = first_fit();
        let mut best: Option<(usize, u64)> = None;
        for (i, s) in self.blocks.iter().enumerate() {
            let Some(b) = s.as_ref() else { continue };
            if b.dedicated || b.ty != ty || b.bytes - b.used < size {
                continue;
            }
            if !Self::admits(b, class, target) {
                continue;
            }
            if !use_first && best.is_some_and(|(_, used)| b.used <= used) {
                continue;
            }
            if self.is_draining(i) {
                continue;
            }
            if b.fits(size, align) {
                best = Some((i, b.used));
                if use_first {
                    break;
                }
            }
        }
        best.map(|(i, _)| i)
    }

    /// Takes a place of `size` at `align` in standard block `bi`, which
    /// joins `class` (an empty spare may come from another), keeping the
    /// indexes. `None` if it does not fit.
    fn take_in(&mut self, bi: usize, class: u8, size: u64, align: u64) -> Option<u64> {
        let (ty, old_class, old_used) = {
            let b = self.blocks[bi].as_ref()?;
            (b.ty, b.class, b.used)
        };
        let offset = {
            let b = self.blocks[bi].as_mut().expect("checked above");
            let offset = take_range(&mut b.free, size, align)?;
            b.used += size;
            b.class = class;
            b.refresh_max_free();
            offset
        };
        self.unindex(bi, ty, old_class, old_used);
        self.index(bi);
        Some(offset)
    }

    /// Adds standard block `bi` (as it is now) to the indexes.
    fn index(&mut self, bi: usize) {
        let b = self.blocks[bi].as_ref().expect("indexing a live block");
        if b.dedicated {
            return;
        }
        let (ty, class, used, bytes) = (b.ty, b.class, b.used, b.bytes);
        self.by_class
            .entry((ty, class))
            .or_default()
            .insert((Reverse(used), bi as u32));
        if used == 0 {
            self.empty.insert((bytes, bi as u32));
        }
    }

    /// Takes standard block `bi` out of the indexes, under the type, class
    /// and use it was indexed with.
    fn unindex(&mut self, bi: usize, ty: u32, class: u8, used: u64) {
        if let Some(set) = self.by_class.get_mut(&(ty, class)) {
            set.remove(&(Reverse(used), bi as u32));
            if set.is_empty() {
                self.by_class.remove(&(ty, class));
            }
        }
        if used == 0 {
            let bytes = self.blocks[bi].as_ref().map_or(0, |b| b.bytes);
            self.empty.remove(&(bytes, bi as u32));
        }
    }

    /// Takes block `bi` out of the arena (its slot is free again).
    fn remove_block(&mut self, bi: usize) -> Block {
        let (ty, class, used, dedicated) = {
            let b = self.blocks[bi].as_ref().expect("removing a live block");
            (b.ty, b.class, b.used, b.dedicated)
        };
        if !dedicated {
            self.unindex(bi, ty, class, used);
        }
        self.vacant.insert(bi as u32);
        let b = self.blocks[bi].take().expect("checked above");
        stats::sat_sub(&stats::BLOCKS_LIVE, 1);
        if b.dedicated {
            stats::sat_sub(&stats::DEDICATED_LIVE, 1);
            stats::sat_sub(&stats::DEDICATED_BYTES, b.bytes);
        }
        b
    }

    /// Wave 10: allocates 64 KiB sparse tiles from [`AliasPool`] keyed by the
    /// title's physical pages `keys`, so render targets over shared physical
    /// pages share card memory. Returns `Ok(None)` if the pool is full or
    /// `req` cannot use the pool's memory type (caller falls back to `alloc`).
    pub fn alloc_aliased(
        &mut self,
        dev: &Device,
        req: vk::MemoryRequirements,
        keys: &[(usize, usize)],
    ) -> Result<Option<(ImagePlace, Vec<vk::SparseMemoryBind>)>> {
        if req.size == 0 || req.size % ALIAS_TILE != 0 || req.alignment > ALIAS_TILE {
            return Ok(None);
        }
        let total = (req.size / ALIAS_TILE) as u32;
        let before_blocks = self.alias.blocks.len();
        let Some((id, binds)) = self
            .alias
            .alloc_tiles(dev, req.memory_type_bits, keys, total)?
        else {
            return Ok(None);
        };
        let added = (self.alias.blocks.len() - before_blocks) as u64 * ALIAS_BLOCK_BYTES;
        self.driver_bytes += added;
        self.in_use += req.size;
        crate::vram::placed(req.size as i64);
        self.publish();
        Ok(Some((
            ImagePlace {
                memory: vk::DeviceMemory::null(),
                offset: id,
                size: req.size,
                block: ALIAS_BLOCK,
            },
            binds,
        )))
    }

    /// Returns a place (called by the retire queue, after the image's last use).
    pub fn free(&mut self, dev: &ash::Device, place: ImagePlace) {
        self.sweep(dev);
        if place.block == ALIAS_BLOCK {
            self.in_use -= place.size;
            crate::vram::placed(-(place.size as i64));
            self.alias.free(place.offset);
            self.shrink_alias(dev);
            self.publish();
            return;
        }
        if let Some((memory, bytes)) = self.give_place(place) {
            self.let_go(dev, memory, bytes);
        }
    }

    /// `free` of a block place, without the driver: returns the memory of a
    /// block that is to go back (dedicated, or a second empty spare).
    fn give_place(&mut self, place: ImagePlace) -> Option<(vk::DeviceMemory, u64)> {
        let bi = place.block as usize;
        let b = self
            .blocks
            .get_mut(bi)
            .and_then(Option::as_mut)
            .expect("ImageArena::free: unknown block");
        assert!(b.used >= place.size, "ImageArena::free: place not live");
        self.in_use -= place.size;
        crate::vram::placed(-(place.size as i64));
        if b.dedicated {
            let block = self.remove_block(bi);
            if quarantine_ms() != 0 && quarantine_reuse_on() {
                self.held_dedicated.insert(block.memory, block.ty);
            }
            return Some((block.memory, block.bytes));
        }
        let (ty, class, old_used) = (b.ty, b.class, b.used);
        give_back(&mut b.free, place.offset, place.size);
        b.used -= place.size;
        b.refresh_max_free();
        let (used, my_bytes) = (b.used, b.bytes);
        self.unindex(bi, ty, class, old_used);
        self.index(bi);
        if used != 0 {
            return None;
        }
        self.draining.retain(|&d| d as usize != bi);
        // `VICTORY_VK_ARENA_KEEP_EMPTY=1` (diagnostic, main 12-04, runs
        // 1319/1320 device lost with the drain): empty blocks stay. Off by
        // default: the drain is safe after waves 16B and 20A (runs
        // 2072..2089).
        static KEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *KEEP.get_or_init(|| std::env::var("VICTORY_VK_ARENA_KEEP_EMPTY").as_deref() == Ok("1"))
        {
            return None;
        }
        // An empty standard block stays warm as the one spare of its block
        // size; any further empty block goes back to the driver.
        let spare_elsewhere = self
            .empty
            .range((my_bytes, 0)..=(my_bytes, u32::MAX))
            .any(|&(_, i)| i as usize != bi);
        if spare_elsewhere {
            let block = self.remove_block(bi);
            return Some((block.memory, block.bytes));
        }
        None
    }

    /// Every 30 s: the standard blocks by fill, and the free bytes in them.
    fn say_shape(&mut self) {
        let now = std::time::Instant::now();
        if self
            .said
            .is_some_and(|t| now.duration_since(t).as_secs() < 30)
        {
            return;
        }
        self.said = Some(now);
        let mut by_fill = [0u32; 5];
        let mut per_class = [(0u32, 0u64); 4];
        let mut largest_hole = 0u64;
        let mut free = 0u64;
        for b in self.blocks.iter().flatten().filter(|b| !b.dedicated) {
            let f = (b.used * 4 / b.bytes.max(1)).min(4) as usize;
            by_fill[f] += 1;
            let c = &mut per_class[(b.class as usize).min(3)];
            c.0 += 1;
            c.1 += b.used;
            for &(_, l) in &b.free {
                free += l;
                largest_hole = largest_hole.max(l);
            }
        }
        let dedicated = self.blocks.iter().flatten().filter(|b| b.dedicated).count();
        let (mut held_mb, mut held_images) = (0u64, 0usize);
        for q in &self.quarantine {
            match q.held {
                Held::Memory(_, bytes) => held_mb += bytes,
                Held::Image(..) => held_images += 1,
            }
        }
        tracing::info!(
            quarantined = self.quarantine.len(),
            quarantined_mb = held_mb >> 20,
            quarantined_alias_images = held_images,
            frame_gated = self.frame_gated,
            frames_done = grace::frames_done(),
            quarantine_frames = grace::quarantine_frames(),
            driver_mb = self.driver_bytes >> 20,
            in_use_mb = self.in_use >> 20,
            free_in_blocks_mb = free >> 20,
            largest_hole_mb = largest_hole >> 20,
            blocks_under_25 = by_fill[0],
            blocks_25_50 = by_fill[1],
            blocks_50_75 = by_fill[2],
            blocks_75_100 = by_fill[3] + by_fill[4],
            dedicated,
            class_tiny = ?per_class[0],
            class_small = ?per_class[1],
            class_mid = ?per_class[2],
            class_big = ?per_class[3],
            first_fit = first_fit(),
            alias_pool_mb = (self.alias.blocks.len() as u64 * ALIAS_BLOCK_BYTES) >> 20,
            alias_placed_mb = self.alias.placed_bytes >> 20,
            alias_made = self.alias.made,
            alias_alive = self.alias.live.len(),
            alias_live_mb = (u64::from(self.alias.live_tiles) * ALIAS_TILE) >> 20,
            arena = %report(),
            "vk image arena shape (blocks, used bytes per class)"
        );
    }

    /// (bytes from the driver, bytes in use).
    pub fn counters(&self) -> (u64, u64) {
        (self.driver_bytes, self.in_use)
    }

    /// The alias pool's figures for [`report`] (O(1)).
    fn publish(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        stats::ALIAS_LIVE_TILES.store(u64::from(self.alias.live_tiles), Relaxed);
        stats::ALIAS_BLOCKS.store(self.alias.blocks.len() as u64, Relaxed);
    }

    /// #4: the alias pool's trailing blocks whose tiles are all free and
    /// that no quarantined alias image was bound to go back to the driver
    /// through the quarantine (as any block's memory), but for
    /// [`ALIAS_SPARE_BLOCKS`] kept warm. A held image's tiles went back to
    /// the pool at its retire, but its sparse binds still name the block's
    /// memory until `vkDestroyImage`, so its block waits for it.
    fn shrink_alias(&mut self, dev: &ash::Device) {
        for (memory, bytes) in self.shrink_alias_take() {
            self.let_go(dev, memory, bytes);
        }
    }

    /// `shrink_alias` without the driver: the blocks taken off the pool.
    fn shrink_alias_take(&mut self) -> Vec<(vk::DeviceMemory, u64)> {
        if !alias_shrink_on() {
            return Vec::new();
        }
        let held: u64 = self
            .quarantine
            .iter()
            .map(|q| match q.held {
                Held::Image(_, mask) => mask,
                Held::Memory(..) => 0,
            })
            .fold(0, |a, m| a | m);
        let mut out = Vec::new();
        while let Some(memory) = self.alias.pop_trailing(held, ALIAS_SPARE_BLOCKS) {
            stats::ALIAS_SHRUNK.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            out.push((memory, ALIAS_BLOCK_BYTES));
        }
        out
    }

    /// Puts `b` in the lowest free slot (or a new one), indexes it and
    /// returns its index.
    fn insert(&mut self, b: Block) -> usize {
        {
            use std::sync::atomic::Ordering::Relaxed;
            stats::BLOCKS_LIVE.fetch_add(1, Relaxed);
            if b.dedicated {
                stats::DEDICATED_LIVE.fetch_add(1, Relaxed);
                stats::DEDICATED_BYTES.fetch_add(b.bytes, Relaxed);
            }
        }
        let i = if let Some(i) = self.vacant.pop_first() {
            let i = i as usize;
            debug_assert!(self.blocks[i].is_none());
            self.blocks[i] = Some(b);
            i
        } else {
            self.blocks.push(Some(b));
            self.blocks.len() - 1
        };
        self.index(i);
        i
    }
}

/// Allocates `bytes` of memory of type `ty`.
fn allocate(dev: &Device, ty: u32, bytes: u64) -> Result<vk::DeviceMemory> {
    let mut prio = vk::MemoryPriorityAllocateInfoEXT::default()
        .priority(crate::vram::priority(crate::vram::Site::Images).unwrap_or(0.5));
    let mut ai = vk::MemoryAllocateInfo::default()
        .allocation_size(bytes)
        .memory_type_index(ty);
    if crate::vram::priority(crate::vram::Site::Images).is_some() {
        ai = ai.push_next(&mut prio);
    }
    // SAFETY: a valid allocate info for a memory type the device reported.
    // The memory is returned through `release`.
    let m = unsafe { dev.device.allocate_memory(&ai, None) }
        .map_err(|r| Error::vk("vkAllocateMemory", r))?;
    crate::vram::made(crate::vram::Site::Images, bytes);
    crate::vram::mem_made(
        m,
        bytes,
        crate::vram::MemKind::Other,
        crate::vram::SysSite::Named("image_arena"),
    );
    Ok(m)
}

/// Frees memory that no live place uses (the caller waited for their last use).
fn release(dev: &ash::Device, memory: vk::DeviceMemory, bytes: u64) {
    crate::vram::freed(crate::vram::Site::Images, bytes);
    crate::vram::mem_freed(memory);
    // SAFETY: `memory` came from `allocate`, its block is empty, and it is
    // released once because the block is removed from the arena here.
    unsafe { dev.free_memory(memory, None) };
}

/// Takes `size` bytes at an `align`-aligned offset out of the first free range
/// that holds them, keeping the bytes before and after the place free.
fn take_range(free: &mut Vec<(u64, u64)>, size: u64, align: u64) -> Option<u64> {
    for i in 0..free.len() {
        let (off, len) = free[i];
        if len < size {
            continue;
        }
        let end_of_range = off + len;
        let at = align_up(off, align);
        if at + size > end_of_range {
            continue;
        }
        let before = (at > off).then_some((off, at - off));
        let after = (at + size < end_of_range).then_some((at + size, end_of_range - at - size));
        match (before, after) {
            (Some(b), Some(a)) => {
                free[i] = b;
                free.insert(i + 1, a);
            }
            (Some(p), None) | (None, Some(p)) => free[i] = p,
            (None, None) => {
                free.remove(i);
            }
        }
        return Some(at);
    }
    None
}

/// Returns `[off, off + len)` to the free list, merging with its neighbours.
fn give_back(free: &mut Vec<(u64, u64)>, off: u64, len: u64) {
    let i = free.partition_point(|&(o, _)| o < off);
    free.insert(i, (off, len));
    if i + 1 < free.len() && free[i].0 + free[i].1 == free[i + 1].0 {
        free[i].1 += free[i + 1].1;
        free.remove(i + 1);
    }
    if i > 0 && free[i - 1].0 + free[i - 1].1 == free[i].0 {
        free[i - 1].1 += free[i].1;
        free.remove(i);
    }
}

/// 64 KiB sparse tile size (matches Xbox Series X physical page size).
pub const ALIAS_TILE: u64 = 64 << 10;
/// 64 MiB backing block size (1,024 tiles per block, grown on demand).
const ALIAS_BLOCK_BYTES: u64 = 64 << 20;
const ALIAS_TILES_PER_BLOCK: u32 = (ALIAS_BLOCK_BYTES / ALIAS_TILE) as u32;

fn alias_capacity_tiles() -> u32 {
    static CAP: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        let mb: u64 = std::env::var("VICTORY_ALIAS_TARGETS_MB")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(1280)
            .clamp(64, 4096);
        ((mb << 20) / ALIAS_TILE) as u32
    })
}

/// Alias-pool image ids, unique across pools (an image's `ImagePlace::offset`
/// when its block is [`ALIAS_BLOCK`]); 0 is never one.
static ALIAS_IDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// The pool tiles of each live alias-pool image, by id (main 12-07: the
/// frontend's per-tile ownership, `victory-gpu` `vk_alias_own`).
static ALIAS_TILES: std::sync::Mutex<
    Option<std::collections::HashMap<u64, std::sync::Arc<[u32]>>>,
> = std::sync::Mutex::new(None);

fn with_tiles<R>(
    f: impl FnOnce(&mut std::collections::HashMap<u64, std::sync::Arc<[u32]>>) -> R,
) -> R {
    let mut g = ALIAS_TILES.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(std::collections::HashMap::new))
}

/// The pool tiles (host tile `i` of the image is pool tile `[i]`) of the
/// live alias-pool image `id` (its place's `offset`), looked up once when
/// its texture image is made.
pub fn alias_tiles(id: u64) -> Option<std::sync::Arc<[u32]>> {
    with_tiles(|m| m.get(&id).cloned())
}

/// Render targets sharing physical card memory where the title's physical
/// pages overlap (Wave 10: Vulkan equivalent of `alias_targets.rs`).
pub struct AliasPool {
    capacity: u32,
    memory_type: Option<u32>,
    blocks: Vec<vk::DeviceMemory>,
    /// Tiles at or past `next` were never handed out (or their block went
    /// back); under it, a tile is live or in `free`.
    next: u32,
    /// Free tiles under `next`, lowest first (#4: the lowest goes first, so
    /// the high blocks drain and [`Self::pop_trailing`] can free them).
    free: BTreeSet<u32>,
    keyed: std::collections::HashMap<(usize, usize), (u32, u32)>,
    live: std::collections::HashMap<u64, (Vec<(usize, usize)>, Vec<u32>, u64)>,
    placed_bytes: u64,
    made: u64,
    /// #4: live tiles (a shared keyed tile counts once), in all and per block.
    live_tiles: u32,
    block_live: Vec<u32>,
}

impl Default for AliasPool {
    fn default() -> Self {
        Self::new()
    }
}

impl AliasPool {
    pub fn new() -> AliasPool {
        AliasPool {
            capacity: alias_capacity_tiles(),
            memory_type: None,
            blocks: Vec::new(),
            next: 0,
            free: BTreeSet::new(),
            keyed: std::collections::HashMap::new(),
            live: std::collections::HashMap::new(),
            placed_bytes: 0,
            made: 0,
            live_tiles: 0,
            block_live: Vec::new(),
        }
    }

    /// A free tile, the lowest first, then a new one; counted live.
    fn fresh(&mut self) -> Option<u32> {
        let t = self.free.pop_first().or_else(|| {
            (self.next < self.capacity).then(|| {
                let t = self.next;
                self.next += 1;
                t
            })
        })?;
        let b = (t / ALIAS_TILES_PER_BLOCK) as usize;
        if self.block_live.len() <= b {
            self.block_live.resize(b + 1, 0);
        }
        self.block_live[b] += 1;
        self.live_tiles += 1;
        Some(t)
    }

    /// Tile `t` is free again.
    fn give(&mut self, t: u32) {
        let b = (t / ALIAS_TILES_PER_BLOCK) as usize;
        debug_assert!(self.block_live.get(b).is_some_and(|&n| n > 0));
        if let Some(n) = self.block_live.get_mut(b) {
            *n = n.saturating_sub(1);
        }
        self.live_tiles = self.live_tiles.saturating_sub(1);
        let fresh = self.free.insert(t);
        debug_assert!(fresh, "alias tile {t} freed twice");
    }

    /// Bit `b` for each block a tile of live image `id` is in (blocks past
    /// 63 share bit 63: the capacity is at most 64 blocks).
    fn block_mask(&self, id: u64) -> u64 {
        self.live.get(&id).map_or(0, |(_, tiles, _)| {
            tiles.iter().fold(0u64, |m, &t| {
                m | 1u64 << (t / ALIAS_TILES_PER_BLOCK).min(63)
            })
        })
    }

    /// #4: takes the last block off the pool if none of its tiles is live,
    /// no bit of `held` names it, and more than `spare` blocks would be
    /// left empty at the end; its memory, for the caller to let go.
    fn pop_trailing(&mut self, held: u64, spare: usize) -> Option<vk::DeviceMemory> {
        // Trailing blocks with no live tile.
        let empty_tail = self
            .blocks
            .iter()
            .enumerate()
            .rev()
            .take_while(|&(b, _)| self.block_live.get(b).copied().unwrap_or(0) == 0)
            .count();
        if empty_tail <= spare {
            return None;
        }
        let b = self.blocks.len() - 1;
        if held & (1u64 << b.min(63)) != 0 {
            return None;
        }
        let memory = self.blocks.pop()?;
        let start = b as u32 * ALIAS_TILES_PER_BLOCK;
        // Its tiles leave the free set; the next new tile is its first.
        self.free.split_off(&start);
        self.next = self.next.min(start);
        self.block_live.truncate(b);
        Some(memory)
    }

    /// Allocates `total` 64 KiB tiles, sharing tiles for `keys` and returning
    /// coalesced `VkSparseMemoryBind` ranges + a handle `id` for `free`.
    fn alloc_tiles(
        &mut self,
        dev: &Device,
        mem_type_bits: u32,
        keys: &[(usize, usize)],
        total: u32,
    ) -> Result<Option<(u64, Vec<vk::SparseMemoryBind>)>> {
        let ty = match self.memory_type {
            Some(t) if mem_type_bits & (1 << t) != 0 => t,
            Some(_) => return Ok(None),
            None => {
                let Some(t) = (0..dev.mem.memory_type_count)
                    .find(|&i| {
                        let f = dev.mem.memory_types[i as usize].property_flags;
                        mem_type_bits & (1 << i) != 0
                            && f.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                            && !f.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
                    })
                    .or_else(|| {
                        dev.memory_type(mem_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                    })
                else {
                    return Ok(None);
                };
                self.memory_type = Some(t);
                t
            }
        };
        self.alloc_tiles_with(keys, total, || allocate(dev, ty, ALIAS_BLOCK_BYTES))
    }

    /// `alloc_tiles` with a new block's memory from `make` (a test's fake
    /// has no device).
    fn alloc_tiles_with(
        &mut self,
        keys: &[(usize, usize)],
        total: u32,
        mut make: impl FnMut() -> Result<vk::DeviceMemory>,
    ) -> Result<Option<(u64, Vec<vk::SparseMemoryBind>)>> {
        let keyed = keys.len().min(total as usize);
        let mut new_keys: Vec<(usize, usize)> = keys[..keyed]
            .iter()
            .filter(|k| !self.keyed.contains_key(k))
            .copied()
            .collect();
        new_keys.sort_unstable();
        new_keys.dedup();
        let wanted = new_keys.len() as u64 + u64::from(total) - keyed as u64;
        let room = u64::from(self.capacity - self.next) + self.free.len() as u64;
        if wanted > room {
            return Ok(None);
        }
        // Pre-allocate backing blocks before mutating pool state so an OOM
        // leaves the pool untouched.
        let need_new_top = self
            .next
            .saturating_add(wanted.saturating_sub(self.free.len() as u64) as u32);
        if need_new_top > 0 {
            let need = ((need_new_top - 1) / ALIAS_TILES_PER_BLOCK) as usize + 1;
            while self.blocks.len() < need {
                let m = make()?;
                self.blocks.push(m);
            }
        }
        let mut tiles = Vec::with_capacity(total as usize);
        for key in &keys[..keyed] {
            let entry = match self.keyed.get_mut(key) {
                Some(e) => e,
                None => {
                    let tile = self.fresh().expect("room checked above");
                    self.keyed.entry(*key).or_insert((tile, 0))
                }
            };
            entry.1 += 1;
            tiles.push(entry.0);
        }
        for _ in keyed..total as usize {
            tiles.push(self.fresh().expect("room checked above"));
        }
        // Coalesce consecutive tiles within the same 64 MiB block.
        let mut binds: Vec<vk::SparseMemoryBind> = Vec::new();
        for (i, &tile) in tiles.iter().enumerate() {
            let bi = (tile / ALIAS_TILES_PER_BLOCK) as usize;
            let mem = self.blocks[bi];
            let mem_off = u64::from(tile % ALIAS_TILES_PER_BLOCK) * ALIAS_TILE;
            let res_off = (i as u64) * ALIAS_TILE;
            if let Some(last) = binds.last_mut()
                && last.memory == mem
                && last.memory_offset + last.size == mem_off
                && last.resource_offset + last.size == res_off
            {
                last.size += ALIAS_TILE;
            } else {
                binds.push(vk::SparseMemoryBind {
                    resource_offset: res_off,
                    size: ALIAS_TILE,
                    memory: mem,
                    memory_offset: mem_off,
                    flags: vk::SparseMemoryBindFlags::empty(),
                });
            }
        }
        let id = ALIAS_IDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let bytes = u64::from(total) * ALIAS_TILE;
        self.placed_bytes += bytes;
        self.made += 1;
        with_tiles(|m| m.insert(id, tiles.as_slice().into()));
        self.live.insert(id, (keys[..keyed].to_vec(), tiles, bytes));
        Ok(Some((id, binds)))
    }

    fn free(&mut self, id: u64) {
        let Some((keys, tiles, bytes)) = self.live.remove(&id) else {
            return;
        };
        with_tiles(|m| m.remove(&id));
        self.placed_bytes = self.placed_bytes.saturating_sub(bytes);
        let keyed = keys.len().min(tiles.len());
        for key in &keys[..keyed] {
            if let Some(entry) = self.keyed.get_mut(key) {
                entry.1 -= 1;
                if entry.1 == 0 {
                    let t = entry.0;
                    self.keyed.remove(key);
                    self.give(t);
                }
            }
        }
        for &t in &tiles[keyed..] {
            self.give(t);
        }
    }
}

#[cfg(test)]
mod tests {
    use ash::vk;

    use std::cmp::Reverse;

    use ash::vk::Handle;

    use super::{ImageArena, ImagePlace, align_up, dedicated_min, take_range};
    use crate::testkit::Kit;

    impl ImageArena {
        /// Every index agrees with the blocks, and every `max_free` with its
        /// block's free list.
        fn check_indexes(&self) {
            let mut std_blocks = 0usize;
            let mut empties = 0usize;
            for (i, s) in self.blocks.iter().enumerate() {
                assert_eq!(
                    s.is_none(),
                    self.vacant.contains(&(i as u32)),
                    "slot {i}: vacant set"
                );
                let Some(b) = s else { continue };
                let longest = b.free.iter().map(|&(_, l)| l).max().unwrap_or(0);
                assert_eq!(b.max_free, longest, "block {i}: max_free");
                if b.dedicated {
                    continue;
                }
                std_blocks += 1;
                assert!(
                    self.by_class
                        .get(&(b.ty, b.class))
                        .is_some_and(|s| s.contains(&(Reverse(b.used), i as u32))),
                    "block {i}: not in its class index"
                );
                assert_eq!(
                    b.used == 0,
                    self.empty.contains(&(b.bytes, i as u32)),
                    "block {i}: empty set"
                );
                if b.used == 0 {
                    empties += 1;
                }
            }
            let indexed: usize = self.by_class.values().map(|s| s.len()).sum();
            assert_eq!(indexed, std_blocks, "class index size");
            assert_eq!(self.empty.len(), empties, "empty set size");
            assert!(
                self.vacant
                    .iter()
                    .all(|&v| (v as usize) < self.blocks.len()),
                "vacant past the end"
            );
        }
    }

    fn fake_memory(n: &mut u64) -> super::Result<vk::DeviceMemory> {
        *n += 1;
        Ok(vk::DeviceMemory::from_raw(*n))
    }

    #[test]
    fn align_up_matches_div_ceil() {
        for align in [1u64, 2, 256, 4096, 65536, 3, 768, 1000] {
            for off in [0u64, 1, 255, 256, 257, 4095, 4096, 65535, 65537, 1 << 30] {
                assert_eq!(
                    align_up(off, align),
                    off.div_ceil(align) * align,
                    "{off} {align}"
                );
            }
        }
    }

    #[test]
    fn take_range_keeps_the_pieces_around_an_aligned_place() {
        let mut free = vec![(100, 1000)];
        assert_eq!(take_range(&mut free, 200, 256), Some(256));
        assert_eq!(free, vec![(100, 156), (456, 644)]);
        assert_eq!(take_range(&mut free, 644, 8), Some(456));
        assert_eq!(free, vec![(100, 156)]);
        assert_eq!(take_range(&mut free, 157, 1), None);
        assert_eq!(take_range(&mut free, 156, 4), Some(100));
        assert!(free.is_empty());
    }

    /// `max_free` follows takes and give-backs, and a block whose longest
    /// range is too short is passed over without its list being read.
    #[test]
    fn max_free_is_kept_and_short_blocks_are_skipped() {
        let mut arena = ImageArena::new(16 << 20);
        let mut n = 0;
        let a = arena
            .alloc_with(0, 64 << 10, 256, |_, _| fake_memory(&mut n))
            .unwrap();
        let bi = a.block as usize;
        let small = arena.blocks[bi].as_ref().unwrap().bytes;
        assert_eq!(
            arena.blocks[bi].as_ref().unwrap().max_free,
            small - (64 << 10)
        );
        let b = arena
            .alloc_with(0, 64 << 10, 256, |_, _| fake_memory(&mut n))
            .unwrap();
        assert_eq!(b.block, a.block, "the same class block takes the second");
        arena.check_indexes();
        // Free the first: two ranges, the longest is the tail.
        assert!(arena.give_place(a).is_none());
        let blk = arena.blocks[bi].as_ref().unwrap();
        assert_eq!(blk.free.len(), 2);
        assert_eq!(blk.max_free, small - (128 << 10));
        // The fast path: the longest range fits with any alignment slack.
        assert!(blk.fits(64 << 10, 65536));
        // Too long for any range: skipped on `max_free` alone.
        assert!(!blk.fits(small, 1));
        // A range just long enough only at the right alignment.
        let mut odd = super::Block {
            memory: vk::DeviceMemory::null(),
            bytes: 8192,
            ty: 0,
            dedicated: false,
            free: vec![(100, 4096)],
            used: 4096,
            class: 0,
            max_free: 0,
        };
        odd.refresh_max_free();
        assert_eq!(odd.max_free, 4096);
        // Fast path (longest >= size + align - 1), the walk, and a miss.
        assert!(odd.fits(3996, 1) && odd.fits(3840, 256));
        assert!(odd.fits(3940, 256), "fits only at the aligned 256");
        assert!(!odd.fits(3997, 256));
        arena.check_indexes();
        assert!(
            arena.give_place(b).is_none(),
            "the one empty block stays warm"
        );
        arena.check_indexes();
    }

    /// The fullest block of the class that fits takes the place, and an
    /// empty spare of the wanted size takes a place of another class.
    #[test]
    fn fullest_block_first_and_a_spare_crosses_classes() {
        let mut arena = ImageArena::new(16 << 20);
        let mut n = 0;
        let mut al = |arena: &mut ImageArena, size: u64| {
            arena
                .alloc_with(0, size, 256, |_, _| fake_memory(&mut n))
                .unwrap()
        };
        // Two class-1 (small) blocks: fill the first, then force a second.
        let small = super::small_block_bytes(16 << 20);
        let per = small / (512 << 10);
        let first: Vec<_> = (0..per).map(|_| al(&mut arena, 512 << 10)).collect();
        let second = al(&mut arena, 512 << 10);
        assert_ne!(second.block, first[0].block);
        // Room in the first again, less full than the second? No: the first
        // has per-1 places, the second 1, so the first is fuller.
        let freed = first[1];
        assert!(arena.give_place(freed).is_none());
        let next = al(&mut arena, 512 << 10);
        assert_eq!(next.block, first[0].block, "the fuller block wins");
        // Empty the second block: it stays as the warm spare...
        assert!(arena.give_place(second).is_none());
        arena.check_indexes();
        // ...and a tiny (class 0) place takes it, since no class-0 block exists.
        let tiny = al(&mut arena, 4 << 10);
        assert_eq!(tiny.block, second.block, "the spare joins class 0");
        assert_eq!(arena.blocks[tiny.block as usize].as_ref().unwrap().class, 0);
        arena.check_indexes();
    }

    /// Random churn over two memory types and every class: the indexed pick
    /// is the old walk's block every time, the indexes stay right, and
    /// places never overlap.
    #[test]
    fn indexed_pick_matches_the_linear_walk_under_churn() {
        let mut arena = ImageArena::new(16 << 20);
        let mut live: Vec<ImagePlace> = Vec::new();
        let mut handles = 0u64;
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let ded = dedicated_min();
        let mut compared = 0u32;
        for round in 0..30_000 {
            if round % 1009 == 0 {
                let n = (next() % 4) as usize;
                arena.pick_drain(0, 90, n);
            }
            if live.len() < 600 && (next() % 5 < 3 || live.is_empty()) {
                let ty = (next() % 2) as u32;
                let size = match next() % 8 {
                    0..=2 => 256 * (1 + next() % 512),
                    3..=5 => 4096 * (1 + next() % 256),
                    6 => 65536 * (1 + next() % 80),
                    _ => (1 << 20) * (1 + next() % 20),
                };
                let align = [256u64, 4096, 65536, 1 << 20][(next() % 4) as usize];
                let dedicated =
                    size.saturating_add(align - 1) > arena.block_bytes || (ded > 0 && size >= ded);
                let (class, target) = arena.class_and_target(size);
                let want = arena.pick_linear(ty, class, size, align, target);
                let got = arena.pick(ty, class, size, align, target);
                if !dedicated {
                    assert_eq!(
                        got, want,
                        "round {round}: size {size} align {align} ty {ty}"
                    );
                    compared += 1;
                }
                let p = arena
                    .alloc_with(ty, size, align, |_, _| fake_memory(&mut handles))
                    .unwrap();
                if !dedicated && let Some(w) = want {
                    assert_eq!(p.block as usize, w, "round {round}: placed elsewhere");
                }
                assert_eq!(p.offset % align, 0, "round {round}: misaligned");
                for q in &live {
                    if q.memory == p.memory {
                        assert!(
                            p.offset + p.size <= q.offset || q.offset + q.size <= p.offset,
                            "round {round}: overlap"
                        );
                    }
                }
                live.push(p);
            } else {
                let i = (next() % live.len() as u64) as usize;
                let _ = arena.give_place(live.swap_remove(i));
            }
            if round % 7 == 0 {
                arena.check_indexes();
            }
            let (_, used) = arena.counters();
            assert_eq!(
                used,
                live.iter().map(|p| p.size).sum::<u64>(),
                "round {round}"
            );
        }
        for p in live.drain(..) {
            let _ = arena.give_place(p);
        }
        arena.check_indexes();
        assert_eq!(arena.counters().1, 0);
        assert!(compared > 10_000, "{compared} picks compared");
    }

    /// VRAM reclaim #1: the 1 MiB dedicated threshold and the live
    /// allocation guard (NVIDIA's 4,096 `vkAllocateMemory` objects).
    #[test]
    fn vk_cpu_reclaim_dedicated_threshold_and_alloc_caps() {
        use super::{AllocCaps, wants_dedicated};
        let caps = AllocCaps::new(4096, 2800, 3400);
        assert_eq!(
            caps,
            AllocCaps {
                soft: 2800,
                hard: 3400
            }
        );
        // A device with a smaller limit clamps both (70 % / 85 %).
        assert_eq!(
            AllocCaps::new(1000, 2800, 3400),
            AllocCaps {
                soft: 700,
                hard: 850
            }
        );
        let mb = 1u64 << 20;
        let blk = 32 * mb;
        // Under the soft cap: 1 MiB and up get their own memory.
        assert_eq!(
            wants_dedicated(mb, 65536, blk, mb, 100, caps),
            (true, false)
        );
        assert_eq!(
            wants_dedicated(mb - 4096, 65536, blk, mb, 100, caps),
            (false, false)
        );
        // At the soft cap: 1-4 MiB go to a shared block, 4 MiB stays dedicated.
        assert_eq!(
            wants_dedicated(2 * mb, 65536, blk, mb, 2800, caps),
            (false, true)
        );
        assert_eq!(
            wants_dedicated(4 * mb, 65536, blk, mb, 2800, caps),
            (true, false)
        );
        // At the hard cap: whatever fits a block is shared...
        assert_eq!(
            wants_dedicated(16 * mb, 65536, blk, mb, 3400, caps),
            (false, true)
        );
        // ...but a request bigger than a block always gets its own memory.
        assert_eq!(
            wants_dedicated(40 * mb, 65536, blk, mb, 4000, caps),
            (true, false)
        );
        // Threshold 0: dedicated only when it must be.
        assert_eq!(
            wants_dedicated(8 * mb, 65536, blk, 0, 0, caps),
            (false, false)
        );
    }

    /// #1 in the arena: past the soft cap a 2 MiB texture lands in a shared
    /// block; a dedicated allocation the driver refuses falls back to one;
    /// `VICTORY_VK_QUARANTINE_REUSE`: held dedicated memory of the same size
    /// and type is a new dedicated place once the frames gate has passed,
    /// with no allocation; another size, another type, a shared block's
    /// memory and memory inside the gate are not taken.
    #[test]
    fn vk_cpu_quarantine_reuse_takes_held_dedicated_memory_of_the_same_size() {
        use std::sync::atomic::Ordering::Relaxed;
        if super::dedicated_min() != 1 << 20
            || !super::quarantine_reuse_on()
            || super::quarantine_ms() == 0
        {
            return; // the switches are set otherwise
        }
        let _g = crate::desc::tic_hold::test_guard();
        let mut arena = ImageArena::new(32 << 20);
        arena.live_override = Some(10);
        let mut n = 0x9000u64;
        let mut made = 0u32;
        let mut alloc = |arena: &mut ImageArena, ty: u32, size: u64| {
            arena
                .alloc_with(ty, size, 65536, |_, _| {
                    made += 1;
                    fake_memory(&mut n)
                })
                .unwrap()
        };
        let a = alloc(&mut arena, 0, 2 << 20);
        let b = alloc(&mut arena, 0, 3 << 20);
        let c = alloc(&mut arena, 1, 2 << 20);
        assert_eq!(made, 3);
        let (driver, a_mem) = (arena.driver_bytes, a.memory);
        // Let go: held, and remembered as dedicated.
        for p in [a, b, c] {
            let (m, bytes) = arena.give_place(p).expect("a dedicated block's memory");
            arena.hold(super::Held::Memory(m, bytes));
        }
        assert_eq!(
            arena.driver_bytes, driver,
            "held memory is still the driver's"
        );
        assert_eq!(arena.held_dedicated.len(), 3);
        let t0 = std::time::Instant::now();
        let f0 = crate::mem::grace::frames_done();
        let frames = super::pressure_frames();
        // Inside the frames gate: not taken.
        assert!(
            arena
                .reuse_held_at(0, 2 << 20, t0, f0 + frames - 1)
                .is_none()
        );
        // No held memory of this size or of this type's size.
        assert!(arena.reuse_held_at(0, 4 << 20, t0, f0 + frames).is_none());
        assert!(arena.reuse_held_at(1, 3 << 20, t0, f0 + frames).is_none());
        // The same size and type: the held memory itself, live again.
        let reused0 = super::stats::REUSED.load(Relaxed);
        let again = arena.reuse_held_at(0, 2 << 20, t0, f0 + frames).unwrap();
        assert_eq!(
            (again.memory, again.offset, again.size),
            (a_mem, 0, 2 << 20)
        );
        assert!(
            arena.blocks[again.block as usize]
                .as_ref()
                .unwrap()
                .dedicated
        );
        assert!(arena.frees_memory(&again));
        assert_eq!(arena.driver_bytes, driver);
        assert_eq!(arena.quarantine.len(), 2);
        assert!(super::stats::REUSED.load(Relaxed) > reused0);
        // Once taken it is gone from the held set.
        assert!(arena.reuse_held_at(0, 2 << 20, t0, f0 + frames).is_none());
        // What the quarantine lets go the usual way is forgotten too.
        let far = t0 + std::time::Duration::from_secs(3600);
        let ready = arena.take_ready(far, f0 + 10_000, std::time::Duration::ZERO, 0);
        assert_eq!(ready.len(), 2);
        assert!(arena.held_dedicated.is_empty());
        assert_eq!(arena.driver_bytes, driver - (5 << 20));
        assert_eq!(made, 3, "no allocation after the first three");
    }

    /// `frees_memory` names the places whose free gives memory back.
    #[test]
    fn vk_cpu_reclaim_capped_requests_share_blocks_and_frees_memory_knows() {
        use std::sync::atomic::Ordering::Relaxed;
        if super::dedicated_min() != 1 << 20 {
            return; // VICTORY_VK_DEDICATED_MIN_MB set
        }
        let mut arena = ImageArena::new(32 << 20);
        let mut n = 0x5000u64;
        let ded =
            |a: &ImageArena, p: &ImagePlace| a.blocks[p.block as usize].as_ref().unwrap().dedicated;
        arena.live_override = Some(10);
        let a = arena
            .alloc_with(0, 2 << 20, 65536, |_, _| fake_memory(&mut n))
            .unwrap();
        assert!(ded(&arena, &a), "2 MiB is dedicated under the cap");
        assert!(arena.frees_memory(&a));
        arena.live_override = Some(2800);
        let capped0 = super::stats::CAPPED.load(Relaxed);
        let b = arena
            .alloc_with(0, 2 << 20, 65536, |_, _| fake_memory(&mut n))
            .unwrap();
        let c = arena
            .alloc_with(0, 2 << 20, 65536, |_, _| fake_memory(&mut n))
            .unwrap();
        assert!(!ded(&arena, &b) && !ded(&arena, &c));
        assert_eq!(b.block, c.block, "the capped places share a block");
        assert!(super::stats::CAPPED.load(Relaxed) >= capped0 + 2);
        assert!(!arena.frees_memory(&b), "c still lives in the block");
        assert!(arena.give_place(c).is_none());
        assert!(arena.frees_memory(&b), "b is the block's last place");
        // A dedicated allocation the driver refuses: a shared block.
        arena.live_override = Some(0);
        let d = arena
            .alloc_with(0, 3 << 20, 65536, |_, bytes| {
                if bytes == 3 << 20 {
                    Err(super::Error::Other("too many objects".into()))
                } else {
                    fake_memory(&mut n)
                }
            })
            .unwrap();
        assert!(!ded(&arena, &d));
        assert!(!arena.frees_memory(&ImagePlace {
            block: super::ALIAS_BLOCK,
            ..d
        }));
        // At the soft cap a new small-class block is a full block (fewer
        // allocations for the shared places); under it, a small block.
        let small = super::small_block_bytes(32 << 20);
        let s1 = arena
            .alloc_with(0, 512 << 10, 4096, |_, _| fake_memory(&mut n))
            .unwrap();
        assert_eq!(
            arena.blocks[s1.block as usize].as_ref().unwrap().bytes,
            small
        );
        let (big0, per) = (super::stats::BIG_FOR_CAP.load(Relaxed), small / (512 << 10));
        let mut fill = Vec::new();
        for _ in 1..per {
            fill.push(
                arena
                    .alloc_with(0, 512 << 10, 4096, |_, _| fake_memory(&mut n))
                    .unwrap(),
            );
        }
        arena.live_override = Some(2800);
        arena.full_blocks_at_cap = true;
        let s2 = arena
            .alloc_with(0, 512 << 10, 4096, |_, _| fake_memory(&mut n))
            .unwrap();
        assert_ne!(s2.block, s1.block, "the small block is full");
        if small < 32 << 20 {
            assert_eq!(
                arena.blocks[s2.block as usize].as_ref().unwrap().bytes,
                32 << 20,
                "a full block at the soft cap"
            );
            assert!(super::stats::BIG_FOR_CAP.load(Relaxed) > big0);
        }
        arena.check_indexes();
        for p in [a, b, d, s1, s2].into_iter().chain(fill) {
            let _ = arena.give_place(p);
        }
        arena.check_indexes();
        assert_eq!(arena.counters().1, 0);
    }

    /// #3: at 95 % of the budget the quarantine lets memory go after the
    /// card has finished `pressure_frames` frames, without the 1.5 s; never
    /// before those frames (a stall holds it whatever the time).
    #[test]
    fn vk_cpu_reclaim_pressure_releases_on_card_frames_only() {
        use std::sync::atomic::Ordering::Relaxed;
        use std::time::Duration;
        if !super::pressure_release_on() || super::quarantine_ms() == 0 {
            return;
        }
        let _g = crate::desc::tic_hold::test_guard();
        let mut arena = ImageArena::new(16 << 20);
        let t0 = std::time::Instant::now();
        let ms = |v: u64| t0 + Duration::from_millis(v);
        let bytes = 8u64 << 20;
        let m = vk::DeviceMemory::from_raw(0x3_0001);
        arena.driver_bytes = bytes;
        arena.quarantine.push(super::Quarantined {
            held: super::Held::Memory(m, bytes),
            stamp: super::grace::Stamp::at(t0, 1000),
            gated: false,
        });
        let pf = super::pressure_frames();
        assert!(pf >= 2);
        // The gates.
        let (g, normal) = super::quarantine_gate(960);
        assert_eq!(g.0, Duration::ZERO);
        assert!(g.1 >= 2 && g.1 <= pf);
        assert!(normal.is_some());
        assert_eq!(super::quarantine_gate(949).1, None, "under 95 %: as before");
        // Under 95 %: the plain gate holds it (its time is not up).
        assert!(arena.tick_take_fill(ms(10), 1000 + pf, 0, 900).is_empty());
        // At 96 %, a stall: no frame finished, however long: held.
        assert!(arena.tick_take_fill(ms(60_000), 1000, 0, 960).is_empty());
        assert!(
            arena
                .tick_take_fill(ms(10), 1000 + g.1 - 1, 0, 960)
                .is_empty()
        );
        let before = super::stats::PRESSURE_RELEASED.load(Relaxed);
        assert_eq!(
            arena.tick_take_fill(ms(10), 1000 + g.1, 0, 960),
            vec![super::Held::Memory(m, bytes)]
        );
        assert!(super::stats::PRESSURE_RELEASED.load(Relaxed) > before);
        assert_eq!(arena.counters().0, 0, "the bytes left the driver's");
        assert!(arena.quarantine.is_empty());
    }

    /// A fake block's memory for the alias pool.
    fn fake_block(n: &mut u64) -> super::Result<vk::DeviceMemory> {
        *n += 1;
        Ok(vk::DeviceMemory::from_raw(0xA1_0000 + *n))
    }

    /// #4: the pool hands out its lowest free tiles first, counts live tiles
    /// (a shared keyed tile once), and its empty trailing blocks go but for
    /// one spare, unless a held image's binds name them.
    #[test]
    fn vk_cpu_reclaim_alias_pool_lowest_tiles_first_and_trailing_blocks_go() {
        let per = super::ALIAS_TILES_PER_BLOCK;
        let mut pool = super::AliasPool::new();
        if pool.capacity < 3 * per {
            return; // VICTORY_ALIAS_TARGETS_MB under 192
        }
        let mut n = 0u64;
        let mut make = || fake_block(&mut n);
        let mut take = |pool: &mut super::AliasPool, keys: &[(usize, usize)], total: u32| {
            pool.alloc_tiles_with(keys, total, &mut make)
                .unwrap()
                .expect("room")
        };
        let (a, _) = take(&mut pool, &[], per);
        let (b, _) = take(&mut pool, &[], per);
        let (c, _) = take(&mut pool, &[], per / 2);
        assert_eq!(pool.blocks.len(), 3);
        assert_eq!(pool.live_tiles, 2 * per + per / 2);
        assert_eq!(pool.block_mask(c), 1 << 2);
        // Block 0 empty, but not at the end: nothing goes.
        pool.free(a);
        assert_eq!(pool.pop_trailing(0, 1), None);
        // The lowest tiles go first (block 0), not the last freed.
        let (d, binds) = take(&mut pool, &[], 4);
        assert_eq!(binds.len(), 1);
        assert_eq!(
            (binds[0].memory, binds[0].memory_offset),
            (pool.blocks[0], 0)
        );
        assert_eq!(binds[0].size, 4 * super::ALIAS_TILE);
        pool.free(b);
        pool.free(c);
        let last = pool.blocks[2];
        // A held image bound in block 2 keeps it.
        assert_eq!(pool.pop_trailing(1 << 2, 1), None);
        assert_eq!(pool.pop_trailing(0, 1), Some(last));
        assert_eq!(pool.pop_trailing(0, 1), None, "block 1 is the spare");
        assert_eq!((pool.blocks.len(), pool.next), (2, 2 * per));
        assert!(pool.free.iter().all(|&t| t < 2 * per));
        assert!(pool.pop_trailing(0, 0).is_some(), "no spare: block 1 goes");
        assert_eq!(pool.pop_trailing(0, 0), None, "block 0 holds d");
        assert_eq!((pool.blocks.len(), pool.live_tiles), (1, 4));
        // It grows again from its end.
        let (e, _) = take(&mut pool, &[], per);
        assert_eq!(pool.blocks.len(), 2);
        pool.free(d);
        pool.free(e);
        assert_eq!(pool.live_tiles, 0);
        // A keyed tile shared by two images counts once.
        let keys = [(1usize, 0usize), (1, 1)];
        let (f, _) = take(&mut pool, &keys, 2);
        let (g, _) = take(&mut pool, &keys, 2);
        assert_eq!(pool.live_tiles, 2);
        pool.free(f);
        assert_eq!(pool.live_tiles, 2);
        pool.free(g);
        assert_eq!(pool.live_tiles, 0);
        assert_eq!(pool.block_live.iter().sum::<u32>(), 0);
    }

    /// #4 in the arena: a quarantined alias image's blocks stay until the
    /// image is gone; then the empty trailing blocks (but a spare) go.
    #[test]
    fn vk_cpu_reclaim_held_alias_image_keeps_its_block() {
        if !super::alias_shrink_on() {
            return;
        }
        let per = super::ALIAS_TILES_PER_BLOCK;
        let mut arena = ImageArena::new(16 << 20);
        if arena.alias.capacity < 3 * per {
            return;
        }
        let mut n = 0u64;
        let mut make = || fake_block(&mut n);
        let mut ids = Vec::new();
        for _ in 0..3 {
            let (id, _) = arena
                .alias
                .alloc_tiles_with(&[], per, &mut make)
                .unwrap()
                .unwrap();
            ids.push(id);
        }
        let mask = arena.alias.block_mask(ids[2]);
        assert_eq!(mask, 1 << 2);
        arena.quarantine.push(super::Quarantined {
            held: super::Held::Image(vk::Image::from_raw(0x99), mask),
            stamp: super::grace::Stamp::at(std::time::Instant::now(), 0),
            gated: false,
        });
        arena.alias.free(ids[2]);
        arena.alias.free(ids[1]);
        assert!(
            arena.shrink_alias_take().is_empty(),
            "block 2 is named by the held image"
        );
        arena.quarantine.clear();
        let taken = arena.shrink_alias_take();
        assert_eq!(taken.len(), 1, "block 2 goes, block 1 is the spare");
        assert_eq!(taken[0].1, super::ALIAS_BLOCK_BYTES);
        arena.alias.free(ids[0]);
        assert_eq!(arena.shrink_alias_take().len(), 1, "block 1 goes, 0 stays");
        assert_eq!(arena.alias.blocks.len(), 1);
    }

    /// The memory types a 2D colour image may use on this card.
    fn image_bits(k: &Kit) -> u32 {
        let d = &k.dev;
        let ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D {
                width: 256,
                height: 256,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST);
        // SAFETY: valid create info; destroyed below.
        unsafe {
            let img = d.device.create_image(&ci, None).unwrap();
            let r = d.device.get_image_memory_requirements(img);
            d.device.destroy_image(img, None);
            r.memory_type_bits
        }
    }

    /// vk-fix-early-world-lost (runs 1919/1947): a dedicated image's memory
    /// let go is held through a load stall (its time up, no frame finished)
    /// and goes back once the card has finished the gate's frames; counted
    /// once by the gate, its bytes in `driver_bytes` until then.
    #[test]
    fn a_let_go_memory_waits_for_the_frames_as_well_as_the_time() {
        let mut arena = ImageArena::new(16 << 20);
        let mut n = 0;
        let size = dedicated_min().max(4 << 20);
        let p = arena
            .alloc_with(0, size, 4096, |_, _| fake_memory(&mut n))
            .unwrap();
        let (m, bytes) = arena
            .give_place(p)
            .expect("a dedicated place gives its memory");
        assert_eq!((m, bytes), (p.memory, size));
        let t0 = std::time::Instant::now();
        arena.quarantine.push(super::Quarantined {
            held: super::Held::Memory(m, bytes),
            stamp: super::grace::Stamp::at(t0, 1000),
            gated: false,
        });
        let wait = std::time::Duration::from_secs(5);
        let s = |secs| t0 + std::time::Duration::from_secs(secs);
        // Before its time: held, not by the gate.
        assert!(arena.take_ready(s(1), 1200, wait, 30).is_empty());
        assert_eq!(arena.frame_gated, 0);
        // A 6 s stall with no frame: still held, by the gate, counted once.
        assert!(arena.take_ready(s(6), 1000, wait, 30).is_empty());
        assert!(arena.take_ready(s(7), 1029, wait, 30).is_empty());
        assert_eq!(arena.frame_gated, 1);
        assert_eq!(arena.counters().0, size, "held bytes stay the driver's");
        // The card is back: the 30th frame lets it go.
        assert_eq!(
            arena.take_ready(s(7), 1030, wait, 30),
            vec![super::Held::Memory(m, bytes)]
        );
        assert_eq!(arena.counters(), (0, 0));
        assert!(arena.quarantine.is_empty());
        // Gate off (0 frames): the time alone, as before.
        arena.quarantine.push(super::Quarantined {
            held: super::Held::Image(vk::Image::from_raw(7), 0),
            stamp: super::grace::Stamp::at(t0, 1000),
            gated: false,
        });
        assert_eq!(
            arena.take_ready(s(5), 1000, wait, 0),
            vec![super::Held::Image(vk::Image::from_raw(7), 0)]
        );
    }

    /// W35, the 12-12 intro -> prologue stuck state (16.1 GB used of a 14.8
    /// GB budget, 1.85 GB of dead image memory held by the texture-header
    /// hold, no texture made or released for minutes): with no `alloc` or
    /// `free`, the idle tick judges the quarantine. Under pressure, memory
    /// held 30 s past its quarantine goes; memory still in its quarantine
    /// (time or frames), or held less than that, stays whatever the
    /// pressure; with no pressure, memory goes once its indices are reused
    /// past the margin, as before.
    #[test]
    fn vk_cpu_w35_idle_tick_frees_held_memory_with_no_alloc_or_free() {
        use crate::desc::tic_hold as h;
        use std::time::Duration;
        let _g = h::test_guard();
        h::reset_for_tests();
        h::set_enabled_for_tests(true);
        let mut arena = ImageArena::new(16 << 20);
        let size = dedicated_min().max(8 << 20);
        let (m1, m2) = (
            vk::DeviceMemory::from_raw(0x35_0000_0001),
            vk::DeviceMemory::from_raw(0x35_0000_0002),
        );
        let mut next = [m2, m1].to_vec();
        let mut alloc = |a: &mut ImageArena| {
            let p = a
                .alloc_with(0, size, 4096, |_, _| Ok(next.pop().unwrap()))
                .unwrap();
            a.give_place(p).expect("a dedicated place gives its memory")
        };
        let (g1, g2) = (alloc(&mut arena), alloc(&mut arena));
        assert_eq!((g1.0, g2.0), (m1, m2));
        let t0 = std::time::Instant::now();
        let s = |ms: u64| t0 + Duration::from_millis(ms);
        // Two retired textures' views (indices 0x501, 0x502) went at t0;
        // their images lived in m1 and m2.
        for (k, img, view, tic) in [
            (m1, 0x35_11u64, 0x35_21u64, 0x501u64),
            (m2, 0x35_12, 0x35_22, 0x502),
        ] {
            h::leaving(
                vk::ImageView::from_raw(view),
                vk::Image::from_raw(img),
                Some(tic),
            );
            h::destroyed_at(vk::ImageView::from_raw(view), s(0));
            h::lived_in(k.as_raw(), vk::Image::from_raw(img));
        }
        // m1 let go at t0 (frame 1000), m2 at 28 s (frame 2000).
        for (m, at, f) in [(m1, 0, 1000), (m2, 28_000, 2000)] {
            arena.quarantine.push(super::Quarantined {
                held: super::Held::Memory(m, size),
                stamp: super::grace::Stamp::at(s(at), f),
                gated: false,
            });
        }
        let gb = 1u64 << 30;
        // 10 s, no pressure: m1 is past its quarantine and held (its index
        // is not reused); m2 is in its quarantine.
        assert!(arena.tick_take(s(10_000), 1100, 0).is_empty());
        assert!(h::held_for_tests(m1.as_raw()).0);
        // 30 s, 1 GB over the low mark: m1 held 20 s (under the 30 s
        // floor), m2 still in its quarantine: nothing goes.
        assert!(arena.tick_take(s(30_000), 2010, gb).is_empty());
        // 41 s: m1 held 31 s goes for the budget. m2's time is up but its
        // frames are not (2010 < 2030): held by the gate, whatever the
        // pressure.
        assert_eq!(
            arena.tick_take(s(41_000), 2010, gb),
            vec![super::Held::Memory(m1, size)]
        );
        assert_eq!(arena.quarantine.len(), 1);
        // The frames pass: m2 is held now (its index not reused), and young.
        assert!(arena.tick_take(s(41_500), 2030, gb).is_empty());
        assert_eq!(h::held_for_tests(m2.as_raw()), (true, size));
        // No pressure; m2's index is reused at 42 s; 30 s later it goes.
        h::born_at(0x502, s(42_000));
        assert!(arena.tick_take(s(60_000), 3000, 0).is_empty());
        assert_eq!(
            arena.tick_take(s(72_500), 3000, 0),
            vec![super::Held::Memory(m2, size)]
        );
        assert!(arena.quarantine.is_empty());
        assert_eq!(arena.counters().0, 0, "both blocks went back");
        assert_eq!(h::held_for_tests(m2.as_raw()), (false, 0));
        h::set_enabled_for_tests(false);
        h::reset_for_tests();
    }

    /// W35's excess: over the high mark only, measured to the low mark (the
    /// 12-12 log: 16,097 MB of 14,839 MB at 90/84 %).
    #[test]
    fn vk_cpu_w35_over_low_is_the_excess_over_the_low_mark() {
        let marks = victory_mem::Watermarks::DEFAULT;
        let b = |usage_mb: u64, budget_mb: u64| victory_mem::Budget {
            device_usage: usage_mb << 20,
            device_budget: budget_mb << 20,
            ..Default::default()
        };
        let over = super::over_low(&b(16_097, 14_839), &marks) >> 20;
        assert!((3_630..=3_635).contains(&over), "{over}");
        assert_eq!(
            super::over_low(&b(13_000, 14_839), &marks),
            0,
            "under the high mark"
        );
        assert_eq!(super::over_low(&b(13_000, 0), &marks), 0, "no figure");
    }

    /// vk-fix-early-world-lost on the card: a dedicated block's memory and a
    /// retired alias-pool image (run 1887: its sparse address goes with the
    /// image) stay alive through a stall and are released once the frames
    /// are finished; the held image is still a valid handle meanwhile.
    #[test]
    fn vk_gpu_a_stall_keeps_freed_memory_and_alias_images_until_frames_pass() {
        let Some(k) = Kit::for_test() else { return };
        if super::quarantine_ms() == 0 || super::grace::quarantine_frames() == 0 {
            return;
        }
        let d = &k.dev;
        let dv = &d.device;
        let bits = image_bits(k);
        let mut arena = ImageArena::new(16 << 20);
        let ded = arena
            .alloc(
                d,
                vk::MemoryRequirements {
                    size: dedicated_min().max(4 << 20),
                    alignment: 65536,
                    memory_type_bits: bits,
                },
            )
            .unwrap();
        let held_bytes = ded.size;
        arena.free(dv, ded);
        assert_eq!(arena.quarantine.len(), 1, "the dedicated memory is held");
        let mut want_held = 1;
        let sparse = d.feats.core.features.sparse_binding == vk::TRUE
            && d.feats.core.features.sparse_residency_aliased == vk::TRUE;
        let mut alias_img = None;
        if sparse {
            let ci = vk::ImageCreateInfo::default()
                .flags(
                    vk::ImageCreateFlags::SPARSE_BINDING
                        | vk::ImageCreateFlags::SPARSE_ALIASED
                        | vk::ImageCreateFlags::ALIAS,
                )
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .extent(vk::Extent3D {
                    width: 512,
                    height: 512,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
                .initial_layout(vk::ImageLayout::UNDEFINED);
            // SAFETY: valid create info; destroyed by the arena's sweep below.
            let img = unsafe { dv.create_image(&ci, None) }.unwrap();
            // SAFETY: our image.
            let req = unsafe { dv.get_image_memory_requirements(img) };
            let pages = req.size.div_ceil(super::ALIAS_TILE) as usize;
            let keys: Vec<(usize, usize)> = (0..pages).map(|i| (11, i)).collect();
            let (place, binds) = arena
                .alloc_aliased(d, req, &keys)
                .unwrap()
                .expect("the pool takes a 1 MiB image");
            let opaque = [vk::SparseImageOpaqueMemoryBindInfo::default()
                .image(img)
                .binds(&binds)];
            let bind = [vk::BindSparseInfo::default().image_opaque_binds(&opaque)];
            // SAFETY: plain fence; the transfer queue is serialised by its lock.
            unsafe {
                let fence = dv
                    .create_fence(&vk::FenceCreateInfo::default(), None)
                    .unwrap();
                let _q = d.transfer_queue.lock().unwrap();
                dv.queue_bind_sparse(d.queues.transfer, &bind, fence)
                    .unwrap();
                dv.wait_for_fences(&[fence], true, 10_000_000_000).unwrap();
                dv.destroy_fence(fence, None);
            }
            arena.retire_image(dv, img, place);
            want_held += 1;
            assert_eq!(arena.alias.live.len(), 0, "the tiles went back to the pool");
            alias_img = Some(img);
        }
        assert_eq!(arena.quarantine.len(), want_held);
        assert_eq!(arena.counters().1, 0, "nothing placed");
        let t0 = std::time::Instant::now();
        let f0 = super::grace::frames_done();
        // A load stall: the time is up, the card has finished no frame.
        arena.sweep_at(dv, t0 + std::time::Duration::from_secs(60), f0);
        assert_eq!(arena.quarantine.len(), want_held, "held through the stall");
        assert_eq!(arena.frame_gated, want_held as u64);
        let before = arena.counters().0;
        if let Some(img) = alias_img {
            // SAFETY: still alive (held): a query on it is valid.
            let r = unsafe { dv.get_image_memory_requirements(img) };
            assert!(r.size > 0);
        }
        // The card is back: the gate's frames are finished.
        arena.sweep_at(
            dv,
            t0 + std::time::Duration::from_secs(61),
            f0 + super::grace::quarantine_frames(),
        );
        assert!(arena.quarantine.is_empty(), "released after the frames");
        assert_eq!(
            before - arena.counters().0,
            held_bytes,
            "the memory went back"
        );
        k.vvl_check().unwrap();
    }

    /// #4 on the card: three 64 MiB sparse targets on the alias pool, all
    /// retired (held, then destroyed once the frames pass); the pool's
    /// trailing blocks go back through the quarantine but for one spare,
    /// and the validation layers see no use of freed memory.
    #[test]
    fn vk_gpu_reclaim_alias_pool_gives_back_trailing_blocks() {
        let Some(k) = Kit::for_test() else { return };
        let d = &k.dev;
        if d.feats.core.features.sparse_binding != vk::TRUE
            || d.feats.core.features.sparse_residency_aliased != vk::TRUE
            || !super::alias_shrink_on()
            || super::quarantine_ms() == 0
            || super::grace::quarantine_frames() == 0
        {
            return;
        }
        let dv = &d.device;
        let mut arena = ImageArena::new(16 << 20);
        if arena.alias.capacity < 3 * super::ALIAS_TILES_PER_BLOCK {
            return;
        }
        let ci = vk::ImageCreateInfo::default()
            .flags(
                vk::ImageCreateFlags::SPARSE_BINDING
                    | vk::ImageCreateFlags::SPARSE_ALIASED
                    | vk::ImageCreateFlags::ALIAS,
            )
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D {
                width: 4096,
                height: 4096,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let mut made = Vec::new();
        for i in 0..3usize {
            // SAFETY: valid create info; destroyed through the arena below.
            let img = unsafe { dv.create_image(&ci, None) }.unwrap();
            // SAFETY: our image.
            let req = unsafe { dv.get_image_memory_requirements(img) };
            let pages = req.size.div_ceil(super::ALIAS_TILE) as usize;
            let keys: Vec<(usize, usize)> = (0..pages).map(|p| (0x4400 + i, p)).collect();
            let Some((place, binds)) = arena.alloc_aliased(d, req, &keys).unwrap() else {
                // SAFETY: never bound.
                unsafe { dv.destroy_image(img, None) };
                for (img, place) in made {
                    arena.retire_image(dv, img, place);
                }
                return;
            };
            let opaque = [vk::SparseImageOpaqueMemoryBindInfo::default()
                .image(img)
                .binds(&binds)];
            let bind = [vk::BindSparseInfo::default().image_opaque_binds(&opaque)];
            // SAFETY: plain fence; the transfer queue is serialised by its lock.
            unsafe {
                let fence = dv
                    .create_fence(&vk::FenceCreateInfo::default(), None)
                    .unwrap();
                let _q = d.transfer_queue.lock().unwrap();
                dv.queue_bind_sparse(d.queues.transfer, &bind, fence)
                    .unwrap();
                dv.wait_for_fences(&[fence], true, 10_000_000_000).unwrap();
                dv.destroy_fence(fence, None);
            }
            made.push((img, place));
        }
        let blocks = arena.alias.blocks.len();
        assert!(blocks >= 3, "{blocks} blocks for three 64 MiB targets");
        let driver0 = arena.counters().0;
        for (img, place) in made {
            arena.retire_image(dv, img, place);
        }
        assert_eq!(arena.alias.live_tiles, 0);
        assert_eq!(
            arena.alias.blocks.len(),
            blocks,
            "the held images keep their blocks"
        );
        let t0 = std::time::Instant::now();
        let f0 = super::grace::frames_done();
        let later = |s: u64| t0 + std::time::Duration::from_secs(s);
        let frames = super::grace::quarantine_frames();
        // The images go; their blocks then enter the quarantine...
        arena.sweep_at(dv, later(10), f0 + frames);
        assert_eq!(arena.alias.blocks.len(), 1, "one spare block stays");
        // ...and go back to the driver after their own time and frames.
        arena.sweep_at(dv, later(20), f0 + 2 * frames);
        assert!(arena.quarantine.is_empty());
        assert_eq!(
            driver0 - arena.counters().0,
            (blocks as u64 - 1) * super::ALIAS_BLOCK_BYTES
        );
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_alloc_free_churn_never_leaks_a_block() {
        let Some(k) = Kit::for_test() else { return };
        let d = &k.dev;
        let bits = image_bits(k);
        let mut arena = ImageArena::new(16 << 20);
        let mut live: Vec<ImagePlace> = Vec::new();
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for round in 0..2000 {
            if live.len() < 64 && (next() % 3 != 0 || live.is_empty()) {
                let size = 4096 * (1 + next() % 512); // up to 2 MiB
                let alignment = [256u64, 4096, 65536][(next() % 3) as usize];
                let req = vk::MemoryRequirements {
                    size,
                    alignment,
                    memory_type_bits: bits,
                };
                let p = arena.alloc(d, req).unwrap();
                assert_eq!(p.offset % alignment, 0, "round {round}: misaligned");
                assert!(p.size >= size);
                for q in &live {
                    if q.memory == p.memory {
                        assert!(
                            p.offset + p.size <= q.offset || q.offset + q.size <= p.offset,
                            "round {round}: overlap"
                        );
                    }
                }
                live.push(p);
            } else {
                let i = (next() % live.len() as u64) as usize;
                arena.free(&d.device, live.swap_remove(i));
            }
            let (_, used) = arena.counters();
            let want: u64 = live.iter().map(|p| p.size).sum();
            assert_eq!(used, want, "round {round}: bytes in use");
        }
        // A request bigger than a block gets its own memory.
        let big = arena
            .alloc(
                d,
                vk::MemoryRequirements {
                    size: 40 << 20,
                    alignment: 65536,
                    memory_type_bits: bits,
                },
            )
            .unwrap();
        assert!(big.size >= 40 << 20);
        live.push(big);
        for p in live.drain(..) {
            arena.free(&d.device, p);
        }
        // Freed memory waits in the quarantine (its time and the card's
        // frames, `grace`): let them pass, as the game's frames do.
        arena.sweep_at(
            &d.device,
            std::time::Instant::now() + std::time::Duration::from_secs(3600),
            super::grace::frames_done() + super::grace::quarantine_frames(),
        );
        assert!(arena.quarantine.is_empty());
        let (from_driver, used) = arena.counters();
        assert_eq!(used, 0);
        // Empty blocks go back to the driver (one may be kept warm).
        assert!(from_driver <= 16 << 20, "{from_driver} bytes still held");
        k.vvl_check().unwrap();
    }

    /// A pair of images on the alias pool over the same title pages
    /// (identical create parameters), and what the second sees of the
    /// first's render-pass clear in three orders (`tex::make_image_aliased`,
    /// runs 1616/1619). With `SPARSE_ALIASED` every texel must agree; the
    /// counts without it are printed, not asserted.
    #[test]
    fn gpu_vk_alias_pool_images_read_each_others_bytes_with_sparse_aliased() {
        let Some(k) = Kit::for_test() else { return };
        let d = &k.dev;
        if d.feats.core.features.sparse_binding != vk::TRUE
            || d.feats.core.features.sparse_residency_aliased != vk::TRUE
        {
            return;
        }
        let dv = &d.device;
        let (w, h) = (1024u32, 1024u32);
        let fmt = vk::Format::R16G16B16A16_SFLOAT;
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let green = [0.0f32, 1.0, 0.0, 1.0];
        let red = [1.0f32, 0.0, 0.0, 1.0];
        // f16 bit patterns of the two colours (1.0 = 0x3c00).
        let px = |c: [f32; 4]| -> [u16; 4] { c.map(|v| if v == 1.0 { 0x3c00 } else { 0 }) };
        // Steps: (image index, what): 0 = UNDEFINED -> GENERAL, 1 = clear green, 2 = clear red.
        // Then image `read` is copied out and compared with `want`.
        let scenarios: [(&str, &[(usize, u8)], usize, [f32; 4]); 3] = [
            (
                "B init, A clear, read B",
                &[(1, 0), (0, 0), (0, 1)],
                1,
                green,
            ),
            (
                "A init+clear, B init, read A",
                &[(0, 0), (0, 1), (1, 0)],
                0,
                green,
            ),
            (
                "A init+clear, B clear, read A",
                &[(0, 0), (0, 1), (1, 0), (1, 2)],
                0,
                red,
            ),
        ];
        let mut failed = Vec::new();
        for aliased in [false, true] {
            for (name, steps, read, want) in scenarios {
                let mut flags = vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::ALIAS;
                if aliased {
                    flags |= vk::ImageCreateFlags::SPARSE_ALIASED;
                }
                let ci = vk::ImageCreateInfo::default()
                    .flags(flags)
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(fmt)
                    .extent(vk::Extent3D {
                        width: w,
                        height: h,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(
                        vk::ImageUsageFlags::COLOR_ATTACHMENT
                            | vk::ImageUsageFlags::SAMPLED
                            | vk::ImageUsageFlags::STORAGE
                            | vk::ImageUsageFlags::TRANSFER_SRC
                            | vk::ImageUsageFlags::TRANSFER_DST,
                    )
                    .initial_layout(vk::ImageLayout::UNDEFINED);
                let mut arena = ImageArena::new(16 << 20);
                let mut made = Vec::new();
                for _ in 0..2 {
                    // SAFETY: valid create info; destroyed below.
                    let img = unsafe { dv.create_image(&ci, None) }.unwrap();
                    // SAFETY: our image.
                    let req = unsafe { dv.get_image_memory_requirements(img) };
                    let pages = req.size.div_ceil(super::ALIAS_TILE) as usize;
                    let keys: Vec<(usize, usize)> = (0..pages).map(|i| (7, i)).collect();
                    let (place, binds) = arena
                        .alloc_aliased(d, req, &keys)
                        .unwrap()
                        .expect("the pool takes an 8 MiB image");
                    let opaque = [vk::SparseImageOpaqueMemoryBindInfo::default()
                        .image(img)
                        .binds(&binds)];
                    let bind = [vk::BindSparseInfo::default().image_opaque_binds(&opaque)];
                    // SAFETY: plain fence; the transfer queue is serialised by its lock.
                    unsafe {
                        let fence = dv
                            .create_fence(&vk::FenceCreateInfo::default(), None)
                            .unwrap();
                        let _q = d.transfer_queue.lock().unwrap();
                        dv.queue_bind_sparse(d.queues.transfer, &bind, fence)
                            .unwrap();
                        dv.wait_for_fences(&[fence], true, 10_000_000_000).unwrap();
                        dv.destroy_fence(fence, None);
                    }
                    let vci = vk::ImageViewCreateInfo::default()
                        .image(img)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(fmt)
                        .subresource_range(range);
                    // SAFETY: valid view info over a bound image; destroyed below.
                    let view = unsafe { dv.create_image_view(&vci, None) }.unwrap();
                    made.push((img, view, place));
                }
                let bytes = u64::from(w * h * 8);
                let out = d
                    .buffer(
                        bytes,
                        vk::BufferUsageFlags::TRANSFER_DST,
                        vk::MemoryPropertyFlags::HOST_VISIBLE
                            | vk::MemoryPropertyFlags::HOST_COHERENT,
                    )
                    .unwrap();
                d.once(|cb| {
                    use vk::AccessFlags2 as A;
                    use vk::PipelineStageFlags2 as S;
                    let all = [vk::MemoryBarrier2::default()
                        .src_stage_mask(S::ALL_COMMANDS)
                        .src_access_mask(A::MEMORY_WRITE)
                        .dst_stage_mask(S::ALL_COMMANDS)
                        .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)];
                    for &(i, what) in steps {
                        let (img, view, _) = made[i];
                        // SAFETY: recording; every handle is ours and live.
                        unsafe {
                            if what == 0 {
                                let b = [vk::ImageMemoryBarrier2::default()
                                    .src_stage_mask(S::ALL_COMMANDS)
                                    .src_access_mask(A::MEMORY_WRITE)
                                    .dst_stage_mask(S::ALL_COMMANDS)
                                    .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)
                                    .old_layout(vk::ImageLayout::UNDEFINED)
                                    .new_layout(vk::ImageLayout::GENERAL)
                                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                    .image(img)
                                    .subresource_range(range)];
                                dv.cmd_pipeline_barrier2(
                                    cb,
                                    &vk::DependencyInfo::default().image_memory_barriers(&b),
                                );
                                continue;
                            }
                            let att = [vk::RenderingAttachmentInfo::default()
                                .image_view(view)
                                .image_layout(vk::ImageLayout::GENERAL)
                                .load_op(vk::AttachmentLoadOp::CLEAR)
                                .store_op(vk::AttachmentStoreOp::STORE)
                                .clear_value(vk::ClearValue {
                                    color: vk::ClearColorValue {
                                        float32: if what == 1 { green } else { red },
                                    },
                                })];
                            let ri = vk::RenderingInfo::default()
                                .render_area(vk::Rect2D {
                                    offset: vk::Offset2D::default(),
                                    extent: vk::Extent2D {
                                        width: w,
                                        height: h,
                                    },
                                })
                                .layer_count(1)
                                .color_attachments(&att);
                            dv.cmd_begin_rendering(cb, &ri);
                            dv.cmd_end_rendering(cb);
                            dv.cmd_pipeline_barrier2(
                                cb,
                                &vk::DependencyInfo::default().memory_barriers(&all),
                            );
                        }
                    }
                    let region = vk::BufferImageCopy::default()
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .image_extent(vk::Extent3D {
                            width: w,
                            height: h,
                            depth: 1,
                        });
                    // SAFETY: as above.
                    unsafe {
                        dv.cmd_pipeline_barrier2(
                            cb,
                            &vk::DependencyInfo::default().memory_barriers(&all),
                        );
                        dv.cmd_copy_image_to_buffer(
                            cb,
                            made[read].0,
                            vk::ImageLayout::GENERAL,
                            out.buffer,
                            &[region],
                        );
                        dv.cmd_pipeline_barrier2(
                            cb,
                            &vk::DependencyInfo::default().memory_barriers(&all),
                        );
                    }
                })
                .unwrap();
                // SAFETY: host-coherent mapping of `bytes`, the copy waited for.
                let texels = unsafe {
                    std::slice::from_raw_parts(out.mapped as *const u16, (bytes / 2) as usize)
                };
                let wanted = px(want);
                let good = texels.chunks_exact(4).filter(|p| *p == wanted).count();
                let total = (w * h) as usize;
                println!(
                    "alias pool, SPARSE_ALIASED {aliased}, {name}: {good} of {total} texels as written"
                );
                d.free(&out);
                for (img, view, place) in made {
                    // SAFETY: idle (`once` waited); ours.
                    unsafe {
                        dv.destroy_image_view(view, None);
                        dv.destroy_image(img, None);
                    }
                    arena.free(dv, place);
                }
                if aliased && good != total {
                    failed.push(name);
                }
            }
        }
        assert!(
            failed.is_empty(),
            "SPARSE_ALIASED images over one tile disagree: {failed:?}"
        );
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_budget_has_numbers_and_follows_an_allocation() {
        let Some(k) = Kit::for_test() else { return };
        let d = &k.dev;
        let b0 = crate::mem::budget(d);
        assert!(b0.device_budget > 0 && b0.host_budget > 0, "{b0:?}");
        assert!(b0.device_usage <= b0.device_budget * 2, "{b0:?}");
        let big = d
            .buffer(
                256 << 20,
                vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .unwrap();
        let b1 = crate::mem::budget(d);
        assert!(
            b1.device_usage >= b0.device_usage + (200 << 20),
            "{b0:?} -> {b1:?}"
        );
        d.free(&big);
        #[cfg(windows)]
        {
            // The WDDM figure for this card agrees with Vulkan's within a quarter.
            let mut id = vk::PhysicalDeviceIDProperties::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
            // SAFETY: plain query.
            unsafe { d.instance.get_physical_device_properties2(d.pdev, &mut p2) };
            assert_eq!(id.device_luid_valid, vk::TRUE);
            let os = crate::platform::os_budget(id.device_luid).expect("WDDM budget on Windows");
            assert!(os.budget > 0 && os.usage > 0, "{os:?}");
            let (a, b) = (os.budget as f64, b1.device_budget as f64);
            assert!((a - b).abs() <= 0.25 * a.max(b), "WDDM {a} vs Vulkan {b}");
        }
        #[cfg(not(windows))]
        assert!(crate::platform::os_budget([0; 8]).is_none());
        k.vvl_check().unwrap();
    }
}
