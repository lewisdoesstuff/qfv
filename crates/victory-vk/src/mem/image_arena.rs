//! Image memory: 16–32 MiB blocks sub-allocated per memory type, and an
//! aliasing pool for render targets whose lifetimes don't overlap
//! (`VICTORY_ALIAS_TARGETS` saves ~1 GB on D3D12; built after M2's first
//! picture gate, interface now). Package: WP-14 (needs WP-03).

use ash::vk;

use crate::device::Device;
use crate::error::{Error, Result};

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
    /// Emptied blocks held before they go back to the driver (`quarantine_ms`).
    quarantine: Vec<(vk::DeviceMemory, u64, std::time::Instant)>,
    /// Wave 10: physical-page aliasing pool for transient render targets.
    alias: AliasPool,
}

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
/// default 4 MiB; 0 disables) get their own `vkAllocateMemory` block instead of
/// sub-allocating inside 32 MiB arena blocks. When residency shrinks or retires
/// a large texture, 100% of its VRAM returns to WDDM with zero fragmentation
/// slack and zero block-drain moves.
fn dedicated_min() -> u64 {
    static MIN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        let mb: u64 = std::env::var("VICTORY_VK_DEDICATED_MIN_MB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4);
        mb.saturating_mul(1 << 20)
    })
}

/// Main 12-04 (runs 1319/1320: device lost with the drain freeing blocks;
/// 1321 with empty blocks kept: none): an emptied block goes back to the
/// driver this long after (`VICTORY_VK_ARENA_QUARANTINE_MS`, default 5000;
/// 0: at once, as before).
fn quarantine_ms() -> u64 {
    static Q: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *Q.get_or_init(|| {
        std::env::var("VICTORY_VK_ARENA_QUARANTINE_MS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(5000)
    })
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
            alias: AliasPool::new(),
        }
    }

    /// Hands an emptied block's memory back, after the quarantine.
    fn let_go(&mut self, dev: &ash::Device, memory: vk::DeviceMemory, bytes: u64) {
        if quarantine_ms() == 0 {
            self.driver_bytes -= bytes;
            release(dev, memory, bytes);
            return;
        }
        self.quarantine
            .push((memory, bytes, std::time::Instant::now()));
    }

    /// Releases the quarantined blocks whose time is up.
    fn sweep(&mut self, dev: &ash::Device) {
        if self.quarantine.is_empty() {
            return;
        }
        let q = std::time::Duration::from_millis(quarantine_ms());
        let mut i = 0;
        while i < self.quarantine.len() {
            if self.quarantine[i].2.elapsed() >= q {
                let (m, bytes, _) = self.quarantine.swap_remove(i);
                self.driver_bytes -= bytes;
                release(dev, m, bytes);
            } else {
                i += 1;
            }
        }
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
        let size = req.size;
        let align = req.alignment.max(1);
        // A request that cannot fit in a block with its alignment slack, or
        // meets `dedicated_min()` (Wave 7: large textures return 100% of VRAM
        // on shrink/free with zero arena fragmentation), gets its own memory.
        let ded_min = dedicated_min();
        if size.saturating_add(align - 1) > self.block_bytes || (ded_min > 0 && size >= ded_min) {
            let memory = allocate(dev, ty, size)?;
            let block = self.insert(Block {
                memory,
                bytes: size,
                ty,
                dedicated: true,
                free: Vec::new(),
                used: size,
                class: 3,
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
        let class = class_of(size);
        let target_block_bytes = if (class == 0 || class == 1) && !first_fit() {
            small_block_bytes(self.block_bytes)
        } else {
            self.block_bytes
        };
        self.say_shape();
        // Single-pass zero-alloc selection: pick the fullest non-draining block
        // of this type and class that fits (or first-fit by index when
        // VICTORY_VK_ARENA_FIT=first). Falls back to an empty warm block of
        // `target_block_bytes` if no partially-filled block fits.
        let use_first = first_fit();
        let mut best: Option<(usize, u64)> = None;
        for (i, s) in self.blocks.iter().enumerate() {
            let Some(b) = s.as_ref() else { continue };
            if b.dedicated || b.ty != ty || b.bytes - b.used < size {
                continue;
            }
            if b.class != class && !(b.used == 0 && b.bytes == target_block_bytes) {
                continue;
            }
            if !use_first && best.is_some_and(|(_, used)| b.used <= used) {
                continue;
            }
            if !self.draining.is_empty() && self.draining.contains(&(i as u32)) {
                continue;
            }
            let fits = b.free.iter().any(|&(off, len)| {
                let at = off.div_ceil(align) * align;
                at + size <= off + len
            });
            if fits {
                best = Some((i, b.used));
                if use_first {
                    break;
                }
            }
        }
        let mut found = None;
        if let Some((bi, _)) = best {
            if let Some(b) = self.blocks[bi].as_mut()
                && let Some(offset) = take_range(&mut b.free, size, align)
            {
                // An empty block (the warm spare) joins this class.
                b.class = class;
                found = Some((bi, offset));
            }
        }
        let (bi, offset) = match found {
            Some(hit) => hit,
            None => {
                let block_sz = target_block_bytes.max(size.saturating_add(align - 1));
                let memory = allocate(dev, ty, block_sz)?;
                let bi = self.insert(Block {
                    memory,
                    bytes: block_sz,
                    ty,
                    dedicated: false,
                    free: vec![(0, block_sz)],
                    used: 0,
                    class,
                });
                self.driver_bytes += block_sz;
                let b = self.blocks[bi].as_mut().expect("block just inserted");
                // The block is empty and at least `size + align - 1` bytes,
                // so the first fit always succeeds.
                let offset = take_range(&mut b.free, size, align)
                    .expect("fresh block holds a request that fits a block");
                (bi, offset)
            }
        };
        let b = self.blocks[bi].as_mut().expect("found block is live");
        b.used += size;
        self.in_use += size;
        crate::vram::placed(size as i64);
        Ok(ImagePlace {
            memory: b.memory,
            offset,
            size,
            block: bi as u32,
        })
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
            return;
        }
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
            let block = self.blocks[bi].take().expect("checked above");
            self.let_go(dev, block.memory, block.bytes);
            return;
        }
        give_back(&mut b.free, place.offset, place.size);
        b.used -= place.size;
        if b.used != 0 {
            return;
        }
        self.draining.retain(|&d| d as usize != bi);
        // `VICTORY_VK_ARENA_KEEP_EMPTY=1` (diagnostic, main 12-04, runs
        // 1319/1320 device lost with the drain): empty blocks stay.
        static KEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *KEEP.get_or_init(|| std::env::var("VICTORY_VK_ARENA_KEEP_EMPTY").as_deref() == Ok("1"))
        {
            return;
        }
        // An empty standard block stays warm as the one spare of its block
        // size; any further empty block goes back to the driver.
        let my_bytes = b.bytes;
        let spare_elsewhere = self.blocks.iter().enumerate().any(|(i, s)| {
            i != bi
                && s.as_ref()
                    .is_some_and(|o| !o.dedicated && o.used == 0 && o.bytes == my_bytes)
        });
        if spare_elsewhere {
            let block = self.blocks[bi].take().expect("checked above");
            self.let_go(dev, block.memory, block.bytes);
        }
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
        tracing::info!(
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
            "vk image arena shape (blocks, used bytes per class)"
        );
    }

    /// (bytes from the driver, bytes in use).
    pub fn counters(&self) -> (u64, u64) {
        (self.driver_bytes, self.in_use)
    }

    /// Puts `b` in a free slot (or a new one) and returns its index.
    fn insert(&mut self, b: Block) -> usize {
        if let Some(i) = self.blocks.iter().position(Option::is_none) {
            self.blocks[i] = Some(b);
            i
        } else {
            self.blocks.push(Some(b));
            self.blocks.len() - 1
        }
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
    Ok(m)
}

/// Frees memory that no live place uses (the caller waited for their last use).
fn release(dev: &ash::Device, memory: vk::DeviceMemory, bytes: u64) {
    crate::vram::freed(crate::vram::Site::Images, bytes);
    // SAFETY: `memory` came from `allocate`, its block is empty, and it is
    // released once because the block is removed from the arena here.
    unsafe { dev.free_memory(memory, None) };
}

/// Takes `size` bytes at an `align`-aligned offset out of the first free range
/// that holds them, keeping the bytes before and after the place free.
fn take_range(free: &mut Vec<(u64, u64)>, size: u64, align: u64) -> Option<u64> {
    for i in 0..free.len() {
        let (off, len) = free[i];
        let end_of_range = off + len;
        let at = off.div_ceil(align) * align;
        if at + size > end_of_range {
            continue;
        }
        let mut pieces = Vec::with_capacity(2);
        if at > off {
            pieces.push((off, at - off));
        }
        if at + size < end_of_range {
            pieces.push((at + size, end_of_range - at - size));
        }
        free.splice(i..=i, pieces);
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
    next: u32,
    free: Vec<u32>,
    keyed: std::collections::HashMap<(usize, usize), (u32, u32)>,
    live: std::collections::HashMap<u64, (Vec<(usize, usize)>, Vec<u32>, u64)>,
    placed_bytes: u64,
    made: u64,
}

impl AliasPool {
    pub fn new() -> AliasPool {
        AliasPool {
            capacity: alias_capacity_tiles(),
            memory_type: None,
            blocks: Vec::new(),
            next: 0,
            free: Vec::new(),
            keyed: std::collections::HashMap::new(),
            live: std::collections::HashMap::new(),
            placed_bytes: 0,
            made: 0,
        }
    }

    fn fresh(&mut self) -> Option<u32> {
        self.free.pop().or_else(|| {
            (self.next < self.capacity).then(|| {
                let t = self.next;
                self.next += 1;
                t
            })
        })
    }

    fn ensure_blocks(&mut self, dev: &Device, ty: u32, max_tile: u32) -> Result<()> {
        let need = (max_tile / ALIAS_TILES_PER_BLOCK) as usize + 1;
        while self.blocks.len() < need {
            let m = allocate(dev, ty, ALIAS_BLOCK_BYTES)?;
            self.blocks.push(m);
        }
        Ok(())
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
            self.ensure_blocks(dev, ty, need_new_top - 1)?;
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
                    self.free.push(entry.0);
                    self.keyed.remove(key);
                }
            }
        }
        self.free.extend_from_slice(&tiles[keyed..]);
    }
}

#[cfg(test)]
mod tests {
    use ash::vk;

    use super::{ImageArena, ImagePlace};
    use crate::testkit::Kit;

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
