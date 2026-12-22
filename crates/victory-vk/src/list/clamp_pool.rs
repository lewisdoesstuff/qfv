//! Wave D (`VICTORY_VK_CLAMP_POOL`, on; `=0` / `off`: every arena's own
//! clamp rings and table, as before): the clamp rings and clamp tables of
//! every command arena are chunks of two buffers per arena pool, instead of
//! a `vkAllocateMemory` (and a `VkBuffer`) per arena for each.
//!
//! **Measured (vice-city-drive, 12-19, same exe):** run 2438 (this alone)
//! `allocs_peak=2599` and 36 sysmem objects against run 2430 (nothing of
//! Wave D) 3,266 and 537; p50 27.5 / p99 84.4 ms against 27.0 / 79.2 (the
//! bench's run-to-run spread); 0 overflows, no errors, a clean capture.
//!
//! # Why
//!
//! Run 2420 (mirror, vk-main 0ff6e7d97), the 10 s memory line:
//! `list/indirect.rs:407=10.2MB/656` (device-local clamp rings) and
//! `list/mod.rs:1431=2.6MB/656` (host-visible clamp tables): 1,312 of the
//! process's 3,768 live allocations (`allocs=3768/3834`, the image arena's
//! soft cap 2,800 and hard cap 3,400 already biting: `capped=41`) held 12.8
//! MB. NVIDIA on Windows allows 4,096 (`maxMemoryAllocationCount`), and
//! every live allocation is on the residency list each submit walks.
//!
//! # How
//!
//! - **Two buffers.** A device-local ring (`VICTORY_VK_CLAMP_POOL_MB`,
//!   default 32) in [`RING_CHUNK`] chunks, with the old ring's usage, and a
//!   host-visible coherent table buffer (`VICTORY_VK_CLAMP_TABLE_MB`,
//!   default 8) in [`TABLE_CHUNK`] chunks. Made at the first checkout of a
//!   pool (the compute sub-pool makes its own pair).
//! - **Chunks per recording.** A recording takes ring chunks one at a time
//!   and bump-allocates its 16-aligned slots inside them (a slot never spans
//!   two chunks), and one table chunk at `finish` ([`super::rv_ring`]'s
//!   [`ChunkAlloc`]: the free list first, then an atomic bump).
//! - **Reclaim at the fence.** The chunks go back when the arena does
//!   (`CmdArenaPool::give_back`: the card finished the last execution of the
//!   arena's list, or it was never submitted), as the set-2 ring's do.
//! - **Overflow.** A slot over a chunk, a table over a chunk, or a full
//!   buffer: the arena's own ring or table, as before (counted).
//!
//! The CPU only writes the table chunks (the rows, at `finish`), never reads
//! them; the ring is written by the clamp program on the card only.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use ash::vk;

use super::rv_ring::ChunkAlloc;

/// Bytes of a ring chunk (the old smallest ring, `RING_MIN`).
pub const RING_CHUNK: u64 = 16 << 10;
/// Bytes of a table chunk (the old smallest table, `TABLE_MIN`).
pub const TABLE_CHUNK: u64 = 4 << 10;

/// Slots that did not fit a chunk, or found the ring full: own rings made.
pub static OVERFLOW_RINGS: AtomicU64 = AtomicU64::new(0);
/// Tables that did not fit a chunk, or found the table buffer full.
pub static OVERFLOW_TABLES: AtomicU64 = AtomicU64::new(0);
/// Slots and tables placed in the pool.
pub static SLOTS: AtomicU64 = AtomicU64::new(0);
pub static TABLES: AtomicU64 = AtomicU64::new(0);

/// The switch: on unless `0` / `off`.
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_CLAMP_POOL").map_or(true, |v| {
            let v = v.trim();
            v != "0" && !v.eq_ignore_ascii_case("off")
        })
    })
}

/// (ring bytes, table bytes) from the two `_MB` switches: whole chunks, at
/// least one each, at most 1 GiB.
pub fn sizes(ring_mb: Option<&str>, table_mb: Option<&str>) -> (u64, u64) {
    sizes_with_defaults(ring_mb, table_mb, 32, 8)
}

fn sizes_with_defaults(
    ring_mb: Option<&str>,
    table_mb: Option<&str>,
    default_ring_mb: u64,
    default_table_mb: u64,
) -> (u64, u64) {
    let mb = |v: Option<&str>, d: u64| {
        v.and_then(|s| s.trim().parse::<u64>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(d)
            .min(1024)
            << 20
    };
    let ring = (mb(ring_mb, default_ring_mb) / RING_CHUNK).max(1) * RING_CHUNK;
    let table = (mb(table_mb, default_table_mb) / TABLE_CHUNK).max(1) * TABLE_CHUNK;
    (ring, table)
}

/// A recording's place in its current ring chunk: (chunk id, bytes used).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cursor {
    pub chunk: Option<u32>,
    pub used: u64,
}

impl Cursor {
    /// The offset in the current chunk of a slot of `need` bytes, 16-aligned,
    /// or `None` when it does not fit (no chunk, or the chunk is full).
    pub fn fit(&mut self, need: u64) -> Option<(u32, u64)> {
        let id = self.chunk?;
        let at = self.used.next_multiple_of(16);
        let end = at.checked_add(need)?;
        if end > RING_CHUNK {
            return None;
        }
        self.used = end;
        Some((id, at))
    }

    /// Starts chunk `id`.
    pub fn start(&mut self, id: u32) {
        self.chunk = Some(id);
        self.used = 0;
    }
}

/// The pool's two buffers and their chunks.
pub struct ClampPool {
    ring: crate::device::Buf,
    pub ring_alloc: ChunkAlloc,
    table: crate::device::Buf,
    pub table_alloc: ChunkAlloc,
}

impl ClampPool {
    pub fn new(dev: &crate::device::Device) -> Result<ClampPool, String> {
        let (default_ring, default_table) = if crate::mem::tight_vram() {
            (4, 1)
        } else {
            (32, 8)
        };
        let (ring_bytes, table_bytes) = sizes_with_defaults(
            std::env::var("VICTORY_VK_CLAMP_POOL_MB").ok().as_deref(),
            std::env::var("VICTORY_VK_CLAMP_TABLE_MB").ok().as_deref(),
            default_ring,
            default_table,
        );
        let ring = dev.buffer(
            ring_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::INDIRECT_BUFFER
                | vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        crate::vram::sys_site(ring.memory, "clamp_pool_ring");
        let table = match dev
            .shader_input(table_bytes, "clamp_pool_table")
            .map_or_else(
                || {
                    dev.buffer(
                        table_bytes,
                        vk::BufferUsageFlags::STORAGE_BUFFER,
                        vk::MemoryPropertyFlags::HOST_VISIBLE
                            | vk::MemoryPropertyFlags::HOST_COHERENT,
                    )
                },
                Ok,
            ) {
            Ok(t) => t,
            Err(e) => {
                dev.free(&ring);
                return Err(e);
            }
        };
        crate::vram::sys_site(table.memory, "clamp_pool_table");
        if table.mapped.is_null() {
            dev.free(&ring);
            dev.free(&table);
            return Err("the clamp table buffer is not mapped".into());
        }
        tracing::info!(
            ring_mb = ring_bytes >> 20,
            table_mb = table_bytes >> 20,
            "vk: clamp pool (Wave D): one ring and one table buffer for every arena"
        );
        Ok(ClampPool {
            ring_alloc: ChunkAlloc::new(ring_bytes, RING_CHUNK),
            table_alloc: ChunkAlloc::new(table_bytes, TABLE_CHUNK),
            ring,
            table,
        })
    }

    /// Ring chunk `id`'s slot at `at`: (the buffer, its offset, its address).
    pub fn ring_slot(&self, id: u32, at: u64) -> (vk::Buffer, u64, vk::DeviceAddress) {
        let off = self.ring_alloc.offset(id) + at;
        (self.ring.buffer, off, self.ring.address + off)
    }

    /// Table chunk `id` as words (write-only use) and its device address.
    #[allow(clippy::mut_from_ref)]
    pub fn table_chunk(&self, id: u32) -> (&mut [u32], vk::DeviceAddress) {
        let off = self.table_alloc.offset(id);
        // SAFETY: `id < chunks`, so `[off, off + TABLE_CHUNK)` lies in the
        // mapping; the chunk is the caller's alone until it frees it.
        let words = unsafe {
            std::slice::from_raw_parts_mut(
                self.table.mapped.add(off as usize).cast::<u32>(),
                (TABLE_CHUNK / 4) as usize,
            )
        };
        (words, self.table.address + off)
    }

    /// Frees both buffers (every arena is gone, the device idle).
    pub fn destroy(&self, dev: &crate::device::Device) {
        dev.free(&self.ring);
        dev.free(&self.table);
    }
}

/// A pool's clamp pool, made at its first use (a failure is said once and
/// leaves the arenas on their own rings).
#[derive(Default)]
pub struct Slot(OnceLock<Option<Arc<ClampPool>>>);

impl Slot {
    pub fn get(&self, dev: &crate::device::Device) -> Option<Arc<ClampPool>> {
        if !on() {
            return None;
        }
        self.0
            .get_or_init(|| match ClampPool::new(dev) {
                Ok(p) => Some(Arc::new(p)),
                Err(e) => {
                    tracing::warn!("vk: clamp pool failed ({e}); arena rings and tables");
                    None
                }
            })
            .clone()
    }

    pub fn take(self) -> Option<Arc<ClampPool>> {
        self.0.into_inner().flatten()
    }
}

/// The pools made (for the report: the first is the graphics pool's).
static POOLS: std::sync::Mutex<Vec<std::sync::Weak<ClampPool>>> = std::sync::Mutex::new(Vec::new());

/// Notes a pool for [`report`].
pub fn publish(p: &Arc<ClampPool>) {
    let mut v = POOLS.lock().unwrap_or_else(|e| e.into_inner());
    v.retain(|w| w.strong_count() > 0);
    if !v.iter().any(|w| w.as_ptr() == Arc::as_ptr(p)) {
        v.push(Arc::downgrade(p));
    }
}

/// `on slots= tables= overflow=r/t ring=live/chunks peak= table=live/chunks peak=`.
pub fn report() -> String {
    let mut s = format!(
        "{} slots={} tables={} overflow={}/{}",
        if on() { "on" } else { "off" },
        SLOTS.load(Ordering::Relaxed),
        TABLES.load(Ordering::Relaxed),
        OVERFLOW_RINGS.load(Ordering::Relaxed),
        OVERFLOW_TABLES.load(Ordering::Relaxed),
    );
    let v = POOLS.lock().unwrap_or_else(|e| e.into_inner());
    for p in v.iter().filter_map(std::sync::Weak::upgrade) {
        s.push_str(&format!(
            " ring={}/{} peak={} table={}/{} peak={}",
            p.ring_alloc.live(),
            p.ring_alloc.chunks(),
            p.ring_alloc.take_peak(),
            p.table_alloc.live(),
            p.table_alloc.chunks(),
            p.table_alloc.take_peak(),
        ));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_cpu_clamp_pool_sizes_are_whole_chunks() {
        assert_eq!(sizes(None, None), (32 << 20, 8 << 20));
        assert_eq!(sizes(Some("4"), Some("1")), (4 << 20, 1 << 20));
        assert_eq!(sizes(Some("junk"), Some("0")), (32 << 20, 8 << 20));
        assert_eq!(sizes(Some("99999"), None).0, 1 << 30);
    }

    #[test]
    fn vk_cpu_clamp_cursor_packs_aligned_slots_in_one_chunk() {
        let mut c = Cursor::default();
        assert_eq!(c.fit(16), None, "no chunk yet");
        c.start(7);
        assert_eq!(c.fit(20), Some((7, 0)));
        // The next slot starts 16-aligned.
        assert_eq!(c.fit(16), Some((7, 32)));
        assert_eq!(c.used, 48);
        // A slot past the chunk's end does not fit (and moves nothing).
        assert_eq!(c.fit(RING_CHUNK), None);
        assert_eq!(c.used, 48);
        // The rest of the chunk exactly.
        assert_eq!(c.fit(RING_CHUNK - 48), Some((7, 48)));
        assert_eq!(c.fit(1), None);
        c.start(9);
        assert_eq!(
            c.fit(RING_CHUNK),
            Some((9, 0)),
            "a whole chunk fits a fresh one"
        );
        assert_eq!(c.fit(u64::MAX), None, "no overflow on a huge request");
    }

    #[test]
    fn vk_cpu_clamp_chunks_come_back_only_when_given_back() {
        let a = ChunkAlloc::new(2 * RING_CHUNK, RING_CHUNK);
        let x = a.alloc().unwrap();
        let y = a.alloc().unwrap();
        assert_eq!(a.alloc(), None, "a full ring overflows to an own ring");
        a.free(&[x]);
        assert_eq!(a.alloc(), Some(x));
        a.free(&[x, y]);
        assert_eq!(a.live(), 0);
    }
}
