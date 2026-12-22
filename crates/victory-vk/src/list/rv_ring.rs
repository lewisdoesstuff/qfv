//! T3.2 Phase A1 (`VICTORY_VK_RV_RING=global`, default `arena`): one global
//! ring of set-2 root-view records in ReBAR card memory, instead of a
//! host-visible ring per command arena.
//!
//! # Why
//!
//! Run 1666's M9 line: `list/mod.rs:634=891.5MB/722`. Every command arena
//! kept its own `RESOURCE_DESCRIPTOR_BUFFER_EXT` rings in host-visible
//! memory (64 KiB asked, ~1 MiB a buffer after the driver's rounding), and
//! the card read every bounded root view's descriptor over PCIe.
//!
//! # How
//!
//! - **One buffer.** `VICTORY_VK_RV_RING_MB` (default 64) of
//!   `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` memory when the card has
//!   ReBAR (that type on a heap over the legacy 256 MiB window, as
//!   `desc::heap`'s descriptor heaps), else host-visible memory (still one
//!   buffer instead of hundreds). Made at the first checkout in this mode.
//! - **Chunks.** The buffer is cut into `VICTORY_VK_RV_RING_CHUNK_KB`
//!   (default 64, a power of two) chunks. A recording takes chunks one at a
//!   time ([`ChunkAlloc::alloc`]: the free list first, then an atomic bump)
//!   and bump-allocates its records inside them. Chunk bases are multiples of
//!   the chunk size, so a record aligned inside its chunk is aligned in the
//!   buffer (`descriptorBufferOffsetAlignment` is far below 64 KiB).
//! - **Reclaim at the fence.** A chunk goes back to the free list when its
//!   arena does (`CmdArenaPool::give_back`): the arena comes back only after
//!   the card finished the last execution of its list (`submit::Executable`'s
//!   last drop, or a list abandoned before it was submitted), which is the
//!   `Retire::after(epoch)` point of the plan without a second queue.
//! - **Full ring.** When no chunk is free (or a record is bigger than a
//!   chunk), the arena makes a host-visible ring of its own, as before
//!   (counted as `overflow`).
//! - **Binding.** The buffer is the same for every recording, so
//!   `bind_all` binds it once per command buffer and only the
//!   `vkCmdSetDescriptorBufferOffsetsEXT` offsets change.
//!
//! # No CPU reads of write-combined memory
//!
//! The CPU only writes the ring: the one-time zero fill, and
//! `rv_record_from_shadow`'s `copy_nonoverlapping` from the recorder's cached
//! shadow (`RvRec::shadow`). Nothing in this module or in the recorder
//! reads the mapping (audited at the commit: every use of `mapped` is a
//! destination).

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use ash::vk;

/// `VICTORY_VK_RV_RING`: where set-2 records live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Unset or `arena`: a host-visible ring per command arena (as before).
    Arena,
    /// `global`: chunks of one ring in ReBAR (or host) memory.
    Global,
}

impl Mode {
    pub fn parse(v: Option<&str>) -> Mode {
        match v.map(|s| s.trim().to_ascii_lowercase()) {
            Some(s) if s == "global" || s == "1" => Mode::Global,
            _ => Mode::Arena,
        }
    }
}

/// The mode of this process (read once).
pub fn mode() -> Mode {
    static M: OnceLock<Mode> = OnceLock::new();
    // Unset is `global` (the production profile, runs 2072..2089); `arena` is
    // the old per-arena ring.
    *M.get_or_init(|| {
        let v = std::env::var("VICTORY_VK_RV_RING").unwrap_or_else(|_| "global".into());
        Mode::parse(Some(&v))
    })
}

/// Default ring and chunk sizes.
pub const RING_DEFAULT: u64 = 64 << 20;
pub const RING_DEFAULT_TIGHT: u64 = 4 << 20;
pub const CHUNK_DEFAULT: u64 = 64 << 10;

/// (ring bytes, chunk bytes) from `VICTORY_VK_RV_RING_MB` and
/// `VICTORY_VK_RV_RING_CHUNK_KB`: the chunk a power of two in [4 KiB, 4 MiB],
/// the ring a whole number of chunks, at least one.
pub fn sizes(ring_mb: Option<&str>, chunk_kb: Option<&str>) -> (u64, u64) {
    sizes_with_default(ring_mb, chunk_kb, RING_DEFAULT)
}

fn sizes_with_default(
    ring_mb: Option<&str>,
    chunk_kb: Option<&str>,
    default_ring: u64,
) -> (u64, u64) {
    let num = |v: Option<&str>| v.and_then(|s| s.trim().parse::<u64>().ok());
    let chunk = num(chunk_kb)
        .map(|kb| kb.saturating_mul(1 << 10))
        .filter(|&b| b > 0)
        .unwrap_or(CHUNK_DEFAULT)
        .clamp(4 << 10, 4 << 20)
        .next_power_of_two()
        .min(4 << 20);
    let ring = num(ring_mb)
        .map(|mb| mb.saturating_mul(1 << 20))
        .filter(|&b| b > 0)
        .unwrap_or(default_ring)
        .min(1 << 30);
    let ring = (ring / chunk).max(1) * chunk;
    (ring, chunk)
}

/// `ring` cut to whole chunks within the card's
/// `maxResourceDescriptorBufferRange` (`range`, 0 = unknown: kept).
pub fn clamp_to_range(ring: u64, chunk: u64, range: u64) -> u64 {
    if range == 0 || ring <= range {
        return ring;
    }
    (range / chunk) * chunk
}

/// The chunk allocator of the global ring: an atomic bump over never-used
/// chunks plus a free list of returned ones. No device: unit-tested alone.
#[derive(Debug)]
pub struct ChunkAlloc {
    chunk: u64,
    chunks: u32,
    /// Chunks handed out by the bump so far (never more than `chunks`).
    bumped: AtomicU32,
    free: Mutex<Vec<u32>>,
    live: AtomicU32,
    peak: AtomicU32,
}

impl ChunkAlloc {
    /// `total` bytes in `chunk`-byte chunks (`chunk` a power of two).
    pub fn new(total: u64, chunk: u64) -> ChunkAlloc {
        assert!(chunk.is_power_of_two(), "chunk size must be a power of two");
        ChunkAlloc {
            chunk,
            chunks: u32::try_from(total / chunk).unwrap_or(u32::MAX),
            bumped: AtomicU32::new(0),
            free: Mutex::new(Vec::new()),
            live: AtomicU32::new(0),
            peak: AtomicU32::new(0),
        }
    }

    pub fn chunk_size(&self) -> u64 {
        self.chunk
    }

    pub fn chunks(&self) -> u32 {
        self.chunks
    }

    /// The byte offset of chunk `id` in the buffer.
    pub fn offset(&self, id: u32) -> u64 {
        u64::from(id) * self.chunk
    }

    /// A free chunk, or `None` when every chunk is held.
    pub fn alloc(&self) -> Option<u32> {
        let id = {
            let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
            free.pop()
        };
        let id = match id {
            Some(id) => id,
            None => {
                // The bump: never past `chunks` (a failed bump is undone so a
                // later free list pop still sees a consistent count).
                let n = self.bumped.fetch_add(1, Ordering::Relaxed);
                if n >= self.chunks {
                    self.bumped.fetch_sub(1, Ordering::Relaxed);
                    return None;
                }
                n
            }
        };
        let live = self.live.fetch_add(1, Ordering::Relaxed) + 1;
        self.peak.fetch_max(live, Ordering::Relaxed);
        Some(id)
    }

    /// Returns chunks (the card is done with every record in them).
    pub fn free(&self, ids: &[u32]) {
        if ids.is_empty() {
            return;
        }
        debug_assert!(ids.iter().all(|&i| i < self.chunks), "a chunk out of range");
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        free.extend_from_slice(ids);
        drop(free);
        self.live.fetch_sub(ids.len() as u32, Ordering::Relaxed);
    }

    /// Chunks held now.
    pub fn live(&self) -> u32 {
        self.live.load(Ordering::Relaxed)
    }

    /// The most chunks held at once since the last call (reset to `live`).
    pub fn take_peak(&self) -> u32 {
        self.peak.swap(self.live(), Ordering::Relaxed)
    }
}

/// The ReBAR flags (as `desc::heap`'s and `mem::bar`'s).
const REBAR: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(
    vk::MemoryPropertyFlags::DEVICE_LOCAL.as_raw()
        | vk::MemoryPropertyFlags::HOST_VISIBLE.as_raw()
        | vk::MemoryPropertyFlags::HOST_COHERENT.as_raw(),
);

/// Whether the first ReBAR-flagged memory type of `mem` (the one
/// `Device::buffer` picks) is on a heap above the legacy 256 MiB BAR window.
pub fn has_rebar(mem: &vk::PhysicalDeviceMemoryProperties) -> bool {
    (0..mem.memory_type_count)
        .map(|i| mem.memory_types[i as usize])
        .find(|t| t.property_flags.contains(REBAR))
        .is_some_and(|t| {
            mem.memory_heaps
                .get(t.heap_index as usize)
                .is_some_and(|h| h.size > 256 << 20)
        })
}

/// The global ring: one buffer and its chunks.
pub struct GlobalRing {
    buf: crate::device::Buf,
    pub alloc: ChunkAlloc,
    /// The buffer is card memory (ReBAR), not host memory.
    pub vram: bool,
}

impl GlobalRing {
    /// The ring of this mode's size, in ReBAR when the card has it (else, or
    /// if that allocation fails, in host-visible memory), zero-filled (a
    /// write-only fill of the mapping).
    pub fn new(dev: &crate::device::Device) -> Result<GlobalRing, String> {
        let default_ring = if crate::mem::tight_vram() {
            RING_DEFAULT_TIGHT
        } else {
            RING_DEFAULT
        };
        let (ring, chunk) = sizes_with_default(
            std::env::var("VICTORY_VK_RV_RING_MB").ok().as_deref(),
            std::env::var("VICTORY_VK_RV_RING_CHUNK_KB").ok().as_deref(),
            default_ring,
        );
        // Every set-2 offset must stay inside one binding's range
        // (`maxResourceDescriptorBufferRange`): the ring is cut to it.
        let range = {
            let mut props = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut props);
            // SAFETY: a plain query into a valid chain.
            unsafe {
                dev.instance
                    .get_physical_device_properties2(dev.pdev, &mut p2)
            };
            props.max_resource_descriptor_buffer_range
        };
        let ring = clamp_to_range(ring, chunk, range);
        if ring == 0 {
            return Err(format!(
                "maxResourceDescriptorBufferRange {range} is under one chunk"
            ));
        }
        let usage = vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT;
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let mut why = String::new();
        let made = if has_rebar(&dev.mem) {
            match dev.buffer(ring, usage, REBAR) {
                Ok(b) => Some(b),
                Err(e) => {
                    why = format!("ReBAR allocation failed: {e}");
                    None
                }
            }
        } else {
            why = "no ReBAR".into();
            None
        };
        let (buf, vram) = match made {
            Some(b) => {
                crate::vram::made(crate::vram::Site::Buffer, b.size);
                crate::vram::mem_site(b.memory, "rv_ring");
                (b, true)
            }
            None => (dev.buffer(ring, usage, host)?, false),
        };
        if buf.mapped.is_null() {
            let r = GlobalRing {
                buf,
                alloc: ChunkAlloc::new(0, chunk),
                vram,
            };
            r.destroy(dev);
            return Err("the set-2 ring is not mapped".into());
        }
        // SAFETY: the whole mapping, ours alone (nothing is handed out yet);
        // a write-only fill (no read of write-combined memory).
        unsafe { std::ptr::write_bytes(buf.mapped, 0, ring as usize) };
        tracing::info!(
            ring_mb = ring >> 20,
            chunk_kb = chunk >> 10,
            vram,
            why = %why,
            "vk: rv_ring=global"
        );
        eprintln!(
            "victory-vk: rv_ring=global {} MB in {} KiB chunks, vram={vram}{}",
            ring >> 20,
            chunk >> 10,
            if why.is_empty() {
                String::new()
            } else {
                format!(" ({why})")
            }
        );
        Ok(GlobalRing {
            alloc: ChunkAlloc::new(ring, chunk),
            buf,
            vram,
        })
    }

    /// The buffer's device address (what `bind_all` binds as buffer 2).
    pub fn address(&self) -> vk::DeviceAddress {
        self.buf.address
    }

    /// The mapping of chunk `id`'s first byte (write-only use).
    pub fn chunk_ptr(&self, id: u32) -> *mut u8 {
        // SAFETY (of the arithmetic): `id < chunks`, so the offset is inside
        // the mapping.
        self.buf.mapped.wrapping_add(self.alloc.offset(id) as usize)
    }

    /// Frees the buffer (every arena is gone, the device idle).
    pub fn destroy(&self, dev: &crate::device::Device) {
        if self.vram {
            crate::vram::freed(crate::vram::Site::Buffer, self.buf.size);
        }
        dev.free(&self.buf);
    }
}

/// The pool's global ring, made at the first checkout in global mode (a
/// failure is said once and the pool stays on arena rings).
#[derive(Default)]
pub struct GlobalSlot(OnceLock<Option<Arc<GlobalRing>>>);

impl GlobalSlot {
    pub fn get(&self, dev: &crate::device::Device) -> Option<Arc<GlobalRing>> {
        self.0
            .get_or_init(|| match GlobalRing::new(dev) {
                Ok(r) => Some(Arc::new(r)),
                Err(e) => {
                    tracing::warn!("vk: rv_ring=global failed ({e}); arena rings");
                    eprintln!("victory-vk: rv_ring=global failed ({e}); arena rings");
                    None
                }
            })
            .clone()
    }

    /// The ring, if made.
    pub fn made(&self) -> Option<&Arc<GlobalRing>> {
        self.0.get().and_then(Option::as_ref)
    }

    pub fn take(self) -> Option<Arc<GlobalRing>> {
        self.0.into_inner().flatten()
    }

    /// Wave 17B: a slot holding `r` already (a sub-pool sharing its
    /// parent's ring).
    pub fn seeded(r: Arc<GlobalRing>) -> GlobalSlot {
        GlobalSlot(OnceLock::from(Some(r)))
    }
}

/// Record bytes written into set-2 rings (both modes), and overflow rings
/// made in global mode, since the process began.
pub static RECORD_BYTES: AtomicU64 = AtomicU64::new(0);
pub static OVERFLOW_RINGS: AtomicU64 = AtomicU64::new(0);
/// The global ring, for [`report`]'s chunk counters (published by the pool
/// that made it; only its counters are read here).
static GLOBAL: OnceLock<Arc<GlobalRing>> = OnceLock::new();

/// Lets [`report`] see the ring (the first one made: one device).
pub fn publish(r: &Arc<GlobalRing>) {
    let _ = GLOBAL.set(r.clone());
}

/// `rv_ring=<mode> used=KB/f overflow=n [chunks=live/total peak=n vram=b]`
/// for the memory line; `frame` is the release's frame (bytes a frame since
/// the last call).
pub fn report(frame: u32) -> String {
    static LAST: Mutex<(u32, u64)> = Mutex::new((0, 0));
    let bytes = RECORD_BYTES.load(Ordering::Relaxed);
    let per_frame = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let frames = u64::from(frame.saturating_sub(last.0)).max(1);
        let d = bytes.saturating_sub(last.1) / frames;
        *last = (frame, bytes);
        d
    };
    let mut s = format!(
        "{} used={}KB/f overflow={}",
        match mode() {
            Mode::Arena => "arena",
            Mode::Global => "global",
        },
        per_frame >> 10,
        OVERFLOW_RINGS.load(Ordering::Relaxed)
    );
    if let Some(g) = GLOBAL.get() {
        s.push_str(&format!(
            " chunks={}/{} peak={} vram={}",
            g.alloc.live(),
            g.alloc.chunks(),
            g.alloc.take_peak(),
            g.vram
        ));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_cpu_rv_ring_mode_parses() {
        assert_eq!(Mode::parse(None), Mode::Arena);
        assert_eq!(Mode::parse(Some("arena")), Mode::Arena);
        assert_eq!(Mode::parse(Some(" Global ")), Mode::Global);
        assert_eq!(Mode::parse(Some("1")), Mode::Global);
        assert_eq!(Mode::parse(Some("0")), Mode::Arena);
    }

    #[test]
    fn vk_cpu_rv_ring_sizes_default_and_clamp() {
        assert_eq!(sizes(None, None), (64 << 20, 64 << 10));
        assert_eq!(sizes(Some("8"), Some("128")), (8 << 20, 128 << 10));
        // A chunk not a power of two rounds up; a tiny one is clamped.
        assert_eq!(sizes(Some("1"), Some("48")).1, 64 << 10);
        assert_eq!(sizes(Some("1"), Some("1")).1, 4 << 10);
        // The ring is whole chunks, at least one.
        assert_eq!(sizes(Some("1"), Some("4096")), (4 << 20, 4 << 20));
        assert_eq!(sizes(Some("junk"), Some("0")), (64 << 20, 64 << 10));
    }

    #[test]
    fn vk_cpu_rv_ring_is_cut_to_the_descriptor_buffer_range() {
        assert_eq!(clamp_to_range(64 << 20, 64 << 10, 0), 64 << 20);
        assert_eq!(clamp_to_range(64 << 20, 64 << 10, 1 << 31), 64 << 20);
        assert_eq!(clamp_to_range(64 << 20, 64 << 10, (1 << 20) + 5), 1 << 20);
        assert_eq!(clamp_to_range(64 << 20, 64 << 10, 1000), 0);
    }

    #[test]
    fn vk_cpu_rv_ring_alloc_bumps_then_runs_out() {
        let a = ChunkAlloc::new(4 * (64 << 10), 64 << 10);
        assert_eq!(a.chunks(), 4);
        let ids: Vec<u32> = (0..4).map(|_| a.alloc().unwrap()).collect();
        assert_eq!(ids, vec![0, 1, 2, 3]);
        assert_eq!(a.alloc(), None, "every chunk held");
        assert_eq!(a.alloc(), None, "a failed bump does not move the count");
        assert_eq!(a.live(), 4);
        assert_eq!(a.offset(3), 3 * (64 << 10));
    }

    #[test]
    fn vk_cpu_rv_ring_wraps_through_the_free_list() {
        let a = ChunkAlloc::new(2 * (64 << 10), 64 << 10);
        let x = a.alloc().unwrap();
        let y = a.alloc().unwrap();
        assert_eq!(a.alloc(), None);
        a.free(&[x]);
        // The ring wraps: the returned chunk is handed out again.
        assert_eq!(a.alloc(), Some(x));
        a.free(&[x, y]);
        let mut again = vec![a.alloc().unwrap(), a.alloc().unwrap()];
        again.sort_unstable();
        assert_eq!(again, vec![0, 1]);
        assert_eq!(a.alloc(), None);
    }

    /// The reclaim rule: a chunk is reusable only after its holder (an arena
    /// whose list the card finished) gives it back, never while held.
    #[test]
    fn vk_cpu_rv_ring_chunks_are_reclaimed_only_when_given_back() {
        let a = ChunkAlloc::new(3 * (64 << 10), 64 << 10);
        // Two "lists in flight" hold chunks.
        let in_flight_1 = [a.alloc().unwrap(), a.alloc().unwrap()];
        let in_flight_2 = [a.alloc().unwrap()];
        // A third recording finds the ring full: it overflows (None).
        assert_eq!(a.alloc(), None);
        // List 1's last execution passes: its chunks come back.
        a.free(&in_flight_1);
        assert_eq!(a.live(), 1);
        let got: Vec<u32> = (0..2).map(|_| a.alloc().unwrap()).collect();
        for g in &got {
            assert!(in_flight_1.contains(g), "only reclaimed chunks are reused");
            assert!(!in_flight_2.contains(g), "a held chunk is never reused");
        }
        assert_eq!(a.alloc(), None);
        assert_eq!(a.take_peak(), 3);
    }

    #[test]
    fn vk_cpu_rv_ring_chunk_offsets_keep_record_alignment() {
        // Records aligned inside a chunk stay aligned in the buffer for any
        // alignment up to the chunk size (descriptorBufferOffsetAlignment).
        let a = ChunkAlloc::new(16 * (64 << 10), 64 << 10);
        for id in 0..16 {
            let base = a.offset(id);
            for align in [1u64, 4, 16, 64, 256, 4096, 64 << 10] {
                let at = 72u64.next_multiple_of(align) % a.chunk_size();
                assert_eq!((base + at) % align, 0, "id {id} align {align}");
            }
        }
    }

    #[test]
    fn vk_cpu_rv_ring_concurrent_allocs_are_distinct() {
        let a = Arc::new(ChunkAlloc::new(256 * 4096, 4096));
        let hs: Vec<_> = (0..8)
            .map(|_| {
                let a = a.clone();
                std::thread::spawn(move || {
                    let mut got = Vec::new();
                    for _ in 0..64 {
                        if let Some(id) = a.alloc() {
                            got.push(id);
                        }
                    }
                    got
                })
            })
            .collect();
        let mut all: Vec<u32> = hs.into_iter().flat_map(|h| h.join().unwrap()).collect();
        all.sort_unstable();
        let n = all.len();
        all.dedup();
        assert_eq!(all.len(), n, "no chunk handed out twice");
        assert_eq!(n, 256);
    }

    #[test]
    fn vk_cpu_rv_ring_rebar_needs_a_big_heap() {
        let mut mem = vk::PhysicalDeviceMemoryProperties::default();
        mem.memory_type_count = 2;
        mem.memory_heap_count = 2;
        mem.memory_types[0].property_flags = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        mem.memory_types[1].property_flags = REBAR;
        mem.memory_types[1].heap_index = 1;
        mem.memory_heaps[1].size = 256 << 20;
        assert!(!has_rebar(&mem), "the legacy 256 MiB window is not ReBAR");
        mem.memory_heaps[1].size = 16 << 30;
        assert!(has_rebar(&mem));
        mem.memory_types[1].property_flags = vk::MemoryPropertyFlags::HOST_VISIBLE;
        assert!(!has_rebar(&mem), "no ReBAR type: the host-visible fallback");
    }
}
