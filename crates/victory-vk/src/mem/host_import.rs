//! Class A: title (or our own) PC memory the card reads in place
//! (`VK_EXT_external_memory_host`). Also used for the title-fence slab
//! (`submit::FenceSlab`). Package: WP-12 (t3-OK without write watch;
//! Windows also with it).

use std::ffi::c_void;

use ash::vk;
use victory_mem::{ArenaId, Range};

use crate::device::Device;
use crate::error::{Error, Result};

/// A title range imported as card-readable host memory.
pub struct HostImport {
    pub arena: ArenaId,
    pub memory: vk::DeviceMemory,
    pub buffer: vk::Buffer,
    pub address: vk::DeviceAddress,
    /// The imported range (aligned to `minImportedHostPointerAlignment`,
    /// 4 KiB on NVIDIA). No guard page past it (D3, open: the next page
    /// isn't ours to import).
    pub range: Range,
}

/// `VICTORY_VK_KEEP_ARENAS=1`: retired imports are never destroyed or freed
/// (a leak; the A/B for runs 1120-1124's device losses).
pub fn keep_imports() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_KEEP_ARENAS").is_ok_and(|v| v == "1"))
}

/// Wave 40-5: the live imports whose memory type has no `HOST_CACHED`
/// (`[start, end)`, a handful). Run 2342: every class A import took type 2
/// (`HOST_VISIBLE | HOST_COHERENT`, heap 1), and its texture sources hashed
/// at ~0.7 GB/s a thread against ~15 GB/s for cached RAM. xmem gives the
/// title's pages the host's protection bits only (`HOST_PROTECTION`,
/// 0x1ff: no `PAGE_WRITECOMBINE` or `PAGE_NOCACHE`), so `VirtualQuery`
/// cannot tell; the import's memory type is the only mark there is.
static UNCACHED: std::sync::RwLock<Vec<(u64, u64)>> = std::sync::RwLock::new(Vec::new());
/// Imports made, all-time: `[cached, uncached]`.
static MADE: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// Whether `at` lies in a live import whose memory type is not
/// `HOST_CACHED` (Wave 40-5: such a class A source is copied once with
/// streaming loads before it is hashed and detiled). One read lock and a
/// scan of a few ranges.
pub fn uncached_at(at: u64) -> bool {
    UNCACHED
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .any(|&(s, e)| s <= at && at < e)
}

/// `(cached, uncached)` imports made since the start, and the uncached ones
/// live now.
pub fn uncached_counts() -> (u64, u64, usize) {
    use std::sync::atomic::Ordering::Relaxed;
    let live = UNCACHED
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .len();
    (MADE[0].load(Relaxed), MADE[1].load(Relaxed), live)
}

/// Wave 41-1 (`VICTORY_VK_HOST_IMPORT_CACHED`, on; `=0` off): a class A
/// import prefers a `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` type that is
/// not device local. Run 2344: NVIDIA offers types 2 (coherent, uncached)
/// and 3 (coherent, cached; the same heap 1, snooped over PCIe) for imports
/// (`bits = 0xc`), and type 2 made the CPU read title pages uncached: ~44 ms
/// per 2.86 MB class A texture, 5.4 s of `prep_ms` per 10 s in the spikes.
/// Coherent is required, so no flush or invalidate is needed.
pub fn import_cached_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_HOST_IMPORT_CACHED").map_or(true, |v| v != "0"))
}

/// The memory type for a host import among `bits`, and whether it is one
/// that is not device local (charged to the host heap). With
/// `prefer_cached`, a coherent cached host type that is not device local
/// comes first; then any host-visible type that is not device local; then
/// any host-visible type; then the lowest type in `bits`.
pub fn pick_import_memory_type(
    mem: &vk::PhysicalDeviceMemoryProperties,
    bits: u32,
    prefer_cached: bool,
) -> (Option<u32>, bool) {
    use vk::MemoryPropertyFlags as F;
    let count = mem.memory_type_count.min(vk::MAX_MEMORY_TYPES as u32);
    let find = |ok: &dyn Fn(F) -> bool| {
        (0..count)
            .find(|&i| bits & (1 << i) != 0 && ok(mem.memory_types[i as usize].property_flags))
    };
    let cached = F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED;
    if prefer_cached {
        if let Some(t) = find(&|f| f.contains(cached) && !f.contains(F::DEVICE_LOCAL)) {
            return (Some(t), true);
        }
    }
    // Main 12-04 (run 1307: heap 0 held 17.2 GB = our device memory + the
    // 2.5 GB of class A imports): a host-visible type that is not device
    // local first, so the import is charged to the host heap and the budget
    // feed sees the card's real use.
    if let Some(t) = find(&|f| f.contains(F::HOST_VISIBLE) && !f.contains(F::DEVICE_LOCAL)) {
        return (Some(t), true);
    }
    let ty = find(&|f| f.contains(F::HOST_VISIBLE))
        .or_else(|| (bits != 0).then(|| bits.trailing_zeros()));
    (ty, false)
}

fn uncached_forget(range: Range) {
    UNCACHED
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .retain(|&(s, e)| (s, e) != (range.start, range.end));
}

impl HostImport {
    /// Imports `[ptr, ptr + len)`. Nothing is copied; the title keeps writing
    /// it. `ptr` and `len` must be multiples of the import alignment (`Other`
    /// otherwise; nothing is rounded silently). The buffer's usage covers
    /// what the card does with title memory: storage, uniform, index,
    /// vertex, indirect, transfer source and destination, device address.
    pub fn new(dev: &Device, arena: ArenaId, ptr: *mut u8, len: u64) -> Result<HostImport> {
        Self::new_on(dev, arena, ptr, len, false)
    }

    /// [`HostImport::new`]; `copy_lane`: the buffer is also shared with the
    /// copy lane's family (`Device::share_copy_lane`; H18a, the VRAM ring's
    /// source, copied there).
    pub fn new_on(
        dev: &Device,
        arena: ArenaId,
        ptr: *mut u8,
        len: u64,
        copy_lane: bool,
    ) -> Result<HostImport> {
        let host = dev.host_mem.as_ref().ok_or_else(|| {
            Error::Other("host import: VK_EXT_external_memory_host is not enabled".into())
        })?;
        if len == 0 {
            return Err(Error::Other("host import: zero length".into()));
        }
        // The import alignment the driver requires (4 KiB on NVIDIA).
        let mut ext = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
        {
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut ext);
            // SAFETY: plain query on our physical device; `p2` and its chain are live.
            unsafe {
                dev.instance
                    .get_physical_device_properties2(dev.pdev, &mut p2)
            };
        }
        let align = ext.min_imported_host_pointer_alignment;
        if align == 0 || ptr.is_null() || ptr as u64 % align != 0 || len % align != 0 {
            return Err(Error::Other(format!(
                "host import: {:#x} + {len:#x} is not aligned to {align:#x}",
                ptr as u64
            )));
        }
        // SAFETY: only queried; the pointer is never dereferenced here.
        let mut hp = vk::MemoryHostPointerPropertiesEXT::default();
        // SAFETY: the device, the handle type and the pointer are valid for
        // this query; `hp` is a live out-structure.
        let r = unsafe {
            (host.fp().get_memory_host_pointer_properties_ext)(
                dev.device.handle(),
                vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
                ptr as *const c_void,
                &mut hp,
            )
        };
        if r != vk::Result::SUCCESS {
            return Err(Error::Other(format!(
                "host import: pointer properties: {r:?}"
            )));
        }

        let d = &dev.device;
        let usage = super::TITLE_BUFFER_USAGE;
        let mut ext_buf = vk::ExternalMemoryBufferCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
        // Wave 17B: shared with the compute family under `async_compute`
        // (H18a: and with the copy lane's when it copies the buffer).
        let mut share = [0u32; 3];
        let info = vk::BufferCreateInfo::default()
            .size(len)
            .usage(usage)
            .push_next(&mut ext_buf);
        let bci = if copy_lane {
            dev.share_copy_lane(info, &mut share)
        } else {
            dev.share_buffer(info, &mut share)
        };
        // SAFETY: valid create info.
        let buffer = unsafe { d.create_buffer(&bci, None) }
            .map_err(|e| Error::Other(format!("host import: buffer: {e}")))?;
        // SAFETY: our buffer.
        let req = unsafe { d.get_buffer_memory_requirements(buffer) };
        // The allocation covers the whole range; a buffer that needs more than
        // the title's range would read past it, so refuse.
        if req.size > len {
            // SAFETY: our buffer, never bound.
            unsafe { d.destroy_buffer(buffer, None) };
            return Err(Error::Other(format!(
                "host import: buffer needs {:#x} bytes, range is {len:#x}",
                req.size
            )));
        }
        let bits = req.memory_type_bits & hp.memory_type_bits;
        let (ty, not_local) = pick_import_memory_type(&dev.mem, bits, import_cached_on());
        if let Some(t) = ty {
            static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                let mt = dev.mem.memory_types[t as usize];
                tracing::info!(
                    bits = format!("{bits:#x}"),
                    ty = t,
                    heap = mt.heap_index,
                    flags = ?mt.property_flags,
                    not_local,
                    cached = mt
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::HOST_CACHED),
                    "vk: host import memory type"
                );
            }
        }
        let Some(ty) = ty else {
            // SAFETY: our buffer, never bound.
            unsafe { d.destroy_buffer(buffer, None) };
            return Err(Error::Other("host import: no common memory type".into()));
        };
        let mut import = vk::ImportMemoryHostPointerInfoEXT::default()
            .handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT)
            .host_pointer(ptr as *mut c_void);
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let ai = vk::MemoryAllocateInfo::default()
            .allocation_size(len)
            .memory_type_index(ty)
            .push_next(&mut import)
            .push_next(&mut flags);
        // SAFETY: valid allocate info; the imported range is ours to pass.
        let memory = match unsafe { d.allocate_memory(&ai, None) } {
            Ok(m) => m,
            Err(e) => {
                // SAFETY: our buffer, never bound.
                unsafe { d.destroy_buffer(buffer, None) };
                return Err(Error::Other(format!("host import: allocate: {e}")));
            }
        };
        // SAFETY: fresh buffer and memory, sizes checked above.
        if let Err(e) = unsafe { d.bind_buffer_memory(buffer, memory, 0) } {
            // SAFETY: nothing uses either handle yet.
            unsafe {
                d.destroy_buffer(buffer, None);
                d.free_memory(memory, None);
            }
            return Err(Error::Other(format!("host import: bind: {e}")));
        }
        crate::vram::sys_made(
            &dev.mem,
            ty,
            memory,
            len,
            crate::vram::SysSite::Named("host_import"),
        );
        // SAFETY: a buffer with device-address usage.
        let address = unsafe {
            d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
        };
        let cached = dev.mem.memory_types[ty as usize]
            .property_flags
            .contains(vk::MemoryPropertyFlags::HOST_CACHED);
        MADE[usize::from(!cached)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if !cached {
            let end = ptr as u64 + len;
            let mut u = UNCACHED
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            // A range made again at the same place replaces the old one.
            u.retain(|&(s, e)| e <= ptr as u64 || end <= s);
            u.push((ptr as u64, end));
        }
        Ok(HostImport {
            arena,
            memory,
            buffer,
            address,
            range: Range::new(ptr as u64, len),
        })
    }

    /// Hands the import to the retire queue (freed after `last`).
    pub fn retire(self, dev: &Device, retire: &crate::submit::Retire, last: victory_mem::GpuEpoch) {
        uncached_forget(self.range);
        let device = dev.device.clone();
        let (buffer, memory) = (self.buffer, self.memory);
        // Runs 1120-1124's A/B: a freed import's card address may still be
        // named by a heap descriptor or an old recording.
        if keep_imports() {
            eprintln!(
                "victory-vk: host import {:#x} kept, not freed (VICTORY_VK_KEEP_ARENAS)",
                ash::vk::Handle::as_raw(buffer)
            );
            return;
        }
        retire.after(
            last,
            Box::new(move || {
                crate::vram::sys_freed(memory);
                // SAFETY: ours; `last` has passed on every queue, so the card
                // is done with both; each is freed once (`self` was consumed).
                unsafe {
                    device.destroy_buffer(buffer, None);
                    device.free_memory(memory, None);
                }
            }),
        );
    }

    /// Frees it now (the caller knows the card is done: tests, teardown).
    pub fn destroy(self, dev: &Device) {
        uncached_forget(self.range);
        crate::vram::sys_freed(self.memory);
        // SAFETY: ours; the caller knows the card is done with both.
        unsafe {
            dev.device.destroy_buffer(self.buffer, None);
            dev.device.free_memory(self.memory, None);
        }
    }
}

/// H18a: VRAM ring buffers made for the copy lane whose zero fill has not
/// run yet: `(buffer, bytes)`. The submitter's next release takes them
/// (`take_ring_zero`) and fills them on the copy lane before any copy, and
/// its batch (and every other queue's next one) waits for that.
static RING_ZERO: std::sync::Mutex<Vec<(vk::Buffer, u64)>> = std::sync::Mutex::new(Vec::new());
/// How many entries [`RING_ZERO`] holds (read without its lock).
static RING_ZERO_N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub(crate) fn ring_zero_push(buffer: vk::Buffer, len: u64) {
    let mut g = RING_ZERO.lock().unwrap_or_else(|e| e.into_inner());
    g.push((buffer, len));
    RING_ZERO_N.store(g.len(), std::sync::atomic::Ordering::Release);
}

/// The pending zero fills (H18a), taken: each `(buffer, bytes)` once. No
/// lock is taken when none waits (every release but the first).
pub(crate) fn take_ring_zero() -> Vec<(vk::Buffer, u64)> {
    if RING_ZERO_N.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return Vec::new();
    }
    let mut g = RING_ZERO.lock().unwrap_or_else(|e| e.into_inner());
    RING_ZERO_N.store(0, std::sync::atomic::Ordering::Release);
    std::mem::take(&mut *g)
}

/// Bucket 2 (`VICTORY_VK_RING_VRAM=1`): a contiguous `DEVICE_LOCAL` VRAM buffer
/// shadowing a `MEM_WRITE_WATCH` PC-RAM ring (`host`). The CPU keeps reading and
/// writing cached PC RAM; before each submission, dirty 4 KiB pages are DMA-copied
/// from `host.buffer` -> `buffer` (`vkCmdCopyBuffer`), and all GPU views/BDA resolve
/// to `buffer` / `address` in GDDR7 VRAM.
pub struct RingVram {
    pub host: HostImport,
    pub memory: vk::DeviceMemory,
    pub buffer: vk::Buffer,
    pub address: vk::DeviceAddress,
    pub len: u64,
}

impl RingVram {
    pub fn new(
        dev: &Device,
        prelude: &crate::sync::Prelude,
        arena: ArenaId,
        ptr: *mut u8,
        len: u64,
    ) -> Result<RingVram> {
        // H18a: with the DMA on the copy lane both buffers are shared with
        // its family, and the zero fill goes there too (ahead of the first
        // copy: in the next prelude it would run after the copies it waits
        // for, and wipe them).
        let lane = crate::submit::ring_on_copy_lane(dev);
        let host = HostImport::new_on(dev, arena, ptr, len, lane)?;
        let d = &dev.device;
        let mut share = [0u32; 3];
        let info = vk::BufferCreateInfo::default()
            .size(len)
            .usage(super::TITLE_BUFFER_USAGE);
        let bci = if lane {
            dev.share_copy_lane(info, &mut share)
        } else {
            dev.share_buffer(info, &mut share)
        };
        // SAFETY: valid create info.
        let buffer = match unsafe { d.create_buffer(&bci, None) } {
            Ok(b) => b,
            Err(e) => {
                host.destroy(dev);
                return Err(Error::Other(format!("ring vram: buffer: {e}")));
            }
        };
        // SAFETY: our buffer.
        let req = unsafe { d.get_buffer_memory_requirements(buffer) };
        let Some(ty) = dev.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
        else {
            unsafe { d.destroy_buffer(buffer, None) };
            host.destroy(dev);
            return Err(Error::Other(
                "ring vram: no DEVICE_LOCAL memory type".into(),
            ));
        };
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut prio = vk::MemoryPriorityAllocateInfoEXT::default()
            .priority(crate::vram::priority(crate::vram::Site::Bar).unwrap_or(0.5));
        let mut ai = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(ty)
            .push_next(&mut flags);
        if crate::vram::priority(crate::vram::Site::Bar).is_some() {
            ai = ai.push_next(&mut prio);
        }
        // SAFETY: valid allocate info.
        let memory = match unsafe { d.allocate_memory(&ai, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { d.destroy_buffer(buffer, None) };
                host.destroy(dev);
                return Err(Error::Other(format!("ring vram: allocate: {e}")));
            }
        };
        // SAFETY: fresh buffer and memory.
        if let Err(e) = unsafe { d.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                d.destroy_buffer(buffer, None);
                d.free_memory(memory, None);
            }
            host.destroy(dev);
            return Err(Error::Other(format!("ring vram: bind: {e}")));
        }
        // Zero-fill on the card in the very next submission's prelude (which runs
        // BEFORE `on_release`'s dirty-page DMA copy); H18a: on the copy lane,
        // first in the next copy-lane DMA (`submit::take_ring_zero`).
        if lane {
            ring_zero_push(buffer, len);
        } else {
            prelude.add_buffer_zero(buffer, 0, len);
        }
        // SAFETY: bound buffer with SHADER_DEVICE_ADDRESS usage.
        let address = unsafe {
            d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
        };
        crate::vram::made(crate::vram::Site::Bar, req.size);
        Ok(RingVram {
            host,
            memory,
            buffer,
            address,
            len,
        })
    }

    pub fn retire(self, dev: &Device, retire: &crate::submit::Retire, last: victory_mem::GpuEpoch) {
        let device = dev.device.clone();
        let (buffer, memory, len) = (self.buffer, self.memory, self.len);
        // H18a: a zero fill not taken yet never names the buffer after this.
        {
            let mut g = RING_ZERO.lock().unwrap_or_else(|e| e.into_inner());
            g.retain(|&(b, _)| b != buffer);
            RING_ZERO_N.store(g.len(), std::sync::atomic::Ordering::Release);
        }
        self.host.retire(dev, retire, last);
        retire.after(
            last,
            Box::new(move || {
                // SAFETY: `last` has passed on every queue.
                unsafe {
                    device.destroy_buffer(buffer, None);
                    device.free_memory(memory, None);
                }
                crate::vram::freed(crate::vram::Site::Bar, len);
            }),
        );
    }
}

#[cfg(test)]
mod tests {
    use ash::vk;
    use victory_mem::{ArenaId, Range};

    use super::{HostImport, pick_import_memory_type};
    use crate::platform::{host_alloc, host_free};
    use crate::testkit::Kit;

    /// A memory table from `(flags, heap)` per type.
    fn table(types: &[(vk::MemoryPropertyFlags, u32)]) -> vk::PhysicalDeviceMemoryProperties {
        let mut m = vk::PhysicalDeviceMemoryProperties::default();
        m.memory_type_count = types.len() as u32;
        m.memory_heap_count = 3;
        for (i, &(f, h)) in types.iter().enumerate() {
            m.memory_types[i] = vk::MemoryType {
                property_flags: f,
                heap_index: h,
            };
        }
        m
    }

    /// NVIDIA's layout (run 2344): 0 device local, 1 device local,
    /// 2 host visible + coherent (heap 1), 3 host visible + coherent +
    /// cached (heap 1), 4 device local + host visible + coherent (ReBAR).
    fn nvidia() -> vk::PhysicalDeviceMemoryProperties {
        use vk::MemoryPropertyFlags as F;
        table(&[
            (F::DEVICE_LOCAL, 0),
            (F::DEVICE_LOCAL, 0),
            (F::HOST_VISIBLE | F::HOST_COHERENT, 1),
            (F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED, 1),
            (F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT, 2),
        ])
    }

    #[test]
    fn import_type_prefers_cached_coherent_on_nvidia() {
        let m = nvidia();
        assert_eq!(pick_import_memory_type(&m, 0xc, true), (Some(3), true));
        // Off: the old pick, the first host-visible type not device local.
        assert_eq!(pick_import_memory_type(&m, 0xc, false), (Some(2), true));
        // Cached is not among the import's bits: the uncached one.
        assert_eq!(pick_import_memory_type(&m, 0x4, true), (Some(2), true));
        // Only the ReBAR type: host visible but device local.
        assert_eq!(pick_import_memory_type(&m, 0x10, true), (Some(4), false));
        // Nothing host visible: the lowest bit; nothing at all: none.
        assert_eq!(pick_import_memory_type(&m, 0x2, true), (Some(1), false));
        assert_eq!(pick_import_memory_type(&m, 0, true), (None, false));
    }

    #[test]
    fn import_type_skips_cached_that_is_not_coherent_or_is_local() {
        use vk::MemoryPropertyFlags as F;
        // Type 0: cached but not coherent; type 1: coherent uncached.
        let m = table(&[
            (F::HOST_VISIBLE | F::HOST_CACHED, 1),
            (F::HOST_VISIBLE | F::HOST_COHERENT, 1),
        ]);
        // Not coherent is never the cached pick; the not-local fallback
        // takes the first host-visible type in `bits`.
        assert_eq!(pick_import_memory_type(&m, 0x3, true), (Some(0), true));
        assert_eq!(pick_import_memory_type(&m, 0x2, true), (Some(1), true));
        // Cached + coherent but device local: not the cached pick either.
        let m = table(&[
            (
                F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED,
                0,
            ),
            (F::HOST_VISIBLE | F::HOST_COHERENT, 1),
        ]);
        assert_eq!(pick_import_memory_type(&m, 0x3, true), (Some(1), true));
        assert_eq!(pick_import_memory_type(&m, 0x1, true), (Some(0), false));
    }

    #[test]
    fn vk_gpu_typed_views_over_a_host_import_are_valid() {
        // P3's finding (p3-sonnet 12-02): a typed SRV/UAV over a class A
        // import failed VUID-VkDescriptorGetInfoEXT-type-12222 (the buffer
        // lacked UNIFORM_TEXEL_BUFFER / STORAGE_TEXEL_BUFFER usage).
        let Some(k) = Kit::for_test() else { return };
        let d = &k.dev;
        let a = host_alloc(1 << 20, false).unwrap();
        let imp = HostImport::new(d, ArenaId(11), a.ptr, a.len as u64).unwrap();
        let heap = crate::desc::Heap::new(d, 16).unwrap();
        for (slot, writable) in [(0, false), (1, true)] {
            heap.write_buffer(
                d,
                slot,
                &crate::desc::BufferDesc::Texel {
                    address: imp.address + 0x1000,
                    len: 4096,
                    format: vk::Format::R32_UINT,
                    writable,
                },
                None,
            )
            .unwrap();
        }
        heap.destroy(d);
        imp.destroy(d);
        host_free(a);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_host_import_is_read_by_the_card_in_place() {
        let Some(k) = Kit::for_test() else { return };
        let d = &k.dev;
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let dst = d
            .buffer(0x1_0000, vk::BufferUsageFlags::TRANSFER_DST, host)
            .unwrap();
        // With and without write watch (Linux has none; Windows both).
        for watch in [false, true] {
            let a = host_alloc(1 << 20, watch).unwrap();
            // SAFETY: ours, `len` bytes.
            let title = unsafe { std::slice::from_raw_parts_mut(a.ptr, a.len) };
            for (i, b) in title.iter_mut().enumerate() {
                *b = (i * 7 + 3) as u8;
            }
            let imp = HostImport::new(d, ArenaId(9), a.ptr, a.len as u64).unwrap();
            assert_eq!(imp.range, Range::new(a.ptr as u64, a.len as u64));
            assert_ne!(imp.address, 0);
            let copy = |from: u64| {
                d.once(|cb| {
                    let r = [vk::BufferCopy::default().src_offset(from).size(0x1_0000)];
                    // SAFETY: recording; both buffers live.
                    unsafe { d.device.cmd_copy_buffer(cb, imp.buffer, dst.buffer, &r) };
                    d.host_read_barrier(cb);
                })
                .unwrap();
                // SAFETY: mapped, 64 KiB.
                unsafe { std::slice::from_raw_parts(dst.mapped, 0x1_0000) }.to_vec()
            };
            // The card reads the title's bytes where they are.
            assert_eq!(copy(0x1_0000), title[0x1_0000..0x2_0000]);
            // A title write after the import is seen with no copy step.
            title[0x3_0000..0x3_0010].fill(0xEE);
            assert_eq!(copy(0x3_0000), title[0x3_0000..0x4_0000]);
            // The card writes into the import; the title sees it in place.
            d.once(|cb| {
                // SAFETY: recording; the import lives.
                unsafe {
                    d.device
                        .cmd_fill_buffer(cb, imp.buffer, 0x5_0000, 4096, 0xA5A5_A5A5)
                };
                d.host_read_barrier(cb);
            })
            .unwrap();
            assert!(title[0x5_0000..0x5_1000].iter().all(|&b| b == 0xA5));
            assert_eq!(title[0x5_1000], ((0x5_1000 * 7 + 3) & 0xFF) as u8);
            // A pointer off the import alignment is refused, not rounded.
            // SAFETY: inside our allocation (never dereferenced here).
            let odd = unsafe { a.ptr.add(100) };
            assert!(HostImport::new(d, ArenaId(10), odd, 4096).is_err());
            imp.destroy(d);
            host_free(a);
        }
        d.free(&dst);
        k.vvl_check().unwrap();
    }
}
