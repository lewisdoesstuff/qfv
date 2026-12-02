//! Class B: section views as sparse buffer pages. Package: WP-M8 (owner
//! vk-mem since the 12-02 rebalance; vk-lead reviews; signatures agreed
//! with vk-lead 12-02).
//!
//! - One sparse buffer (`SPARSE_BINDING | RESIDENCY | ALIASED`) of
//!   [`POOL_SIZE`], indexed by title address − [`POOL_BASE`] (title
//!   addresses lie between 2^34 and 2^37), with a title buffer's usage
//!   (storage, uniform, index, vertex, indirect, transfer both ways, device
//!   address).
//! - **Condition 1 (M0):** at start every 2 MiB region of the pool has one
//!   page bound to the pool's zero page, and it stays bound: binds then stay
//!   in the fast class (3.4–4.4 ms per 950 pages, against 17–23 ms in fresh
//!   regions). 128 GiB took 1.47 s once and +0 MiB (Q2). `new` does it
//!   synchronously on the transfer queue, before the submitter exists, and
//!   logs its time once.
//! - A physical page gets card backing when it is first named (the
//!   engine's `SubmissionPlan::back`): [`SparsePool::back`] hands out
//!   64 KiB backings from 64 MiB blocks of device-local memory, reclaimed
//!   ones first. The release fills them (zero, or the page's current title
//!   bytes). The binds come from the engine (`take_binds`, S3: every alias
//!   of the page), through [`SparsePool::bind`]. Aliases share the backing
//!   (Q2: 9 aliases correct; 9,216 binds 37.6 ms to the fence).
//! - Pages stay bound: `to: None` binds the zero page, never "unbinds"
//!   (S3: the card never writes it; the engine names what the card writes).
//! - **Remaps.** A bind at an address that has real backing now (another
//!   backing, or the zero page in place of one) is a remap: a submission in
//!   flight may read the old bytes there, so the batch waits for the
//!   readers (graphics → bind → graphics: 0.14 ms round trip, Q2). Fresh
//!   binds (an address on the zero page or never bound) never wait.
//! - Sparse buffers take device-local memory only (Q2): cold pages give
//!   back their backing and become CPU memory again; they don't spill.

use std::time::{Duration, Instant};

use ash::vk;
use victory_mem::{ArenaId, Backing, Bind, PAGE, PhysPage};

use crate::device::Device;
use crate::error::{Error, Result};
use crate::mem::release::TransferSlot;

/// Title address of the pool buffer's byte 0.
pub const POOL_BASE: u64 = 1 << 34;
/// The pool buffer's size (covers title addresses up to 2^37).
pub const POOL_SIZE: u64 = (1 << 37) - POOL_BASE;
/// Backings per block of device-local memory (64 MiB).
pub const BLOCK_PAGES: u32 = 1024;

/// Pool pages (64 KiB each).
const POOL_PAGES: u64 = POOL_SIZE / PAGE;
/// The pre-touch region: one page in every 2 MiB.
const REGION: u64 = 2 << 20;
/// A block's size in bytes.
const BLOCK_BYTES: u64 = BLOCK_PAGES as u64 * PAGE;
/// How long `new` waits for the pre-touch (it takes ~1.5 s).
const PRETOUCH_TIMEOUT_NS: u64 = 60_000_000_000;

pub struct SparsePool {
    pub arena: ArenaId,
    pub buffer: vk::Buffer,
    pub address: vk::DeviceAddress,
    /// The memory type of every block and of the zero page.
    memory_type: u32,
    /// One 64 KiB allocation of zeros: what every unbacked page shows.
    zero: vk::DeviceMemory,
    /// 64 MiB blocks of device-local memory; `Backing::block` indexes this.
    blocks: Vec<vk::DeviceMemory>,
    /// Backings free to hand out; the last is the most recently reclaimed.
    free: Vec<Backing>,
    /// One bit per pool page: bound to real backing now (as of the binds
    /// queued so far).
    real: Vec<u64>,
    /// Queued binds, in order (adjacent runs merged).
    queue: Vec<vk::SparseMemoryBind>,
    /// Whether a queued bind landed on a page that had real backing.
    remap: bool,
}

/// `vkAllocateMemory` with the device-address flag every pool allocation
/// carries (the pool buffer has device-address usage).
fn allocate(
    dev: &Device,
    memory_type: u32,
    size: u64,
    what: &'static str,
) -> Result<vk::DeviceMemory> {
    let mut flags =
        vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let ai = vk::MemoryAllocateInfo::default()
        .allocation_size(size)
        .memory_type_index(memory_type)
        .push_next(&mut flags);
    // SAFETY: valid allocate info; freed by `destroy` (or by the caller on
    // an error path).
    unsafe { dev.device.allocate_memory(&ai, None) }.map_err(|r| Error::vk(what, r))
}

/// Bytes in use on `heap` (`VK_EXT_memory_budget`), if the card reports it.
fn heap_usage(dev: &Device, heap: u32) -> Option<u64> {
    if !dev.has("VK_EXT_memory_budget") {
        return None;
    }
    let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut p = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
    // SAFETY: plain query on our physical device; `p` and its chain are live.
    unsafe {
        dev.instance
            .get_physical_device_memory_properties2(dev.pdev, &mut p)
    };
    Some(budget.heap_usage[heap as usize])
}

impl SparsePool {
    /// The pool buffer and the condition-1 pre-touch (module doc), sent on
    /// `dev.queues.transfer` and waited for here. Fails if the card can't
    /// make the buffer, its sparse block isn't 64 KiB, it lacks aliased
    /// buffer residency, or unbound reads aren't guaranteed zero
    /// (`residencyNonResidentStrict`).
    pub fn new(dev: &Device, arena: ArenaId) -> Result<SparsePool> {
        let f = &dev.feats.core.features;
        if f.sparse_binding == vk::FALSE
            || f.sparse_residency_buffer == vk::FALSE
            || f.sparse_residency_aliased == vk::FALSE
        {
            return Err(Error::Unsupported(
                "sparse pool (needs sparseBinding, sparseResidencyBuffer and sparseResidencyAliased)",
            ));
        }
        if dev.props.sparse_properties.residency_non_resident_strict == vk::FALSE {
            return Err(Error::Unsupported(
                "sparse pool (needs residencyNonResidentStrict: unbound reads must be zero)",
            ));
        }
        if dev.props.limits.sparse_address_space_size < POOL_SIZE {
            return Err(Error::Other(format!(
                "sparse pool: the card's sparse address space is {:#x} bytes, the pool needs {POOL_SIZE:#x}",
                dev.props.limits.sparse_address_space_size
            )));
        }

        let d = &dev.device;
        // A title buffer's usage (the same set as `HostImport`).
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::UNIFORM_BUFFER
            | vk::BufferUsageFlags::INDEX_BUFFER
            | vk::BufferUsageFlags::VERTEX_BUFFER
            | vk::BufferUsageFlags::INDIRECT_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let bci = vk::BufferCreateInfo::default()
            .size(POOL_SIZE)
            .flags(
                vk::BufferCreateFlags::SPARSE_BINDING
                    | vk::BufferCreateFlags::SPARSE_RESIDENCY
                    | vk::BufferCreateFlags::SPARSE_ALIASED,
            )
            .usage(usage);
        // SAFETY: valid create info; destroyed by `destroy` or on the error
        // paths below.
        let buffer = unsafe { d.create_buffer(&bci, None) }
            .map_err(|r| Error::vk("vkCreateBuffer (sparse pool)", r))?;
        // SAFETY: our buffer.
        let req = unsafe { d.get_buffer_memory_requirements(buffer) };
        let fail = |e: Error| {
            // SAFETY: our buffer, with nothing bound or in flight.
            unsafe { d.destroy_buffer(buffer, None) };
            e
        };
        if req.alignment != PAGE {
            return Err(fail(Error::Other(format!(
                "sparse pool: the card's sparse block is {:#x} bytes, not {PAGE:#x}",
                req.alignment
            ))));
        }

        // The zero page's memory type must suit the temporary buffer that
        // zeroes it as well as the sparse buffer.
        let tbci = vk::BufferCreateInfo::default()
            .size(PAGE)
            .usage(vk::BufferUsageFlags::TRANSFER_DST);
        // SAFETY: valid create info; destroyed below.
        let tmp = match unsafe { d.create_buffer(&tbci, None) } {
            Ok(b) => b,
            Err(r) => return Err(fail(Error::vk("vkCreateBuffer (zero page)", r))),
        };
        // SAFETY: our buffer.
        let treq = unsafe { d.get_buffer_memory_requirements(tmp) };
        let Some(memory_type) = dev.memory_type(
            req.memory_type_bits & treq.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        ) else {
            // SAFETY: our buffer, never bound.
            unsafe { d.destroy_buffer(tmp, None) };
            return Err(fail(Error::Other(
                "sparse pool: no device-local memory type for the pool".into(),
            )));
        };

        // The zero page: one allocation, zeroed on the card.
        let zero = match allocate(dev, memory_type, PAGE, "vkAllocateMemory (zero page)") {
            Ok(m) => m,
            Err(e) => {
                // SAFETY: our buffer, never bound.
                unsafe { d.destroy_buffer(tmp, None) };
                return Err(fail(e));
            }
        };
        let zeroed = (|| -> Result<()> {
            // SAFETY: fresh buffer and memory (`treq.size <= PAGE` for a
            // 64 KiB transfer buffer, checked by the bind itself under VVL).
            unsafe { d.bind_buffer_memory(tmp, zero, 0) }
                .map_err(|r| Error::vk("vkBindBufferMemory (zero page)", r))?;
            dev.once(|cb| {
                // SAFETY: recording into the one-shot buffer; `tmp` covers
                // the whole page.
                unsafe { d.cmd_fill_buffer(cb, tmp, 0, PAGE, 0) };
                dev.barrier(cb);
            })
            .map_err(|e| Error::Other(format!("sparse pool: zeroing the zero page: {e}")))
        })();
        // SAFETY: `once` has waited; nothing else uses the temporary buffer.
        unsafe { d.destroy_buffer(tmp, None) };
        if let Err(e) = zeroed {
            // SAFETY: never bound to the pool.
            unsafe { d.free_memory(zero, None) };
            return Err(fail(e));
        }

        let mut pool = SparsePool {
            arena,
            buffer,
            address: 0,
            memory_type,
            zero,
            blocks: Vec::new(),
            free: Vec::new(),
            real: vec![0; (POOL_PAGES / 64) as usize],
            queue: Vec::new(),
            remap: false,
        };
        // From here `pool` owns the handles: an error path destroys it.
        if let Err(e) = pool.pretouch(dev) {
            pool.release(dev);
            return Err(e);
        }
        // SAFETY: a buffer with device-address usage.
        pool.address = unsafe {
            d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
        };
        Ok(pool)
    }

    /// Condition 1: one page of every 2 MiB region bound to the zero page,
    /// one `vkQueueBindSparse` on the transfer queue, waited for.
    fn pretouch(&self, dev: &Device) -> Result<()> {
        let d = &dev.device;
        let regions = POOL_SIZE / REGION;
        let binds: Vec<vk::SparseMemoryBind> = (0..regions)
            .map(|r| {
                vk::SparseMemoryBind::default()
                    .resource_offset(r * REGION)
                    .size(PAGE)
                    .memory(self.zero)
                    .memory_offset(0)
            })
            .collect();
        let bb = [vk::SparseBufferMemoryBindInfo::default()
            .buffer(self.buffer)
            .binds(&binds)];
        let info = [vk::BindSparseInfo::default().buffer_binds(&bb)];
        let heap = dev.mem.memory_types[self.memory_type as usize].heap_index;
        let before = heap_usage(dev, heap);
        // SAFETY: a plain fence, destroyed below.
        let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }
            .map_err(|r| Error::vk("vkCreateFence (pre-touch)", r))?;
        let t0 = Instant::now();
        // SAFETY: our buffer and zero page; the transfer queue is ours to
        // submit on (the pool is behind one lock and nothing else binds).
        let sent = unsafe { d.queue_bind_sparse(dev.queues.transfer, &info, fence) }
            .map_err(|r| Error::vk("vkQueueBindSparse (pre-touch)", r));
        let waited = match sent {
            // SAFETY: our fence.
            Ok(()) => unsafe { d.wait_for_fences(&[fence], true, PRETOUCH_TIMEOUT_NS) }
                .map_err(|r| Error::vk("vkWaitForFences (pre-touch)", r)),
            Err(e) => Err(e),
        };
        let took: Duration = t0.elapsed();
        if waited.is_err() {
            // The bind may still be in flight: the fence and the handles it
            // names stay (leaked) rather than being destroyed under it.
            return waited;
        }
        // SAFETY: signalled.
        unsafe { d.destroy_fence(fence, None) };
        let grew = match (before, heap_usage(dev, heap)) {
            (Some(a), Some(b)) => format!(", card heap {:+} MiB", (b as i64 - a as i64) >> 20),
            _ => String::new(),
        };
        // (victory-vk has no tracing dependency: it logs on stderr.)
        eprintln!(
            "victory-vk: sparse pool pre-touch: {regions} regions in {:.1} ms{grew}",
            took.as_secs_f64() * 1e3
        );
        Ok(())
    }

    /// A backing for each of `pages` (the engine's `plan.back`), in order:
    /// reclaimed backings first (the most recently reclaimed first), then
    /// new ones from blocks allocated as needed. Queues no binds.
    pub fn back(&mut self, dev: &Device, pages: &[PhysPage]) -> Result<Vec<(PhysPage, Backing)>> {
        let mut out: Vec<(PhysPage, Backing)> = Vec::with_capacity(pages.len());
        for &p in pages {
            if self.free.is_empty() {
                if let Err(e) = self.new_block(dev) {
                    // Hand back what this call took, most recent last.
                    self.free.extend(out.iter().rev().map(|&(_, b)| b));
                    return Err(e);
                }
            }
            let b = self.free.pop().expect("a block was just added");
            out.push((p, b));
        }
        Ok(out)
    }

    /// One more 64 MiB block, its backings pushed so that page 0 comes out
    /// first.
    fn new_block(&mut self, dev: &Device) -> Result<()> {
        let memory = allocate(
            dev,
            self.memory_type,
            BLOCK_BYTES,
            "vkAllocateMemory (sparse block)",
        )?;
        let block = self.blocks.len() as u32;
        self.blocks.push(memory);
        self.free
            .extend((0..BLOCK_PAGES).rev().map(|page| Backing { block, page }));
        Ok(())
    }

    /// Queues the engine's binds, in order (a later bind of an address wins).
    /// `to: None` binds the zero page. Whether a bind is a remap is judged
    /// against the binds queued before it.
    pub fn bind(&mut self, binds: &[Bind]) {
        for b in binds {
            let off =
                b.va.checked_sub(POOL_BASE)
                    .filter(|&o| o < POOL_SIZE && o % PAGE == 0)
                    .unwrap_or_else(|| panic!("sparse bind at {:#x}: not a pool page", b.va));
            let (word, bit) = ((off / PAGE / 64) as usize, 1u64 << (off / PAGE % 64));
            if self.real[word] & bit != 0 {
                self.remap = true;
            }
            let (memory, memory_offset) = match b.to {
                Some(to) => {
                    self.real[word] |= bit;
                    (self.blocks[to.block as usize], u64::from(to.page) * PAGE)
                }
                None => {
                    self.real[word] &= !bit;
                    (self.zero, 0)
                }
            };
            // A run of consecutive pages onto consecutive backing is one bind.
            if let Some(last) = self.queue.last_mut() {
                if last.memory == memory
                    && last.resource_offset + last.size == off
                    && last.memory_offset + last.size == memory_offset
                {
                    last.size += PAGE;
                    continue;
                }
            }
            self.queue.push(
                vk::SparseMemoryBind::default()
                    .resource_offset(off)
                    .size(PAGE)
                    .memory(memory)
                    .memory_offset(memory_offset),
            );
        }
    }

    /// Whether binds are queued (the release reserves a transfer value only
    /// then).
    pub fn pending(&self) -> bool {
        !self.queue.is_empty()
    }

    /// Returns `backings` to the free list at once. The caller defers it:
    /// `MemRelease` hands `plan.free` to `Retire` at the release epoch (the
    /// zero binds went out in that release, and that epoch covers every
    /// queue's in-flight readers, vk-lead 12-02).
    pub fn reclaim(&mut self, backings: &[Backing]) {
        self.free.extend_from_slice(backings);
    }

    /// Sends the queued binds in one `vkQueueBindSparse` on `slot.queue`
    /// that signals `slot.value` on `slot.semaphore`: always, even with
    /// nothing queued (the value is reserved). When the batch holds a remap
    /// it waits on `slot.readers` first; otherwise it waits on nothing.
    pub fn flush(&mut self, dev: &Device, slot: &TransferSlot) -> Result<()> {
        let bb = [vk::SparseBufferMemoryBindInfo::default()
            .buffer(self.buffer)
            .binds(&self.queue)];
        let wait = [slot.readers[0].0, slot.readers[1].0];
        let wait_values = [slot.readers[0].1, slot.readers[1].1];
        let signal = [slot.semaphore];
        let signal_values = [slot.value];
        let mut timeline =
            vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&signal_values);
        let mut info = vk::BindSparseInfo::default().signal_semaphores(&signal);
        if !self.queue.is_empty() {
            info = info.buffer_binds(&bb);
        }
        if self.remap {
            info = info.wait_semaphores(&wait);
            timeline = timeline.wait_semaphore_values(&wait_values);
        }
        let info = [info.push_next(&mut timeline)];
        // SAFETY: our buffer and the memory the binds name (all alive until
        // `destroy`); the queue is the release's transfer queue, used under
        // the pool's lock; the semaphores are the submitter's timelines.
        let sent = unsafe {
            dev.device
                .queue_bind_sparse(slot.queue, &info, vk::Fence::null())
        };
        // Sent or failed, the batch is spent (the value is reserved either
        // way; a failure is fatal to the release).
        self.queue.clear();
        self.remap = false;
        sent.map_err(|r| Error::vk("vkQueueBindSparse", r))
    }

    pub fn destroy(self, dev: &Device) {
        let mut pool = self;
        pool.release(dev);
    }

    /// Destroys the buffer, the blocks and the zero page. The caller has
    /// waited for every use.
    fn release(&mut self, dev: &Device) {
        // SAFETY: ours, and idle (callers wait before destroying).
        unsafe {
            dev.device.destroy_buffer(self.buffer, None);
            for &m in &self.blocks {
                dev.device.free_memory(m, None);
            }
            dev.device.free_memory(self.zero, None);
        }
        self.blocks.clear();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

    use victory_mem::{PAGE, SectionId};

    use super::*;
    use crate::submit::Timeline;
    use crate::testkit::Kit;

    const SECOND: u64 = 1_000_000_000;
    const SHORT: u64 = 100_000_000;

    /// One pool for the test binary (its pre-touch takes ~1.5 s), taken by
    /// one test at a time. Each test uses its own addresses and sections.
    fn pool(k: &Kit) -> MutexGuard<'static, SparsePool> {
        static POOL: OnceLock<Mutex<SparsePool>> = OnceLock::new();
        POOL.get_or_init(|| Mutex::new(SparsePool::new(&k.dev, ArenaId(9)).expect("pool")))
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// The transfer slot submit would hand out: `value` on `t`, readers
    /// graphics and compute at `g` and `c`.
    fn slot(
        k: &Kit,
        t: &Timeline,
        value: u64,
        g: (&Timeline, u64),
        c: (&Timeline, u64),
    ) -> TransferSlot {
        TransferSlot {
            queue: k.dev.queues.transfer,
            semaphore: t.semaphore,
            value,
            readers: [(g.0.semaphore, g.1), (c.0.semaphore, c.1)],
        }
    }

    fn signal(k: &Kit, t: &Timeline, value: u64) {
        let si = vk::SemaphoreSignalInfo::default()
            .semaphore(t.semaphore)
            .value(value);
        // SAFETY: a timeline of ours, signalled upward from the host.
        unsafe { k.dev.device.signal_semaphore(&si) }.expect("signal");
    }

    fn page(section: u32, page: u32) -> PhysPage {
        PhysPage {
            section: SectionId(section),
            page,
        }
    }

    /// Fills `len` bytes at title address `va` with `word` (graphics queue).
    fn fill(k: &Kit, p: &SparsePool, va: u64, len: u64, word: u32) {
        k.dev
            .once(|cb| {
                // SAFETY: recording into the kit's one-shot buffer; `va` is
                // backed (the card never writes the zero page).
                unsafe {
                    k.dev
                        .device
                        .cmd_fill_buffer(cb, p.buffer, va - POOL_BASE, len, word)
                };
                k.dev.barrier(cb);
            })
            .expect("fill");
    }

    /// The `len` bytes at title address `va`, as the card reads them.
    fn read(k: &Kit, p: &SparsePool, va: u64, len: u64) -> Vec<u8> {
        let out = k
            .dev
            .buffer(
                len,
                vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .expect("readback buffer");
        k.dev
            .once(|cb| {
                let region = vk::BufferCopy {
                    src_offset: va - POOL_BASE,
                    dst_offset: 0,
                    size: len,
                };
                // SAFETY: both buffers live until `once` has waited.
                unsafe {
                    k.dev
                        .device
                        .cmd_copy_buffer(cb, p.buffer, out.buffer, &[region])
                };
                k.dev.host_read_barrier(cb);
            })
            .expect("read");
        // SAFETY: mapped host-coherent memory of `len` bytes, written above.
        let v = unsafe { std::slice::from_raw_parts(out.mapped, len as usize) }.to_vec();
        k.dev.free(&out);
        v
    }

    fn word(w: u32, n: usize) -> Vec<u8> {
        w.to_le_bytes().repeat(n)
    }

    #[test]
    fn vk_gpu_a_backed_page_shows_the_same_bytes_at_every_alias() {
        let Some(k) = Kit::for_test() else { return };
        let mut p = pool(k);
        let (t, g, c) = (
            Timeline::new(&k.dev).unwrap(),
            Timeline::new(&k.dev).unwrap(),
            Timeline::new(&k.dev).unwrap(),
        );
        let got = p.back(&k.dev, &[page(1, 0)]).unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].0, page(1, 0));
        let b = got[0].1;
        // The pool's first page, one mid-pool, and its last page (2^37 − 64 KiB).
        let vas = [
            POOL_BASE,
            POOL_BASE + (5 << 30) + PAGE,
            POOL_BASE + POOL_SIZE - PAGE,
        ];
        p.bind(&vas.map(|va| Bind { va, to: Some(b) }));
        assert!(p.pending());
        p.flush(&k.dev, &slot(k, &t, 1, (&g, 0), (&c, 0))).unwrap();
        assert!(!p.pending());
        assert!(t.wait(&k.dev, 1, SECOND).unwrap());
        fill(k, &p, vas[1] + 0x100, 16, 0xDEAD_BEEF);
        for va in vas {
            assert_eq!(read(k, &p, va + 0x100, 16), word(0xDEAD_BEEF, 4), "{va:#x}");
        }
        p.bind(&vas.map(|va| Bind { va, to: None }));
        p.flush(&k.dev, &slot(k, &t, 2, (&g, 0), (&c, 0))).unwrap();
        assert!(t.wait(&k.dev, 2, SECOND).unwrap());
        p.reclaim(&[b]);
        for tl in [t, g, c] {
            tl.destroy(&k.dev);
        }
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_zero_bound_and_never_bound_addresses_read_zero() {
        let Some(k) = Kit::for_test() else { return };
        let mut p = pool(k);
        let (t, g, c) = (
            Timeline::new(&k.dev).unwrap(),
            Timeline::new(&k.dev).unwrap(),
            Timeline::new(&k.dev).unwrap(),
        );
        let b = p.back(&k.dev, &[page(2, 0)]).unwrap()[0].1;
        // A region's first page: the one the pre-touch bound to the zero page.
        let va = POOL_BASE + (7 << 30);
        p.bind(&[Bind { va, to: Some(b) }]);
        p.flush(&k.dev, &slot(k, &t, 1, (&g, 0), (&c, 0))).unwrap();
        assert!(t.wait(&k.dev, 1, SECOND).unwrap());
        fill(k, &p, va, PAGE, 0xFFFF_FFFF);
        assert_eq!(read(k, &p, va + PAGE - 16, 16), word(0xFFFF_FFFF, 4));
        // Back to the zero page: the backing's bytes no longer show there.
        p.bind(&[Bind { va, to: None }]);
        p.flush(&k.dev, &slot(k, &t, 2, (&g, 0), (&c, 0))).unwrap();
        assert!(t.wait(&k.dev, 2, SECOND).unwrap());
        assert_eq!(read(k, &p, va, 64), vec![0; 64]);
        p.reclaim(&[b]);
        // A pre-touched page never backed, and a page in its region never bound.
        let region = POOL_BASE + (9 << 30);
        assert_eq!(read(k, &p, region, 64), vec![0; 64]);
        assert_eq!(read(k, &p, region + 3 * PAGE + 0x40, 64), vec![0; 64]);
        for tl in [t, g, c] {
            tl.destroy(&k.dev);
        }
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_a_remap_waits_for_its_readers_and_a_fresh_bind_does_not() {
        let Some(k) = Kit::for_test() else { return };
        let mut p = pool(k);
        let (t, g, c) = (
            Timeline::new(&k.dev).unwrap(),
            Timeline::new(&k.dev).unwrap(),
            Timeline::new(&k.dev).unwrap(),
        );
        let got = p.back(&k.dev, &[page(3, 0), page(3, 1)]).unwrap();
        let (b0, b1) = (got[0].1, got[1].1);
        assert_ne!(b0, b1);
        let va = POOL_BASE + (11 << 30) + 2 * PAGE;
        // Fresh: lands although the readers (graphics 5, compute 7) never signal.
        p.bind(&[Bind { va, to: Some(b0) }]);
        p.flush(&k.dev, &slot(k, &t, 1, (&g, 5), (&c, 7))).unwrap();
        assert!(t.wait(&k.dev, 1, SECOND).unwrap(), "a fresh bind waited");
        // Remap to another backing: waits for both readers.
        p.bind(&[Bind { va, to: Some(b1) }]);
        p.flush(&k.dev, &slot(k, &t, 2, (&g, 5), (&c, 7))).unwrap();
        assert!(!t.wait(&k.dev, 2, SHORT).unwrap(), "a remap didn't wait");
        signal(k, &g, 5);
        assert!(
            !t.wait(&k.dev, 2, SHORT).unwrap(),
            "a remap didn't wait for compute"
        );
        signal(k, &c, 7);
        assert!(t.wait(&k.dev, 2, SECOND).unwrap());
        // The zero page in place of real backing is a remap too.
        p.bind(&[Bind { va, to: None }]);
        p.flush(&k.dev, &slot(k, &t, 3, (&g, 6), (&c, 7))).unwrap();
        assert!(
            !t.wait(&k.dev, 3, SHORT).unwrap(),
            "a zero bind didn't wait"
        );
        signal(k, &g, 6);
        assert!(t.wait(&k.dev, 3, SECOND).unwrap());
        p.reclaim(&[b0, b1]);
        for tl in [t, g, c] {
            tl.destroy(&k.dev);
        }
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_flush_signals_its_value_with_nothing_queued() {
        let Some(k) = Kit::for_test() else { return };
        let mut p = pool(k);
        let (t, g, c) = (
            Timeline::new(&k.dev).unwrap(),
            Timeline::new(&k.dev).unwrap(),
            Timeline::new(&k.dev).unwrap(),
        );
        assert!(!p.pending());
        p.flush(&k.dev, &slot(k, &t, 4, (&g, 100), (&c, 100)))
            .unwrap();
        assert!(t.wait(&k.dev, 4, SECOND).unwrap());
        for tl in [t, g, c] {
            tl.destroy(&k.dev);
        }
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_a_reclaimed_backing_is_handed_out_before_new_memory() {
        let Some(k) = Kit::for_test() else { return };
        let mut p = pool(k);
        let got: Vec<Backing> = p
            .back(&k.dev, &[page(4, 0), page(4, 1), page(4, 2)])
            .unwrap()
            .into_iter()
            .map(|(_, b)| b)
            .collect();
        assert!(got[0] != got[1] && got[1] != got[2] && got[0] != got[2]);
        p.reclaim(&[got[1]]);
        let again = p.back(&k.dev, &[page(4, 3)]).unwrap();
        assert_eq!(again, vec![(page(4, 3), got[1])]);
        // More than a block's worth: every backing distinct.
        let many = p
            .back(
                &k.dev,
                &(0..BLOCK_PAGES + 8).map(|i| page(5, i)).collect::<Vec<_>>(),
            )
            .unwrap();
        let mut seen: Vec<Backing> = many.iter().map(|(_, b)| *b).collect();
        seen.extend([got[0], got[1], got[2]]);
        let n = seen.len();
        seen.sort_by_key(|b| (b.block, b.page));
        seen.dedup();
        assert_eq!(seen.len(), n, "a backing was handed out twice");
        p.reclaim(&seen);
        k.vvl_check().unwrap();
    }
}
