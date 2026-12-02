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

use ash::vk;
use victory_mem::{ArenaId, Backing, Bind, PhysPage};

use crate::device::Device;
use crate::error::Result;
use crate::mem::release::TransferSlot;

/// Title address of the pool buffer's byte 0.
pub const POOL_BASE: u64 = 1 << 34;
/// The pool buffer's size (covers title addresses up to 2^37).
pub const POOL_SIZE: u64 = (1 << 37) - POOL_BASE;
/// Backings per block of device-local memory (64 MiB).
pub const BLOCK_PAGES: u32 = 1024;

pub struct SparsePool {
    pub arena: ArenaId,
    pub buffer: vk::Buffer,
    pub address: vk::DeviceAddress,
    // (WP-M8: the zero page, the backing blocks and their free list, which
    // pool pages have real backing now, the queued binds and whether they
    // hold a remap)
}

impl SparsePool {
    /// The pool buffer and the condition-1 pre-touch (module doc), sent on
    /// `dev.queues.transfer` and waited for here. Fails if the card can't
    /// make the buffer, its sparse block isn't 64 KiB, it lacks aliased
    /// buffer residency, or unbound reads aren't guaranteed zero
    /// (`residencyNonResidentStrict`).
    pub fn new(dev: &Device, arena: ArenaId) -> Result<SparsePool> {
        todo!("WP-M8")
    }

    /// A backing for each of `pages` (the engine's `plan.back`), in order:
    /// reclaimed backings first (the most recently reclaimed first), then
    /// new ones from blocks allocated as needed. Queues no binds.
    pub fn back(&mut self, dev: &Device, pages: &[PhysPage]) -> Result<Vec<(PhysPage, Backing)>> {
        todo!("WP-M8")
    }

    /// Queues the engine's binds, in order (a later bind of an address wins).
    /// `to: None` binds the zero page. Whether a bind is a remap is judged
    /// against the binds queued before it.
    pub fn bind(&mut self, binds: &[Bind]) {
        todo!("WP-M8")
    }

    /// Whether binds are queued (the release reserves a transfer value only
    /// then).
    pub fn pending(&self) -> bool {
        todo!("WP-M8")
    }

    /// Returns `backings` to the free list at once. The caller defers it:
    /// `MemRelease` hands `plan.free` to `Retire` at the release epoch (the
    /// zero binds went out in that release, and that epoch covers every
    /// queue's in-flight readers, vk-lead 12-02).
    pub fn reclaim(&mut self, backings: &[Backing]) {
        todo!("WP-M8")
    }

    /// Sends the queued binds in one `vkQueueBindSparse` on `slot.queue`
    /// that signals `slot.value` on `slot.semaphore`: always, even with
    /// nothing queued (the value is reserved). When the batch holds a remap
    /// it waits on `slot.readers` first; otherwise it waits on nothing.
    pub fn flush(&mut self, dev: &Device, slot: &TransferSlot) -> Result<()> {
        todo!("WP-M8")
    }

    pub fn destroy(self, dev: &Device) {
        todo!("WP-M8")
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
    #[ignore = "WP-M8: not built yet (vk_gpu; t3-OK)"]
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
    #[ignore = "WP-M8: not built yet (vk_gpu; t3-OK)"]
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
    #[ignore = "WP-M8: not built yet (vk_gpu; t3-OK)"]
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
    #[ignore = "WP-M8: not built yet (vk_gpu; t3-OK)"]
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
    #[ignore = "WP-M8: not built yet (vk_gpu; t3-OK)"]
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
