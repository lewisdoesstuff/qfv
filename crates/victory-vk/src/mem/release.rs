//! The memory half of a release. Package: WP-M9 (owner vk-mem since the
//! 12-02 rebalance; vk-lead reviews). It runs when work is **released** to
//! Vulkan, not at the title's submit: held work has neither pushed nor
//! begun a submission. [`crate::submit::Submitter::submit`] does, per
//! release, in this order, under the submitter's lock:
//!
//! 1. [`MemRelease::before`] with the lists whose first segment is in this
//!    release: steps 1-5 of the `submit.rs` module doc
//!    - `engine.begin_submission(frame, named)`, `named` being every list's
//!      `Recorded::named`;
//!    - `plan.back` backed from the sparse pool, `engine.backed` for each
//!      page;
//!    - `engine.arm(&plan)` **before any byte is copied**;
//!    - the fills (each newly backed page: its current bytes, or zero if
//!      its section is gone) and the pushes (`plan.push.runs`; a run of
//!      whole guard units is dropped when `engine.guards.changed` says
//!      every unit is unchanged) copied into the up staging ring. Title
//!      bytes are read **only** through `engine.with_page_bytes` (xmem's own
//!      section views), never at title addresses: a mixed or card-owned
//!      page is no-access there. A copy targets the page's backing through
//!      one of its addresses in the pool (`engine.pages.aliases`). An
//!      `Exhausted` ring never defers a copy (the card would read stale
//!      bytes): the rest goes into a one-off host-visible buffer, freed
//!      through `Retire` at the release epoch and counted;
//!    - `engine.take_binds()` into the sparse pool; if it then has binds
//!      pending, `reserve` once and `SparsePool::flush` on that slot
//!      (the transfer queue is touched only here: the submitter's lock
//!      makes it externally synchronised).
//! 2. The submitter records [`MemRelease::record`] (the copies and one
//!    dependency making them visible to everything after) first in the
//!    release's prelude command buffer, then the creation prelude, the
//!    clamps and the lists' segments. Graphics and compute wait on
//!    [`Prepared::binds_at`] when it is set (fills and pushes go through
//!    pool addresses the binds just made).
//! 3. It submits, then [`MemRelease::after`] with `epoch`: the queue's
//!    reserved value for the **last** segment of those lists (it may still
//!    be held) and the other queues' last values handed to Vulkan. Step 7:
//!    `engine.end_submission` with the lists' `gpu_writes`,
//!    `staging.commit` of this release's tickets (its own and
//!    [`Prepared::uploads`]), `plan.free` backings and
//!    overflow buffers through `Retire` at that epoch (the free closure
//!    calls `SparsePool::reclaim`).

use std::sync::{Arc, Mutex};

use ash::vk;
use victory_mem::{GpuEpoch, Range, TextureId};

use crate::device::Device;
use crate::error::Result;
use crate::list::Recorded;
use crate::mem::sparse::SparsePool;
use crate::mem::staging::StagingRing;
use crate::submit::Retire;

/// A transfer-queue timeline value for sparse binds. Submit hands one out
/// only when asked (`SparsePool::pending`), and makes the release's
/// graphics/compute work wait on it. (Agreed vk-mem ↔ vk-lead 12-02.)
#[derive(Clone, Copy, Debug)]
pub struct TransferSlot {
    pub queue: vk::Queue,
    /// The transfer timeline.
    pub semaphore: vk::Semaphore,
    /// The value the binds signal (reserved by submit: always signalled).
    pub value: u64,
    /// Graphics and compute: each timeline's semaphore and the last value
    /// already handed to Vulkan when `reserve` was called (never a held or
    /// reserved-only one). A batch holding a remap waits on both.
    pub readers: [(vk::Semaphore, u64); 2],
}

/// One release's memory numbers, for the frame log.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemCounters {
    /// Pages backed (`plan.back`) and bytes filled into them.
    pub backed_pages: u64,
    pub filled_bytes: u64,
    /// Bytes pushed, and bytes of whole guard units dropped as unchanged.
    pub pushed_bytes: u64,
    pub unchanged_bytes: u64,
    /// Inexact runs refused on card-owned pages (`plan.push.refused`).
    pub refused_runs: u64,
    /// Writes with no home, and named pages with nothing mapped.
    pub homeless_writes: u64,
    pub unmapped_named: u64,
    /// Pages whose section was gone when their bytes were read (filled with
    /// zero, or their push skipped).
    pub gone_pages: u64,
    /// Bytes copied through a one-off buffer because the ring was full.
    pub overflow_bytes: u64,
    /// Sparse binds sent.
    pub binds: u64,
}

/// What `before` prepared for `record` and `after`.
pub struct Prepared {
    /// The transfer timeline value the release's sparse binds signal
    /// (`None`: no binds this release).
    pub binds_at: Option<u64>,
    /// Textures whose title bytes a write touched (the plan's): the glue
    /// re-uploads them (`tex::dirty_subresources`, `tex::record_upload`).
    pub dirty_textures: Vec<(TextureId, Range)>,
    pub counters: MemCounters,
    /// Ring tickets of the texture re-uploads the glue's `ReleaseHook`
    /// records into this release (`tex::record_upload`); `after` commits
    /// them at the release epoch with the rest.
    pub uploads: Vec<crate::mem::staging::Ticket>,
    // (WP-M9: the plan's free list, staged tickets, the copies to record,
    // overflow buffers)
}

/// The engine, staging ring and sparse pool, as the release uses them.
pub struct MemRelease {
    // (WP-M9)
}

impl MemRelease {
    pub fn new(
        engine: Arc<victory_mem::Engine>,
        staging: Arc<StagingRing>,
        sparse: Arc<Mutex<SparsePool>>,
    ) -> MemRelease {
        todo!("WP-M9")
    }

    /// Step 1 of the module doc for `lists` (in release order). `reserve`
    /// gives a transfer timeline value; call it at most once, and only if
    /// the sparse pool has binds pending.
    pub fn before(
        &self,
        dev: &Device,
        lists: &[&Recorded],
        frame: u32,
        reserve: &mut dyn FnMut() -> TransferSlot,
    ) -> Result<Prepared> {
        todo!("WP-M9")
    }

    /// Records the fills and pushes into `cb` (the release's first command
    /// buffer, before anything else), then one dependency that makes them
    /// visible to every later command.
    pub fn record(&self, dev: &ash::Device, cb: vk::CommandBuffer, p: &Prepared) {
        todo!("WP-M9")
    }

    /// Step 3 of the module doc, once the release is submitted at `epoch`.
    pub fn after(&self, p: Prepared, lists: &[&Recorded], epoch: GpuEpoch, retire: &Retire) {
        todo!("WP-M9")
    }
}

/// Tests for [`MemRelease`]. The rig in here (an engine over the pool window,
/// fake title bytes, a recording protector, a staging ring, the one shared
/// sparse pool, test timelines) is `pub(crate)`: `copyback`'s tests use it too.
///
/// Everything here drives the release the way the submitter does (module
/// doc): `before`, then `record` into one command buffer, then `after`. Two
/// stand-ins for what the submitter does, both ordinary in the test:
/// - the release's work "waits on `binds_at`" by a host wait on the transfer
///   timeline before the command buffer is submitted (`Device::once` has no
///   semaphore waits; the data dependency is the same);
/// - epochs are `GpuEpoch([n, 0, 0])` with `n` counting up from 1, handed to
///   `after` after the card has finished the release (the tests wait).
#[cfg(test)]
pub(crate) mod tests {
    use std::cell::Cell;
    use std::collections::HashMap;
    use std::ptr::NonNull;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{MutexGuard, OnceLock, PoisonError};

    use victory_mem::engine::{PageBytes, Protector};
    use victory_mem::guard::{GuardOp, Protect};
    use victory_mem::{
        ArenaId, Class, Engine, Home, Kind, Owner, PAGE, PhysPage, Producer, SectionId,
    };

    use super::*;
    use crate::list::CmdArena;
    use crate::mem::sparse::{POOL_BASE, POOL_SIZE};
    use crate::mem::staging::Direction;
    use crate::submit::Timeline;
    use crate::testkit::Kit;

    pub(crate) const SECOND: u64 = 1_000_000_000;
    /// The sparse pool's arena (the engine's home for the pool window).
    const ARENA: ArenaId = ArenaId(9);
    /// A ring that never runs out in a test: 1 MiB slabs, four of them.
    pub(crate) const RING: (u64, u32) = (1 << 20, 4);

    // ---- fakes ---------------------------------------------------------------

    /// A step in the order things happened: what the fakes saw, numbered by one
    /// counter they share.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(crate) enum Ev {
        /// The protector was called (`arm`, `end_submission`), with these ops
        /// (possibly none).
        Protect(Vec<GuardOp>),
        /// `PageBytes::with` was asked for these pages.
        Read(Vec<PhysPage>),
    }

    #[derive(Default)]
    pub(crate) struct Events {
        seq: AtomicU64,
        log: Mutex<Vec<(u64, Ev)>>,
    }

    impl Events {
        fn push(&self, e: Ev) {
            let mut log = self.log.lock().unwrap_or_else(PoisonError::into_inner);
            // The number is taken under the lock: log order is number order.
            log.push((self.seq.fetch_add(1, Ordering::SeqCst), e));
        }

        /// Everything since the last call, in order.
        pub(crate) fn take(&self) -> Vec<(u64, Ev)> {
            std::mem::take(&mut *self.log.lock().unwrap_or_else(PoisonError::into_inner))
        }
    }

    /// Title bytes of physical pages, in host buffers (nothing is mapped at a
    /// title address). A page with no buffer is a page whose section is gone.
    /// `with` is the only call that counts as a read; the test's own `put`,
    /// `patch` and `get` don't.
    pub(crate) struct FakeBytes {
        pages: Mutex<HashMap<PhysPage, Box<[u8]>>>,
        events: Arc<Events>,
    }

    impl FakeBytes {
        pub(crate) fn put(&self, page: PhysPage, bytes: Vec<u8>) {
            assert_eq!(bytes.len() as u64, PAGE);
            self.pages
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(page, bytes.into_boxed_slice());
        }

        /// A CPU write into the page's bytes (the test says to the engine
        /// separately, with `engine.record`, that it happened).
        pub(crate) fn patch(&self, page: PhysPage, offset: usize, bytes: &[u8]) {
            let mut m = self.pages.lock().unwrap_or_else(PoisonError::into_inner);
            m.get_mut(&page).expect("page has bytes")[offset..offset + bytes.len()]
                .copy_from_slice(bytes);
        }

        pub(crate) fn get(&self, page: PhysPage, offset: usize, len: usize) -> Vec<u8> {
            let m = self.pages.lock().unwrap_or_else(PoisonError::into_inner);
            m[&page][offset..offset + len].to_vec()
        }

        /// The section is gone: its pages have no bytes any more.
        pub(crate) fn gone(&self, section: SectionId) {
            self.pages
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .retain(|p, _| p.section != section);
        }
    }

    struct Bytes(Arc<FakeBytes>);

    impl PageBytes for Bytes {
        fn with(&self, pages: &[PhysPage], f: &mut dyn FnMut(&[Option<NonNull<u8>>])) {
            if !pages.is_empty() {
                self.0.events.push(Ev::Read(pages.to_vec()));
            }
            let ptrs: Vec<Option<NonNull<u8>>> = {
                let mut m = self.0.pages.lock().unwrap_or_else(PoisonError::into_inner);
                pages
                    .iter()
                    .map(|p| m.get_mut(p).and_then(|b| NonNull::new(b.as_mut_ptr())))
                    .collect()
            };
            f(&ptrs);
        }
    }

    /// A protector that only records its calls.
    struct Prot(Arc<Events>);

    impl Protector for Prot {
        fn protect(&self, ops: &[GuardOp]) {
            self.0.push(Ev::Protect(ops.to_vec()));
        }
    }

    // ---- data ----------------------------------------------------------------

    /// `n` bytes that are never zero, different for different seeds.
    pub(crate) fn pattern(seed: u8, n: usize) -> Vec<u8> {
        (0..n)
            .map(|i| ((i * 7 + usize::from(seed) * 13) % 251 + 1) as u8)
            .collect()
    }

    pub(crate) fn same(got: &[u8], want: &[u8], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        if let Some(i) = got.iter().zip(want).position(|(a, b)| a != b) {
            panic!(
                "{what}: first difference at {i:#x}: got {:#04x}, want {:#04x}",
                got[i], want[i]
            );
        }
    }

    /// A list that names `named` and writes `gpu_writes` (the frontend names
    /// every written range too), with no segments: `before` and `after` read
    /// only `named` and `gpu_writes`.
    pub(crate) fn recorded(named: &[Range], gpu_writes: &[Range]) -> Recorded {
        Recorded {
            segments: vec![],
            clamps: vec![],
            hoisted: None,
            gpu_writes: gpu_writes.to_vec(),
            named: named.iter().chain(gpu_writes).copied().collect(),
            staged: vec![],
            arena: CmdArena::detached(),
        }
    }

    // ---- the rig ---------------------------------------------------------------

    /// One pool for the test binary (its pre-touch takes ~1.5 s).
    fn shared_pool(k: &Kit) -> Arc<Mutex<SparsePool>> {
        static POOL: OnceLock<Arc<Mutex<SparsePool>>> = OnceLock::new();
        POOL.get_or_init(|| {
            Arc::new(Mutex::new(
                SparsePool::new(&k.dev, ARENA).expect("sparse pool"),
            ))
        })
        .clone()
    }

    /// The release tests and the copy-back tests share one pool and one set of
    /// addresses: one test at a time (the lock is held for a `Rig`'s life).
    static SERIAL: Mutex<()> = Mutex::new(());

    /// What one whole release gave back.
    pub(crate) struct Released {
        pub counters: MemCounters,
        pub epoch: GpuEpoch,
    }

    pub(crate) struct Rig {
        pub k: &'static Kit,
        _serial: MutexGuard<'static, ()>,
        pub engine: Arc<Engine>,
        pub bytes: Arc<FakeBytes>,
        pub events: Arc<Events>,
        pub staging: Arc<StagingRing>,
        pub pool: Arc<Mutex<SparsePool>>,
        pub rel: MemRelease,
        pub retire: Retire,
        pub t: Timeline,
        g: Timeline,
        c: Timeline,
        section: SectionId,
        base: u64,
        reserves: Cell<u32>,
        last_bind: Cell<u64>,
        frame: Cell<u32>,
        epoch: Cell<u64>,
    }

    impl Rig {
        /// A fresh engine over the pool window (class B everywhere), its own
        /// 64 KiB-page addresses `va(0..)` (a 1 GiB slot per `slot`, so tests
        /// never share an address in the shared pool) and physical section
        /// `SectionId(100 + slot)`; a ring of `ring` (slab bytes, slabs);
        /// with `guards`, a recording protector.
        pub(crate) fn new(k: &'static Kit, slot: u64, ring: (u64, u32), guards: bool) -> Rig {
            let serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
            let engine = Arc::new(Engine::new(Range::new(POOL_BASE, POOL_SIZE)));
            engine.edit_ranges(|t| {
                t.insert(
                    Range::new(POOL_BASE, POOL_SIZE),
                    Home {
                        class: Class::Section,
                        kind: Kind::CardOnly,
                        arena: ARENA,
                        offset: 0,
                    },
                )
                .unwrap()
            });
            let events = Arc::new(Events::default());
            let bytes = Arc::new(FakeBytes {
                pages: Mutex::new(HashMap::new()),
                events: events.clone(),
            });
            engine.set_page_bytes(Box::new(Bytes(bytes.clone())));
            if guards {
                engine.set_protector(Box::new(Prot(events.clone())));
            }
            let staging = Arc::new(StagingRing::new(&k.dev, ring.0, ring.1).expect("ring"));
            let pool = shared_pool(k);
            let rel = MemRelease::new(engine.clone(), staging.clone(), pool.clone());
            Rig {
                k,
                _serial: serial,
                engine,
                bytes,
                events,
                staging,
                pool,
                rel,
                retire: Retire::new(),
                t: Timeline::new(&k.dev).unwrap(),
                g: Timeline::new(&k.dev).unwrap(),
                c: Timeline::new(&k.dev).unwrap(),
                section: SectionId(100 + slot as u32),
                base: POOL_BASE + ((20 + slot) << 30),
                reserves: Cell::new(0),
                last_bind: Cell::new(0),
                frame: Cell::new(0),
                epoch: Cell::new(0),
            }
        }

        /// The title address of this test's virtual page `i`.
        pub(crate) fn va(&self, i: u64) -> u64 {
            self.base + i * PAGE
        }

        /// This test's physical page `n`.
        pub(crate) fn phys(&self, n: u32) -> PhysPage {
            PhysPage {
                section: self.section,
                page: n,
            }
        }

        pub(crate) fn section(&self) -> SectionId {
            self.section
        }

        /// Maps physical page `n` (with `seed`'s bytes as its title bytes) at
        /// virtual page `i`; returns it.
        pub(crate) fn page_at(&self, i: u64, n: u32, seed: u8) -> PhysPage {
            let p = self.phys(n);
            self.bytes.put(p, pattern(seed, PAGE as usize));
            self.engine.map(self.va(i), p);
            p
        }

        /// How many times `reserve` was called.
        pub(crate) fn reserves(&self) -> u32 {
            self.reserves.get()
        }

        /// The value the last `reserve` handed out.
        pub(crate) fn last_bind_value(&self) -> u64 {
            self.last_bind.get()
        }

        /// What the submitter's reserve gives: the next value on the transfer
        /// timeline, readers at 0 (so a remap never waits in a test).
        pub(crate) fn reserve(&self) -> impl FnMut() -> TransferSlot + '_ {
            move || {
                self.reserves.set(self.reserves.get() + 1);
                let value = self.last_bind.get() + 1;
                self.last_bind.set(value);
                TransferSlot {
                    queue: self.k.dev.queues.transfer,
                    semaphore: self.t.semaphore,
                    value,
                    readers: [(self.g.semaphore, 0), (self.c.semaphore, 0)],
                }
            }
        }

        /// Step 1 for `lists`, in a new frame.
        pub(crate) fn before(&self, lists: &[&Recorded]) -> Prepared {
            self.frame.set(self.frame.get() + 1);
            let mut reserve = self.reserve();
            self.rel
                .before(&self.k.dev, lists, self.frame.get(), &mut reserve)
                .expect("before")
        }

        /// Step 2: waits for the binds, records the release's command buffer,
        /// runs it and waits for the card.
        pub(crate) fn submit(&self, p: &Prepared) {
            if let Some(v) = p.binds_at {
                assert!(
                    self.t.wait(&self.k.dev, v, SECOND).unwrap(),
                    "the binds never landed"
                );
            }
            self.k
                .dev
                .once(|cb| self.rel.record(&self.k.dev.device, cb, p))
                .expect("record");
        }

        /// Step 3 at the next epoch.
        pub(crate) fn after(&self, p: Prepared, lists: &[&Recorded]) -> GpuEpoch {
            self.epoch.set(self.epoch.get() + 1);
            let e = GpuEpoch([self.epoch.get(), 0, 0]);
            self.rel.after(p, lists, e, &self.retire);
            e
        }

        /// All three steps.
        pub(crate) fn release(&self, lists: &[&Recorded]) -> Released {
            let p = self.before(lists);
            self.submit(&p);
            let counters = p.counters;
            let epoch = self.after(p, lists);
            Released { counters, epoch }
        }

        pub(crate) fn pool_buffer(&self) -> vk::Buffer {
            self.pool
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .buffer
        }

        /// The `len` bytes at title address `va`, as the card reads them.
        pub(crate) fn pool_read(&self, va: u64, len: u64) -> Vec<u8> {
            let k = self.k;
            let src = self.pool_buffer();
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
                    unsafe { k.dev.device.cmd_copy_buffer(cb, src, out.buffer, &[region]) };
                    k.dev.host_read_barrier(cb);
                })
                .expect("read");
            // SAFETY: mapped host-coherent memory of `len` bytes, written above.
            let v = unsafe { std::slice::from_raw_parts(out.mapped, len as usize) }.to_vec();
            k.dev.free(&out);
            v
        }

        /// The card writes `data` at title address `va` (a stand-in for a
        /// shader store; `va` and the length are multiples of 4).
        pub(crate) fn pool_put(&self, va: u64, data: &[u8]) {
            let k = self.k;
            let dst = self.pool_buffer();
            for (i, chunk) in data.chunks(0x1_0000).enumerate() {
                let at = va - POOL_BASE + (i as u64) * 0x1_0000;
                k.dev
                    .once(|cb| {
                        // SAFETY: recording into the kit's one-shot buffer; the
                        // range is backed (the card never writes the zero page).
                        unsafe { k.dev.device.cmd_update_buffer(cb, dst, at, chunk) };
                        k.dev.barrier(cb);
                    })
                    .expect("pool_put");
            }
        }

        /// Runs the retire closures `epoch` has reached.
        pub(crate) fn retire_through(&self, epoch: GpuEpoch) -> usize {
            self.retire.reached(epoch)
        }

        /// Frees what the test made, checks the validation layer.
        pub(crate) fn finish(self) {
            let Rig {
                k,
                engine,
                rel,
                staging,
                retire,
                t,
                g,
                c,
                ..
            } = self;
            // SAFETY: the card is idle before anything below is destroyed.
            unsafe { k.dev.device.device_wait_idle() }.unwrap();
            retire.run_all();
            drop(rel);
            drop(engine);
            for tl in [t, g, c] {
                tl.destroy(&k.dev);
            }
            if let Ok(s) = Arc::try_unwrap(staging) {
                s.destroy(&k.dev);
            }
            k.vvl_check().unwrap();
        }
    }

    // ---- 1: a newly named page ----------------------------------------------

    #[test]
    #[ignore = "WP-M9: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_a_newly_named_page_is_backed_bound_and_filled_with_its_bytes() {
        let Some(k) = Kit::for_test() else { return };
        let rig = Rig::new(k, 0, RING, false);
        let want = pattern(1, PAGE as usize);
        let p0 = rig.page_at(0, 0, 1);
        rig.engine.map(rig.va(8), p0); // a second alias of the same page
        let list = recorded(&[Range::new(rig.va(0), 0x40)], &[]);

        let prep = rig.before(&[&list]);
        assert_eq!(rig.reserves(), 1, "one transfer value for the binds");
        assert_eq!(prep.binds_at, Some(rig.last_bind_value()));
        assert_eq!(prep.counters.backed_pages, 1);
        assert_eq!(prep.counters.filled_bytes, PAGE);
        assert_eq!(prep.counters.binds, 2, "one bind per alias");
        assert!(rig.engine.pages.backing(p0).is_some(), "engine.backed");
        assert!(
            rig.staging.counts()[0].0 >= PAGE,
            "the fill is copied into the up ring"
        );

        rig.submit(&prep);
        for i in [0, 8] {
            same(
                &rig.pool_read(rig.va(i), PAGE),
                &want,
                &format!("alias {i} of the backed page"),
            );
        }
        let epoch = rig.after(prep, &[&list]);
        // The ring's tickets were committed at that epoch: recycled by it.
        rig.staging.recycle(epoch);
        assert_eq!(rig.staging.counts()[0].0, 0);
        rig.finish();
    }

    // ---- 2: a later CPU write ----------------------------------------------

    #[test]
    #[ignore = "WP-M9: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_a_later_cpu_write_is_pushed_next_release_without_a_reserve() {
        let Some(k) = Kit::for_test() else { return };
        let rig = Rig::new(k, 1, RING, false);
        let mut want = pattern(2, PAGE as usize);
        let p0 = rig.page_at(0, 0, 2);
        let list = recorded(&[Range::new(rig.va(0), 0x40)], &[]);
        rig.release(&[&list]);
        let reserves = rig.reserves();

        let new = pattern(9, 0x100);
        rig.bytes.patch(p0, 0x2000, &new);
        want[0x2000..0x2100].copy_from_slice(&new);
        rig.engine
            .record(Range::new(rig.va(0) + 0x2000, 0x100), Producer::Hle);
        let prep = rig.before(&[&list]);
        assert_eq!(prep.binds_at, None, "nothing was bound");
        assert_eq!(rig.reserves(), reserves, "no reserve without binds");
        assert_eq!(prep.counters.backed_pages, 0);
        assert_eq!(prep.counters.filled_bytes, 0);
        assert_eq!(prep.counters.binds, 0);
        assert_eq!(prep.counters.pushed_bytes, 0x100);
        rig.submit(&prep);
        same(
            &rig.pool_read(rig.va(0), PAGE),
            &want,
            "page after the push",
        );
        rig.after(prep, &[&list]);
        rig.finish();
    }

    // ---- 3: unchanged whole units are not pushed again -----------------------

    #[test]
    #[ignore = "WP-M9: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_a_run_of_whole_units_that_did_not_change_is_not_pushed_again() {
        let Some(k) = Kit::for_test() else { return };
        let rig = Rig::new(k, 2, RING, false);
        let p0 = rig.page_at(0, 0, 3);
        let list = recorded(&[Range::new(rig.va(0), 0x40)], &[]);
        rig.release(&[&list]);
        // Two whole 4 KiB guard units.
        let run = Range::new(rig.va(0) + 0x3000, 0x2000);

        // First push: new bytes, so the filter lets them through.
        let x = pattern(4, 0x2000);
        rig.bytes.patch(p0, 0x3000, &x);
        rig.engine.record(run, Producer::Hle);
        let r = rig.release(&[&list]);
        assert_eq!(r.counters.pushed_bytes, 0x2000);
        assert_eq!(r.counters.unchanged_bytes, 0);
        same(
            &rig.pool_read(rig.va(0) + 0x3000, 0x2000),
            &x,
            "first push landed",
        );

        // The card's copy changes behind the engine's back; the same bytes
        // written again must not be pushed, so the card keeps its own.
        rig.pool_put(rig.va(0) + 0x3000, &vec![0xAA; 0x2000]);
        rig.engine.record(run, Producer::Hle);
        let r = rig.release(&[&list]);
        assert_eq!(r.counters.pushed_bytes, 0, "unchanged units were pushed");
        assert_eq!(r.counters.unchanged_bytes, 0x2000);
        same(
            &rig.pool_read(rig.va(0) + 0x3000, 0x2000),
            &vec![0xAA; 0x2000],
            "the card's bytes after a dropped push",
        );

        // One byte of the run differs: the whole run goes (and counts as pushed).
        let mut y = x.clone();
        y[0x1010] ^= 0xFF;
        rig.bytes.patch(p0, 0x3000, &y);
        rig.engine.record(run, Producer::Hle);
        let r = rig.release(&[&list]);
        assert_eq!(r.counters.pushed_bytes, 0x2000);
        assert_eq!(r.counters.unchanged_bytes, 0);
        same(
            &rig.pool_read(rig.va(0) + 0x3000, 0x2000),
            &y,
            "a run with one changed unit is pushed whole",
        );
        rig.finish();
    }

    // ---- 4: arm before any byte is read --------------------------------------

    #[test]
    #[ignore = "WP-M9: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_arm_comes_before_any_byte_is_read() {
        let Some(k) = Kit::for_test() else { return };
        let rig = Rig::new(k, 3, RING, true);
        let p0 = rig.page_at(0, 0, 5);
        let list = recorded(&[Range::new(rig.va(0), 0x40)], &[]);

        // A release that fills a newly backed page.
        rig.events.take();
        let prep = rig.before(&[&list]);
        let evs = rig.events.take();
        let first_protect = evs.iter().find(|(_, e)| matches!(e, Ev::Protect(_)));
        let first_read = evs.iter().find(|(_, e)| matches!(e, Ev::Read(_)));
        let (Some((protect_at, protect)), Some((read_at, _))) = (first_protect, first_read) else {
            panic!("expected an arm and a read of the page's bytes: {evs:?}");
        };
        assert!(protect_at < read_at, "a byte was read before arm: {evs:?}");
        let Ev::Protect(ops) = protect else {
            unreachable!()
        };
        assert!(
            ops.iter()
                .any(|o| o.page == p0 && o.to == Protect::WriteGuard),
            "arm write-guards the newly backed page: {ops:?}"
        );
        rig.submit(&prep);
        rig.after(prep, &[&list]);
        rig.events.take();

        // A release that pushes a CPU write.
        rig.bytes.patch(p0, 0x40, &pattern(6, 0x80));
        rig.engine
            .record(Range::new(rig.va(0) + 0x40, 0x80), Producer::Hle);
        let prep = rig.before(&[&list]);
        let evs = rig.events.take();
        assert!(
            evs.iter().any(|(_, e)| matches!(e, Ev::Read(_))),
            "the push reads the page's bytes: {evs:?}"
        );
        assert!(
            matches!(evs.first(), Some((_, Ev::Protect(_)))),
            "arm is the first thing: {evs:?}"
        );
        rig.submit(&prep);
        rig.after(prep, &[&list]);
        rig.finish();
    }

    // ---- 5: after: claims and the retire queue --------------------------------

    #[test]
    #[ignore = "WP-M9: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_after_claims_the_lists_gpu_writes_at_the_epoch() {
        let Some(k) = Kit::for_test() else { return };
        let rig = Rig::new(k, 4, RING, true);
        let (p0, p1, p2) = (
            rig.page_at(0, 0, 1),
            rig.page_at(1, 1, 2),
            rig.page_at(2, 2, 3),
        );
        // Two lists that write (one page each); a third only names a page.
        let a = recorded(
            &[Range::new(rig.va(0), 0x40)],
            &[Range::new(rig.va(0) + 0x10, 0x20)],
        );
        let b = recorded(&[], &[Range::new(rig.va(1), 0x40)]);
        let c = recorded(&[Range::new(rig.va(2), 0x40)], &[]);
        let lists = [&a, &b, &c];

        let prep = rig.before(&lists);
        for p in [p0, p1, p2] {
            assert_eq!(rig.engine.owners.owner(p), Owner::Cpu, "claimed in before");
        }
        rig.submit(&prep);
        let e = rig.after(prep, &lists);
        assert_eq!(rig.engine.owners.owner(p0), Owner::Gpu(e));
        assert_eq!(rig.engine.owners.owner(p1), Owner::Gpu(e));
        assert_eq!(
            rig.engine.owners.owner(p2),
            Owner::Cpu,
            "only written pages"
        );
        // Claimed pages are no-access through the protector.
        let evs = rig.events.take();
        for p in [p0, p1] {
            let last = evs
                .iter()
                .filter_map(|(_, e)| match e {
                    Ev::Protect(ops) => ops.iter().rev().find(|o| o.page == p),
                    Ev::Read(_) => None,
                })
                .next_back();
            assert_eq!(last.map(|o| o.to), Some(Protect::NoAccess), "{p:?}");
        }
        rig.finish();
    }

    #[test]
    #[ignore = "WP-M9: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_a_dropped_sections_backing_returns_to_the_pool_once_retire_reaches_the_epoch() {
        let Some(k) = Kit::for_test() else { return };
        let rig = Rig::new(k, 5, RING, false);
        let p0 = rig.page_at(0, 0, 7);
        let list = recorded(&[Range::new(rig.va(0), 0x40)], &[]);
        rig.release(&[&list]);
        let b = rig.engine.pages.backing(p0).expect("backed");

        // xmem frees the section; the next release carries its zero bind.
        rig.engine.drop_section(rig.section());
        let none = recorded(&[], &[]);
        let prep = rig.before(&[&none]);
        assert!(prep.binds_at.is_some(), "the zero bind needs a value");
        assert_eq!(prep.counters.binds, 1);
        rig.submit(&prep);
        assert_eq!(
            rig.pool_read(rig.va(0), 64),
            vec![0; 64],
            "the page's address is on the zero page again"
        );
        let e = rig.after(prep, &[&none]);
        assert!(rig.retire.pending() >= 1, "the backing waits in Retire");

        // The pool still holds the backing until every queue passes `e`.
        let probe = PhysPage {
            section: SectionId(900),
            page: 0,
        };
        let take = |rig: &Rig| {
            let mut pool = rig.pool.lock().unwrap_or_else(PoisonError::into_inner);
            let got = pool.back(&rig.k.dev, &[probe]).unwrap()[0].1;
            pool.reclaim(&[got]);
            got
        };
        let before_e = GpuEpoch([e.0[0] - 1, 0, 0]);
        rig.retire_through(before_e);
        assert_ne!(take(&rig), b, "reclaimed before its epoch passed");
        assert!(rig.retire_through(e) >= 1);
        assert_eq!(take(&rig), b, "reclaimed backings go out first");
        rig.finish();
    }

    // ---- 6: sections that are gone ----------------------------------------------

    #[test]
    #[ignore = "WP-M9: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_a_page_whose_section_is_gone_is_filled_with_zero_and_counted() {
        let Some(k) = Kit::for_test() else { return };
        let rig = Rig::new(k, 6, RING, false);

        // Make a dirty backing: a page of another section filled with bytes,
        // then its section dropped and its backing freed through Retire.
        let dirty = PhysPage {
            section: SectionId(500),
            page: 0,
        };
        rig.bytes.put(dirty, pattern(0xAB, PAGE as usize));
        rig.engine.map(rig.va(0), dirty);
        let list = recorded(&[Range::new(rig.va(0), 0x40)], &[]);
        rig.release(&[&list]);
        let dirty_backing = rig.engine.pages.backing(dirty).expect("backed");
        rig.engine.drop_section(SectionId(500));
        let none = recorded(&[], &[]);
        let r = rig.release(&[&none]);
        rig.retire_through(r.epoch);

        // A page whose section has no bytes: it gets that backing and a zero fill.
        let gone = rig.phys(0); // never given bytes
        rig.engine.map(rig.va(4), gone);
        let list = recorded(&[Range::new(rig.va(4), 0x40)], &[]);
        let r = rig.release(&[&list]);
        assert_eq!(
            rig.engine.pages.backing(gone),
            Some(dirty_backing),
            "the pool should hand out the freed (dirty) backing first"
        );
        assert_eq!(r.counters.backed_pages, 1);
        assert_eq!(r.counters.gone_pages, 1);
        same(
            &rig.pool_read(rig.va(4), PAGE),
            &vec![0; PAGE as usize],
            "a gone page's fill",
        );

        // A push whose page's section went away since the write is skipped.
        let live = PhysPage {
            section: SectionId(501),
            page: 0,
        };
        let old = pattern(0xCD, PAGE as usize);
        rig.bytes.put(live, old.clone());
        rig.engine.map(rig.va(8), live);
        let list = recorded(&[Range::new(rig.va(8), 0x40)], &[]);
        rig.release(&[&list]);
        rig.bytes.gone(SectionId(501));
        rig.engine
            .record(Range::new(rig.va(8) + 0x500, 0x100), Producer::Hle);
        let r = rig.release(&[&list]);
        assert_eq!(r.counters.gone_pages, 1);
        assert_eq!(r.counters.pushed_bytes, 0);
        same(
            &rig.pool_read(rig.va(8), PAGE),
            &old,
            "the card's bytes after a skipped push",
        );
        rig.finish();
    }

    // ---- 7: a ring too small ------------------------------------------------------

    #[test]
    #[ignore = "WP-M9: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_a_ring_too_small_overflows_into_a_one_off_buffer() {
        let Some(k) = Kit::for_test() else { return };
        // One 1 MiB slab, all but 32 KiB of it held (uncommitted): the release's
        // three pages (192 KiB) cannot all go through the ring, however it
        // splits its takes, and each take is within a slab (so `Exhausted`).
        let rig = Rig::new(k, 7, (1 << 20, 1), false);
        let hog = rig
            .staging
            .take(Direction::Up, (1 << 20) - 0x8000, 1)
            .unwrap();
        let wants: Vec<Vec<u8>> = (0..3u8).map(|i| pattern(10 + i, PAGE as usize)).collect();
        for i in 0..3u32 {
            rig.page_at(u64::from(i), i, 10 + i as u8);
        }
        let list = recorded(&[Range::new(rig.va(0), 3 * PAGE)], &[]);

        let prep = rig.before(&[&list]);
        assert_eq!(prep.counters.backed_pages, 3);
        assert!(prep.counters.overflow_bytes > 0, "{:?}", prep.counters);
        rig.submit(&prep);
        for (i, want) in wants.iter().enumerate() {
            same(
                &rig.pool_read(rig.va(i as u64), PAGE),
                want,
                &format!("page {i}"),
            );
        }
        let e = rig.after(prep, &[&list]);
        // The one-off buffer is freed through Retire at the release epoch.
        assert!(rig.retire.pending() >= 1);
        assert_eq!(rig.retire_through(GpuEpoch([e.0[0] - 1, 0, 0])), 0);
        assert!(rig.retire_through(e) >= 1);
        assert_eq!(rig.retire.pending(), 0);
        rig.staging.cancel(&[hog.ticket]);
        rig.finish();
    }

    // ---- 8: textures ---------------------------------------------------------------

    #[test]
    #[ignore = "WP-M9: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_dirty_textures_come_through_from_the_plan() {
        let Some(k) = Kit::for_test() else { return };
        let rig = Rig::new(k, 8, RING, false);
        let p0 = rig.page_at(0, 0, 8);
        let list = recorded(&[Range::new(rig.va(0), 0x40)], &[]);
        rig.release(&[&list]);

        // One texture over the bytes about to be written, one elsewhere.
        rig.engine
            .textures
            .watch(TextureId(7), Range::new(rig.va(0) + 0x1000, 0x4000));
        rig.engine
            .textures
            .watch(TextureId(8), Range::new(rig.va(0) + 0x8000, 0x1000));
        rig.bytes.patch(p0, 0x2000, &pattern(9, 0x100));
        let written = Range::new(rig.va(0) + 0x2000, 0x100);
        rig.engine.record(written, Producer::Hle);

        let prep = rig.before(&[&list]);
        let hit: Vec<_> = prep
            .dirty_textures
            .iter()
            .filter(|(t, _)| *t == TextureId(7))
            .collect();
        assert_eq!(hit.len(), 1, "{:?}", prep.dirty_textures);
        assert!(
            hit[0].1.start <= written.start && hit[0].1.end >= written.end,
            "{:?} does not cover {written:?}",
            hit[0].1
        );
        assert!(
            prep.dirty_textures.iter().all(|(t, _)| *t != TextureId(8)),
            "a texture the write did not touch: {:?}",
            prep.dirty_textures
        );
        rig.submit(&prep);
        rig.after(prep, &[&list]);
        rig.finish();
    }
}
