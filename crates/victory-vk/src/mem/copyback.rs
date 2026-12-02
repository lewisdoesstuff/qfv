//! S9: the engine's `CopyBackExec`. Package: WP-M9 (owner vk-mem since the
//! 12-02 rebalance; vk-lead reviews). Called on the faulting title thread
//! (`Engine::on_touch`'s fetch) or by a CPU reader, which blocks until the
//! bytes land:
//!
//! 1. one card item through [`SubmitHandle::run_item`] on the graphics
//!    queue after `plan.after` (clamped by submit to what is already handed
//!    to Vulkan: held title work hasn't pushed yet, so a copy-back never
//!    waits behind it; submit moves the item to the transfer queue if
//!    graphics has held work): first the `plan.push_first` runs (their
//!    bytes read now through `engine.with_page_bytes` into the up ring and
//!    copied to the page's backing), then each `plan.fetch` page copied
//!    from the pool (one of its pool addresses, `engine.pages.aliases`)
//!    into the down ring;
//! 2. [`SubmitHandle::wait_epoch`] on the item's epoch;
//! 3. the bytes written into the page through `engine.with_page_bytes`
//!    (xmem's own section view: never the title's views, which are
//!    no-access);
//! 4. the ring tickets committed at the epoch (already passed).
//!
//! It does **not** call `finish_cpu_acquire`: `Engine::on_touch`'s fetch
//! does that after `copy_back` returns, and a CPU reader through
//! `Engine::acquire_for_cpu` does it itself. A failure (device lost, a
//! ring that can't take a page) returns false; the engine reports it.

use std::sync::Arc;

use ash::vk;
use victory_mem::PAGE;

use crate::mem::sparse::{POOL_BASE, POOL_SIZE};
use crate::mem::staging::{Direction, StagingRing, Ticket};
use crate::submit::{QueueKind, SubmitHandle};

/// Ring pieces start on this boundary (as the release's).
const ALIGN: u64 = 16;

/// How long the title thread waits for the card. The threads waiting on its
/// fetch give up after 10 s (`Engine`'s `FETCH_WAIT`), so this is shorter:
/// the fetcher reports the failure first.
const WAIT_NS: u64 = 8_000_000_000;

pub struct CopyBack {
    submit: SubmitHandle,
    staging: Arc<StagingRing>,
    engine: Arc<victory_mem::Engine>,
    /// The sparse pool's buffer (title address − `POOL_BASE` is the offset).
    pool: vk::Buffer,
}

/// One buffer-to-buffer copy of the item.
#[derive(Clone, Copy)]
struct Op {
    src: vk::Buffer,
    src_offset: u64,
    dst: vk::Buffer,
    dst_offset: u64,
    len: u64,
}

/// The pool offset of `phys`'s first address in the pool window, if it has one.
fn pool_offset(engine: &victory_mem::Engine, phys: victory_mem::PhysPage) -> Option<u64> {
    engine
        .pages
        .aliases(phys)
        .into_iter()
        .find(|va| (POOL_BASE..POOL_BASE + POOL_SIZE).contains(va))
        .map(|va| va - POOL_BASE)
}

/// One memory dependency between the item's steps.
fn barrier(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    src: (vk::PipelineStageFlags2, vk::AccessFlags2),
    dst: (vk::PipelineStageFlags2, vk::AccessFlags2),
) {
    let mb = [vk::MemoryBarrier2::default()
        .src_stage_mask(src.0)
        .src_access_mask(src.1)
        .dst_stage_mask(dst.0)
        .dst_access_mask(dst.1)];
    // SAFETY: `cb` is recording.
    unsafe { dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb)) };
}

/// Records `ops`, one `vkCmdCopyBuffer` per run of the same buffer pair.
fn record_ops(dev: &ash::Device, cb: vk::CommandBuffer, ops: &[Op]) {
    let mut i = 0;
    while i < ops.len() {
        let (src, dst) = (ops[i].src, ops[i].dst);
        let mut regions = Vec::new();
        while i < ops.len() && ops[i].src == src && ops[i].dst == dst {
            regions.push(vk::BufferCopy {
                src_offset: ops[i].src_offset,
                dst_offset: ops[i].dst_offset,
                size: ops[i].len,
            });
            i += 1;
        }
        // SAFETY: `cb` is recording; the buffers live until the item's epoch
        // passes (the pool for good, the ring pieces through their tickets).
        unsafe { dev.cmd_copy_buffer(cb, src, dst, &regions) };
    }
}

impl CopyBack {
    pub fn new(
        submit: SubmitHandle,
        staging: Arc<StagingRing>,
        engine: Arc<victory_mem::Engine>,
        pool: vk::Buffer,
    ) -> CopyBack {
        CopyBack {
            submit,
            staging,
            engine,
            pool,
        }
    }
}

impl victory_mem::guard::CopyBackExec for CopyBack {
    fn copy_back(&self, plan: &victory_mem::own::CopyBackPlan) -> bool {
        if plan.fetch.is_empty() {
            return true;
        }
        let engine = &*self.engine;
        let ring = &*self.staging;

        // Where each page's backing is in the pool window. A page nothing
        // names there can't be copied from (or pushed to).
        let mut homes: Vec<(victory_mem::PhysPage, u64)> = Vec::with_capacity(plan.fetch.len());
        for &p in &plan.fetch {
            match pool_offset(engine, p) {
                Some(o) => homes.push((p, o)),
                None => return false,
            }
        }
        homes.sort_unstable_by_key(|h| h.0);
        let home = |p: victory_mem::PhysPage| {
            homes
                .binary_search_by_key(&p, |h| h.0)
                .ok()
                .map(|i| homes[i].1)
        };

        // The ring pieces of the whole item first: up for each push run, down
        // for each fetched page. A ring that can't take them fails the
        // copy-back: nothing is deferred (the card would read stale bytes).
        let mut tickets: Vec<Ticket> = Vec::new();
        let mut pushes: Vec<(victory_mem::PhysRange, u64, crate::mem::staging::Staged)> =
            Vec::new();
        for &(run, _) in &plan.push_first {
            if run.len == 0 {
                continue;
            }
            let at = home(run.page);
            let fits = u64::from(run.offset) + u64::from(run.len) <= PAGE;
            let (Some(at), true) = (at, fits) else {
                ring.cancel(&tickets);
                return false;
            };
            match ring.take(Direction::Up, u64::from(run.len), ALIGN) {
                Ok(s) => {
                    tickets.push(s.ticket);
                    pushes.push((run, at + u64::from(run.offset), s));
                }
                Err(_) => {
                    ring.cancel(&tickets);
                    return false;
                }
            }
        }
        let mut downs: Vec<(u64, crate::mem::staging::Staged)> =
            Vec::with_capacity(plan.fetch.len());
        for &p in &plan.fetch {
            let at = home(p).expect("listed page");
            match ring.take(Direction::Down, PAGE, ALIGN) {
                Ok(s) => {
                    tickets.push(s.ticket);
                    downs.push((at, s));
                }
                Err(_) => {
                    ring.cancel(&tickets);
                    return false;
                }
            }
        }

        // The push runs' current bytes into the up pieces: the one read of
        // title bytes, with no lock held, and nothing else in the callback.
        let mut copied = vec![false; pushes.len()];
        if !pushes.is_empty() {
            let mut pages: Vec<victory_mem::PhysPage> = pushes.iter().map(|p| p.0.page).collect();
            pages.sort_unstable();
            pages.dedup();
            engine.with_page_bytes(&pages, &mut |ptrs| {
                for (i, (run, _, s)) in pushes.iter().enumerate() {
                    let k = pages.binary_search(&run.page).expect("listed page");
                    if let Some(p) = ptrs[k] {
                        // SAFETY: `PAGE` readable bytes from `p` for the length
                        // of this call, `offset + len <= PAGE` was checked, and
                        // `s.ptr` has `len` writable bytes (a ring piece we
                        // alone hold); the two never overlap.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                p.as_ptr().add(run.offset as usize),
                                s.ptr,
                                run.len as usize,
                            )
                        };
                        copied[i] = true;
                    }
                }
            });
        }
        // A run whose section is gone has nothing to push (its fetch page is
        // skipped below as well).
        let ups: Vec<Op> = pushes
            .iter()
            .zip(&copied)
            .filter(|(_, c)| **c)
            .map(|((run, dst, s), _)| Op {
                src: s.buffer,
                src_offset: s.offset,
                dst: self.pool,
                dst_offset: *dst,
                len: u64::from(run.len),
            })
            .collect();
        let fetches: Vec<Op> = downs
            .iter()
            .map(|(at, s)| Op {
                src: self.pool,
                src_offset: *at,
                dst: s.buffer,
                dst_offset: s.offset,
                len: PAGE,
            })
            .collect();

        // One item on graphics: the pushes, then the pages back.
        let transfer = vk::PipelineStageFlags2::ALL_TRANSFER;
        let mut record = |dev: &ash::Device, cb: vk::CommandBuffer| {
            barrier(
                dev,
                cb,
                (
                    vk::PipelineStageFlags2::ALL_COMMANDS,
                    vk::AccessFlags2::MEMORY_WRITE,
                ),
                (
                    transfer,
                    vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE,
                ),
            );
            if !ups.is_empty() {
                record_ops(dev, cb, &ups);
                // The pushed bytes are in the pool before they are read back.
                barrier(
                    dev,
                    cb,
                    (transfer, vk::AccessFlags2::TRANSFER_WRITE),
                    (transfer, vk::AccessFlags2::TRANSFER_READ),
                );
            }
            record_ops(dev, cb, &fetches);
            barrier(
                dev,
                cb,
                (transfer, vk::AccessFlags2::TRANSFER_WRITE),
                (vk::PipelineStageFlags2::HOST, vk::AccessFlags2::HOST_READ),
            );
        };
        let epoch = match self
            .submit
            .run_item(QueueKind::Graphics, plan.after, &mut record)
        {
            Ok(e) => e,
            Err(_) => {
                // Never submitted: the pieces are free.
                ring.cancel(&tickets);
                return false;
            }
        };
        // No lock is held across the wait: this is a faulting title thread.
        if !matches!(self.submit.wait_epoch(epoch, WAIT_NS), Ok(true)) {
            // Submitted: the card may still use the pieces.
            ring.commit(&tickets, epoch);
            return false;
        }

        // The card's bytes into the pages, through xmem's own section views.
        engine.with_page_bytes(&plan.fetch, &mut |ptrs| {
            for (p, (_, s)) in ptrs.iter().zip(&downs) {
                if let Some(p) = *p {
                    // SAFETY: `PAGE` writable bytes at `p` for this call; `s.ptr`
                    // has `PAGE` bytes the card finished writing (the epoch
                    // passed, the item ended in a host-read barrier); distinct
                    // allocations.
                    unsafe { std::ptr::copy_nonoverlapping(s.ptr, p.as_ptr(), PAGE as usize) };
                }
            }
        });
        ring.commit(&tickets, epoch);
        true
    }
}

/// Tests for [`CopyBack`], on the release tests' rig
/// (`mem::release::tests::Rig`: the engine, fake title bytes, ring and the one
/// shared sparse pool).
///
/// A `SubmitHandle` comes only from `Submitter::new(..).handle()`.
///
/// The page is claimed with `engine.end_submission(.., GpuEpoch::default())`
/// and not through `MemRelease::after`: `run_item` clamps `after` to what the
/// *submitter's* timelines have handed out, and the rig's epochs are not theirs.
#[cfg(test)]
mod tests {
    use victory_mem::guard::CopyBackExec;
    use victory_mem::{GpuEpoch, Owner, PAGE, PhysRange, Range};

    use super::*;
    use crate::list::{CmdArenaPool, ValueWriter};
    use crate::mem::release::MemRelease;
    use crate::mem::release::tests::{RING, Rig, pattern, recorded, same};
    use crate::submit::{DevRef, FenceSlab, SubmitDeps, Submitter};
    use crate::sync::Prelude;
    use crate::testkit::Kit;

    /// A rig, the submitter over it (its own `MemRelease` on the rig's
    /// engine, ring and pool) and the copy-back on the submitter's handle.
    /// `read` only matters for value waits (false counts as met).
    fn setup(k: &'static Kit, slot: u64) -> (Rig, Submitter, CopyBack) {
        let rig = Rig::new(k, slot, RING, false);
        let deps = SubmitDeps {
            mem: Some(MemRelease::new(
                rig.engine.clone(),
                rig.staging.clone(),
                rig.pool.clone(),
            )),
            prelude: Arc::new(Prelude::default()),
            arenas: Arc::new(CmdArenaPool::new(&k.dev)),
            writer: Arc::new(ValueWriter::new(&k.dev).unwrap()),
            slab: Arc::new(FenceSlab::new(&k.dev, 16).unwrap()),
            read: Box::new(|_, _| false),
            on_release: None,
        };
        let sub = Submitter::new(DevRef::Static(&k.dev), deps).unwrap();
        let cb = CopyBack::new(
            sub.handle(),
            rig.staging.clone(),
            rig.engine.clone(),
            rig.pool_buffer(),
        );
        (rig, sub, cb)
    }

    fn teardown(k: &Kit, rig: Rig, sub: Submitter, cb: CopyBack) {
        drop(cb);
        sub.destroy(&k.dev);
        rig.finish();
    }

    /// Backs page 0 at `va(0)` with `old` as its title bytes, then has the
    /// card write `card` over its backing and claims the page.
    fn card_owned_page(rig: &Rig, old: u8, card: &[u8]) -> victory_mem::PhysPage {
        let p0 = rig.page_at(0, 0, old);
        let list = recorded(&[Range::new(rig.va(0), 0x40)], &[]);
        rig.release(&[&list]);
        rig.pool_put(rig.va(0), card);
        rig.engine
            .end_submission(&[Range::new(rig.va(0), 0x40)], GpuEpoch::default());
        assert!(matches!(rig.engine.owners.owner(p0), Owner::Gpu(_)));
        p0
    }

    #[test]
    fn vk_gpu_a_copy_back_lands_the_cards_bytes_in_the_page() {
        let Some(k) = Kit::for_test() else { return };
        let (rig, sub, cb) = setup(k, 10);
        let card = pattern(2, PAGE as usize);
        let p0 = card_owned_page(&rig, 1, &card);
        // The title's bytes are stale until the copy-back.
        assert_eq!(
            rig.bytes.get(p0, 0, PAGE as usize),
            pattern(1, PAGE as usize)
        );

        let plan = rig
            .engine
            .acquire_for_cpu(Range::new(rig.va(0) + 0x10, 4), false);
        assert_eq!(plan.fetch, vec![p0]);
        assert!(cb.copy_back(&plan), "copy_back failed");
        same(
            &rig.bytes.get(p0, 0, PAGE as usize),
            &card,
            "the page after the copy-back",
        );
        // The ring tickets (up and down) were committed: recycled by any epoch.
        rig.staging.recycle(GpuEpoch([u64::MAX; 3]));
        let c = rig.staging.counts();
        assert_eq!((c[0].0, c[1].0), (0, 0), "tickets left uncommitted");
        rig.engine.owners.finish_cpu_acquire(&plan.fetch);
        teardown(k, rig, sub, cb);
    }

    #[test]
    fn vk_gpu_push_first_runs_reach_the_card_before_the_fetch_is_read() {
        let Some(k) = Kit::for_test() else { return };
        let (rig, sub, cb) = setup(k, 11);
        let card = pattern(2, PAGE as usize);
        let p0 = card_owned_page(&rig, 1, &card);

        // The CPU wrote [0x100, 0x110) after the claim: logged, not yet pushed.
        let y = pattern(3, 0x10);
        rig.bytes.patch(p0, 0x100, &y);
        rig.engine.record(
            Range::new(rig.va(0) + 0x100, 0x10),
            victory_mem::Producer::Hle,
        );
        let plan = rig
            .engine
            .acquire_for_cpu(Range::new(rig.va(0) + 0x10, 4), false);
        let run = PhysRange {
            page: p0,
            offset: 0x100,
            len: 0x10,
        };
        assert_eq!(plan.push_first, vec![(run, true)]);

        assert!(cb.copy_back(&plan), "copy_back failed");
        // The run went to the card first (its bytes are the CPU's), then the
        // whole page came back: the card's bytes everywhere else.
        let mut want = card.clone();
        want[0x100..0x110].copy_from_slice(&y);
        same(
            &rig.bytes.get(p0, 0, PAGE as usize),
            &want,
            "the page after the copy-back",
        );
        rig.engine.owners.finish_cpu_acquire(&plan.fetch);
        teardown(k, rig, sub, cb);
    }

    /// WP-M11 (Neon 3.2): an inexact run (a guard-logged write the engine
    /// can't vouch for) must never go over a card-owned page's bytes
    /// (run 498); `push_first` carries it with `exact == false`.
    #[test]
    fn vk_gpu_an_inexact_push_first_run_is_not_pushed_over_the_cards_bytes() {
        let Some(k) = Kit::for_test() else { return };
        let (rig, sub, cb) = setup(k, 14);
        let card = pattern(2, PAGE as usize);
        let p0 = card_owned_page(&rig, 1, &card);
        // The title's bytes differ at [0x100, 0x110); the plan says that run
        // is inexact.
        rig.bytes.patch(p0, 0x100, &pattern(3, 0x10));
        let mut plan = rig
            .engine
            .acquire_for_cpu(Range::new(rig.va(0) + 0x10, 4), false);
        assert_eq!(plan.fetch, vec![p0]);
        plan.push_first = vec![(
            PhysRange {
                page: p0,
                offset: 0x100,
                len: 0x10,
            },
            false,
        )];
        assert!(cb.copy_back(&plan), "copy_back failed");
        // Not pushed: the card's bytes come back whole.
        same(
            &rig.bytes.get(p0, 0, PAGE as usize),
            &card,
            "the page after the copy-back",
        );
        rig.engine.owners.finish_cpu_acquire(&plan.fetch);
        teardown(k, rig, sub, cb);
    }

    /// A small deterministic generator (xorshift64) for the stress test.
    struct Xs(u64);

    impl Xs {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    /// Sets the flag when dropped, so a failed assertion in the driver still
    /// stops the churn thread (a scope waits for it).
    struct Stop<'a>(&'a std::sync::atomic::AtomicBool);

    impl Drop for Stop<'_> {
        fn drop(&mut self) {
            self.0.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// WP-M11 (Neon top 4, the pool-VA race): one thread maps, remaps (to a
    /// never-backed page, which binds the address to the zero page) and
    /// unmaps aliases of four pages through the engine without stopping,
    /// while this thread writes into the pages, releases, and every few
    /// rounds copies a page back. Each page also has a permanent alias, kept
    /// *above* the churned addresses so a first-alias lookup lands on a
    /// churned one. At the end: the zero page reads zero wherever it shows,
    /// and every page's bytes are at every address it is mapped at. The run
    /// lasts `VK_STRESS_SECS` seconds (default 3); it prints its counts.
    #[test]
    fn vk_gpu_stress_alias_churn_while_releases_and_copy_backs_run() {
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
        use std::time::{Duration, Instant};

        const PAGES: u32 = 4;
        const CHURN: u64 = 16;
        let Some(k) = Kit::for_test() else { return };
        let (rig, sub, cb) = setup(k, 20);
        let secs: u64 = std::env::var("VK_STRESS_SECS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(3);
        let perm = |j: u32| rig.va(70 + u64::from(j));
        let vas: Vec<u64> = (0..CHURN).map(|i| rig.va(i)).collect();
        let pages: Vec<victory_mem::PhysPage> = (0..PAGES)
            .map(|j| rig.page_at(70 + u64::from(j), j, 10 + j as u8))
            .collect();
        // Never named: no backing, so mapping it binds an address to zero.
        let nothing = rig.phys(60);
        let names: Vec<Range> = (0..PAGES).map(|j| Range::new(perm(j), 0x40)).collect();
        let list = recorded(&names, &[]);
        let all = GpuEpoch([u64::MAX; 3]);

        let stop = AtomicBool::new(false);
        let churned = AtomicU64::new(0);
        let (mut releases, mut copy_backs) = (0u64, 0u64);
        std::thread::scope(|s| {
            let engine = rig.engine.clone();
            let (vas, pages) = (&vas, &pages);
            let (stop, churned) = (&stop, &churned);
            s.spawn(move || {
                let mut r = Xs(0x9E37_79B9_7F4A_7C15);
                while !stop.load(Relaxed) {
                    let va = vas[(r.next() % CHURN) as usize];
                    match r.next() % 3 {
                        0 => {
                            engine.map(va, pages[(r.next() % u64::from(PAGES)) as usize]);
                        }
                        1 => {
                            engine.map(va, nothing);
                        }
                        _ => {
                            engine.unmap(va);
                        }
                    }
                    churned.fetch_add(1, Relaxed);
                }
            });
            let _stop = Stop(stop);
            let mut r = Xs(0x1234_5678_9ABC_DEF1);
            let t0 = Instant::now();
            while t0.elapsed() < Duration::from_secs(secs) {
                let j = (r.next() % u64::from(PAGES)) as u32;
                let off = ((r.next() % 0xF00) & !15) as usize;
                let len = (16 + (r.next() % 0x100) & !15) as usize;
                rig.bytes
                    .patch(pages[j as usize], off, &pattern((releases % 250) as u8, len));
                rig.engine.record(
                    Range::new(perm(j) + off as u64, len as u64),
                    victory_mem::Producer::Hle,
                );
                let done = rig.release(&[&list]);
                rig.staging.recycle(all);
                rig.retire_through(done.epoch);
                releases += 1;
                if releases % 8 == 7 {
                    let at = Range::new(perm(j) + 0x10, 4);
                    rig.engine.end_submission(&[at], GpuEpoch::default());
                    let plan = rig.engine.acquire_for_cpu(at, false);
                    assert_eq!(plan.fetch, vec![pages[j as usize]], "round {releases}");
                    assert!(cb.copy_back(&plan), "copy_back failed in round {releases}");
                    rig.engine.owners.finish_cpu_acquire(&plan.fetch);
                    same(
                        &rig.bytes.get(pages[j as usize], 0, PAGE as usize),
                        &rig.pool_read(perm(j), PAGE),
                        &format!("page {j} after a copy-back in round {releases}"),
                    );
                    rig.staging.recycle(all);
                    copy_backs += 1;
                }
            }
        });
        eprintln!(
            "stress: {releases} releases, {copy_backs} copy-backs, {} alias changes in {secs} s",
            churned.load(Relaxed)
        );

        // The churn has stopped: carry every queued bind out.
        let none = recorded(&[], &[]);
        for _ in 0..2 {
            let done = rig.release(&[&none]);
            rig.retire_through(done.epoch);
        }
        for (j, &p) in pages.iter().enumerate() {
            let want = rig.bytes.get(p, 0, PAGE as usize);
            for va in rig.engine.pages.aliases(p) {
                same(
                    &rig.pool_read(va, PAGE),
                    &want,
                    &format!("page {j} at its alias {va:#x}"),
                );
            }
        }
        let zero = vec![0; PAGE as usize];
        for &va in &vas {
            if rig.engine.pages.phys_at(va) == Some(nothing) {
                same(
                    &rig.pool_read(va, PAGE),
                    &zero,
                    &format!("{va:#x}, mapped to a page with no backing"),
                );
            }
        }
        // Pre-touched pages nothing was ever bound at: the zero page itself.
        for i in [32, 96, 160] {
            same(&rig.pool_read(rig.va(i), PAGE), &zero, "the zero page");
        }
        teardown(k, rig, sub, cb);
    }

    #[test]
    fn vk_gpu_copy_back_leaves_the_page_fetching_for_its_caller_to_finish() {
        let Some(k) = Kit::for_test() else { return };
        let (rig, sub, cb) = setup(k, 12);
        let p0 = card_owned_page(&rig, 1, &pattern(2, PAGE as usize));
        let plan = rig.engine.acquire_for_cpu(Range::new(rig.va(0), 4), false);
        assert!(matches!(rig.engine.owners.owner(p0), Owner::Fetching(_)));

        assert!(cb.copy_back(&plan));
        // `Engine::on_touch`'s fetch (or the CPU reader) finishes the acquire.
        assert!(
            matches!(rig.engine.owners.owner(p0), Owner::Fetching(_)),
            "copy_back must not call finish_cpu_acquire"
        );
        rig.engine.owners.finish_cpu_acquire(&plan.fetch);
        assert_eq!(rig.engine.owners.owner(p0), Owner::Cpu);
        teardown(k, rig, sub, cb);
    }
}
