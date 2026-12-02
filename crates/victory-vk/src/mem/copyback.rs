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

use crate::mem::staging::StagingRing;
use crate::submit::SubmitHandle;

pub struct CopyBack {
    // (WP-M9)
}

impl CopyBack {
    pub fn new(
        submit: SubmitHandle,
        staging: Arc<StagingRing>,
        engine: Arc<victory_mem::Engine>,
        pool: vk::Buffer,
    ) -> CopyBack {
        todo!("WP-M9")
    }
}

impl victory_mem::guard::CopyBackExec for CopyBack {
    fn copy_back(&self, plan: &victory_mem::own::CopyBackPlan) -> bool {
        todo!("WP-M9")
    }
}

/// Tests for [`CopyBack`], on the release tests' rig
/// (`mem::release::tests::Rig`: the engine, fake title bytes, ring and the one
/// shared sparse pool).
///
/// A `SubmitHandle` comes only from `Submitter::new(..).handle()`, so these
/// need the submitter's deps to be buildable (`CmdArenaPool::new`, WP-09;
/// `FenceSlab::new`, vk-lead) and `SubmitHandle`'s bodies (vk-lead).
///
/// The page is claimed with `engine.end_submission(.., GpuEpoch::default())`
/// and not through `MemRelease::after`: `run_item` waits on the *submitter's*
/// timelines for `plan.after`, and the rig's epochs are not theirs.
#[cfg(test)]
mod tests {
    use victory_mem::guard::CopyBackExec;
    use victory_mem::{GpuEpoch, Owner, PAGE, PhysRange, Range};

    use super::*;
    use crate::list::{CmdArenaPool, ValueWriter};
    use crate::mem::release::MemRelease;
    use crate::mem::release::tests::{RING, Rig, pattern, recorded, same};
    use crate::submit::{FenceSlab, SubmitDeps, Submitter};
    use crate::sync::Prelude;
    use crate::testkit::Kit;

    /// A rig, the submitter over it (its own `MemRelease` on the rig's
    /// engine, ring and pool) and the copy-back on the submitter's handle.
    ///
    /// NOTE for vk-mem: `CopyBack::new` takes no `Device`, and
    /// `SubmitHandle::run_item` / `wait_epoch` take `&Device` (the recording
    /// callback gets only the command buffer, but `cmd_copy_buffer` needs the
    /// `ash::Device`). The tests build it as the signature says; the body
    /// needs a device from somewhere (a field on `SubmitHandle`, or a new
    /// `CopyBack::new` argument).
    fn setup(k: &'static Kit, slot: u64) -> (Rig, Submitter, CopyBack) {
        let rig = Rig::new(k, slot, RING, false);
        let deps = SubmitDeps {
            mem: MemRelease::new(rig.engine.clone(), rig.staging.clone(), rig.pool.clone()),
            prelude: Arc::new(Prelude::default()),
            arenas: Arc::new(CmdArenaPool::new(&k.dev)),
            writer: Arc::new(ValueWriter::new(&k.dev).unwrap()),
            slab: Arc::new(FenceSlab::new(&k.dev, 16).unwrap()),
        };
        let sub = Submitter::new(&k.dev, k.dev.queues, deps).unwrap();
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
    #[ignore = "WP-M9: not built yet; needs SubmitHandle bodies (vk_gpu; t3-OK)"]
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
    #[ignore = "WP-M9: not built yet; needs SubmitHandle bodies (vk_gpu; t3-OK)"]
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

    #[test]
    #[ignore = "WP-M9: not built yet; needs SubmitHandle bodies (vk_gpu; t3-OK)"]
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
