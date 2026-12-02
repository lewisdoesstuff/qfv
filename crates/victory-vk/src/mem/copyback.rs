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
