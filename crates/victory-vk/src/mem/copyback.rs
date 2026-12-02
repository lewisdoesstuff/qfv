//! S9: the engine's `CopyBackExec` (owner: vk-mem, rebalance 12-02;
//! vk-lead reviews). One card item on the graphics queue, ordered after
//! every submission that holds pushes for those pages: `push_first` runs,
//! then the fetch pages go into the down ring; wait for `after` and the
//! copy; write the bytes into title memory (one alias);
//! `finish_cpu_acquire`. Called on the faulting title thread, which blocks
//! until it lands. The queue side is [`SubmitHandle::run_item`] and
//! [`SubmitHandle::wait_epoch`] (vk-lead).

use std::sync::Arc;

use crate::mem::staging::StagingRing;
use crate::submit::SubmitHandle;

pub struct CopyBack {
    // (implementation: vk-mem)
}

impl CopyBack {
    pub fn new(submit: SubmitHandle, staging: Arc<StagingRing>) -> CopyBack {
        todo!("vk-mem")
    }
}

impl victory_mem::guard::CopyBackExec for CopyBack {
    fn copy_back(&self, plan: &victory_mem::own::CopyBackPlan) -> bool {
        todo!("vk-mem")
    }
}
