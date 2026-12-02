//! Queries: timestamps (`SIGNAL_TIMES`, `FRAME_LOG`, the bench's card
//! times), occlusion and pipeline statistics, resolved into title memory
//! where the title asks (`resolve_queries`).
//!
//! Pipeline statistics are reordered into D3D12's field order (a raw
//! `vkCmdCopyQueryPoolResults` would not match). Package: WP-18.

use ash::vk;

use crate::device::Device;
use crate::error::Result;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueryKind {
    Timestamp,
    Occlusion,
    BinaryOcclusion,
    PipelineStatistics,
}

pub struct QueryHeap {
    pub pool: vk::QueryPool,
    pub kind: QueryKind,
    pub count: u32,
}

impl QueryHeap {
    pub fn new(dev: &Device, kind: QueryKind, count: u32) -> Result<QueryHeap> {
        todo!("WP-18")
    }

    /// Records resetting `count` queries from `first` (before reuse).
    pub fn record_reset(&self, dev: &Device, cb: vk::CommandBuffer, first: u32, count: u32) {
        todo!("WP-18")
    }

    /// Records copying `count` results from `first` into `dst` (buffer,
    /// offset) as the title's D3D12 layout (u64 each; statistics in D3D12
    /// order).
    pub fn record_resolve(
        &self,
        dev: &Device,
        cb: vk::CommandBuffer,
        first: u32,
        count: u32,
        dst: (vk::Buffer, u64),
    ) {
        todo!("WP-18")
    }

    /// Nanoseconds per timestamp tick.
    pub fn period_ns(dev: &Device) -> f64 {
        f64::from(dev.props.limits.timestamp_period)
    }

    pub fn destroy(self, dev: &Device) {
        todo!("WP-18")
    }
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "WP-18: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_timestamps_resolve_increasing() {
        todo!("WP-18")
    }
}
