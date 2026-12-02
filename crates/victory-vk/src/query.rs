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
    use ash::vk;

    use super::{QueryHeap, QueryKind};
    use crate::testkit::Kit;

    #[test]
    #[ignore = "WP-18: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_timestamps_resolve_increasing() {
        let Some(k) = Kit::for_test() else { return };
        let d = &k.dev;
        let heap = QueryHeap::new(d, QueryKind::Timestamp, 8).unwrap();
        assert_eq!((heap.kind, heap.count), (QueryKind::Timestamp, 8));
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let out = d
            .buffer(256, vk::BufferUsageFlags::TRANSFER_DST, host)
            .unwrap();
        let scratch = d
            .buffer(
                16 << 20,
                vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .unwrap();
        d.once(|cb| {
            heap.record_reset(d, cb, 0, 8);
            for i in 0..4u32 {
                // SAFETY: recording; the pool lives and query i was reset.
                unsafe {
                    d.device.cmd_write_timestamp2(
                        cb,
                        vk::PipelineStageFlags2::ALL_COMMANDS,
                        heap.pool,
                        i,
                    );
                    // Some work between stamps.
                    d.device.cmd_fill_buffer(cb, scratch.buffer, 0, 16 << 20, i);
                }
                d.barrier(cb);
            }
            // Resolved at offset 16 of the buffer (not 0): the offset is honoured.
            heap.record_resolve(d, cb, 0, 4, (out.buffer, 16));
            d.host_read_barrier(cb);
        })
        .unwrap();
        // SAFETY: mapped, 256 bytes; u64 aligned.
        let v = unsafe { std::slice::from_raw_parts(out.mapped.add(16) as *const u64, 4) }.to_vec();
        assert!(v[0] > 0, "{v:?}");
        assert!(v.windows(2).all(|w| w[1] >= w[0]), "not increasing: {v:?}");
        // 16 MiB fills take some ticks; the stamps are not all equal.
        assert!(v[3] > v[0], "{v:?}");
        // SAFETY: mapped; bytes 0..16 were never written.
        let head = unsafe { std::slice::from_raw_parts(out.mapped, 16) };
        assert!(head.iter().all(|&b| b == 0), "wrote before the offset");
        assert!(QueryHeap::period_ns(d) > 0.0);
        // The other kinds can be made.
        for kind in [
            QueryKind::Occlusion,
            QueryKind::BinaryOcclusion,
            QueryKind::PipelineStatistics,
        ] {
            QueryHeap::new(d, kind, 4).unwrap().destroy(d);
        }
        heap.destroy(d);
        d.free(&out);
        d.free(&scratch);
        k.vvl_check().unwrap();
    }
}
