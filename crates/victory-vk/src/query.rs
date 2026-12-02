//! Queries: timestamps (`SIGNAL_TIMES`, `FRAME_LOG`, the bench's card
//! times), occlusion and pipeline statistics, resolved into title memory
//! where the title asks (`resolve_queries`).
//!
//! Pipeline statistics are reordered into D3D12's field order (a raw
//! `vkCmdCopyQueryPoolResults` would not match). Package: WP-18.

use ash::vk;

use crate::device::Device;
use crate::error::{Error, Result};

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

/// u64 fields in one pipeline-statistics result (D3D12's
/// `D3D12_QUERY_DATA_PIPELINE_STATISTICS`).
const STATS_FIELDS: u64 = 11;

impl QueryHeap {
    /// Creates a heap of `count` queries. Pipeline statistics need the
    /// `pipelineStatisticsQuery` and `tessellationShader` features: all eleven
    /// Vulkan bits are enabled so the results fill the eleven D3D12 slots.
    pub fn new(dev: &Device, kind: QueryKind, count: u32) -> Result<QueryHeap> {
        if count == 0 {
            return Err(Error::Other("query heap with 0 queries".into()));
        }
        let (query_type, stats) = match kind {
            QueryKind::Timestamp => (
                vk::QueryType::TIMESTAMP,
                vk::QueryPipelineStatisticFlags::empty(),
            ),
            QueryKind::Occlusion | QueryKind::BinaryOcclusion => (
                vk::QueryType::OCCLUSION,
                vk::QueryPipelineStatisticFlags::empty(),
            ),
            QueryKind::PipelineStatistics => {
                let f = &dev.feats.core.features;
                if f.pipeline_statistics_query == vk::FALSE || f.tessellation_shader == vk::FALSE {
                    return Err(Error::Unsupported(
                        "pipeline statistics (needs pipelineStatisticsQuery and tessellationShader)",
                    ));
                }
                (
                    vk::QueryType::PIPELINE_STATISTICS,
                    vk::QueryPipelineStatisticFlags::INPUT_ASSEMBLY_VERTICES
                        | vk::QueryPipelineStatisticFlags::INPUT_ASSEMBLY_PRIMITIVES
                        | vk::QueryPipelineStatisticFlags::VERTEX_SHADER_INVOCATIONS
                        | vk::QueryPipelineStatisticFlags::GEOMETRY_SHADER_INVOCATIONS
                        | vk::QueryPipelineStatisticFlags::GEOMETRY_SHADER_PRIMITIVES
                        | vk::QueryPipelineStatisticFlags::CLIPPING_INVOCATIONS
                        | vk::QueryPipelineStatisticFlags::CLIPPING_PRIMITIVES
                        | vk::QueryPipelineStatisticFlags::FRAGMENT_SHADER_INVOCATIONS
                        | vk::QueryPipelineStatisticFlags::TESSELLATION_CONTROL_SHADER_PATCHES
                        | vk::QueryPipelineStatisticFlags::TESSELLATION_EVALUATION_SHADER_INVOCATIONS
                        | vk::QueryPipelineStatisticFlags::COMPUTE_SHADER_INVOCATIONS,
                )
            }
        };
        let ci = vk::QueryPoolCreateInfo::default()
            .query_type(query_type)
            .query_count(count)
            .pipeline_statistics(stats);
        // SAFETY: valid create info on our device.
        let pool = unsafe { dev.device.create_query_pool(&ci, None) }
            .map_err(|r| Error::vk("create_query_pool", r))?;
        Ok(QueryHeap { pool, kind, count })
    }

    /// u64 fields per query in the result.
    fn fields(&self) -> u64 {
        if self.kind == QueryKind::PipelineStatistics {
            STATS_FIELDS
        } else {
            1
        }
    }

    /// Records making every query available with a result (a heap just
    /// made): all reset, then each ended with nothing counted (occlusion,
    /// statistics: 0) or written (timestamps). A resolve copies with
    /// `WAIT`, so a query the card never ran would otherwise hang it (a
    /// list that ended it was recorded but never executed). Outside a
    /// render pass.
    pub fn record_prime(&self, dev: &Device, cb: vk::CommandBuffer) {
        let d = &dev.device;
        // SAFETY: recording outside a render pass; the pool is ours and
        // every index is inside it; each begin is ended before the next.
        unsafe {
            d.cmd_reset_query_pool(cb, self.pool, 0, self.count);
            for i in 0..self.count {
                if self.kind == QueryKind::Timestamp {
                    d.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, self.pool, i);
                } else {
                    d.cmd_begin_query(cb, self.pool, i, vk::QueryControlFlags::empty());
                    d.cmd_end_query(cb, self.pool, i);
                }
            }
        }
    }

    /// Records resetting `count` queries from `first` (before reuse).
    pub fn record_reset(&self, dev: &Device, cb: vk::CommandBuffer, first: u32, count: u32) {
        debug_assert!(first + count <= self.count);
        // SAFETY: recording; the pool is ours and the range is inside it.
        unsafe { dev.device.cmd_reset_query_pool(cb, self.pool, first, count) };
    }

    /// Records copying `count` results from `first` into `dst` (buffer,
    /// offset) as the title's D3D12 layout (u64 each; statistics in D3D12
    /// order).
    ///
    /// Vulkan writes each query's statistics in ascending bit order, and the
    /// eleven bits we enable match D3D12's field order slot for slot: slot 8
    /// (TESSELLATION_CONTROL_SHADER_PATCHES) is HSInvocations and slot 9
    /// (TESSELLATION_EVALUATION_SHADER_INVOCATIONS) is DSInvocations, so one
    /// copy is the whole resolve. Occlusion and binary occlusion share
    /// `OCCLUSION`; the precision bit is the recorder's, at begin. The
    /// destination needs `count * 8 * fields` bytes at `dst.1`, with
    /// `TRANSFER_DST`.
    pub fn record_resolve(
        &self,
        dev: &Device,
        cb: vk::CommandBuffer,
        first: u32,
        count: u32,
        dst: (vk::Buffer, u64),
    ) {
        debug_assert!(first + count <= self.count);
        let (buffer, offset) = dst;
        let stride = self.fields() * 8;
        // SAFETY: recording; the pool's queries were written earlier in this
        // command buffer's submission (or by work the caller waited for), and
        // the destination has room for `count` results at `stride`.
        unsafe {
            dev.device.cmd_copy_query_pool_results(
                cb,
                self.pool,
                first,
                count,
                buffer,
                offset,
                stride,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        };
    }

    /// Nanoseconds per timestamp tick.
    pub fn period_ns(dev: &Device) -> f64 {
        f64::from(dev.props.limits.timestamp_period)
    }

    /// Destroys the pool. The caller has waited for the work that used it.
    pub fn destroy(self, dev: &Device) {
        // SAFETY: ours; idle by the caller's wait.
        unsafe { dev.device.destroy_query_pool(self.pool, None) };
    }
}

#[cfg(test)]
mod tests {
    use ash::vk;

    use super::{QueryHeap, QueryKind};
    use crate::testkit::Kit;

    #[test]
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
