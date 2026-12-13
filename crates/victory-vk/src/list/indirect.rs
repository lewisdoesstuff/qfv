//! ExecuteIndirect and its clamp (L34; review C3). Contract and clamp
//! program: vk-lead (task 4, 12-02). The five signatures: WP-10 (Haiku).
//!
//! Every title ExecuteIndirect is one `vkCmd*IndirectCount` call reading the
//! **clamped copy** in a [`ClampRing`] slot (the console's single-dispatch
//! signature `0x69` included: a plain dispatch, stride 12; U6). Arguments
//! the card wrote can be garbage (a 101,456-group dispatch hung run 521), so
//! counts and sizes are clamped on the card by [`ClampProgram`]:
//! - **hoisted**: nothing earlier **in the same list** writes the arguments
//!   or the count (the recorder saw no dispatch, copy or clear before the
//!   call) → batched with the list's other hoisted entries, run by submit
//!   just before the list's first segment;
//! - **part** (Wave 37): not hoistable, but nothing in the call's own part
//!   (command buffer) before it writes buffer memory. The recorder starts a
//!   new part before a render pass that follows writes, so a pass's calls
//!   are clamped in one batch that runs just before that part, behind an
//!   `ALL_COMMANDS` barrier: no pass break (run 2327: 432k a 10 s inline);
//! - **inline**: an earlier dispatch, copy or clear in the list may write
//!   them (run 732 hung when hoisting crossed a writer) → a clamp dispatch
//!   plus a compute → indirect barrier right before the call.
//!
//! **A ring slot** is [`RING_HEADER`] bytes (the clamped count, a u32, at
//! offset 0) then `max_count` records at the title's stride. The call reads
//! its count from the slot's start and its records from `+ RING_HEADER`,
//! with `maxDrawCount` = `max_count`. Draw and mesh records past the clamped
//! count are never written and never read; dispatch records past it are
//! written empty, `(0, 0, 0)`, because a dispatch reads each record by itself
//! (Vulkan has no counted dispatch; `Recorder::indirect` step 6).
//!
//! **Bounds** (the D3D12 path's, `victory-gpu/src/indirect.rs`):
//! - draws: vertices or indices at most 2^24, instances at most
//!   2^26 / count; 2^23 or more a instance → the draw runs empty (0, 0);
//! - dispatches (and `0x69`): x at most 4 × 65,535 (the D3D12 path splits
//!   those; Vulkan runs them whole), y and z at most 65,535, and more than
//!   2^20 groups in all → empty;
//! - mesh: one-dimensional, x at most 65,535, y and z always 1 (the console
//!   ignores them, and terrain's `CS_CalcChunkOffsets` writes `(x, 0, 0, 0)`;
//!   Vulkan runs x·y·z groups, so a 0 there would drop the whole call);
//! - the count: `min(max_count, *count)`.
//! The D3D12 path's per-list budget (2^27) is not here yet (carried).
//!
//! U6 (12-02): strides draw 16, draw indexed 20, dispatch 12, mesh 12,
//! `0x69` 12; no signature carries root constants or root views, so a
//! record is just the arguments (the clamp copies any words past them).

use ash::vk;

use crate::device::Device;
use crate::error::{Error, Result};

/// The console's ExecuteIndirect signatures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Indirect {
    Draw,
    DrawIndexed,
    Dispatch,
    /// The console's single-dispatch signature `0x69`.
    DispatchSingle,
    DispatchMesh,
}

impl Indirect {
    /// The clamp program's kind number.
    pub fn kind(self) -> u32 {
        match self {
            Indirect::Draw => 0,
            Indirect::DrawIndexed => 1,
            Indirect::Dispatch => 2,
            Indirect::DispatchSingle => 3,
            Indirect::DispatchMesh => 4,
        }
    }

    /// Bytes of the arguments the clamp rewrites (any words past them in a
    /// record are copied as they are).
    pub fn arg_bytes(self) -> u32 {
        match self {
            Indirect::Draw => 16,
            Indirect::DrawIndexed => 20,
            _ => 12,
        }
    }
}

/// Where a clamp may run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClampAt {
    /// Batched just before the list's first segment.
    Hoisted,
    /// Right before the call, after the writers before it.
    Inline,
    /// Wave 37: batched just before part `n` of the list (its `n`th command
    /// buffer, counted over every segment), where nothing in that part
    /// before the call writes buffer memory (`Recorder::indirect`).
    Part(u32),
}

/// One indirect call's arguments to clamp.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClampEntry {
    pub kind: Indirect,
    pub args: vk::DeviceAddress,
    /// Bytes between two commands' arguments.
    pub stride: u32,
    pub max_count: u32,
    pub count_at: Option<vk::DeviceAddress>,
    pub at: ClampAt,
    /// The ring slot's address (header, then records); the call reads it.
    pub ring: vk::DeviceAddress,
}

impl ClampEntry {
    /// The program's row for this entry.
    pub fn row(&self) -> ClampRow {
        ClampRow {
            args: self.args,
            count_at: self.count_at.unwrap_or(0),
            ring: self.ring,
            kind: self.kind.kind(),
            stride: self.stride,
            max_count: self.max_count,
            pad: 0,
        }
    }
}

/// Bytes before a slot's records: the clamped count, padded to 16.
pub const RING_HEADER: u64 = 16;

/// The clamp program's row (`Row` in `programs::CLAMP`), 40 bytes; the
/// batched pass reads a table of them.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClampRow {
    pub args: u64,
    pub count_at: u64,
    pub ring: u64,
    pub kind: u32,
    pub stride: u32,
    pub max_count: u32,
    pub pad: u32,
}

const _: () = assert!(size_of::<ClampRow>() == 40);

impl ClampRow {
    pub fn bytes(&self) -> [u8; 40] {
        let mut b = [0u8; 40];
        b[..8].copy_from_slice(&self.args.to_le_bytes());
        b[8..16].copy_from_slice(&self.count_at.to_le_bytes());
        b[16..24].copy_from_slice(&self.ring.to_le_bytes());
        b[24..28].copy_from_slice(&self.kind.to_le_bytes());
        b[28..32].copy_from_slice(&self.stride.to_le_bytes());
        b[32..36].copy_from_slice(&self.max_count.to_le_bytes());
        b
    }
}

/// Push block: a row, the table address, the batched flag (and padding).
const CLAMP_PUSH: u32 = 56;

/// The clamp program (vk-lead): one pipeline, used inline (one entry in the
/// push block) or batched (a table of [`ClampRow`]s, one per workgroup row).
pub struct ClampProgram {
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
}

impl ClampProgram {
    pub fn new(dev: &Device) -> Result<ClampProgram> {
        let d = &dev.device;
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(CLAMP_PUSH)];
        // SAFETY: valid create info; destroyed by `destroy`.
        let layout = unsafe {
            d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push),
                None,
            )
        }
        .map_err(|r| Error::vk("vkCreatePipelineLayout (clamp)", r))?;
        // SAFETY: SPIR-V checked by spirv-val (programs.rs).
        let module = unsafe {
            d.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(super::programs::CLAMP),
                None,
            )
        };
        let module = match module {
            Ok(m) => m,
            Err(r) => {
                // SAFETY: ours, unused.
                unsafe { d.destroy_pipeline_layout(layout, None) };
                return Err(Error::vk("vkCreateShaderModule (clamp)", r));
            }
        };
        // Not robust (D3): our own program reads raw addresses.
        let mut rob = crate::shader::pipeline::robustness(false);
        let ci = [vk::ComputePipelineCreateInfo::default()
            .flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT)
            .stage(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(c"main")
                    .push_next(&mut rob),
            )
            .layout(layout)];
        // SAFETY: valid create info; the module and `rob` outlive the call,
        // and the module is destroyed after.
        let made = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &ci, None) };
        // SAFETY: the pipeline (if made) holds what it needs.
        unsafe { d.destroy_shader_module(module, None) };
        match made {
            Ok(p) => Ok(ClampProgram {
                pipeline: p[0],
                layout,
            }),
            Err((_, r)) => {
                // SAFETY: ours, unused.
                unsafe { d.destroy_pipeline_layout(layout, None) };
                Err(Error::vk("vkCreateComputePipelines (clamp)", r))
            }
        }
    }

    /// Records one entry's clamp, then the dependency that makes the slot
    /// readable as indirect arguments (and its count). Outside a render
    /// pass; the caller re-binds its own compute state after.
    pub fn record_inline(&self, dev: &ash::Device, cb: vk::CommandBuffer, e: &ClampEntry) {
        let mut push = [0u8; CLAMP_PUSH as usize];
        push[..40].copy_from_slice(&e.row().bytes());
        // SAFETY: recording outside a render pass (the caller's contract).
        unsafe {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            dev.cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
            dev.cmd_dispatch(cb, e.max_count.div_ceil(64).max(1), 1, 1);
        }
        Self::to_indirect(dev, cb);
    }

    /// Records the batched clamp of `rows` entries whose rows are at
    /// `table` (device address, 8-aligned; written before this runs), then
    /// the same dependency. `most` is the largest `max_count` among them.
    pub fn record_batch(
        &self,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        table: vk::DeviceAddress,
        rows: u32,
        most: u32,
    ) {
        if rows == 0 {
            return;
        }
        let mut push = [0u8; CLAMP_PUSH as usize];
        push[40..48].copy_from_slice(&table.to_le_bytes());
        push[48..52].copy_from_slice(&1u32.to_le_bytes());
        // SAFETY: as `record_inline`.
        unsafe {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            dev.cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
            dev.cmd_dispatch(cb, most.div_ceil(64).max(1), rows, 1);
        }
        Self::to_indirect(dev, cb);
    }

    /// Clamp writes → indirect reads (and shader reads of the count).
    fn to_indirect(dev: &ash::Device, cb: vk::CommandBuffer) {
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::DRAW_INDIRECT)
            .dst_access_mask(vk::AccessFlags2::INDIRECT_COMMAND_READ)];
        // SAFETY: recording (the caller's contract).
        unsafe {
            dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb))
        };
    }

    pub fn destroy(self, dev: &Device) {
        // SAFETY: ours; idle (the caller waited).
        unsafe {
            dev.device.destroy_pipeline(self.pipeline, None);
            dev.device.destroy_pipeline_layout(self.layout, None);
        }
    }
}

/// A list's clamp ring: device-local, bump-allocated, 16-aligned slots;
/// reset when its arena is reused (the list it served has run).
pub struct ClampRing {
    pub buffer: crate::device::Buf,
    used: u64,
}

impl ClampRing {
    /// `bytes` of ring (`STORAGE_BUFFER | INDIRECT_BUFFER | TRANSFER_DST`).
    pub fn new(dev: &Device, bytes: u64) -> Result<ClampRing> {
        let buffer = dev
            .buffer(
                bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::INDIRECT_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::TRANSFER_SRC,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .map_err(Error::Other)?;
        Ok(ClampRing { buffer, used: 0 })
    }

    /// A slot for `max_count` records of `stride` bytes: (offset in the
    /// buffer, device address). `Exhausted` when the ring is full.
    pub fn slot(&mut self, stride: u32, max_count: u32) -> Result<(u64, vk::DeviceAddress)> {
        let at = self.used.next_multiple_of(16);
        let end = at + RING_HEADER + u64::from(stride) * u64::from(max_count);
        if end > self.buffer.size {
            return Err(Error::Exhausted("clamp ring"));
        }
        self.used = end;
        Ok((at, self.buffer.address + at))
    }

    /// The list it served has run: every slot is free again.
    pub fn reset(&mut self) {
        self.used = 0;
    }

    pub fn destroy(self, dev: &Device) {
        dev.free(&self.buffer);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::Kit;

    #[test]
    fn vk_gpu_clamp_program_bounds_every_kind_inline_and_batched() {
        // vk-lead's program, alone: each kind's bounds, the count, the words
        // past the arguments, inline and batched (two rows) alike.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
        let p = ClampProgram::new(dev).unwrap();
        // Source records (words), at stride 20 (draw indexed) or 12 or 16.
        let src = dev.buffer(4096, usage, host).unwrap();
        let ring = dev.buffer(4096, usage, host).unwrap();
        let table = dev.buffer(256, usage, host).unwrap();
        src.words().fill(0);
        ring.words().fill(0xAAAA_AAAA);
        let w = src.words();
        // Draw indexed (stride 20) at 0: fine, huge count, 2^23 vertices.
        w[0..5].copy_from_slice(&[300, 7, 11, 0xFFFF_FFFE, 13]);
        w[5..10].copy_from_slice(&[u32::MAX, u32::MAX, 1, 2, 3]);
        w[10..15].copy_from_slice(&[1 << 23, 1, 4, 5, 6]);
        // Dispatch (stride 12) at 256: fine, oversized x, too many in all.
        w[64..67].copy_from_slice(&[8, 4, 2]);
        w[67..70].copy_from_slice(&[101_456, 1, 1]);
        w[70..73].copy_from_slice(&[300_000, 8, 1]);
        w[73..76].copy_from_slice(&[1024, 1024, 2]);
        // Mesh (stride 12) at 512: wide and multi-dimensional; the console's
        // one-dimensional form (terrain writes (x, 0, 0)); empty; multi-dimensional.
        w[128..131].copy_from_slice(&[70_000, 3, 9]);
        w[131..134].copy_from_slice(&[5, 0, 0]);
        w[134..137].copy_from_slice(&[0, 0, 0]);
        w[137..140].copy_from_slice(&[5, 9, 9]);
        // A count of 2 at 1000 (bytes).
        w[250] = 2;
        let a = src.address;
        let r = ring.address;
        let e = |kind, args, stride, max_count, count_at, slot: u64| ClampEntry {
            kind,
            args,
            stride,
            max_count,
            count_at,
            at: ClampAt::Inline,
            ring: r + slot,
        };
        let draws = e(Indirect::DrawIndexed, a, 20, 3, None, 0);
        let dispatches = e(Indirect::Dispatch, a + 256, 12, 4, None, 256);
        let counted = e(
            Indirect::DispatchSingle,
            a + 256,
            12,
            4,
            Some(a + 1000),
            512,
        );
        let mesh = e(Indirect::DispatchMesh, a + 512, 12, 4, None, 768);
        // Inline: draws and the counted one. Batched: dispatches and mesh.
        let rows = [dispatches.row(), mesh.row()];
        for (i, row) in rows.iter().enumerate() {
            let b = row.bytes();
            for (j, c) in b.chunks(4).enumerate() {
                table.words()[i * 10 + j] = u32::from_le_bytes(c.try_into().unwrap());
            }
        }
        dev.once(|cb| {
            p.record_inline(&dev.device, cb, &draws);
            p.record_inline(&dev.device, cb, &counted);
            p.record_batch(&dev.device, cb, table.address, 2, 4);
            dev.host_read_barrier(cb);
        })
        .unwrap();
        let o = ring.words();
        let rec = |slot: usize, i: usize, n: usize| {
            let at = slot / 4 + RING_HEADER as usize / 4 + i * n;
            o[at..at + n].to_vec()
        };
        // Draws: header = 3; the fine one whole (words past the counts copied);
        // the huge one clamps to 2^24, which is past 2^23: empty, as is 2^23.
        assert_eq!(o[0], 3);
        assert_eq!(rec(0, 0, 5), vec![300, 7, 11, 0xFFFF_FFFE, 13]);
        assert_eq!(rec(0, 1, 5), vec![0, 0, 1, 2, 3]);
        assert_eq!(rec(0, 2, 5), vec![0, 0, 4, 5, 6]);
        // Dispatches: fine; 101,456 runs whole (under 4 x 65,535); 300,000 x 8
        // clamps x to 262,140 and is then over 2^20 in all: empty; so is
        // 1024 x 1024 x 2.
        assert_eq!(o[256 / 4], 4);
        assert_eq!(rec(256, 0, 3), vec![8, 4, 2]);
        assert_eq!(rec(256, 1, 3), vec![101_456, 1, 1]);
        assert_eq!(rec(256, 2, 3), vec![0, 0, 0]);
        assert_eq!(rec(256, 3, 3), vec![0, 0, 0]);
        // 0x69 with a count of 2: header 2, two records, the rest untouched.
        assert_eq!(o[512 / 4], 2);
        assert_eq!(rec(512, 1, 3), vec![101_456, 1, 1]);
        assert_eq!(
            rec(512, 2, 3),
            vec![0; 3],
            "a dispatch record past the count: empty (one dispatch per record)"
        );
        assert_eq!(rec(512, 3, 3), vec![0; 3]);
        assert_eq!(
            o[512 / 4 + RING_HEADER as usize / 4 + 4 * 3],
            0xAAAA_AAAA,
            "nothing past max_count"
        );
        // Mesh: one-dimensional, x at most 65,535, y and z always 1.
        assert_eq!(o[768 / 4], 4);
        assert_eq!(rec(768, 0, 3), vec![65_535, 1, 1]);
        assert_eq!(
            rec(768, 1, 3),
            vec![5, 1, 1],
            "the console's (x, 0, 0) runs x groups, not 0"
        );
        assert_eq!(rec(768, 2, 3), vec![0, 1, 1]);
        assert_eq!(rec(768, 3, 3), vec![5, 1, 1]);
        for b in [&src, &ring, &table] {
            dev.free(b);
        }
        p.destroy(dev);
        k.vvl_check().unwrap();
    }
}
