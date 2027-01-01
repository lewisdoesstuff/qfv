//! Production `VK_EXT_device_generated_commands` (DGC) batch recorder.
//!
//! Batches consecutive graphics draws (`draw`, `draw_indexed`, `dispatch_mesh`,
//! and `indirect_direct` with `max_count == 1 && count.is_none()`) while the
//! render pass is deferred (`!self.pass_open`). On any state/pass/barrier
//! boundary — or when hitting [`DGC_MAX_BATCH`] — flushes the batch:
//! - `< DGC_MIN_BATCH` (4) draws: replays directly via standard `vkCmd*`.
//! - `>= DGC_MIN_BATCH` draws: uploads tokens, optionally runs 1 batched GPU
//!   BDA arg-gather compute dispatch for indirect draws, runs
//!   `vkCmdPreprocessGeneratedCommandsEXT` with `self.cb` as
//!   `stateCommandBuffer` (and `initialPipeline` bound for `EXECUTION_SET`),
//!   calls `ensure_pass()`, and emits ONE `vkCmdExecuteGeneratedCommandsEXT`.
//!
//! When `dev.dgc.is_none()` or `VICTORY_VK_DGC=0`/`off`, zero DGC memory is
//! allocated and zero DGC work happens.

use ash::vk;

use super::*;
use crate::dgc::{
    self, ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT, ACCESS_2_COMMAND_PREPROCESS_WRITE_BIT_EXT,
    BindIndexBufferIndirectCommandEXT, BindVertexBufferIndirectCommandEXT, DXGI_FORMAT_R16_UINT,
    DXGI_FORMAT_R32_UINT, DgcMode, DgcPipeInfo, DrawKind, GatherEntry, GatherPush,
    GeneratedCommandsInfoEXT, GeneratedCommandsMemoryRequirementsInfoEXT,
    GeneratedCommandsPipelineInfoEXT, IndirectExecutionSetEXT, LayoutKey,
    PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT,
};

/// Maximum draws accumulated in a single DGC batch before flushing.
pub(super) const DGC_MAX_BATCH: usize = 512;
/// Initial per-arena host-visible DGC upload buffer size (256 KiB).
const DGC_UPLOAD_MIN: u64 = 256 << 10;

/// Per-`CmdArena` DGC scratch buffers (lazily allocated only when a batch fires).
#[derive(Default)]
pub(super) struct DgcArenaState {
    /// Host-visible upload buffer for token streams and `GatherEntry` arrays.
    pub(super) upload: Option<crate::device::Buf>,
    pub(super) upload_used: u64,
    /// Device-local `VK_BUFFER_USAGE_2_PREPROCESS_BUFFER_BIT_EXT` buffer.
    pub(super) preprocess: Option<PreprocessBuf>,
    pub(super) preprocess_used: u64,
}

/// Device-local (or fallback) preprocess scratch buffer with BDA.
pub(super) struct PreprocessBuf {
    pub(super) buf: vk::Buffer,
    pub(super) mem: vk::DeviceMemory,
    pub(super) address: vk::DeviceAddress,
    pub(super) size: u64,
}

impl DgcArenaState {
    pub(super) fn reset(&mut self) {
        self.upload_used = 0;
        self.preprocess_used = 0;
    }

    pub(super) fn destroy(&mut self, dev: &ash::Device) {
        if let Some(b) = self.upload.take() {
            // SAFETY: caller guarantees arena's work has retired.
            unsafe {
                dev.destroy_buffer(b.buffer, None);
                dev.free_memory(b.memory, None);
            }
        }
        if let Some(p) = self.preprocess.take() {
            // SAFETY: caller guarantees arena's work has retired.
            unsafe {
                dev.destroy_buffer(p.buf, None);
                dev.free_memory(p.mem, None);
            }
        }
        self.upload_used = 0;
        self.preprocess_used = 0;
    }

    /// Suballocates `size` bytes aligned to `align` from the arena's upload buffer.
    /// Returns `(device_address, mapped_ptr)`.
    ///
    /// Note: if the upload buffer must grow, the old buffer is replaced; callers
    /// should only rely on the returned slice until the end of the recording
    /// (Wait: if a second batch in the SAME recording grows the buffer, we must
    /// keep the old buffer alive until arena reset! We simply check size upfront
    /// or move old buffers to a retired vec on the arena.)
    fn alloc_upload(
        &mut self,
        dev_ref: &DevRef,
        size: u64,
        align: u64,
        retired: &mut Vec<crate::device::Buf>,
    ) -> Option<(vk::DeviceAddress, *mut u8)> {
        let align = align.max(16);
        let off = (self.upload_used + align - 1) & !(align - 1);
        let need = off.checked_add(size)?;
        let cap = self.upload.as_ref().map_or(0, |b| b.size);
        if need > cap {
            let new_size = DGC_UPLOAD_MIN.max(need.next_power_of_two());
            let dev = dev_ref.get();
            let new_buf = dev
                .buffer(
                    new_size,
                    vk::BufferUsageFlags::INDIRECT_BUFFER
                        | vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::TRANSFER_SRC
                        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                )
                .ok()?;
            debug_assert!(new_buf.address != 0);
            if new_buf.address == 0 {
                dev.free(&new_buf);
                return None;
            }
            if let Some(old) = self.upload.replace(new_buf) {
                retired.push(old);
            }
            self.upload_used = 0;
            let b = self.upload.as_ref()?;
            self.upload_used = size;
            return Some((b.address, b.mapped));
        }
        let b = self.upload.as_ref()?;
        self.upload_used = need;
        // SAFETY: `off + size <= b.size` and `b.mapped` is valid host memory.
        Some((b.address + off, unsafe { b.mapped.add(off as usize) }))
    }

    /// Suballocates `need` bytes aligned to `align` from the arena's preprocess
    /// scratch buffer so back-to-back DGC batches in the same command buffer
    /// never overwrite each other's preprocessed commands.
    fn alloc_preprocess(
        &mut self,
        dev_ref: &DevRef,
        need: u64,
        align: u64,
        retired: &mut Vec<PreprocessBuf>,
    ) -> Option<(vk::DeviceAddress, u64)> {
        let align = align.max(16);
        let need = (need + align - 1) & !(align - 1);
        let off = (self.preprocess_used + align - 1) & !(align - 1);
        let end = off.checked_add(need)?;
        if let Some(p) = &self.preprocess
            && end <= p.size
        {
            self.preprocess_used = end;
            return Some((p.address + off, need));
        }
        let dev = dev_ref.get();
        let new_size = need.max(1 << 20).next_power_of_two();
        let mut u2 = vk::BufferUsageFlags2CreateInfoKHR::default().usage(
            vk::BufferUsageFlags2KHR::from_raw(
                dgc::BUFFER_USAGE_2_PREPROCESS_BUFFER_BIT_EXT
                    | u64::from(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw()),
            ),
        );
        let bci = vk::BufferCreateInfo::default()
            .size(new_size)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut u2);
        // SAFETY: valid create info.
        let buf = unsafe { dev.device.create_buffer(&bci, None) }.ok()?;
        let req = unsafe { dev.device.get_buffer_memory_requirements(buf) };
        let mem_props = unsafe { dev.instance.get_physical_device_memory_properties(dev.pdev) };
        let mut mem_idx = None;
        for i in 0..mem_props.memory_type_count {
            if (req.memory_type_bits & (1 << i)) != 0
                && mem_props.memory_types[i as usize]
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            {
                mem_idx = Some(i);
                break;
            }
        }
        let mem_idx = mem_idx.or_else(|| {
            (0..mem_props.memory_type_count).find(|&i| (req.memory_type_bits & (1 << i)) != 0)
        });
        let Some(mem_idx) = mem_idx else {
            unsafe { dev.device.destroy_buffer(buf, None) };
            return None;
        };
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mai = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_idx)
            .push_next(&mut flags);
        let mem = match unsafe { dev.device.allocate_memory(&mai, None) } {
            Ok(m) => m,
            Err(_) => {
                unsafe { dev.device.destroy_buffer(buf, None) };
                return None;
            }
        };
        if unsafe { dev.device.bind_buffer_memory(buf, mem, 0) }.is_err() {
            unsafe {
                dev.device.destroy_buffer(buf, None);
                dev.device.free_memory(mem, None);
            }
            return None;
        }
        let addr = unsafe {
            dev.device
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf))
        };
        debug_assert!(addr != 0);
        if addr == 0 {
            unsafe {
                dev.device.destroy_buffer(buf, None);
                dev.device.free_memory(mem, None);
            }
            return None;
        }
        if let Some(old) = self.preprocess.replace(PreprocessBuf {
            buf,
            mem,
            address: addr,
            size: new_size,
        }) {
            // Keep the old buffer alive until the arena retires after GPU execution.
            retired.push(old);
        }
        self.preprocess_used = need;
        Some((addr, need))
    }
}

#[derive(Clone, Copy)]
pub(super) enum DgcAction {
    Draw {
        vertices: u32,
        instances: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    DrawIndexed {
        indices: u32,
        instances: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    },
    Mesh {
        x: u32,
        y: u32,
        z: u32,
    },
    Indirect {
        buf: vk::Buffer,
        offset: u64,
        src_va: vk::DeviceAddress,
        stride: u32,
        dwords: u32,
    },
}

#[derive(Clone)]
pub(super) struct DgcEntry {
    pub(super) pipe: Pipeline,
    pub(super) slot: u32,
    pub(super) push: [u8; PUSH_BLOCK],
    pub(super) index: Option<(vk::Buffer, u64, u64, vk::IndexType)>,
    pub(super) vertex: [(u32, VertexView); 16],
    pub(super) vb_count: u32,
    pub(super) action: DgcAction,
}

/// Pending batch of DGC-eligible draws accumulated while `!self.pass_open`.
pub(super) struct DgcBatch {
    entries: Vec<DgcEntry>,
    kind: Option<DrawKind>,
    cross_pso: bool,
    in_pass: bool,
    exec_set: u64,
    same_pipe: vk::Pipeline,
    layout: vk::PipelineLayout,
    shader_stages: u32,
    push_bytes: u32,
    vb_mask: u32,
    has_dynamic_stride: bool,
    last_lookup: (u64, Option<DgcPipeInfo>),
    addr_cache: Vec<(vk::Buffer, vk::DeviceAddress)>,
    /// Tracks which `exec_set` was last flushed to count `exec_set_switches`.
    last_exec_set: u64,
}

impl DgcBatch {
    pub(super) fn new() -> Self {
        Self {
            entries: Vec::new(),
            kind: None,
            cross_pso: false,
            in_pass: false,
            exec_set: 0,
            same_pipe: vk::Pipeline::null(),
            layout: vk::PipelineLayout::null(),
            shader_stages: 0,
            push_bytes: 0,
            vb_mask: 0,
            has_dynamic_stride: false,
            last_lookup: (0, None),
            addr_cache: Vec::new(),
            last_exec_set: 0,
        }
    }

    #[inline]
    pub(super) fn is_pending(&self) -> bool {
        !self.entries.is_empty()
    }

    pub(super) fn reset_for_recording(&mut self) {
        self.entries.clear();
        self.kind = None;
        self.last_lookup = (0, None);
        self.addr_cache.clear();
        self.last_exec_set = 0;
    }

    fn clear_open(&mut self) {
        self.kind = None;
        self.cross_pso = false;
        self.in_pass = false;
        self.exec_set = 0;
        self.same_pipe = vk::Pipeline::null();
        self.layout = vk::PipelineLayout::null();
        self.shader_stages = 0;
        self.push_bytes = 0;
        self.vb_mask = 0;
        self.has_dynamic_stride = false;
        self.addr_cache.clear();
    }

    fn buf_addr(&mut self, dev: &ash::Device, buf: vk::Buffer) -> vk::DeviceAddress {
        for &(b, a) in &self.addr_cache {
            if b == buf {
                return a;
            }
        }
        // SAFETY: all title and arena buffers in `victory-vk` carry `SHADER_DEVICE_ADDRESS`.
        let a = unsafe {
            dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf))
        };
        if self.addr_cache.len() < 64 {
            self.addr_cache.push((buf, a));
        }
        a
    }
}

/// Converts a Vulkan index type to DXGI format for `DXGI_INDEX_BUFFER` mode.
#[inline]
fn vk_index_to_dxgi(ty: vk::IndexType) -> u32 {
    if ty == vk::IndexType::UINT16 {
        DXGI_FORMAT_R16_UINT
    } else {
        DXGI_FORMAT_R32_UINT
    }
}

impl Recorder {
    /// Checks whether a draw can be appended to `self.dgc_batch` and appends it.
    /// Returns `true` if queued for DGC, or `false` if caller should emit normally.
    ///
    /// INVARIANT: whenever this returns `false`, `self.dgc_batch` is GUARANTEED
    /// to have been flushed first so no earlier draws can ever stay queued across
    /// a subsequent direct draw or `vkCmdBeginRendering`.
    pub(super) fn dgc_try_draw(&mut self, kind: DrawKind, action: DgcAction) -> bool {
        macro_rules! fallback {
            () => {{
                self.flush_dgc();
                return false;
            }};
        }
        let Some(rt) = self.pool.dgc_rt.as_ref().map(Arc::clone) else {
            fallback!();
        };
        let mode = dgc::dgc_mode();
        if mode == DgcMode::Off || kind == DrawKind::Dispatch {
            fallback!();
        }
        if self.pass_open && !dgc::in_pass() {
            dgc::COUNTERS.fb_pass_open.fetch_add(1, Ordering::Relaxed);
            fallback!();
        }
        if self.crumbs.is_some() || !self.quiet || !self.w30 {
            fallback!();
        }
        if self.pass_open
            && (matches!(action, DgcAction::Indirect { .. })
                || self.pending_barrier.is_some()
                || !self.pending_clears.is_empty())
        {
            dgc::COUNTERS.fb_pass_open.fetch_add(1, Ordering::Relaxed);
            fallback!();
        }
        if self.gfx_refused("draw") {
            fallback!();
        }
        let Some(p) = self.st.pipeline[GFX] else {
            fallback!();
        };
        // Pipelines with bounded set-2 root views fall back to direct draws so
        // set-2 descriptor buffer offsets can never mismatch inside a DGC batch.
        if p.robust || p.push.iter().any(|s| s.bounded != 0) {
            dgc::COUNTERS.fb_robust.fetch_add(1, Ordering::Relaxed);
            fallback!();
        }
        if kind == DrawKind::Mesh && dgc::no_mesh() {
            fallback!();
        }
        if matches!(action, DgcAction::Indirect { .. }) && dgc::no_gather() {
            fallback!();
        }
        if p.uav_writes && dgc::no_uav() {
            fallback!();
        }
        // Lookup execution-set info (Full mode) or fall back to SamePso.
        let pipe_raw = vk::Handle::as_raw(p.pipeline);
        let pipe_info = if mode == DgcMode::Full {
            if self.dgc_batch.last_lookup.0 == pipe_raw {
                self.dgc_batch.last_lookup.1
            } else {
                let info = self
                    .pool
                    .dgc_exec_sets
                    .as_ref()
                    .and_then(|s| s.lookup(p.pipeline));
                self.dgc_batch.last_lookup = (pipe_raw, info);
                info
            }
        } else {
            None
        };
        let (cross_pso, exec_set, slot, shader_stages) = match (mode, pipe_info) {
            (DgcMode::Full, Some(info)) => (true, info.exec_set, info.slot, info.stages),
            (DgcMode::SamePso, _) => {
                // Use the pipeline's exact recorded shader stage flags so
                // depth-only, geometry, and task+mesh pipelines never mismatch.
                let Some(stages) = dgc::pipeline_stages(p.pipeline) else {
                    fallback!();
                };
                (false, 0, 0, stages)
            }
            // In Full mode, unregistered pipeline falls back to direct draw.
            _ => fallback!(),
        };
        // Reject any pipeline whose stage mask is not supported by DGC on this GPU.
        let supported = if cross_pso {
            rt.dgc
                .props
                .supported_indirect_commands_shader_stages_pipeline_binding
                .as_raw()
        } else {
            rt.dgc
                .props
                .supported_indirect_commands_shader_stages
                .as_raw()
        };
        if (shader_stages & !supported) != 0 {
            dgc::COUNTERS.fb_stages.fetch_add(1, Ordering::Relaxed);
            fallback!();
        }

        let push_bytes = ((p.push_bytes as usize).min(PUSH_BLOCK) as u32 + 3) & !3;
        // VUID-VkGeneratedCommandsInfoEXT-indirectCommandsLayout-11079:
        // VERTEX_BUFFER tokens are only legal when the bound graphics pipeline
        // declared VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE (attribute-less
        // and mesh pipelines have `has_dynamic_stride == false`).
        let vb_mask = if kind == DrawKind::Mesh || !p.has_dynamic_stride {
            0
        } else {
            self.st.vertex_args.set_mask() & 0xFFFF
        };
        if kind == DrawKind::DrawIndexed {
            match self.st.index {
                Some((_, _, len, _)) if len > 0 => {}
                // `len == 0` means VK_WHOLE_SIZE in Recorder; DGC requires explicit byte size.
                _ => {
                    dgc::COUNTERS.fb_zero_len.fetch_add(1, Ordering::Relaxed);
                    fallback!();
                }
            }
        }
        if kind != DrawKind::Mesh {
            let mut m = vb_mask;
            while m != 0 {
                let slot_i = m.trailing_zeros() as usize;
                m &= m - 1;
                match self.st.vertex[slot_i] {
                    Some((_, _, len, _)) if len > 0 => {}
                    // `len == 0` means VK_WHOLE_SIZE in Recorder; DGC requires explicit byte size.
                    _ => {
                        dgc::COUNTERS.fb_zero_len.fetch_add(1, Ordering::Relaxed);
                        fallback!();
                    }
                }
            }
        }

        // Resolve BDA for indirect draws before committing to the batch.
        let action = match action {
            DgcAction::Indirect {
                buf,
                offset,
                stride,
                dwords,
                ..
            } => {
                let va = self.dgc_batch.buf_addr(&self.dev, buf);
                if va == 0 {
                    fallback!();
                }
                DgcAction::Indirect {
                    buf,
                    offset,
                    src_va: va + offset,
                    stride,
                    dwords,
                }
            }
            other => other,
        };

        // Check batch compatibility.
        if let Some(open_kind) = self.dgc_batch.kind {
            let compat = open_kind == kind
                && self.dgc_batch.cross_pso == cross_pso
                && self.dgc_batch.in_pass == self.pass_open
                && self.dgc_batch.layout == p.layout
                && self.dgc_batch.shader_stages == shader_stages
                && self.dgc_batch.push_bytes == push_bytes
                && self.dgc_batch.vb_mask == vb_mask
                && self.dgc_batch.has_dynamic_stride == p.has_dynamic_stride
                && if cross_pso {
                    self.dgc_batch.exec_set == exec_set
                } else {
                    self.dgc_batch.same_pipe == p.pipeline
                };
            if !compat {
                self.flush_dgc();
                // If flushing opened a render pass, let the new draw go directly
                // inside that open pass instead of breaking it!
                if self.pass_open {
                    return false;
                }
            }
        }

        if self.dgc_batch.kind.is_none() {
            if cross_pso
                && self.dgc_batch.last_exec_set != 0
                && self.dgc_batch.last_exec_set != exec_set
            {
                dgc::COUNTERS
                    .exec_set_switches
                    .fetch_add(1, Ordering::Relaxed);
            }
            self.dgc_batch.kind = Some(kind);
            self.dgc_batch.cross_pso = cross_pso;
            self.dgc_batch.in_pass = self.pass_open;
            self.dgc_batch.exec_set = exec_set;
            self.dgc_batch.same_pipe = p.pipeline;
            self.dgc_batch.layout = p.layout;
            self.dgc_batch.shader_stages = shader_stages;
            self.dgc_batch.push_bytes = push_bytes;
            self.dgc_batch.vb_mask = vb_mask;
            self.dgc_batch.has_dynamic_stride = p.has_dynamic_stride;
            if cross_pso {
                self.dgc_batch.last_exec_set = exec_set;
            }
        }

        // Snapshot push block bytes (identical layout to `Recorder::push_block`).
        let mut push = [0u8; PUSH_BLOCK];
        let size = push_bytes as usize;
        for (s, sp) in p.push.iter().enumerate() {
            let views = usize::from(sp.root_views).min(MAX_VIEWS);
            let words = usize::from(sp.user_words).min(MAX_WORDS);
            let base = usize::from(sp.base);
            let user = base + views * 8;
            if user + words * 4 > size {
                continue;
            }
            let part = &self.st.args[GFX][s];
            for (i, &v) in part.views[..views].iter().enumerate() {
                let at = base + i * 8;
                push[at..at + 8].copy_from_slice(&v.to_le_bytes());
            }
            for (i, &w) in part.words[..words].iter().enumerate() {
                let at = user + i * 4;
                push[at..at + 4].copy_from_slice(&w.to_le_bytes());
            }
            if sp.rooms != 0 {
                let sink = self.heaps.root_views.sink;
                put_rooms(&mut push[..size], part, sp, self.rv_limit, sink);
            }
        }

        // Snapshot vertex buffers for all bits in `vb_mask`.
        let mut vertex = [(0u32, (vk::Buffer::null(), 0u64, 0u64, 0u64)); 16];
        let mut vb_count = 0u32;
        if kind != DrawKind::Mesh {
            let mut m = vb_mask;
            while m != 0 {
                let slot_i = m.trailing_zeros() as usize;
                m &= m - 1;
                if let Some(vv) = self.st.vertex[slot_i] {
                    vertex[vb_count as usize] = (slot_i as u32, vv);
                    vb_count += 1;
                }
            }
        }

        let index = if kind == DrawKind::DrawIndexed {
            self.st.index
        } else {
            None
        };

        self.dgc_batch.entries.push(DgcEntry {
            pipe: p,
            slot,
            push,
            index,
            vertex,
            vb_count,
            action,
        });

        if self.dgc_batch.entries.len() >= DGC_MAX_BATCH {
            self.flush_dgc();
        }
        true
    }

    /// Flushes any queued DGC graphics draws and compute dispatches.
    pub(super) fn flush_dgc(&mut self) {
        self.flush_dgc_compute();
        if self.dgc_batch.entries.is_empty() {
            return;
        }
        let entries = std::mem::take(&mut self.dgc_batch.entries);
        let kind = self.dgc_batch.kind.unwrap_or(DrawKind::Draw);
        let cross_pso = self.dgc_batch.cross_pso;
        let in_pass = self.dgc_batch.in_pass;
        let exec_set = self.dgc_batch.exec_set;
        let same_pipe = self.dgc_batch.same_pipe;
        let layout = self.dgc_batch.layout;
        let shader_stages = self.dgc_batch.shader_stages;
        let push_bytes = self.dgc_batch.push_bytes;
        let vb_mask = self.dgc_batch.vb_mask;
        self.dgc_batch.clear_open();

        dgc::maybe_log_counters();

        if entries.len() < dgc::min_batch() {
            dgc::COUNTERS
                .fallback_small
                .fetch_add(entries.len() as u64, Ordering::Relaxed);
            self.replay_dgc_direct(entries);
            return;
        }

        let ok = self.emit_dgc_batch(
            &entries,
            kind,
            cross_pso,
            in_pass,
            exec_set,
            same_pipe,
            layout,
            shader_stages,
            push_bytes,
            vb_mask,
        );
        if ok {
            self.dgc_batch.entries = {
                let mut v = entries;
                v.clear();
                v
            };
        } else {
            dgc::COUNTERS
                .fallback_small
                .fetch_add(entries.len() as u64, Ordering::Relaxed);
            self.replay_dgc_direct(entries);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_dgc_batch(
        &mut self,
        entries: &[DgcEntry],
        kind: DrawKind,
        cross_pso: bool,
        in_pass: bool,
        exec_set: u64,
        same_pipe: vk::Pipeline,
        layout: vk::PipelineLayout,
        shader_stages: u32,
        push_bytes: u32,
        vb_mask: u32,
    ) -> bool {
        if in_pass {
            debug_assert!(self.pass_open, "in-pass DGC batch emitted outside a pass");
            debug_assert!(
                self.pending_barrier.is_none() && self.pending_clears.is_empty(),
                "in-pass DGC batch emitted with pending barrier/clears"
            );
            if !self.pass_open || self.pending_barrier.is_some() || !self.pending_clears.is_empty()
            {
                return false;
            }
        } else if self.pass_open {
            debug_assert!(false, "DGC batch emitted inside an open render pass");
            return false;
        }
        let explicit_preprocess = !in_pass && !dgc::no_preprocess();
        let Some(rt) = self.pool.dgc_rt.as_ref().map(Arc::clone) else {
            return false;
        };
        let state_pipe = if cross_pso {
            let Some(init) = self
                .pool
                .dgc_exec_sets
                .as_ref()
                .and_then(|s| s.initial_pipeline(exec_set))
            else {
                return false;
            };
            init
        } else {
            same_pipe
        };

        let key = LayoutKey {
            kind,
            cross_pso,
            explicit_preprocess,
            push_bytes,
            vb_mask,
            shader_stages,
            layout_raw: vk::Handle::as_raw(layout),
        };
        let Some(li) = rt.layout(key) else {
            return false;
        };

        let count = entries.len() as u32;
        let seq_bytes = u64::from(li.stride) * u64::from(count);
        let Some(arena) = self.arena.as_mut() else {
            return false;
        };
        let Some((seq_va, seq_ptr)) =
            arena
                .dgc
                .alloc_upload(&self.dev_ref, seq_bytes, 16, &mut arena.dgc_retired_uploads)
        else {
            return false;
        };

        // Resolve buffer device addresses for IB/VB before encoding.
        let mut gather: Vec<GatherEntry> = Vec::new();
        let mut any_uav = false;
        let mut has_indirect = false;

        // Zero sequence buffer for safety (covers padding & gathered slots).
        // SAFETY: `seq_ptr` is valid for `seq_bytes` bytes.
        unsafe { std::ptr::write_bytes(seq_ptr, 0, seq_bytes as usize) };

        for (idx, e) in entries.iter().enumerate() {
            any_uav |= e.pipe.uav_writes;
            let base = (idx as u64) * u64::from(li.stride);
            // SAFETY: `base + li.stride <= seq_bytes`.
            let dst = unsafe { seq_ptr.add(base as usize) };

            if cross_pso {
                unsafe {
                    dst.add(li.exec_off as usize)
                        .cast::<u32>()
                        .write_unaligned(e.slot);
                }
            }
            if push_bytes > 0 {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        e.push.as_ptr(),
                        dst.add(li.push_off as usize),
                        push_bytes as usize,
                    );
                }
            }
            if kind == DrawKind::DrawIndexed {
                let Some((ib_buf, ib_off, ib_len, ib_ty)) = e.index else {
                    return false;
                };
                let ib_base = self.dgc_batch.buf_addr(&self.dev, ib_buf);
                if ib_base == 0 {
                    return false;
                }
                let ib_va = ib_base + ib_off;
                let cmd = BindIndexBufferIndirectCommandEXT {
                    buffer_address: ib_va,
                    size: ib_len.min(u64::from(u32::MAX)) as u32,
                    index_type: if li.dxgi_index {
                        vk_index_to_dxgi(ib_ty)
                    } else {
                        ib_ty.as_raw() as u32
                    },
                };
                unsafe {
                    dst.add(li.ib_off as usize)
                        .cast::<BindIndexBufferIndirectCommandEXT>()
                        .write_unaligned(cmd);
                }
            }
            if kind != DrawKind::Mesh {
                for vi in 0..li.vb_count as usize {
                    let (slot_i, tok_off) = li.vb_offs[vi];
                    let found = e.vertex[..e.vb_count as usize]
                        .iter()
                        .find(|(s, _)| *s == slot_i);
                    let Some(&(_, (vb_buf, vb_off, vb_len, vb_stride))) = found else {
                        continue;
                    };
                    let vb_base = self.dgc_batch.buf_addr(&self.dev, vb_buf);
                    if vb_base == 0 {
                        return false;
                    }
                    let vb_va = vb_base + vb_off;
                    let cmd = BindVertexBufferIndirectCommandEXT {
                        buffer_address: vb_va,
                        size: vb_len.min(u64::from(u32::MAX)) as u32,
                        stride: vb_stride.min(u64::from(u32::MAX)) as u32,
                    };
                    unsafe {
                        dst.add(tok_off as usize)
                            .cast::<BindVertexBufferIndirectCommandEXT>()
                            .write_unaligned(cmd);
                    }
                }
            }

            let action_dst = unsafe { dst.add(li.action_off as usize) };
            match e.action {
                DgcAction::Draw {
                    vertices,
                    instances,
                    first_vertex,
                    first_instance,
                } => {
                    let cmd = [vertices, instances, first_vertex, first_instance];
                    unsafe {
                        std::ptr::copy_nonoverlapping(cmd.as_ptr().cast::<u8>(), action_dst, 16);
                    }
                }
                DgcAction::DrawIndexed {
                    indices,
                    instances,
                    first_index,
                    vertex_offset,
                    first_instance,
                } => {
                    let cmd = [
                        indices,
                        instances,
                        first_index,
                        vertex_offset as u32,
                        first_instance,
                    ];
                    unsafe {
                        std::ptr::copy_nonoverlapping(cmd.as_ptr().cast::<u8>(), action_dst, 20);
                    }
                }
                DgcAction::Mesh { x, y, z } => {
                    let cmd = [x, y, z];
                    unsafe {
                        std::ptr::copy_nonoverlapping(cmd.as_ptr().cast::<u8>(), action_dst, 12);
                    }
                }
                DgcAction::Indirect { src_va, dwords, .. } => {
                    has_indirect = true;
                    gather.push(GatherEntry {
                        src_va,
                        dst_offset: (base as u32) + li.action_off,
                        dwords,
                    });
                }
            }
        }

        // Query preprocess buffer requirements.
        let mut pipe_info_req = GeneratedCommandsPipelineInfoEXT::new(state_pipe);
        let mut mr_info = GeneratedCommandsMemoryRequirementsInfoEXT {
            indirect_execution_set: if cross_pso {
                IndirectExecutionSetEXT(exec_set)
            } else {
                IndirectExecutionSetEXT::null()
            },
            indirect_commands_layout: li.layout,
            max_sequence_count: count,
            max_draw_count: count,
            ..Default::default()
        };
        if !cross_pso {
            mr_info.p_next = (&raw mut pipe_info_req).cast();
        }
        // SAFETY: valid memory requirements query.
        let mr = unsafe { rt.dgc.get_generated_commands_memory_requirements(&mr_info) };
        let Some(arena) = self.arena.as_mut() else {
            return false;
        };
        let need_pp = mr.size.max(1);
        let Some((pp_va, pp_size)) = arena.dgc.alloc_preprocess(
            &self.dev_ref,
            need_pp,
            mr.alignment,
            &mut arena.dgc_retired_preprocess,
        ) else {
            return false;
        };

        // Upload gather entries before recording if indirect draws are present.
        let gather_upload = if !gather.is_empty() {
            let gbytes = (gather.len() * std::mem::size_of::<GatherEntry>()) as u64;
            let Some((gva, gptr)) =
                arena
                    .dgc
                    .alloc_upload(&self.dev_ref, gbytes, 16, &mut arena.dgc_retired_uploads)
            else {
                return false;
            };
            unsafe {
                std::ptr::copy_nonoverlapping(gather.as_ptr().cast::<u8>(), gptr, gbytes as usize);
            }
            Some((gva, gather.len() as u32))
        } else {
            None
        };

        let gather_count = gather_upload.as_ref().map_or(0, |&(_, c)| c);
        let batch_idx = dgc::record_recent_batch(dgc::RecentBatch {
            batch_idx: 0,
            count,
            kind: match kind {
                DrawKind::Draw => 0,
                DrawKind::DrawIndexed => 1,
                DrawKind::Mesh => 2,
                DrawKind::Dispatch => 3,
            },
            cross_pso,
            any_uav,
            push_bytes,
            vb_mask,
            shader_stages,
            gather_count,
            seq_va,
            pp_va,
            pp_size,
        });
        if batch_idx < 16 {
            tracing::info!(
                batch_idx,
                count,
                ?kind,
                cross_pso,
                any_uav,
                push_bytes,
                vb_mask,
                shader_stages,
                gather_count,
                seq_va,
                pp_va,
                pp_size,
                pass_open = self.pass_open,
                "dgc batch emit"
            );
        }

        if in_pass && has_indirect {
            debug_assert!(false, "in-pass DGC batch cannot contain indirect draws");
            return false;
        }

        // Flush pending barriers outside the render pass and bind descriptor
        // buffers/heaps BEFORE Step 1 (gather CS) so `emit_dgc_batch` never
        // returns `false` after mutating `self.cb`.
        if !in_pass {
            self.emit_barrier();
        }
        let first_pipe = entries[0].pipe;
        if !self.root_views_ready(GFX, &first_pipe) || !self.bind_heaps(GFX, &first_pipe) {
            return false;
        }
        if has_indirect {
            self.reads_indirect();
            self.pay_indirect();
        }

        // Step 1: Batched GPU BDA arg-gather CS for indirect draws (outside pass only).
        if let Some((entries_va, gcount)) = gather_upload {
            // `pay_indirect()` only syncs to DRAW_INDIRECT | INDIRECT_COMMAND_READ;
            // the Gather CS reads `args_buf` via COMPUTE_SHADER | SHADER_READ (BDA).
            let pre_mb = vk::MemoryBarrier2::default()
                .src_stage_mask(
                    vk::PipelineStageFlags2::COMPUTE_SHADER
                        | vk::PipelineStageFlags2::TRANSFER
                        | vk::PipelineStageFlags2::ALL_GRAPHICS,
                )
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ);
            let pre_dep =
                vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&pre_mb));
            unsafe { self.dev.cmd_pipeline_barrier2(self.cb, &pre_dep) };
            let (gp, gl) = rt.gather_pipeline();
            let push = GatherPush {
                entries_va,
                seq_base_va: seq_va,
                count: gcount,
                _pad: 0,
            };
            let groups = gcount.div_ceil(64);
            unsafe {
                self.dev
                    .cmd_bind_pipeline(self.cb, vk::PipelineBindPoint::COMPUTE, gp);
                let bytes = std::slice::from_raw_parts(
                    (&raw const push).cast::<u8>(),
                    std::mem::size_of::<GatherPush>(),
                );
                self.dev
                    .cmd_push_constants(self.cb, gl, vk::ShaderStageFlags::COMPUTE, 0, bytes);
                self.dev.cmd_dispatch(self.cb, groups, 1, 1);
            }
            let mb = vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::from_raw(
                    PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT,
                ))
                .dst_access_mask(vk::AccessFlags2::from_raw(
                    ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT,
                ));
            let dep = vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&mb));
            unsafe { self.dev.cmd_pipeline_barrier2(self.cb, &dep) };
            self.part_dirty = true;
            self.w4.note(stage_track::W_C);
            // Gather CS clobbered compute pipeline + push block.
            self.st.bound_pipeline[CMP] = vk::Pipeline::null();
            self.st.pipe_dirty[CMP] = true;
            self.st.push_owner = None;
            self.st.push_memo.forget();
            dgc::COUNTERS
                .gather_draws
                .fetch_add(u64::from(gcount), Ordering::Relaxed);
        }

        // Step 2: Bind dynamic state and state pipeline.
        self.fixed_state(first_pipe.strip_cut);
        unsafe {
            self.dev
                .cmd_bind_pipeline(self.cb, vk::PipelineBindPoint::GRAPHICS, state_pipe);
        }

        // Step 3: Preprocess generated commands (`stateCommandBuffer = self.cb`).
        let mut pipe_info_cmd = GeneratedCommandsPipelineInfoEXT::new(state_pipe);
        let mut gen_info = GeneratedCommandsInfoEXT {
            shader_stages: li.shader_stages,
            indirect_execution_set: if cross_pso {
                IndirectExecutionSetEXT(exec_set)
            } else {
                IndirectExecutionSetEXT::null()
            },
            indirect_commands_layout: li.layout,
            indirect_address: seq_va,
            indirect_address_size: seq_bytes,
            preprocess_address: pp_va,
            preprocess_size: pp_size,
            max_sequence_count: count,
            sequence_count_address: 0,
            max_draw_count: count,
            ..Default::default()
        };
        if !cross_pso {
            gen_info.p_next = (&raw mut pipe_info_cmd).cast();
        }
        if in_pass {
            // In-pass DGC: layout created without EXPLICIT_PREPROCESS_BIT_EXT,
            // no preprocess command, no barrier, no open_pass_no_split().
            unsafe {
                rt.dgc
                    .cmd_execute_generated_commands(self.cb, false, &gen_info);
            }
        } else {
            if explicit_preprocess {
                unsafe {
                    rt.dgc
                        .cmd_preprocess_generated_commands(self.cb, &gen_info, self.cb);
                }

                // Step 4: Barrier COMMAND_PREPROCESS -> DRAW_INDIRECT | COMMAND_PREPROCESS.
                let mb = vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::from_raw(
                        PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT,
                    ))
                    .src_access_mask(vk::AccessFlags2::from_raw(
                        ACCESS_2_COMMAND_PREPROCESS_WRITE_BIT_EXT,
                    ))
                    .dst_stage_mask(
                        vk::PipelineStageFlags2::DRAW_INDIRECT
                            | vk::PipelineStageFlags2::from_raw(
                                PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT,
                            ),
                    )
                    .dst_access_mask(
                        vk::AccessFlags2::INDIRECT_COMMAND_READ
                            | vk::AccessFlags2::from_raw(ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT),
                    );
                let dep = vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&mb));
                unsafe { self.dev.cmd_pipeline_barrier2(self.cb, &dep) };
            }

            // Step 5: Open render pass lazily (never splitting `self.cb` after preprocess!),
            // re-bind `state_pipe` inside the pass (matching Kill-Test 3 Scenario A2),
            // and emit ONE execute call!
            self.open_pass_no_split();
            unsafe {
                self.dev
                    .cmd_bind_pipeline(self.cb, vk::PipelineBindPoint::GRAPHICS, state_pipe);
                rt.dgc
                    .cmd_execute_generated_commands(self.cb, explicit_preprocess, &gen_info);
            }
        }
        if has_indirect {
            self.read_done();
        }

        // Step 6: Propagate state & invalidate shadows mutated by DGC on GPU.
        self.pass_work += count;
        self.seg_work += 1;
        self.w4.note(stage_track::W_G);
        if any_uav {
            self.shader_dirty |= crate::sync::DIRTY_GFX_UAV;
            self.pass_dirty = true;
            self.stages.storage_written();
        }
        self.st.bound_pipeline[GFX] = vk::Pipeline::null();
        self.st.pipe_dirty[GFX] = true;
        self.st.args_dirty[GFX] = true;
        self.st.args_dirty_stages[GFX] = u8::MAX;
        self.st.push_owner = None;
        self.st.push_whole[GFX] = true;
        self.st.push_memo.forget();
        self.st.dirty |= D_INDEX | D_VERTEX;
        self.st.vertex_args.forget();

        dgc::COUNTERS.batches.fetch_add(1, Ordering::Relaxed);
        dgc::COUNTERS
            .draws
            .fetch_add(u64::from(count), Ordering::Relaxed);
        if !cross_pso {
            dgc::COUNTERS
                .same_pso_batches
                .fetch_add(1, Ordering::Relaxed);
        }
        if in_pass {
            dgc::COUNTERS
                .in_pass_batches
                .fetch_add(1, Ordering::Relaxed);
            dgc::COUNTERS
                .in_pass_draws
                .fetch_add(u64::from(count), Ordering::Relaxed);
        }
        true
    }

    /// Replays a small or fallback DGC batch via standard direct `vkCmd*` calls.
    fn replay_dgc_direct(&mut self, entries: Vec<DgcEntry>) {
        let has_indirect = entries
            .iter()
            .any(|e| matches!(e.action, DgcAction::Indirect { .. }));
        // Always flush pending barriers (and pay indirect visibility outside the
        // render pass, matching `Recorder::indirect_direct`).
        self.emit_barrier();
        if has_indirect {
            self.reads_indirect();
            self.pay_indirect();
        }
        self.ensure_pass();
        for e in entries {
            unsafe {
                self.dev.cmd_bind_pipeline(
                    self.cb,
                    vk::PipelineBindPoint::GRAPHICS,
                    e.pipe.pipeline,
                );
            }
            self.st.bound_pipeline[GFX] = e.pipe.pipeline;
            self.st.pipe_dirty[GFX] = false;
            self.st
                .on_gfx_pipeline_bound(e.pipe.has_dynamic_stride, lean::vb_stride_keep_on());
            if !self.root_views_ready(GFX, &e.pipe) || !self.bind_heaps(GFX, &e.pipe) {
                continue;
            }
            let size = (e.pipe.push_bytes as usize).min(PUSH_BLOCK);
            if size > 0 {
                unsafe {
                    self.dev.cmd_push_constants(
                        self.cb,
                        e.pipe.layout,
                        vk::ShaderStageFlags::ALL,
                        0,
                        &e.push[..size],
                    );
                }
            }
            self.st.push_owner = Some(GFX);
            self.st.push_whole[GFX] = true;
            self.fixed_state(e.pipe.strip_cut);
            if let Some((buf, off, _len, ty)) = e.index {
                unsafe { self.dev.cmd_bind_index_buffer(self.cb, buf, off, ty) };
                self.st.dirty &= !D_INDEX;
            }
            for &(slot_i, (buf, off, len, stride)) in &e.vertex[..e.vb_count as usize] {
                let sz = if len == 0 { vk::WHOLE_SIZE } else { len };
                unsafe {
                    self.dev.cmd_bind_vertex_buffers2(
                        self.cb,
                        slot_i,
                        &[buf],
                        &[off],
                        Some(&[sz]),
                        Some(&[stride]),
                    );
                }
            }
            self.st.dirty &= !D_VERTEX;
            self.st.vertex_args.forget();
            self.crumb();
            match e.action {
                DgcAction::Draw {
                    vertices,
                    instances,
                    first_vertex,
                    first_instance,
                } => unsafe {
                    self.dev
                        .cmd_draw(self.cb, vertices, instances, first_vertex, first_instance);
                },
                DgcAction::DrawIndexed {
                    indices,
                    instances,
                    first_index,
                    vertex_offset,
                    first_instance,
                } => unsafe {
                    self.dev.cmd_draw_indexed(
                        self.cb,
                        indices,
                        instances,
                        first_index,
                        vertex_offset,
                        first_instance,
                    );
                },
                DgcAction::Mesh { x, y, z } => {
                    if let Some(mesh) = self.pool.mesh.as_ref() {
                        unsafe { mesh.cmd_draw_mesh_tasks(self.cb, x, y, z) };
                    }
                }
                DgcAction::Indirect {
                    buf,
                    offset,
                    stride,
                    dwords,
                    ..
                } => unsafe {
                    match dwords {
                        5 => self
                            .dev
                            .cmd_draw_indexed_indirect(self.cb, buf, offset, 1, stride),
                        4 => self.dev.cmd_draw_indirect(self.cb, buf, offset, 1, stride),
                        3 => {
                            if let Some(mesh) = self.pool.mesh.as_ref() {
                                mesh.cmd_draw_mesh_tasks_indirect(self.cb, buf, offset, 1, stride);
                            }
                        }
                        _ => {}
                    }
                },
            }
            self.pass_work += 1;
            if e.pipe.uav_writes {
                self.shader_dirty |= crate::sync::DIRTY_GFX_UAV;
                self.pass_dirty = true;
                self.stages.storage_written();
            }
        }
        if has_indirect {
            self.read_done();
        }
        // Replay may have been triggered AFTER the caller mutated `self.st` for
        // a newer draw (new pipeline, push args, IB, or VBs), and replay pushed
        // `e.push` directly without updating `push_memo`. Invalidate all GPU
        // shadows so the next draw re-syncs cleanly with zero stale Wave 35 diff.
        self.st.bound_pipeline[GFX] = vk::Pipeline::null();
        self.st.pipe_dirty[GFX] = true;
        self.st.push_owner = None;
        self.st.push_memo.forget();
        self.st.push_whole[GFX] = true;
        self.st.args_dirty[GFX] = true;
        self.st.args_dirty_stages[GFX] = u8::MAX;
        self.st.dirty |= D_INDEX | D_VERTEX;
        self.st.vertex_args.forget();
        self.st.args_dirty_stages[GFX] = u8::MAX;
        self.st.dirty |= D_INDEX | D_VERTEX;
    }
}

/// Action encoded inside a same-PSO compute DGC batch entry.
#[derive(Clone, Copy)]
pub(super) enum DgcComputeAction {
    Direct {
        x: u32,
        y: u32,
        z: u32,
    },
    Indirect {
        buf: vk::Buffer,
        offset: u64,
        src_va: vk::DeviceAddress,
    },
}

#[derive(Clone)]
pub(super) struct DgcComputeEntry {
    pub(super) pipe: Pipeline,
    pub(super) push: [u8; PUSH_BLOCK],
    pub(super) action: DgcComputeAction,
}

/// Pending batch of consecutive same-PSO compute dispatches (no intervening barriers).
pub(super) struct DgcComputeBatch {
    entries: Vec<DgcComputeEntry>,
    same_pipe: vk::Pipeline,
    layout: vk::PipelineLayout,
    push_bytes: u32,
    addr_cache: Vec<(vk::Buffer, vk::DeviceAddress)>,
}

impl DgcComputeBatch {
    pub(super) fn new() -> Self {
        Self {
            entries: Vec::new(),
            same_pipe: vk::Pipeline::null(),
            layout: vk::PipelineLayout::null(),
            push_bytes: 0,
            addr_cache: Vec::new(),
        }
    }

    #[inline]
    pub(super) fn is_pending(&self) -> bool {
        !self.entries.is_empty()
    }

    pub(super) fn reset_for_recording(&mut self) {
        self.entries.clear();
        self.same_pipe = vk::Pipeline::null();
        self.layout = vk::PipelineLayout::null();
        self.push_bytes = 0;
        self.addr_cache.clear();
    }

    fn clear_open(&mut self) {
        self.same_pipe = vk::Pipeline::null();
        self.layout = vk::PipelineLayout::null();
        self.push_bytes = 0;
        self.addr_cache.clear();
    }

    fn buf_addr(&mut self, dev: &ash::Device, buf: vk::Buffer) -> vk::DeviceAddress {
        for &(b, a) in &self.addr_cache {
            if b == buf {
                return a;
            }
        }
        // SAFETY: all title and arena buffers in `victory-vk` carry `SHADER_DEVICE_ADDRESS`.
        let a = unsafe {
            dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf))
        };
        if self.addr_cache.len() < 64 {
            self.addr_cache.push((buf, a));
        }
        a
    }
}

impl Recorder {
    fn snapshot_compute_push(&self, p: &Pipeline, push_bytes: u32) -> [u8; PUSH_BLOCK] {
        let mut push = [0u8; PUSH_BLOCK];
        let size = push_bytes as usize;
        for (s, sp) in p.push.iter().enumerate() {
            let views = usize::from(sp.root_views).min(MAX_VIEWS);
            let words = usize::from(sp.user_words).min(MAX_WORDS);
            let base = usize::from(sp.base);
            let user = base + views * 8;
            if user + words * 4 > size {
                continue;
            }
            let part = &self.st.args[CMP][s];
            for (i, &v) in part.views[..views].iter().enumerate() {
                let at = base + i * 8;
                push[at..at + 8].copy_from_slice(&v.to_le_bytes());
            }
            for (i, &w) in part.words[..words].iter().enumerate() {
                let at = user + i * 4;
                push[at..at + 4].copy_from_slice(&w.to_le_bytes());
            }
            if sp.rooms != 0 {
                let sink = self.heaps.root_views.sink;
                put_rooms(&mut push[..size], part, sp, self.rv_limit, sink);
            }
        }
        push
    }

    fn compute_dgc_eligible(&self) -> Option<(Pipeline, u32)> {
        let rt = self.pool.dgc_rt.as_ref()?;
        if dgc::dgc_mode() == DgcMode::Off || !dgc::compute_enabled() {
            return None;
        }
        if self.crumbs.is_some() || !self.quiet || !self.w30 || self.read_next {
            return None;
        }
        let supported = rt
            .dgc
            .props
            .supported_indirect_commands_shader_stages
            .as_raw();
        if (vk::ShaderStageFlags::COMPUTE.as_raw() & !supported) != 0 {
            return None;
        }
        let p = self.st.pipeline[CMP]?;
        if p.pipeline == vk::Pipeline::null()
            || p.uses_ray_query
            || p.robust
            || p.push.iter().any(|s| s.bounded != 0)
        {
            return None;
        }
        let push_bytes = ((p.push_bytes as usize).min(PUSH_BLOCK) as u32 + 3) & !3;
        Some((p, push_bytes))
    }

    /// Attempts to queue a direct compute dispatch `(x, y, z)` into the
    /// same-PSO compute DGC batch. Returns `false` if caller should emit normally
    /// (guaranteeing any prior pending DGC batch has been flushed first).
    pub(super) fn dgc_try_dispatch(&mut self, x: u32, y: u32, z: u32) -> bool {
        let Some((p, push_bytes)) = self.compute_dgc_eligible() else {
            self.flush_dgc();
            return false;
        };
        if self.dgc_batch.is_pending() {
            self.flush_dgc();
        }
        if !self.dgc_compute.entries.is_empty() {
            let compat = self.dgc_compute.same_pipe == p.pipeline
                && self.dgc_compute.layout == p.layout
                && self.dgc_compute.push_bytes == push_bytes;
            if !compat {
                self.flush_dgc_compute();
            }
        }
        if self.dgc_compute.entries.is_empty() {
            self.dgc_compute.same_pipe = p.pipeline;
            self.dgc_compute.layout = p.layout;
            self.dgc_compute.push_bytes = push_bytes;
        }
        let push = self.snapshot_compute_push(&p, push_bytes);
        self.dgc_compute.entries.push(DgcComputeEntry {
            pipe: p,
            push,
            action: DgcComputeAction::Direct { x, y, z },
        });
        if self.dgc_compute.entries.len() >= DGC_MAX_BATCH {
            self.flush_dgc_compute();
        }
        true
    }

    /// Attempts to queue `max_count` consecutive indirect compute dispatches
    /// (`count == None`) into the same-PSO compute DGC batch. All-or-nothing:
    /// returns `false` if ineligible (after flushing any prior pending batch).
    pub(super) fn dgc_try_dispatch_indirect_batch(
        &mut self,
        buf: vk::Buffer,
        offset: u64,
        stride: u32,
        max_count: u32,
    ) -> bool {
        if max_count == 0 || max_count > 64 || dgc::no_gather() {
            self.flush_dgc();
            return false;
        }
        let Some((p, push_bytes)) = self.compute_dgc_eligible() else {
            self.flush_dgc();
            return false;
        };
        let va = self.dgc_compute.buf_addr(&self.dev, buf);
        if va == 0 {
            self.flush_dgc();
            return false;
        }
        if self.dgc_batch.is_pending() {
            self.flush_dgc();
        }
        if !self.dgc_compute.entries.is_empty() {
            let compat = self.dgc_compute.same_pipe == p.pipeline
                && self.dgc_compute.layout == p.layout
                && self.dgc_compute.push_bytes == push_bytes
                && self.dgc_compute.entries.len() + max_count as usize <= DGC_MAX_BATCH;
            if !compat {
                self.flush_dgc_compute();
            }
        }
        if self.dgc_compute.entries.is_empty() {
            self.dgc_compute.same_pipe = p.pipeline;
            self.dgc_compute.layout = p.layout;
            self.dgc_compute.push_bytes = push_bytes;
        }
        let push = self.snapshot_compute_push(&p, push_bytes);
        for i in 0..u64::from(max_count) {
            let off = offset + i * u64::from(stride);
            self.dgc_compute.entries.push(DgcComputeEntry {
                pipe: p,
                push,
                action: DgcComputeAction::Indirect {
                    buf,
                    offset: off,
                    src_va: va + off,
                },
            });
        }
        if self.dgc_compute.entries.len() >= DGC_MAX_BATCH {
            self.flush_dgc_compute();
        }
        true
    }

    /// Flushes any queued same-PSO compute DGC dispatches.
    pub(super) fn flush_dgc_compute(&mut self) {
        if self.dgc_compute.entries.is_empty() {
            return;
        }
        let entries = std::mem::take(&mut self.dgc_compute.entries);
        let same_pipe = self.dgc_compute.same_pipe;
        let layout = self.dgc_compute.layout;
        let push_bytes = self.dgc_compute.push_bytes;
        self.dgc_compute.clear_open();

        dgc::maybe_log_counters();

        if entries.len() < dgc::compute_min_batch() {
            dgc::COUNTERS
                .compute_fallback_small
                .fetch_add(entries.len() as u64, Ordering::Relaxed);
            self.replay_dgc_compute_direct(entries);
            return;
        }

        let ok = self.emit_dgc_compute_batch(&entries, same_pipe, layout, push_bytes);
        if ok {
            self.dgc_compute.entries = {
                let mut v = entries;
                v.clear();
                v
            };
        } else {
            dgc::COUNTERS
                .compute_fallback_small
                .fetch_add(entries.len() as u64, Ordering::Relaxed);
            self.replay_dgc_compute_direct(entries);
        }
    }

    fn emit_dgc_compute_batch(
        &mut self,
        entries: &[DgcComputeEntry],
        same_pipe: vk::Pipeline,
        layout: vk::PipelineLayout,
        push_bytes: u32,
    ) -> bool {
        let explicit_preprocess = !dgc::no_preprocess() && !dgc::compute_no_preprocess();
        let Some(rt) = self.pool.dgc_rt.as_ref().map(Arc::clone) else {
            return false;
        };
        let key = LayoutKey {
            kind: DrawKind::Dispatch,
            cross_pso: false,
            explicit_preprocess,
            push_bytes,
            vb_mask: 0,
            shader_stages: vk::ShaderStageFlags::COMPUTE.as_raw(),
            layout_raw: vk::Handle::as_raw(layout),
        };
        let Some(li) = rt.layout(key) else {
            return false;
        };

        let count = entries.len() as u32;
        let seq_bytes = u64::from(li.stride) * u64::from(count);
        let Some(arena) = self.arena.as_mut() else {
            return false;
        };
        let Some((seq_va, seq_ptr)) =
            arena
                .dgc
                .alloc_upload(&self.dev_ref, seq_bytes, 16, &mut arena.dgc_retired_uploads)
        else {
            return false;
        };

        // SAFETY: `seq_ptr` is valid for `seq_bytes` bytes.
        unsafe { std::ptr::write_bytes(seq_ptr, 0, seq_bytes as usize) };

        let mut gather: Vec<GatherEntry> = Vec::new();
        let mut has_indirect = false;

        for (idx, e) in entries.iter().enumerate() {
            let base = (idx as u64) * u64::from(li.stride);
            // SAFETY: `base + li.stride <= seq_bytes`.
            let dst = unsafe { seq_ptr.add(base as usize) };
            if push_bytes > 0 {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        e.push.as_ptr(),
                        dst.add(li.push_off as usize),
                        push_bytes as usize,
                    );
                }
            }
            let action_dst = unsafe { dst.add(li.action_off as usize) };
            match e.action {
                DgcComputeAction::Direct { x, y, z } => {
                    let cmd = [x, y, z];
                    unsafe {
                        std::ptr::copy_nonoverlapping(cmd.as_ptr().cast::<u8>(), action_dst, 12);
                    }
                }
                DgcComputeAction::Indirect { src_va, .. } => {
                    has_indirect = true;
                    gather.push(GatherEntry {
                        src_va,
                        dst_offset: (base as u32) + li.action_off,
                        dwords: 3,
                    });
                }
            }
        }

        let mut pipe_info_req = GeneratedCommandsPipelineInfoEXT::new(same_pipe);
        let mut mr_info = GeneratedCommandsMemoryRequirementsInfoEXT {
            indirect_execution_set: IndirectExecutionSetEXT::null(),
            indirect_commands_layout: li.layout,
            max_sequence_count: count,
            max_draw_count: count,
            ..Default::default()
        };
        mr_info.p_next = (&raw mut pipe_info_req).cast();
        // SAFETY: valid memory requirements query.
        let mr = unsafe { rt.dgc.get_generated_commands_memory_requirements(&mr_info) };
        let Some(arena) = self.arena.as_mut() else {
            return false;
        };
        let need_pp = mr.size.max(1);
        let Some((pp_va, pp_size)) = arena.dgc.alloc_preprocess(
            &self.dev_ref,
            need_pp,
            mr.alignment,
            &mut arena.dgc_retired_preprocess,
        ) else {
            return false;
        };

        let gather_upload = if !gather.is_empty() {
            let gbytes = (gather.len() * std::mem::size_of::<GatherEntry>()) as u64;
            let Some((gva, gptr)) =
                arena
                    .dgc
                    .alloc_upload(&self.dev_ref, gbytes, 16, &mut arena.dgc_retired_uploads)
            else {
                return false;
            };
            unsafe {
                std::ptr::copy_nonoverlapping(gather.as_ptr().cast::<u8>(), gptr, gbytes as usize);
            }
            Some((gva, gather.len() as u32))
        } else {
            None
        };

        let gather_count = gather_upload.as_ref().map_or(0, |&(_, c)| c);
        dgc::record_recent_batch(dgc::RecentBatch {
            batch_idx: 0,
            count,
            kind: 3,
            cross_pso: false,
            any_uav: true,
            push_bytes,
            vb_mask: 0,
            shader_stages: vk::ShaderStageFlags::COMPUTE.as_raw(),
            gather_count,
            seq_va,
            pp_va,
            pp_size,
        });

        self.retain_non_uav_discarded();
        self.end_pass(PassEnd::Compute);
        self.emit_barrier();
        let first_pipe = entries[0].pipe;
        if !self.root_views_ready(CMP, &first_pipe) || !self.bind_heaps(CMP, &first_pipe) {
            return false;
        }
        if has_indirect {
            self.reads_indirect();
            self.pay_indirect();
        }

        if let Some((entries_va, gcount)) = gather_upload {
            let pre_mb = vk::MemoryBarrier2::default()
                .src_stage_mask(
                    vk::PipelineStageFlags2::COMPUTE_SHADER
                        | vk::PipelineStageFlags2::TRANSFER
                        | vk::PipelineStageFlags2::ALL_GRAPHICS,
                )
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ);
            let pre_dep =
                vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&pre_mb));
            unsafe { self.dev.cmd_pipeline_barrier2(self.cb, &pre_dep) };
            let (gp, gl) = rt.gather_pipeline();
            let push = GatherPush {
                entries_va,
                seq_base_va: seq_va,
                count: gcount,
                _pad: 0,
            };
            let groups = gcount.div_ceil(64);
            unsafe {
                self.dev
                    .cmd_bind_pipeline(self.cb, vk::PipelineBindPoint::COMPUTE, gp);
                let bytes = std::slice::from_raw_parts(
                    (&raw const push).cast::<u8>(),
                    std::mem::size_of::<GatherPush>(),
                );
                self.dev
                    .cmd_push_constants(self.cb, gl, vk::ShaderStageFlags::COMPUTE, 0, bytes);
                self.dev.cmd_dispatch(self.cb, groups, 1, 1);
            }
            let mb = vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::from_raw(
                    PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT,
                ))
                .dst_access_mask(vk::AccessFlags2::from_raw(
                    ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT,
                ));
            let dep = vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&mb));
            unsafe { self.dev.cmd_pipeline_barrier2(self.cb, &dep) };
            dgc::COUNTERS
                .gather_draws
                .fetch_add(u64::from(gcount), Ordering::Relaxed);
        }

        // Bind target compute pipeline and preprocess/execute generated dispatches.
        unsafe {
            self.dev
                .cmd_bind_pipeline(self.cb, vk::PipelineBindPoint::COMPUTE, same_pipe);
        }
        let mut pipe_info_cmd = GeneratedCommandsPipelineInfoEXT::new(same_pipe);
        let mut gen_info = GeneratedCommandsInfoEXT {
            shader_stages: li.shader_stages,
            indirect_execution_set: IndirectExecutionSetEXT::null(),
            indirect_commands_layout: li.layout,
            indirect_address: seq_va,
            indirect_address_size: seq_bytes,
            preprocess_address: pp_va,
            preprocess_size: pp_size,
            max_sequence_count: count,
            sequence_count_address: 0,
            max_draw_count: count,
            ..Default::default()
        };
        gen_info.p_next = (&raw mut pipe_info_cmd).cast();

        if explicit_preprocess {
            unsafe {
                rt.dgc
                    .cmd_preprocess_generated_commands(self.cb, &gen_info, self.cb);
            }
            let mb = vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::from_raw(
                    PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT,
                ))
                .src_access_mask(vk::AccessFlags2::from_raw(
                    ACCESS_2_COMMAND_PREPROCESS_WRITE_BIT_EXT,
                ))
                .dst_stage_mask(
                    vk::PipelineStageFlags2::DRAW_INDIRECT
                        | vk::PipelineStageFlags2::from_raw(
                            PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT,
                        ),
                )
                .dst_access_mask(
                    vk::AccessFlags2::INDIRECT_COMMAND_READ
                        | vk::AccessFlags2::from_raw(ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT),
                );
            let dep = vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&mb));
            unsafe { self.dev.cmd_pipeline_barrier2(self.cb, &dep) };
        }
        unsafe {
            rt.dgc
                .cmd_execute_generated_commands(self.cb, explicit_preprocess, &gen_info);
        }
        if has_indirect {
            self.read_done();
        }

        self.shader_dirty |= crate::sync::DIRTY_COMPUTE;
        self.part_dirty = true;
        if !self.hoist_ranges {
            self.may_write = true;
        }
        self.seg_work += 1;
        self.w4.note(stage_track::W_C);
        self.st.bound_pipeline[CMP] = vk::Pipeline::null();
        self.st.pipe_dirty[CMP] = true;
        self.st.args_dirty[CMP] = true;
        self.st.args_dirty_stages[CMP] = u8::MAX;
        self.st.push_owner = None;
        self.st.push_whole[CMP] = true;
        self.st.push_memo.forget();

        dgc::COUNTERS
            .compute_batches
            .fetch_add(1, Ordering::Relaxed);
        dgc::COUNTERS
            .compute_dispatches
            .fetch_add(u64::from(count), Ordering::Relaxed);
        true
    }

    fn replay_dgc_compute_direct(&mut self, entries: Vec<DgcComputeEntry>) {
        let has_indirect = entries
            .iter()
            .any(|e| matches!(e.action, DgcComputeAction::Indirect { .. }));
        self.retain_non_uav_discarded();
        self.end_pass(PassEnd::Compute);
        self.emit_barrier();
        if has_indirect {
            self.reads_indirect();
            self.pay_indirect();
        }
        for e in entries {
            unsafe {
                self.dev.cmd_bind_pipeline(
                    self.cb,
                    vk::PipelineBindPoint::COMPUTE,
                    e.pipe.pipeline,
                );
            }
            self.st.bound_pipeline[CMP] = e.pipe.pipeline;
            self.st.pipe_dirty[CMP] = false;
            if !self.root_views_ready(CMP, &e.pipe) || !self.bind_heaps(CMP, &e.pipe) {
                continue;
            }
            let size = (e.pipe.push_bytes as usize).min(PUSH_BLOCK);
            if size > 0 {
                unsafe {
                    self.dev.cmd_push_constants(
                        self.cb,
                        e.pipe.layout,
                        vk::ShaderStageFlags::ALL,
                        0,
                        &e.push[..size],
                    );
                }
            }
            self.crumb();
            match e.action {
                DgcComputeAction::Direct { x, y, z } => {
                    self.card_groups(u64::from(x) * u64::from(y) * u64::from(z));
                    unsafe { self.dev.cmd_dispatch(self.cb, x, y, z) };
                }
                DgcComputeAction::Indirect { buf, offset, .. } => unsafe {
                    self.dev.cmd_dispatch_indirect(self.cb, buf, offset);
                },
            }
            self.shader_dirty |= crate::sync::DIRTY_COMPUTE;
            self.part_dirty = true;
            if !self.hoist_ranges {
                self.may_write = true;
            }
            self.w4.note(stage_track::W_C);
        }
        if has_indirect {
            self.read_done();
        }
        self.st.bound_pipeline[CMP] = vk::Pipeline::null();
        self.st.pipe_dirty[CMP] = true;
        self.st.push_owner = None;
        self.st.push_memo.forget();
        self.st.push_whole[CMP] = true;
        self.st.args_dirty[CMP] = true;
        self.st.args_dirty_stages[CMP] = u8::MAX;
    }
}
