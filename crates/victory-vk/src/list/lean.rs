//! `VICTORY_VK_REC_LEAN` (default on; `=0`: every draw and dispatch looks at
//! everything, as before): what a draw or dispatch does on the processor when
//! little changed since the one before it.
//!
//! The recorder emits no command twice, but it found that out anew at each
//! call: it copied the pipeline (over 160 bytes), looked through its six stages
//! three times (bounded views twice, room words once), asked for the set-2
//! ring twice, zeroed and compared the whole push block for one changed word,
//! and, when one vertex buffer changed, zeroed 1 KiB to bind them all again.
//!
//! - What the stages say is read once, when the pipeline is set ([`Facts`]).
//! - [`Recorder::binds_hold`] is the one question that `root_views_ready` and
//!   `bind_heaps` ask piecemeal: would both do nothing. If not, they run.
//! - A vertex buffer is bound again only if it changed ([`VertexArgs`]), all of
//!   them after a pipeline was bound: one made without the dynamic stride
//!   leaves the strides on the command buffer undefined.
//!
//! What the driver is told is the same at every draw and dispatch, the binds
//! of unchanged vertex buffers aside.

use std::sync::OnceLock;

use ash::vk;

use super::*;
use crate::shader::pipeline::{Pipeline, StagePush};

/// `VICTORY_VK_REC_FAST_PATH` (default on; `=0` off): fast handle check in
/// `set_pipeline`, preserved `push_whole` across identical push layouts,
/// per-stage dirty filtering, and 8-byte word compare/copy in `push_changed`.
#[inline]
pub(super) fn rec_fast_path_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_REC_FAST_PATH").map_or(true, |v| v.trim() != "0"))
}

/// `VICTORY_VK_VB_STRIDE_KEEP` (default on; `=0` off): keep bound vertex
/// buffer dynamic strides across graphics pipeline switches when both
/// pipelines enable `VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE` (re-emitting
/// only when transitioning back from a non-dynamic-stride pipeline).
#[inline]
pub(super) fn vb_stride_keep_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_VB_STRIDE_KEEP").map_or(true, |v| v.trim() != "0"))
}

/// `VICTORY_VK_REC_LEAN`, read once.
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_REC_LEAN").map_or(true, |v| v.trim() != "0"))
}

/// Whether nothing looks at every name, write and call: the diagnostics
/// `VICTORY_VK_NAMED_SITES`, `_CB_VERIFY`, `_WATCH_WRITE`, `_CARD_TIME` and
/// `_CHAIN_TRACE` are all off. Each was asked at every draw or view.
/// `VICTORY_VK_REC_QUIET=0`: they still are.
pub(super) fn quiet() -> bool {
    static QUIET: OnceLock<bool> = OnceLock::new();
    *QUIET.get_or_init(|| {
        std::env::var("VICTORY_VK_REC_QUIET").map_or(true, |v| v.trim() != "0")
            && !crate::vram::named_sites_on()
            && !crate::mem::copyback::verify_on()
            && watched_write().is_none()
            && !card_time::on()
            && !chain_trace::on()
    })
}

/// What a call asks of the set pipeline's stages.
#[derive(Clone, Copy, Default)]
pub(super) struct Facts {
    /// `Recorder::needs_rv`.
    needs_rv: bool,
    /// Some stage has room words (Wave 30).
    rooms: bool,
    /// Bit `s`: stage `s` has a part of the push block.
    pub(super) parts: u8,
}

impl Facts {
    pub(super) fn of(p: &Pipeline, needs_rv: bool) -> Facts {
        let part = |s: &StagePush| s.root_views != 0 || s.user_words != 0 || s.rooms != 0;
        Facts {
            needs_rv,
            rooms: p.push.iter().any(|s| s.rooms != 0),
            parts: (0..p.push.len()).fold(0, |m, s| m | (u8::from(part(&p.push[s])) << s)),
        }
    }
}

/// The set vertex buffers as `vkCmdBindVertexBuffers2` takes them.
pub(super) struct VertexArgs {
    buffers: [vk::Buffer; MAX_VERTEX_SLOTS],
    offsets: [u64; MAX_VERTEX_SLOTS],
    sizes: [u64; MAX_VERTEX_SLOTS],
    strides: [u64; MAX_VERTEX_SLOTS],
    /// The slots that are set, and of them those not bound as they are now.
    set: u32,
    changed: u32,
}

impl VertexArgs {
    pub(super) fn new() -> VertexArgs {
        VertexArgs {
            buffers: [vk::Buffer::null(); MAX_VERTEX_SLOTS],
            offsets: [0; MAX_VERTEX_SLOTS],
            sizes: [0; MAX_VERTEX_SLOTS],
            strides: [0; MAX_VERTEX_SLOTS],
            set: 0,
            changed: 0,
        }
    }

    /// Slot `slot` is now `(buffer, offset, len, stride)`.
    #[inline]
    pub(super) fn put(&mut self, slot: usize, (buffer, offset, len, stride): VertexView) {
        self.buffers[slot] = buffer;
        self.offsets[slot] = offset;
        self.sizes[slot] = if len == 0 { vk::WHOLE_SIZE } else { len };
        self.strides[slot] = stride;
        self.set |= 1 << slot;
        self.changed |= 1 << slot;
    }

    /// Nothing on the command buffer is to be relied on.
    #[inline]
    pub(super) fn forget(&mut self) {
        self.changed = self.set;
    }

    /// Bitmask of vertex buffer slots that have been written in this recording.
    #[inline]
    pub(super) fn set_mask(&self) -> u32 {
        self.set
    }

    /// Bitmask of vertex buffer slots pending a bind (`vkCmdBindVertexBuffers2`).
    #[cfg(test)]
    #[inline]
    pub(super) fn changed_mask(&self) -> u32 {
        self.changed
    }

    /// Drains all pending slot binds (as `flush_graphics_lean` does).
    #[cfg(test)]
    #[inline]
    pub(super) fn drain_changed(&mut self) {
        self.changed = 0;
    }

    /// O(1) reset for a recycled recorder (caller clears `Shadow::vertex` for
    /// all bits in [`Self::set_mask`]).
    #[inline]
    pub(super) fn clear_all(&mut self) {
        self.set = 0;
        self.changed = 0;
    }

    /// The next run of slots to bind, taken: its first slot and its length.
    #[inline]
    fn next(&mut self) -> Option<(usize, usize)> {
        if self.changed == 0 {
            return None;
        }
        let first = self.changed.trailing_zeros();
        let n = (self.changed >> first).trailing_ones();
        self.changed &= !(((1u64 << n) - 1) << first) as u32;
        Some((first as usize, n as usize))
    }
}

impl Recorder {
    /// Whether `root_views_ready` and `bind_heaps` would find everything as the
    /// pipeline of bind point `b` needs it, and record nothing.
    #[inline]
    fn binds_hold(&self, b: usize) -> bool {
        let (Some(p), Some(arena)) = (&self.st.pipeline[b], &self.arena) else {
            return false;
        };
        let st = &self.st;
        if st.heap_layout[b] != Some(p.layout) {
            return false;
        }
        if st.facts[b].needs_rv {
            // `rv_buf` is the ring's address whenever set 2 has been bound, and
            // `rv.ring == rv_key` that the record is in the ring in use.
            let rec = &self.rv[b];
            self.rv_clean[b]
                && rec.have
                && rec.ring == arena.rv_key()
                && st.rv_buf.is_some_and(|a| Some(a) == arena.rv_bound_at())
                && st.rv_bound[b] == Some((p.layout, rec.at))
        } else if self.w30 && arena.rv_rings.is_empty() {
            st.rv_buf == Some(0)
        } else {
            // (Without Wave 30 a pipeline that is not robust: as `bind_heaps`.)
            st.rv_buf.is_some_and(|a| Some(a) == arena.rv_bound_at())
        }
    }

    /// The pipeline of bind point `b`, its heaps, set-2 record and push block.
    #[inline]
    fn call_state(&mut self, b: usize) -> bool {
        let (bind_point, pipeline, has_dyn, robust) = match &self.st.pipeline[b] {
            Some(p) => (p.bind_point, p.pipeline, p.has_dynamic_stride, p.robust),
            None => return false,
        };
        if self.st.pipe_dirty[b] {
            if pipeline == vk::Pipeline::null() || pipeline != self.st.bound_pipeline[b] {
                // SAFETY: recording; the pipeline is alive until the list
                // has run (the frontend holds it).
                unsafe { self.dev.cmd_bind_pipeline(self.cb, bind_point, pipeline) };
                self.st.bound_pipeline[b] = pipeline;
                self.w30_counts[W30_VK_CMDS] += 1;
                if b == GFX {
                    self.st.on_gfx_pipeline_bound(has_dyn, vb_stride_keep_on());
                }
            }
            self.st.pipe_dirty[b] = false;
        }
        if self.binds_hold(b) {
            // As the two count a call that finds everything in place.
            if !self.st.facts[b].needs_rv {
                self.w30_counts[W30_RV_SKIPPED] += 1;
            }
            self.counters.robust_calls += u32::from(robust);
        } else {
            let Some(p) = self.st.pipeline[b] else {
                return false;
            };
            if !self.root_views_ready(b, &p) || !self.bind_heaps(b, &p) {
                return false;
            }
        }
        if (self.st.args_dirty[b] || self.st.push_owner != Some(b)) && !self.push_changed(b) {
            let Some(p) = self.st.pipeline[b] else {
                return false;
            };
            self.push_block(b, &p);
            self.st.push_whole[b] = false;
        }
        true
    }

    /// [`Self::push_block`] where the command buffer holds bind point `b`'s
    /// block for this very pipeline: only the stages' own words can differ, and
    /// they are compared where they are. False: not so, nothing done.
    #[inline]
    fn push_changed(&mut self, b: usize) -> bool {
        let (st, limit) = (&mut self.st, self.rv_limit);
        let Some(p) = &st.pipeline[b] else {
            return false;
        };
        let size = (p.push_bytes as usize).min(PUSH_BLOCK);
        if st.push_whole[b] || st.push_owner != Some(b) || !w35::on() {
            return false;
        }
        let Some(held) = st.push_memo.held(p.layout, size) else {
            return false;
        };
        let (mut lo, mut hi) = (usize::MAX, 0);
        let fast = rec_fast_path_on();
        let mut parts = if fast {
            st.facts[b].parts & st.args_dirty_stages[b]
        } else {
            st.facts[b].parts
        };
        while parts != 0 {
            let s = parts.trailing_zeros() as usize;
            parts &= parts - 1;
            let (part, sp) = (&st.args[b][s], &p.push[s]);
            let views = usize::from(sp.root_views).min(MAX_VIEWS);
            let words = usize::from(sp.user_words).min(MAX_WORDS);
            let base = usize::from(sp.base);
            let user = base + views * 8;
            if user + words * 4 > size {
                debug_assert!(false, "a stage part passes the push block");
                continue;
            }
            #[cfg(target_endian = "little")]
            if fast {
                let ptr = held.as_mut_ptr();
                for (i, &v) in part.views[..views].iter().enumerate() {
                    let at = base + i * 8;
                    // SAFETY: `at + 8 <= user <= size == held.len()`.
                    let old = unsafe { ptr.add(at).cast::<u64>().read_unaligned() };
                    if old != v {
                        // SAFETY: `at + 8 <= size == held.len()`.
                        unsafe { ptr.add(at).cast::<u64>().write_unaligned(v) };
                        let diff = old ^ v;
                        let first = if (diff as u32) != 0 { at } else { at + 4 };
                        let last = if (diff >> 32) != 0 { at + 8 } else { at + 4 };
                        lo = lo.min(first);
                        hi = hi.max(last);
                    }
                }
                for (i, &w) in part.words[..words].iter().enumerate() {
                    let at = user + i * 4;
                    // SAFETY: `at + 4 <= user + words * 4 <= size == held.len()`.
                    let old = unsafe { ptr.add(at).cast::<u32>().read_unaligned() };
                    if old != w {
                        // SAFETY: `at + 4 <= size == held.len()`.
                        unsafe { ptr.add(at).cast::<u32>().write_unaligned(w) };
                        lo = lo.min(at);
                        hi = hi.max(at + 4);
                    }
                }
                let rooms = usize::from(sp.rooms_at);
                if sp.rooms != 0 && rooms + sp.rooms.count_ones() as usize * 4 + 8 <= size {
                    for (i, room) in rooms_of(part, sp.rooms, limit).enumerate() {
                        let at = rooms + i * 4;
                        // SAFETY: `at + 4 <= rooms + count*4 <= size == held.len()`.
                        let old = unsafe { ptr.add(at).cast::<u32>().read_unaligned() };
                        if old != room {
                            // SAFETY: `at + 4 <= size == held.len()`.
                            unsafe { ptr.add(at).cast::<u32>().write_unaligned(room) };
                            lo = lo.min(at);
                            hi = hi.max(at + 4);
                        }
                    }
                }
                continue;
            }
            let _ = fast;
            let mut put = |at: usize, v: u32| {
                let was = &mut held[at..at + 4];
                if *was != v.to_le_bytes() {
                    was.copy_from_slice(&v.to_le_bytes());
                    lo = lo.min(at);
                    hi = hi.max(at + 4);
                }
            };
            for (i, &v) in part.views[..views].iter().enumerate() {
                put(base + i * 8, v as u32);
                put(base + i * 8 + 4, (v >> 32) as u32);
            }
            for (i, &w) in part.words[..words].iter().enumerate() {
                put(user + i * 4, w);
            }
            // (The sink behind the room words never changes.)
            let rooms = usize::from(sp.rooms_at);
            if sp.rooms != 0 && rooms + sp.rooms.count_ones() as usize * 4 + 8 <= size {
                for (i, room) in rooms_of(part, sp.rooms, limit).enumerate() {
                    put(rooms + i * 4, room);
                }
            }
        }
        st.args_dirty[b] = false;
        st.args_dirty_stages[b] = 0;
        if hi == 0 {
            self.w35_counts[w35::PUSH_SKIPPED] += 1;
            return true;
        }
        // SAFETY: recording; `p.layout` has one `ALL` range of at least
        // `p.push_bytes` bytes, and `[lo, hi)` is of whole words inside it.
        unsafe {
            self.dev.cmd_push_constants(
                self.cb,
                p.layout,
                vk::ShaderStageFlags::ALL,
                lo as u32,
                &held[lo..hi],
            )
        };
        self.w30_counts[W30_VK_CMDS] += 1;
        self.w35_counts[w35::PUSHED] += 1;
        true
    }

    /// The parts of the push block that bind point `b`'s pipeline has.
    #[inline]
    pub(super) fn push_parts(&self, b: usize) -> u8 {
        if self.lean {
            self.st.facts[b].parts
        } else {
            !0
        }
    }

    /// [`Self::flush_graphics`], once a pipeline is known to be set.
    pub(super) fn flush_graphics_lean(&mut self, indexed: bool) -> bool {
        if !self.pass_open {
            self.ensure_pass();
        }
        if !self.call_state(GFX) {
            return false;
        }
        let Some(p) = &self.st.pipeline[GFX] else {
            return false;
        };
        let (strip_cut, uav_writes) = (p.strip_cut, p.uav_writes);
        if self.st.dirty & !(D_INDEX | D_VERTEX) != 0
            || self.st.restart != Some(restarts(strip_cut, self.st.topology))
        {
            self.fixed_state(strip_cut);
        }
        if indexed && self.st.dirty & D_INDEX != 0 {
            self.bind_index();
        }
        if self.st.dirty & D_VERTEX != 0 {
            let (d, cb, v) = (&self.dev, self.cb, &mut self.st.vertex_args);
            while let Some((first, n)) = v.next() {
                let r = first..first + n;
                // SAFETY: recording; the buffers are alive until the list has
                // run (the frontend names them).
                unsafe {
                    d.cmd_bind_vertex_buffers2(
                        cb,
                        first as u32,
                        &v.buffers[r.clone()],
                        &v.offsets[r.clone()],
                        Some(&v.sizes[r.clone()]),
                        Some(&v.strides[r]),
                    )
                };
                self.w30_counts[W30_VK_CMDS] += 1;
            }
            self.st.dirty &= !D_VERTEX;
        }
        self.pass_work += 1;
        if uav_writes {
            self.shader_dirty |= crate::sync::DIRTY_GFX_UAV;
            self.pass_dirty = true;
            self.stages.storage_written();
        }
        self.count_call(GFX, W30_DRAWS);
        true
    }

    /// [`Self::flush_compute`], once a pipeline is known to be set.
    pub(super) fn flush_compute_lean(&mut self) -> bool {
        self.retain_non_uav_discarded();
        self.end_pass(PassEnd::Compute);
        self.emit_barrier();
        if self.read_next {
            self.pay_indirect();
        }
        if !self.call_state(CMP) {
            return false;
        }
        self.shader_dirty |= crate::sync::DIRTY_COMPUTE;
        self.part_dirty = true;
        #[cfg(test)]
        self.fence_log.push(FenceEv::Dispatch);
        self.count_call(CMP, W30_DISPATCHES);
        true
    }

    /// Whether the recorder's compute pipeline, descriptor heaps, push block,
    /// and barriers are already bound and flushed so a consecutive direct
    /// dispatch that only changed 32-bit root constants can skip
    /// `call_state(CMP)` / `flush_compute_lean`.
    #[inline]
    pub fn compute_fast_state_ok(&self) -> bool {
        self.fail.is_none()
            && !self.pass_open
            && !self.read_next
            && self.pending_barrier.is_none()
            && self.st.push_owner == Some(CMP)
            && !self.st.push_whole[CMP]
            && !self.st.pipe_dirty[CMP]
            && !self.st.args_dirty[CMP]
            && self.st.pipeline[CMP].is_some()
    }

    /// Returns `(bound_pipeline, layout, push_bytes)` when the compute
    /// pipeline is bound and `push_memo` holds its full prefix under the
    /// current layout.
    #[inline]
    pub fn cmp_push_layout_info(&self) -> Option<(vk::Pipeline, vk::PipelineLayout, u16)> {
        let p = self.st.pipeline[CMP].as_ref()?;
        let size = (p.push_bytes as usize).min(PUSH_BLOCK);
        if p.pipeline == vk::Pipeline::null()
            || self.st.bound_pipeline[CMP] != p.pipeline
            || self.st.push_memo.layout != Some(p.layout)
            || usize::from(self.st.push_memo.valid_len) < size
        {
            return None;
        }
        Some((p.pipeline, p.layout, size as u16))
    }

    /// Byte offset inside the compute push block for `Stage::Compute`
    /// `word_idx`, validated against the active pipeline's `push_bytes`.
    #[inline]
    pub fn cmp_push_word_offset(&self, word_idx: usize) -> Option<u16> {
        let p = self.st.pipeline[CMP].as_ref()?;
        let sp = p.push.get(Stage::Compute as usize)?;
        let words = usize::from(sp.user_words).min(MAX_WORDS);
        if word_idx >= words {
            return None;
        }
        let views = usize::from(sp.root_views).min(MAX_VIEWS);
        let at = usize::from(sp.base) + views * 8 + word_idx * 4;
        let size = (p.push_bytes as usize).min(PUSH_BLOCK);
        (at + 4 <= size).then_some(at as u16)
    }

    /// Applies updated compute 32-bit root-constant words directly to both
    /// `Shadow::args` and `push_memo` and emits at most one
    /// `vkCmdPushConstants` covering `[lo, hi)`.
    ///
    /// Each entry in `edits` is `(user_word_idx, push_byte_off, value)`.
    #[inline]
    pub fn cmp_push_consts_fast(&mut self, edits: &[(u8, u16, u32)]) {
        if edits.is_empty() {
            return;
        }
        let Some(p) = &self.st.pipeline[CMP] else {
            return;
        };
        let layout = p.layout;
        let size = (p.push_bytes as usize).min(PUSH_BLOCK);
        let Some(held) = self.st.push_memo.held(layout, size) else {
            return;
        };
        let s = Stage::Compute as usize;
        let (mut lo, mut hi) = (usize::MAX, 0usize);
        for &(word_idx, push_off, val) in edits {
            let w = word_idx as usize;
            let at = push_off as usize;
            if s < self.st.args[CMP].len() && w < MAX_WORDS {
                self.st.args.stage(CMP, s).words[w] = val;
            }
            if at + 4 <= size {
                let bytes = val.to_le_bytes();
                let dst = &mut held[at..at + 4];
                if dst != bytes {
                    dst.copy_from_slice(&bytes);
                    lo = lo.min(at);
                    hi = hi.max(at + 4);
                }
            }
        }
        if hi == 0 {
            self.w35_counts[w35::PUSH_SKIPPED] += 1;
            return;
        }
        // SAFETY: `compute_fast_state_ok` guarantees `layout` matches the
        // bound compute pipeline and `[lo, hi)` lies within its `ALL` range.
        unsafe {
            self.dev.cmd_push_constants(
                self.cb,
                layout,
                vk::ShaderStageFlags::ALL,
                lo as u32,
                &held[lo..hi],
            );
        }
        self.w30_counts[W30_VK_CMDS] += 1;
        self.w35_counts[w35::PUSHED] += 1;
    }

    /// Fast path for a direct `Dispatch(x, y, z)` when `compute_fast_state_ok`.
    #[inline]
    pub fn dispatch_fast(&mut self, x: u32, y: u32, z: u32) -> bool {
        if self.fail.is_some() || self.pass_open || self.read_next || self.pending_barrier.is_some()
        {
            return false;
        }
        self.retain_non_uav_discarded();
        self.shader_dirty |= crate::sync::DIRTY_COMPUTE;
        self.part_dirty = true;
        #[cfg(test)]
        self.fence_log.push(FenceEv::Dispatch);
        self.count_call(CMP, W30_DISPATCHES);
        self.crumb();
        // SAFETY: recording outside any render pass with compute state bound.
        unsafe { self.dev.cmd_dispatch(self.cb, x, y, z) };
        true
    }

    /// Shadow parity check for `VICTORY_DISPATCH_FASTPATH=verify`.
    pub fn verify_compute_fast_state(
        &self,
        expected_pipe: vk::Pipeline,
        expected_layout: vk::PipelineLayout,
        word_edits: &[(u8, u16, u32)],
    ) -> std::result::Result<(), String> {
        let p = self.st.pipeline[CMP]
            .as_ref()
            .ok_or_else(|| "no compute pipeline bound after slow path".to_string())?;
        if p.pipeline != expected_pipe || self.st.bound_pipeline[CMP] != expected_pipe {
            return Err(format!(
                "compute pipeline mismatch: fast={expected_pipe:?} slow={:?} bound={:?}",
                p.pipeline, self.st.bound_pipeline[CMP]
            ));
        }
        if p.layout != expected_layout || self.st.push_memo.layout != Some(expected_layout) {
            return Err(format!(
                "compute layout mismatch: fast={expected_layout:?} slow={:?} memo={:?}",
                p.layout, self.st.push_memo.layout
            ));
        }
        if self.st.push_owner != Some(CMP) {
            return Err(format!(
                "compute push_owner mismatch: {:?}",
                self.st.push_owner
            ));
        }
        let s = Stage::Compute as usize;
        for &(word_idx, push_off, expected_val) in word_edits {
            let actual = self.st.args[CMP]
                .get(s)
                .and_then(|sa| sa.words.get(word_idx as usize))
                .copied();
            if actual != Some(expected_val) {
                return Err(format!(
                    "compute word mismatch at word={word_idx}: fast={expected_val:#x} slow={actual:?}"
                ));
            }
            let at = push_off as usize;
            let memo_val = self
                .st
                .push_memo
                .bytes
                .get(at..at + 4)
                .and_then(|b| b.try_into().ok())
                .map(u32::from_le_bytes);
            if memo_val != Some(expected_val) {
                return Err(format!(
                    "compute push bytes mismatch at off={at}: fast={expected_val:#x} slow={memo_val:?}"
                ));
            }
        }
        Ok(())
    }

    /// As `w30_call`.
    #[inline]
    fn count_call(&mut self, b: usize, kind: usize) {
        let c = &mut self.w30_counts;
        c[kind] += 1;
        c[W30_VK_CMDS] += 1;
        c[W30_BDA_CALLS] += u64::from(self.w30 && self.st.facts[b].rooms);
    }

    /// Whether the recorder's graphics pipeline, descriptor heaps, set-2
    /// root views, push block, dynamic state, and render pass are already
    /// bound and flushed so a consecutive draw that only changed 32-bit root
    /// constants can skip `call_state` / `flush_graphics`.
    #[inline]
    pub fn draw_fast_state_ok(&self) -> bool {
        self.fail.is_none()
            && self.pass_open
            && !self.dgc_batch.is_pending()
            && !self.dgc_compute.is_pending()
            && self.st.push_owner == Some(GFX)
            && !self.st.push_whole[GFX]
            && !self.st.pipe_dirty[GFX]
            && !self.st.args_dirty[GFX]
            && self.st.dirty & !D_INDEX == 0
            && self.st.pipeline[GFX].is_some()
    }

    /// Returns `(bound_pipeline, layout, push_bytes, uav_writes)` when the
    /// graphics pipeline is bound and `push_memo` holds its full prefix under
    /// the current layout.
    #[inline]
    pub fn gfx_push_layout_info(&self) -> Option<(vk::Pipeline, vk::PipelineLayout, u16, bool)> {
        let p = self.st.pipeline[GFX].as_ref()?;
        let size = (p.push_bytes as usize).min(PUSH_BLOCK);
        if p.pipeline == vk::Pipeline::null()
            || self.st.bound_pipeline[GFX] != p.pipeline
            || self.st.push_memo.layout != Some(p.layout)
            || usize::from(self.st.push_memo.valid_len) < size
        {
            return None;
        }
        Some((p.pipeline, p.layout, size as u16, p.uav_writes))
    }

    /// Byte offset inside the graphics push block for `(stage, word_idx)`,
    /// validated against the active pipeline's `push_bytes`.
    #[inline]
    pub fn gfx_push_word_offset(&self, stage: Stage, word_idx: usize) -> Option<u16> {
        let p = self.st.pipeline[GFX].as_ref()?;
        let sp = p.push.get(stage as usize)?;
        let words = usize::from(sp.user_words).min(MAX_WORDS);
        if word_idx >= words {
            return None;
        }
        let views = usize::from(sp.root_views).min(MAX_VIEWS);
        let at = usize::from(sp.base) + views * 8 + word_idx * 4;
        let size = (p.push_bytes as usize).min(PUSH_BLOCK);
        (at + 4 <= size).then_some(at as u16)
    }

    /// Whether the active graphics pipeline uses a set-2 root-view descriptor
    /// ring (instead of push-constant BDA pointers).
    #[inline]
    pub fn gfx_needs_rv(&self) -> bool {
        self.st.facts[GFX].needs_rv
    }

    /// Returns `(view_byte_off, room_byte_off)` inside the graphics push block
    /// for `(stage, view_idx)` when the active graphics pipeline does not use
    /// a set-2 root-view ring.
    #[inline]
    pub fn gfx_view_push_offset(
        &self,
        stage: Stage,
        view_idx: usize,
    ) -> Option<(u16, Option<u16>)> {
        if self.st.facts[GFX].needs_rv {
            return None;
        }
        let p = self.st.pipeline[GFX].as_ref()?;
        let sp = p.push.get(stage as usize)?;
        let views = usize::from(sp.root_views).min(MAX_VIEWS);
        if view_idx >= views {
            return None;
        }
        let size = (p.push_bytes as usize).min(PUSH_BLOCK);
        let at = usize::from(sp.base) + view_idx * 8;
        if at + 8 > size {
            return None;
        }
        let room_off = if sp.rooms & (1u32 << view_idx) != 0 {
            let slot_pos = (sp.rooms & ((1u32 << view_idx) - 1)).count_ones() as usize;
            let rat = usize::from(sp.rooms_at) + slot_pos * 4;
            if rat + 4 > size {
                return None;
            }
            Some(rat as u16)
        } else {
            None
        };
        Some((at as u16, room_off))
    }

    /// Applies updated graphics root views (BDA `u64` + range + optional room
    /// word) and 32-bit root-constant / table-offset words directly to both
    /// `Shadow::args` and `push_memo`, emitting at most one
    /// `vkCmdPushConstants` covering `[lo, hi)`.
    ///
    /// - `view_edits`: `(stage, view_idx, push_off, addr, room, room_push_off)`
    /// - `word_edits`: `(stage, user_word_idx, push_off, value)`
    #[inline]
    pub fn gfx_push_views_and_consts_fast(
        &mut self,
        view_edits: &[(u8, u8, u16, u64, u64, Option<u16>)],
        word_edits: &[(u8, u8, u16, u32)],
    ) {
        if view_edits.is_empty() && word_edits.is_empty() {
            return;
        }
        let limit = self.rv_limit;
        let Some(p) = &self.st.pipeline[GFX] else {
            return;
        };
        let layout = p.layout;
        let size = (p.push_bytes as usize).min(PUSH_BLOCK);
        let Some(held) = self.st.push_memo.held(layout, size) else {
            return;
        };
        let (mut lo, mut hi) = (usize::MAX, 0usize);
        for &(stage, view_idx, push_off, addr, room, room_off) in view_edits {
            let s = stage as usize;
            let v = view_idx as usize;
            let at = push_off as usize;
            if s < self.st.args[GFX].len() && v < MAX_VIEWS {
                let sa = self.st.args.stage(GFX, s);
                sa.views[v] = addr;
                sa.ranges[v] = room;
            }
            if at + 8 <= size {
                let bytes = addr.to_le_bytes();
                let dst = &mut held[at..at + 8];
                if dst != bytes {
                    dst.copy_from_slice(&bytes);
                    lo = lo.min(at);
                    hi = hi.max(at + 8);
                }
            }
            if let Some(roff) = room_off {
                let rat = roff as usize;
                let rword = if addr == 0 {
                    0
                } else {
                    u32::try_from(room.min(limit) / 4).unwrap_or(u32::MAX)
                };
                if rat + 4 <= size {
                    let bytes = rword.to_le_bytes();
                    let dst = &mut held[rat..rat + 4];
                    if dst != bytes {
                        dst.copy_from_slice(&bytes);
                        lo = lo.min(rat);
                        hi = hi.max(rat + 4);
                    }
                }
            }
        }
        for &(stage, word_idx, push_off, val) in word_edits {
            let s = stage as usize;
            let w = word_idx as usize;
            let at = push_off as usize;
            if s < self.st.args[GFX].len() && w < MAX_WORDS {
                self.st.args.stage(GFX, s).words[w] = val;
            }
            if at + 4 <= size {
                let bytes = val.to_le_bytes();
                let dst = &mut held[at..at + 4];
                if dst != bytes {
                    dst.copy_from_slice(&bytes);
                    lo = lo.min(at);
                    hi = hi.max(at + 4);
                }
            }
        }
        if hi == 0 {
            self.w35_counts[w35::PUSH_SKIPPED] += 1;
            return;
        }
        // SAFETY: `draw_state_clean` guarantees `layout` matches the bound
        // graphics pipeline and `[lo, hi)` lies within its `ALL` push range.
        unsafe {
            self.dev.cmd_push_constants(
                self.cb,
                layout,
                vk::ShaderStageFlags::ALL,
                lo as u32,
                &held[lo..hi],
            );
        }
        self.w30_counts[W30_VK_CMDS] += 1;
        self.w35_counts[w35::PUSHED] += 1;
    }

    /// Applies updated graphics 32-bit root-constant words directly to both
    /// `Shadow::args` and `push_memo` and emits at most one
    /// `vkCmdPushConstants` covering `[lo, hi)`.
    ///
    /// Each entry in `edits` is `(stage, user_word_idx, push_byte_off, value)`.
    #[inline]
    pub fn gfx_push_consts_fast(&mut self, edits: &[(u8, u8, u16, u32)]) {
        if edits.is_empty() {
            return;
        }
        let Some(p) = &self.st.pipeline[GFX] else {
            return;
        };
        let layout = p.layout;
        let size = (p.push_bytes as usize).min(PUSH_BLOCK);
        let Some(held) = self.st.push_memo.held(layout, size) else {
            return;
        };
        let (mut lo, mut hi) = (usize::MAX, 0usize);
        for &(stage, word_idx, push_off, val) in edits {
            let s = stage as usize;
            let w = word_idx as usize;
            let at = push_off as usize;
            if s < self.st.args[GFX].len() && w < MAX_WORDS {
                self.st.args.stage(GFX, s).words[w] = val;
            }
            if at + 4 <= size {
                let bytes = val.to_le_bytes();
                let dst = &mut held[at..at + 4];
                if dst != bytes {
                    dst.copy_from_slice(&bytes);
                    lo = lo.min(at);
                    hi = hi.max(at + 4);
                }
            }
        }
        if hi == 0 {
            self.w35_counts[w35::PUSH_SKIPPED] += 1;
            return;
        }
        // SAFETY: `draw_state_clean` guarantees `layout` matches the bound
        // graphics pipeline and `[lo, hi)` lies within its `ALL` push range.
        unsafe {
            self.dev.cmd_push_constants(
                self.cb,
                layout,
                vk::ShaderStageFlags::ALL,
                lo as u32,
                &held[lo..hi],
            );
        }
        self.w30_counts[W30_VK_CMDS] += 1;
        self.w35_counts[w35::PUSHED] += 1;
    }

    /// Minimal per-draw bookkeeping for the `draw_state_clean` fast path.
    /// Returns `false` if the pass is not open or the recording has failed.
    #[inline]
    pub(super) fn gfx_draw_fast_header(&mut self, indexed: bool, uav_writes: bool) -> bool {
        if self.fail.is_some() || !self.pass_open {
            return false;
        }
        if indexed && self.st.dirty & D_INDEX != 0 {
            self.bind_index();
        }
        self.pass_work += 1;
        if uav_writes {
            self.shader_dirty |= crate::sync::DIRTY_GFX_UAV;
            self.pass_dirty = true;
            self.stages.storage_written();
        }
        self.count_call(GFX, W30_DRAWS);
        true
    }

    /// Fast path for a graphics `ExecuteIndirect` without a count buffer when
    /// `draw_state_clean` guarantees the pipeline, heaps, root views, VB/IB,
    /// viewport/scissor, and render pass are already bound and flushed.
    #[inline]
    pub fn indirect_direct_fast(
        &mut self,
        kind: Indirect,
        args: (vk::Buffer, u64),
        stride: u32,
        max_count: u32,
        uav_writes: bool,
    ) -> bool {
        if self.fail.is_some() || max_count == 0 {
            return max_count == 0;
        }
        if kind == Indirect::DispatchMesh && self.pool.mesh.is_none() {
            debug_assert!(false, "indirect mesh call on a card without mesh shaders");
            return true;
        }
        if !self.deferred_values.is_empty() {
            self.flush_values(FlushWhy::Indirect);
        }
        let indexed = kind == Indirect::DrawIndexed;
        if !self.gfx_draw_fast_header(indexed, uav_writes) {
            return false;
        }
        self.seg_work += 1;
        self.w4.note(stage_track::W_G);
        self.counts.direct += 1;
        self.crumb();
        self.reads_indirect();
        let (args_buf, args_off) = args;
        match kind {
            Indirect::DrawIndexed => unsafe {
                self.dev
                    .cmd_draw_indexed_indirect(self.cb, args_buf, args_off, max_count, stride);
            },
            Indirect::Draw => unsafe {
                self.dev
                    .cmd_draw_indirect(self.cb, args_buf, args_off, max_count, stride);
            },
            Indirect::DispatchMesh => {
                if let Some(mesh) = self.pool.mesh.as_ref() {
                    unsafe {
                        mesh.cmd_draw_mesh_tasks_indirect(
                            self.cb, args_buf, args_off, max_count, stride,
                        );
                    }
                }
            }
            Indirect::Dispatch | Indirect::DispatchSingle => {
                debug_assert!(false, "indirect_direct_fast called with compute kind");
                return false;
            }
        }
        true
    }

    /// Fast path for a direct `DispatchMesh(x, y, z)` when `draw_state_clean`.
    #[inline]
    pub fn dispatch_mesh_fast(&mut self, x: u32, y: u32, z: u32, uav_writes: bool) -> bool {
        if self.fail.is_some() {
            return false;
        }
        if self.pool.mesh.is_none() {
            debug_assert!(false, "dispatch_mesh on a card without mesh shaders");
            return true;
        }
        if !self.hoist_mesh {
            self.may_write = true;
        }
        if !self.gfx_draw_fast_header(false, uav_writes) {
            return false;
        }
        self.crumb();
        if let Some(mesh) = self.pool.mesh.as_ref() {
            // SAFETY: recording inside the active pass with state already flushed.
            unsafe { mesh.cmd_draw_mesh_tasks(self.cb, x, y, z) };
        }
        true
    }

    /// Fast path for a direct `Draw` when `draw_state_clean`.
    #[inline]
    pub fn draw_fast(
        &mut self,
        vertices: u32,
        instances: u32,
        first_vertex: u32,
        first_instance: u32,
        uav_writes: bool,
    ) -> bool {
        if !self.gfx_draw_fast_header(false, uav_writes) {
            return false;
        }
        self.crumb();
        // SAFETY: recording inside the active pass with state already flushed.
        unsafe {
            self.dev
                .cmd_draw(self.cb, vertices, instances, first_vertex, first_instance);
        }
        true
    }

    /// Fast path for a direct `DrawIndexed` when `draw_state_clean`.
    #[inline]
    pub fn draw_indexed_fast(
        &mut self,
        indices: u32,
        instances: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
        uav_writes: bool,
    ) -> bool {
        if !self.gfx_draw_fast_header(true, uav_writes) {
            return false;
        }
        self.crumb();
        // SAFETY: recording inside the active pass with state already flushed.
        unsafe {
            self.dev.cmd_draw_indexed(
                self.cb,
                indices,
                instances,
                first_index,
                vertex_offset,
                first_instance,
            );
        }
        true
    }

    /// Shadow parity check for `VICTORY_DRAW_FASTPATH=verify`: verifies that
    /// after the full slow draw ran, the bound pipeline, push owner, and every
    /// expected `(stage, word_idx, push_off, value)` match byte-for-byte.
    pub fn verify_draw_fast_state(
        &self,
        expected_pipe: vk::Pipeline,
        expected_layout: vk::PipelineLayout,
        expected_push_bytes: u16,
        view_edits: &[(u8, u8, u16, u64, u64, Option<u16>)],
        edits: &[(u8, u8, u16, u32)],
    ) -> std::result::Result<(), String> {
        let bound = self.st.bound_pipeline[GFX];
        if bound != expected_pipe {
            return Err(format!(
                "pipeline mismatch: fast={expected_pipe:?} slow={bound:?}"
            ));
        }
        if self.st.push_owner != Some(GFX) {
            return Err(format!(
                "push_owner mismatch: slow={:?}",
                self.st.push_owner
            ));
        }
        let memo = &self.st.push_memo;
        if memo.layout != Some(expected_layout) {
            return Err(format!(
                "push layout mismatch: fast={expected_layout:?} slow={:?}",
                memo.layout
            ));
        }
        let len = usize::from(expected_push_bytes).min(PUSH_BLOCK);
        if usize::from(memo.valid_len) < len {
            return Err(format!(
                "push valid_len too small: need={len} have={}",
                memo.valid_len
            ));
        }
        let limit = self.rv_limit;
        for &(stage, view_idx, push_off, addr, room, room_off) in view_edits {
            let s = stage as usize;
            let v = view_idx as usize;
            let at = push_off as usize;
            let got_addr = self.st.args[GFX][s].views[v];
            if got_addr != addr {
                return Err(format!(
                    "view addr mismatch stage={s} view={v}: fast={addr:#x} slow={got_addr:#x}"
                ));
            }
            if at + 8 <= len {
                let got_bytes = &memo.bytes[at..at + 8];
                let exp_bytes = addr.to_le_bytes();
                if got_bytes != exp_bytes {
                    return Err(format!(
                        "view bytes mismatch off={at}: fast={exp_bytes:02x?} slow={got_bytes:02x?}"
                    ));
                }
            }
            if let Some(roff) = room_off {
                let rat = roff as usize;
                let exp_room = if addr == 0 {
                    0
                } else {
                    u32::try_from(room.min(limit) / 4).unwrap_or(u32::MAX)
                };
                if rat + 4 <= len {
                    let got_bytes = &memo.bytes[rat..rat + 4];
                    let exp_bytes = exp_room.to_le_bytes();
                    if got_bytes != exp_bytes {
                        return Err(format!(
                            "view room mismatch off={rat}: fast={exp_bytes:02x?} slow={got_bytes:02x?}"
                        ));
                    }
                }
            }
        }
        for &(stage, word_idx, push_off, val) in edits {
            let s = stage as usize;
            let w = word_idx as usize;
            let at = push_off as usize;
            let got_arg = self.st.args[GFX][s].words[w];
            if got_arg != val {
                return Err(format!(
                    "arg word mismatch stage={s} word={w}: fast={val:#x} slow={got_arg:#x}"
                ));
            }
            if at + 4 <= len {
                let got_bytes = &memo.bytes[at..at + 4];
                let exp_bytes = val.to_le_bytes();
                if got_bytes != exp_bytes {
                    return Err(format!(
                        "push bytes mismatch off={at}: fast={exp_bytes:02x?} slow={got_bytes:02x?}"
                    ));
                }
            }
        }
        Ok(())
    }
}

/// The recorder's counters of barriers, passes and syncs for the 10 s lines: a
/// recording keeps its own and adds them once, when it ends. (Each was an
/// atomic add, three to six a barrier, and each barrier read the clock to see
/// whether a line was due.)
pub(super) struct Counts {
    pub(super) drain: [u32; DC_LEN],
    pub(super) pass: [u32; PC_LEN],
    pub(super) sync: [u32; 4],
    /// Indirect calls that read the title's records in place.
    pub(super) direct: u32,
}

impl Counts {
    pub(super) const fn new() -> Counts {
        Counts {
            drain: [0; DC_LEN],
            pass: [0; PC_LEN],
            sync: [0; 4],
            direct: 0,
        }
    }

    /// Adds them up, and says the lines that are due.
    pub(super) fn add(&self) {
        fn put<const N: usize>(all: &tally::Tally<N>, own: &[u32; N]) -> bool {
            let mut any = false;
            for (i, &n) in own.iter().enumerate().filter(|(_, n)| **n != 0) {
                all[i].fetch_add(u64::from(n), Ordering::Relaxed);
                any = true;
            }
            any
        }
        if self.direct != 0 {
            CLAMP_DIAG[2].fetch_add(u64::from(self.direct), Ordering::Relaxed);
            indirect_vis::add(indirect_vis::Count::Calls, u64::from(self.direct));
        }
        put(&PASS_COUNTERS, &self.pass);
        if put(&DRAIN_COUNTERS, &self.drain) {
            report_drain_counters();
        }
        if put(&SYNC_COUNTS, &self.sync) {
            report_sync_counts();
        }
    }
}

#[cfg(test)]
mod tests {
    use ash::vk::Handle;

    use super::*;

    #[test]
    fn bound_pipeline_resets_on_reemit_all() {
        let mut rooms = rooms::Rooms::default();
        let mut st = Shadow::new(&mut rooms);
        assert_eq!(st.bound_pipeline, [vk::Pipeline::null(); 2]);
        assert_eq!(st.pipe_dirty, [true; 2]);

        let p = vk::Pipeline::from_raw(0x1234);
        st.bound_pipeline[GFX] = p;
        st.pipe_dirty[GFX] = false;
        st.reemit_all();
        assert_eq!(st.bound_pipeline, [vk::Pipeline::null(); 2]);
        assert_eq!(st.pipe_dirty, [true; 2]);
    }
}
