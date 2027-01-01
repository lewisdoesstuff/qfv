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

    /// As `w30_call`.
    #[inline]
    fn count_call(&mut self, b: usize, kind: usize) {
        let c = &mut self.w30_counts;
        c[kind] += 1;
        c[W30_VK_CMDS] += 1;
        c[W30_BDA_CALLS] += u64::from(self.w30 && self.st.facts[b].rooms);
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
