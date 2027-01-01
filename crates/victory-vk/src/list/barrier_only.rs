//! Recordings that hold barriers and nothing else, and the recorder that the
//! thread keeps from one of them to the next.
//!
//! The title opens some lists only to record the barriers that are pending:
//! `Reset`, one or two barrier calls, `Close`. Each built a recorder of some 17 KB
//! (the function table of the device alone is over 3 KB), let its end look for
//! names, writes, clamps and parts that were never there, and threw the
//! recorder away.
//!
//! - [`Recorder::finish_barriers`] ends a recording as [`Recorder::finish`]
//!   does. If there was nothing in it but what goes straight into its one
//!   command buffer, the rest is skipped.
//! - A recorder that ends so, and was never told any state of draws, is as good
//!   as new: the thread keeps it, and [`Recorder::begin_again`] opens it with
//!   another arena.
//!
//! Invariant: what a recorder that is opened again records, and the
//! [`Recorded`] it ends with, are those of a new one. [`Recorder::pristine`]
//! names every field that a new one has at its default and that `begin_again`
//! does not set.

use std::cell::RefCell;

use super::*;

/// Recorders a thread keeps (it records few lists at a time).
const SPARES: usize = 4;

/// `VICTORY_VK_REC_REUSE` (default on; `=0` off): recycle `Box<Recorder>` on
/// EVERY finished/discarded recording (not only pristine barrier-only lists),
/// avoiding per-list ~14 KB `Box::new` + >3 KB `ash::Device::clone()` +
/// `rooms` TLS bounce on `rec_reset`/`rec_close`.
#[inline]
pub(super) fn rec_reuse_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_REC_REUSE").map_or(true, |v| v.trim() != "0"))
}

std::thread_local! {
    /// Recorders with no arena and nothing in them.
    static SPARE: RefCell<Vec<Box<Recorder>>> = const { RefCell::new(Vec::new()) };
}

/// A recording's number. `begin_on` counts up from 1; these are the upper half
/// of the numbers, which it does not come to.
fn next_seq() -> u32 {
    static SEQ: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    1 << 31 | SEQ.fetch_add(1, Ordering::Relaxed)
}

impl Recorder {
    /// [`Self::begin_on`], in a recorder that the thread kept if it has one.
    pub fn begin_again(
        dev: &crate::device::Device,
        arenas: &Arc<CmdArenaPool>,
        writer: &Arc<ValueWriter>,
        heaps: crate::desc::HeapAddrs,
        queue: crate::submit::QueueKind,
    ) -> Result<Box<Recorder>> {
        let kept = SPARE.try_with(|s| s.try_borrow_mut().ok()?.pop());
        let Some(mut r) = kept.ok().flatten() else {
            return Self::begin_on(dev, arenas, writer, heaps, queue);
        };
        // (Another device: only in tests.)
        if !std::ptr::eq(r.dev_ref.0, dev) || r.dev.handle() != dev.device.handle() {
            return Self::begin_on(dev, arenas, writer, heaps, queue);
        }
        let arenas = arenas.for_queue(dev, queue);
        let mut arena = arenas.checkout(dev)?;
        let started = match arena.begun.take() {
            Some(cb) => Ok(cb),
            None => arena
                .next_cb(&dev.device)
                .and_then(|cb| begin_cb(&dev.device, cb).map(|()| cb)),
        };
        let cb = match started {
            Ok(cb) => cb,
            Err(e) => {
                arenas.give_back(arena);
                return Err(e);
            }
        };
        r.compute_list = queue == crate::submit::QueueKind::Compute;
        r.compute_only = arena.family != dev.family;
        r.arena = Some(arena);
        r.cb = cb;
        r.pool = arenas;
        if !Arc::ptr_eq(&r.writer, writer) {
            r.writer = writer.clone();
        }
        r.open_anew(heaps);
        r.card_mark(card_time::OWN);
        Ok(r)
    }

    /// What `begin_on` gives a recorder besides its device and its arena.
    fn open_anew(&mut self, heaps: crate::desc::HeapAddrs) {
        self.seq = next_seq();
        self.heaps = heaps;
        self.call_tag = 0;
        self.call_ctx = 0;
        self.tracker = Tracker::new();
        self.may_write = false;
        self.shader_dirty = crate::sync::LIST_START_DIRTY;
        self.part_dirty = false;
        self.pass_dirty = false;
        self.counters = ListCounters::default();
        self.rv_clean = [false; 2];
        self.pass_area = vk::Rect2D::default();
        self.pass_layers = 1;
        self.pending_barrier = None;
        self.pending_src = 0;
        self.stages = StageTrack::START;
        self.owed = indirect_vis::Owed::start();
        self.read_next = false;
        self.pass_first = 0;
        self.w4 = IdleProbe::default();
        self.pass_work = 0;
        self.seg_work = 0;
        self.record_opt = record_opt_default();
        self.w28a = w28a_default();
        self.rv_fast = w28a_default() && rv_fast_ok(&heaps.root_views);
        self.w30 = crate::shader::layout::w30_bda_roots() != 0 && heaps.root_views.sink != 0;
        self.clear_fence = crate::sync::clear_fence_on();
        self.hoist_ranges = hoist_ranges_on();
        self.hoist_mesh = hoist_mesh_on();
        self.st.reemit_all();
        #[cfg(test)]
        {
            self.fence_log.clear();
            self.exact_log.clear();
        }
        if self.st.args.is_empty() {
            let mut rooms = rooms::take();
            self.named_pages = std::mem::take(&mut rooms.named);
            for (rv, shadow) in self.rv.iter_mut().zip(&mut rooms.shadows) {
                rv.shadow = std::mem::take(shadow);
            }
            self.st.args = std::mem::take(&mut rooms.args);
            self.st.colors = std::mem::take(&mut rooms.colors);
            self.st.viewports = std::mem::take(&mut rooms.viewports);
            self.st.scissors = std::mem::take(&mut rooms.scissors);
        }
    }

    /// Whether all that was recorded went straight into the one command buffer:
    /// nothing is queued, named, declared written, or to be clamped.
    fn only_barriers(&self) -> bool {
        self.fail.is_none()
            && self.calls == 0
            && !self.pass_open
            && self.open_queries == 0
            && self.wait.is_none()
            && self.segments.is_empty()
            && self.parts.is_empty()
            && self.writes.is_empty()
            && self.deferred_values.is_empty()
            && self.pending_clears.is_empty()
            && self.clamps.is_empty()
            && self.gpu_writes.is_empty()
            && self.named.is_empty()
            && self.named_unknown.is_empty()
            && self.named_weak.is_empty()
            && self.staged.is_empty()
    }

    /// Whether, once ended by [`Self::finish_barriers`], it holds nothing that
    /// [`Self::begin_again`] does not set. (The root arguments go back to the
    /// thread's rooms, which make them new.)
    fn pristine(&self) -> bool {
        let st = &self.st;
        self.trip.is_none()
            && !self.trip_used
            && self.written.is_empty()
            && self.heap_binds == [0; 2]
            && self.w28a_counts == [0; W28A_N]
            && self.w30_counts == [0; W30_N]
            && self.w35_counts == [0; w35::N]
            && self
                .rv
                .iter()
                .all(|r| !r.have && r.valid == 0 && r.shadow.is_empty())
            && st.pipeline.iter().all(Option::is_none)
            && st.colors.is_empty()
            && st.depth.is_none()
            && st.viewports.is_empty()
            && st.scissors.is_empty()
            && st.index.is_none()
            && st.vertex.iter().all(Option::is_none)
            && st.topology == vk::PrimitiveTopology::TRIANGLE_LIST
            && st.blend == [1.0; 4]
            && st.stencil_ref == 0
            && st.depth_bounds == (0.0, 1.0)
    }

    /// [`Self::finish`], short for a recording that holds only barriers; the
    /// thread keeps the recorder of one.
    pub fn finish_barriers(mut self: Box<Self>) -> Result<Recorded> {
        if !self.only_barriers() {
            return self.finish();
        }
        // As `close_segment`, with nothing queued and no pass open.
        self.emit_barrier();
        self.card_mark(card_time::END);
        self.counts.pass[PC_SEGMENTS] += 1;
        if self.seg_work == 0 {
            self.counts.pass[PC_EMPTY_SEGMENTS] += 1;
        }
        // SAFETY: `cb` is recording and no pass is open.
        unsafe { self.dev.end_command_buffer(self.cb) }
            .map_err(|r| Error::vk("vkEndCommandBuffer", r))?;
        let mut arena = self
            .arena
            .take()
            .ok_or_else(|| Error::Other("recorder already finished".into()))?;
        arena.recorded = 0;
        let done = Recorded {
            segments: vec![Segment {
                cb: self.cb,
                wait: None,
                writes: Vec::new(),
                run: Vec::new(),
                rt_async: Vec::new(),
                reads_rt: false,
            }],
            clamps: Vec::new(),
            hoisted: None,
            gpu_writes: Vec::new(),
            named: Vec::new(),
            named_exact: None,
            named_weak: Vec::new(),
            staged: Vec::new(),
            counters: self.counters,
            arena,
            seq: self.seq,
            has_rt_build: false,
            reads_rt: false,
        };
        if self.pristine() {
            self.keep();
        } else if rec_reuse_on() {
            self.reset_and_keep();
        }
        Ok(done)
    }

    /// Discards an open recording and recycles its `Box<Recorder>` into the
    /// thread-local spare pool (giving back its arena first).
    pub fn discard_reuse(mut self: Box<Self>) {
        if let Some(mut a) = self.arena.take() {
            a.recorded = self.calls;
            self.pool.give_back(a);
        }
        if rec_reuse_on() {
            self.reset_and_keep();
        }
    }

    /// Resets all per-recording state in place (keeping `dev`, `dbuf`, and
    /// `rooms` buffers alive inside the box) and pushes `self` to `SPARE`.
    pub(super) fn reset_and_keep(mut self: Box<Self>) {
        debug_assert!(self.arena.is_none(), "arena must be taken before reuse");
        self.flush_counters();
        self.calls = 0;
        self.call_tag = 0;
        self.call_ctx = 0;
        self.fail = None;
        self.segments.clear();
        self.wait = None;
        self.writes.clear();
        self.clamps.clear();
        self.parts.clear();
        self.gpu_writes.clear();
        self.named.clear();
        self.named_weak.clear();
        self.named_unknown.clear();
        self.staged.clear();
        self.deferred_values.clear();
        self.pending_clears.clear();
        self.dgc_batch.reset_for_recording();
        self.dgc_compute.reset_for_recording();
        self.written.clear();
        self.writes_seen.clear();
        self.named_pages.renew();
        for rv in &mut self.rv {
            rv.reset();
        }
        self.rv_clean = [false; 2];
        self.st.reset_for_reuse();
        self.pass_open = false;
        self.open_queries = 0;
        self.last_emitted_barrier = None;
        self.trip = None;
        self.trip_used = false;
        let _ = SPARE.try_with(|s| {
            if let Ok(mut s) = s.try_borrow_mut()
                && s.len() < SPARES
            {
                s.push(self);
            }
        });
    }

    /// Ends it as its drop would, but keeps it for the thread's next recording.
    fn keep(mut self: Box<Self>) {
        self.flush_counters();
        self.named_pages.renew();
        let _ = SPARE.try_with(|s| {
            if let Ok(mut s) = s.try_borrow_mut()
                && s.len() < SPARES
            {
                s.push(self);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::desc::{Heap, HeapAddrs, SamplerHeap};
    use crate::device::Device;
    use crate::submit::QueueKind;
    use crate::sync::{barrier_access, barrier_sync, state};

    struct Rig {
        arenas: Arc<CmdArenaPool>,
        writer: Arc<ValueWriter>,
        heap: Heap,
        samplers: SamplerHeap,
        buffer: crate::device::Buf,
        dir: std::path::PathBuf,
    }

    impl Rig {
        fn new(dev: &Device) -> Rig {
            let dir = std::env::temp_dir().join(format!("vk-barrier-only-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            Rig {
                arenas: Arc::new(CmdArenaPool::new(dev)),
                writer: Arc::new(ValueWriter::new(dev).unwrap()),
                heap: Heap::new(dev, 1024).unwrap(),
                samplers: SamplerHeap::new(dev, 16, &dir).unwrap(),
                buffer: dev
                    .buffer(
                        256,
                        vk::BufferUsageFlags::TRANSFER_DST,
                        vk::MemoryPropertyFlags::DEVICE_LOCAL,
                    )
                    .unwrap(),
                dir,
            }
        }

        fn heaps(&self) -> HeapAddrs {
            self.heap.addrs(&self.samplers)
        }

        fn begin(&self, dev: &Device, again: bool) -> Box<Recorder> {
            let open = if again {
                Recorder::begin_again
            } else {
                Recorder::begin_on
            };
            open(
                dev,
                &self.arenas,
                &self.writer,
                self.heaps(),
                QueueKind::Graphics,
            )
            .unwrap()
        }

        fn run(&self, dev: &Device, r: Recorded) {
            let cbs: Vec<_> = r
                .segments
                .iter()
                .flat_map(|s| s.cbs())
                .map(|&cb| vk::CommandBufferSubmitInfo::default().command_buffer(cb))
                .collect();
            // SAFETY: recorded, ended command buffers of ours; waited below.
            unsafe {
                let submit = [vk::SubmitInfo2::default().command_buffer_infos(&cbs)];
                dev.device
                    .queue_submit2(dev.queue, &submit, vk::Fence::null())
                    .unwrap();
                dev.device.queue_wait_idle(dev.queue).unwrap();
            }
            self.arenas.give_back(r.arena);
        }

        fn end(self, dev: &Device) {
            SPARE.with(|s| s.borrow_mut().clear());
            Arc::into_inner(self.arenas).unwrap().destroy(dev);
            Arc::into_inner(self.writer).unwrap().destroy(dev);
            dev.free(&self.buffer);
            self.heap.destroy(dev);
            self.samplers.destroy(dev);
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    /// What the driver was told by [`spied`] functions, in order.
    static TOLD: Mutex<Vec<String>> = Mutex::new(Vec::new());
    static REAL: OnceLock<[usize; 3]> = OnceLock::new();

    unsafe extern "system" fn barrier(cb: vk::CommandBuffer, dep: *const vk::DependencyInfo<'_>) {
        // SAFETY: the recorder's own valid description.
        let d = unsafe { &*dep };
        assert_eq!(
            (d.buffer_memory_barrier_count, d.image_memory_barrier_count),
            (0, 0)
        );
        let n = d.memory_barrier_count as usize;
        // SAFETY: `n` barriers, by the description.
        let m = unsafe { std::slice::from_raw_parts(d.p_memory_barriers, n) };
        let each: Vec<_> = m
            .iter()
            .map(|b| {
                (
                    b.src_stage_mask,
                    b.src_access_mask,
                    b.dst_stage_mask,
                    b.dst_access_mask,
                )
            })
            .collect();
        TOLD.lock().unwrap().push(format!("barrier {each:?}"));
        // SAFETY: the driver's own function of this name.
        unsafe {
            let f: vk::PFN_vkCmdPipelineBarrier2 = std::mem::transmute(REAL.get().unwrap()[0]);
            f(cb, dep);
        }
    }

    unsafe extern "system" fn end(cb: vk::CommandBuffer) -> vk::Result {
        TOLD.lock().unwrap().push("end".into());
        // SAFETY: the driver's own function of this name.
        unsafe {
            let f: vk::PFN_vkEndCommandBuffer = std::mem::transmute(REAL.get().unwrap()[1]);
            f(cb)
        }
    }

    unsafe extern "system" fn update(
        cb: vk::CommandBuffer,
        b: vk::Buffer,
        at: u64,
        len: u64,
        data: *const std::ffi::c_void,
    ) {
        TOLD.lock().unwrap().push(format!("update {at} {len}"));
        // SAFETY: the driver's own function of this name.
        unsafe {
            let f: vk::PFN_vkCmdUpdateBuffer = std::mem::transmute(REAL.get().unwrap()[2]);
            f(cb, b, at, len, data);
        }
    }

    /// `dev`'s functions, those above listened to.
    fn spied(dev: &Device) -> ash::Device {
        let names = [
            c"vkCmdPipelineBarrier2",
            c"vkEndCommandBuffer",
            c"vkCmdUpdateBuffer",
        ];
        let mine = [barrier as *const (), end as *const (), update as *const ()];
        let real = |n: &std::ffi::CStr| {
            // SAFETY: a name of the device's functions.
            unsafe {
                (dev.instance.fp_v1_0().get_device_proc_addr)(dev.device.handle(), n.as_ptr())
            }
            .map_or(0, |f| f as usize)
        };
        REAL.get_or_init(|| names.map(real));
        let load = |n: &std::ffi::CStr| match names.iter().position(|m| *m == n) {
            Some(i) => mine[i].cast(),
            None => real(n) as *const std::ffi::c_void,
        };
        // SAFETY: each is the device's function, or one that calls it.
        unsafe { ash::Device::load_with(load, dev.device.handle()) }
    }

    /// Everything of a recorder just opened that a recording can see, but for
    /// what each has of its own (arena, command buffer, number).
    fn looks(r: &Recorder) -> String {
        let st = &r.st;
        let args_new = (0..2).all(|b| {
            let new = StageArgs::default();
            st.args[b]
                .iter()
                .all(|s| (s.views, s.ranges, s.words) == (new.views, new.ranges, new.words))
        });
        format!(
            "{:?}",
            [
                format!(
                    "{:?}",
                    (r.calls, r.call_tag, r.call_ctx, r.tracker.recorded)
                ),
                format!("{:?}", (r.heaps, r.segments.len(), r.wait, r.writes.len())),
                format!(
                    "{:?}",
                    (r.clamps.len(), r.may_write, r.shader_dirty, r.parts.len())
                ),
                format!(
                    "{:?}",
                    (r.written.is_empty(), r.part_dirty, r.pass_dirty, r.quiet)
                ),
                format!("{:?}", (&r.gpu_writes, &r.named, &r.named_weak)),
                format!("{:?}", (&r.named_unknown, r.staged.len(), r.counters)),
                format!("{:?}", (r.rv_clean, r.rv_limit, r.max_fb, r.precise_ok)),
                format!(
                    "{:?}",
                    r.rv.each_ref()
                        .map(|v| (v.have, v.valid, v.content, v.shadow.len()))
                ),
                format!("{:?}", (r.pass_open, r.pass_area, r.pass_layers)),
                format!("{:?}", (r.open_queries, r.pending_barrier, r.pending_src)),
                format!("{:?}", (r.stages, r.owed, r.read_next, r.pass_first)),
                format!("{:?}", (r.read_feats, r.w4, r.trip, r.trip_used)),
                format!(
                    "{:?}",
                    (r.pass_work, r.seg_work, r.deferred_values.is_empty())
                ),
                format!("{:?}", (r.record_opt, r.heap_binds, r.w28a, r.rv_fast)),
                format!("{:?}", (r.w28a_counts, r.w30, r.w30_counts, r.w35_counts)),
                format!("{:?}", (r.lean, r.counts.drain, r.counts.pass)),
                format!("{:?}", (r.counts.sync, r.counts.direct, r.fail.is_none())),
                format!("{:?}", (r.compute_list, r.compute_only, r.clear_fence)),
                format!("{:?}", (r.pending_clears.len(), &r.fence_log, &r.exact_log)),
                format!("{:?}", (args_new, st.colors.len(), st.depth.is_none())),
                format!(
                    "{:?}",
                    (st.pipeline.each_ref().map(Option::is_none), st.topology)
                ),
                format!("{:?}", (&st.viewports, &st.scissors, st.blend)),
                format!("{:?}", (st.stencil_ref, st.depth_bounds, st.index)),
                format!("{:?}", (st.vertex, st.push_whole, st.pipe_dirty)),
                format!("{:?}", (st.args_dirty, st.push_owner, st.heap_layout)),
                format!("{:?}", (st.rv_buf, st.rv_bound, st.restart, st.dirty)),
            ]
        )
    }

    /// The scopes of a queue and of each kind of state, some of them the same on
    /// both sides or reads on both.
    fn some_barrier(x: &mut u64) -> ConsoleBarrier {
        let mut next = |n: usize| {
            *x ^= *x << 13;
            *x ^= *x >> 7;
            *x ^= *x << 17;
            (*x >> 20) as usize % n
        };
        let states = [
            state::COMMON,
            state::RENDER_TARGET,
            state::UNORDERED_ACCESS,
            state::DEPTH_WRITE,
            state::DEPTH_READ,
            state::PIXEL_SHADER_RESOURCE,
            state::NON_PIXEL_SHADER_RESOURCE,
            state::COPY_DEST,
            state::COPY_SOURCE,
            state::INDIRECT_ARGUMENT,
        ];
        let syncs = [
            barrier_sync::NONE,
            barrier_sync::ALL,
            barrier_sync::DRAW,
            barrier_sync::PIXEL_SHADING,
            barrier_sync::RENDER_TARGET,
            barrier_sync::COMPUTE_SHADING,
            barrier_sync::COPY,
        ];
        let accesses = [
            barrier_access::COMMON,
            barrier_access::RENDER_TARGET,
            barrier_access::UNORDERED_ACCESS,
        ];
        match next(8) {
            0 => ConsoleBarrier::Aliasing {
                before: None,
                after: None,
            },
            1 => ConsoleBarrier::Uav {
                image: None,
                buffer: None,
            },
            2..5 => ConsoleBarrier::Transition {
                image: None,
                buffer: None,
                subresource: u32::MAX,
                before: states[next(states.len())],
                after: states[next(states.len())],
            },
            _ => ConsoleBarrier::Global {
                sync_before: syncs[next(syncs.len())],
                sync_after: syncs[next(syncs.len())],
                access_before: accesses[next(accesses.len())],
                access_after: accesses[next(accesses.len())],
            },
        }
    }

    /// Records list `n` of the random ones: mostly barriers alone, but some
    /// that set state, write values, name memory or split the segment.
    fn record(r: &mut Recorder, rig: &Rig, n: u64) {
        let mut x = (n + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let odd = n % 4 == 3;
        for i in 0..n % 5 {
            let some: Vec<_> = (0..1 + (n + i) % 4).map(|_| some_barrier(&mut x)).collect();
            r.barrier_scoped(&some, x >> 9 & 1 == 0);
            match x >> 33 & 7 {
                0 => r.full_barrier(),
                1 => r.console_sync(0x0010_0000),
                2 => {
                    r.barrier_after_discard(&some);
                }
                _ => {}
            }
        }
        if !odd {
            return;
        }
        match n / 4 % 9 {
            0 => r.set_topology(vk::PrimitiveTopology::LINE_LIST),
            1 => r.set_scissors(&[vk::Rect2D::default()]),
            2 => r.set_blend_factor([0.5; 4]),
            3 => r.set_user_data(Bind::Graphics, Stage::Pixel, 3, &[7, 8]),
            4 => r.set_root_view(Bind::Compute, Stage::Compute, 1, 0x4000),
            5 => r.note_named(victory_mem::Range::new(0x10_0000, 64)),
            6 => r.write_value_buf(
                ValueWrite {
                    address: 0x7000,
                    gpu: 0x10_0000_7000,
                    value: 5,
                    wide: true,
                },
                rig.buffer.buffer,
                16,
            ),
            7 => {
                r.set_vertex_buffers(2, &[(rig.buffer.buffer, 0, 64, 16)]);
                r.set_index_buffer(rig.buffer.buffer, 0, 64, vk::IndexType::UINT16);
            }
            _ => {
                r.external(|_| ());
            }
        }
    }

    fn ended(r: &Recorded) -> String {
        format!(
            "{:?}",
            (
                r.segments
                    .iter()
                    .map(|s| (s.wait, s.writes.len(), s.run.len()))
                    .collect::<Vec<_>>(),
                (r.clamps.len(), r.hoisted, r.staged.len(), r.counters),
                (&r.gpu_writes, &r.named, &r.named_exact, &r.named_weak),
                r.arena.recorded,
            )
        )
    }

    /// Hundreds of lists, each by the short way and by the long one: the
    /// recorder is as new when it opens, the driver is told the same commands,
    /// and the lists end the same. The short way does reuse recorders.
    #[test]
    fn vk_gpu_barrier_lists_are_recorded_alike_in_a_kept_recorder() {
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        let rig = Rig::new(dev);
        let spy = spied(dev);
        let mut kept = 0;
        for n in 0..400 {
            let mut both = [false, true].map(|again| {
                let from_spare = again && SPARE.with(|s| !s.borrow().is_empty());
                let mut r = rig.begin(dev, again);
                assert_eq!(r.seq >> 31 == 1, from_spare, "list {n}");
                kept += u32::from(from_spare);
                r.dev = spy.clone();
                let new = looks(&r);
                TOLD.lock().unwrap().clear();
                record(&mut r, &rig, n);
                let done = if again {
                    r.finish_barriers()
                } else {
                    r.finish()
                }
                .unwrap();
                let told = std::mem::take(&mut *TOLD.lock().unwrap());
                (new, told, ended(&done), Some(done))
            });
            let [a, b] = &both;
            assert_eq!(a.0, b.0, "list {n} opened");
            assert_eq!(a.1, b.1, "list {n} told the driver");
            assert_eq!(a.2, b.2, "list {n} ended");
            for d in &mut both {
                rig.run(dev, d.3.take().unwrap());
            }
        }
        assert!(kept > 250, "recorders were kept: {kept}");
        rig.end(dev);
        k.vvl_check().unwrap();
    }
}
