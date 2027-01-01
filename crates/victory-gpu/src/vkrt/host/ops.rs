//! The title's calls carried out at their place in a recording.

use super::*;

impl VkRtManager {
    // ---- prebuild ----------------------------------------------------

    /// The sizes the title is told for `inp`.
    fn prebuild(
        &self,
        inp: &XboxBuildInputs,
        geometries: &[OwnedGeometry],
        out: &mut XboxPrebuildInfo,
    ) {
        let sizes = if inp.kind == 0 {
            rt::tlas_sizes(&self.b.dev, inp.num_descs)
        } else {
            let geoms: Vec<Geometry> = shape_geometries(geometries);
            if geoms.is_empty() {
                return;
            }
            if crate::vkrt::w19a_bits() & crate::vkrt::W19A_STATIC_TRACE != 0 {
                // Wave 19A: the larger of the two builds' sizes, so a
                // structure built either way fits what the title was told.
                let fast = rt::blas_sizes_static(&self.b.dev, &geoms);
                let trace = rt::blas_sizes_static_as(&self.b.dev, &geoms, true);
                match (fast, trace) {
                    (Ok(a), Ok(b)) => Ok(if b.structure > a.structure { b } else { a }),
                    (a, _) => a,
                }
            } else {
                rt::blas_sizes_static(&self.b.dev, &geoms)
            }
        };
        let Ok(sizes) = sizes else { return };
        // The title's scratch stays tiny: the host holds its own.
        out.result_data_max_size = told_size(sizes.structure);
        out.scratch_data_size = 256;
        out.update_scratch_data_size = 256;
    }

    // ---- ops ---------------------------------------------------------

    /// Records `op` on `cb` (the list's command buffer, outside a render
    /// pass); `snap` resolves the title's addresses. The structures made
    /// and used stay held by `keep`.
    pub(crate) fn execute_op(
        &self,
        snap: &mut Arc<AddrTable>,
        cb: vk::CommandBuffer,
        keep: &RtKeep,
        op: VkRtOp,
    ) -> Executed {
        let mut done = Executed::default();
        let mut guard = keep.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let Some(scratch) = guard.as_mut() else {
            return done;
        };
        match op {
            VkRtOp::Build(builds) => {
                // Built static BLASes are compacted, and nearly-empty
                // slabs' BLASes move to fuller ones; TLASes name the
                // copies once this recording has run (`moves`).
                // After the title's builds with `upkeep`, which says when.
                let upkeep = upkeep::on();
                if !upkeep {
                    self.drain_compact_batch(cb, keep, None);
                    self.drain_defrag_batch(cb, keep, None);
                }
                // Wave 19A bit 4: the flags of the static BLASes built now.
                rt::set_static_fast_trace(
                    crate::vkrt::w19a_bits() & crate::vkrt::W19A_STATIC_TRACE != 0,
                );
                // The op's barriers (`rt::OpBarriers`). Wave 36 (W36-1):
                // a TLAS run after BLAS builds records its remap
                // dispatches before their barrier, which then orders
                // both before its builds (`build_tlas_batch`).
                let dev = &self.b.dev;
                card_stamp(dev, cb, "begin", [builds.len() as u32, 0, 0, 0]);
                let mut bars = rt::OpBarriers::new(w36_on());
                // Evicted BLASes an instance named since (`recipes`):
                // built again from their recipes first, so this op's
                // TLASes name them again.
                let mut deferred_compact = Vec::new();
                if self.rebuild_wanted(
                    snap,
                    cb,
                    scratch,
                    keep,
                    &mut done,
                    Some(&mut deferred_compact),
                ) {
                    bars.blas_built();
                }
                let mut i = 0;
                while i < builds.len() {
                    if builds[i].is_tlas {
                        if let Some(b) = bars.tlas_run_begins() {
                            b.record(dev, cb);
                        }
                        let run = tlas_run(&builds[i..]);
                        self.build_tlas_batch(
                            snap,
                            cb,
                            scratch,
                            keep,
                            &builds[i..i + run],
                            &mut done,
                            &mut bars,
                        );
                        // W36: a run that recorded no TLAS build left
                        // the BLAS barrier to come: now, before what
                        // follows (as at the run's start without W36).
                        if let Some(b) = bars.tlas_run_ends() {
                            b.record(dev, cb);
                        }
                        i += run;
                    } else {
                        let start = i;
                        while i < builds.len() && !builds[i].is_tlas {
                            i += 1;
                        }
                        let built = self.build_blas_batch(
                            snap,
                            cb,
                            scratch,
                            keep,
                            &builds[start..i],
                            &mut done,
                            false,
                            Some(&mut deferred_compact),
                        );
                        if built > 0 {
                            bars.blas_built();
                        }
                    }
                }
                if let Some(b) = bars.op_ends() {
                    b.record(dev, cb);
                    card_stamp(dev, cb, "blas", take_blas_counts());
                }
                if !deferred_compact.is_empty() && upkeep::allow_compact(&self.b.dev) {
                    self.flush_compact_queries(cb, scratch, keep, deferred_compact);
                }
                if upkeep {
                    self.upkeep(cb, keep);
                }
                self.mark_ran(cb, scratch, keep);
            }
            VkRtOp::Copy { dest, src, mode } => self.copy(cb, dest, src, mode),
        }
        done
    }

    /// The builder's own copies, when this frame has room for them
    /// ([`upkeep`]). The op's last barrier is recorded: the title's builds
    /// before it are done when a copy runs, and no copy reads one of them
    /// ([`rt::Writes::stamp`]).
    fn upkeep(&self, cb: vk::CommandBuffer, keep: &RtKeep) {
        use upkeep::Kind;
        let now = crate::frame::current();
        let pressure = victory_vk::mem::vram_pressure();
        let holes_big = pressure >= victory_vk::mem::VramPressure::High
            && victory_vk::rt::slab_fills(&self.b.dev)
                .iter()
                .map(|s| s.cap.saturating_sub(s.used))
                .sum::<u64>()
                >= (128 << 20);
        let turn = |kind, waiting| {
            let mut u = self.upkeep.lock().unwrap_or_else(|e| e.into_inner());
            u.turn_with_holes(now, kind, waiting, pressure, holes_big)
        };
        let done = |kind| {
            let mut u = self.upkeep.lock().unwrap_or_else(|e| e.into_inner());
            u.done(kind);
        };
        let waiting = self
            .compact_queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len();
        if waiting > 0
            && let Some(share) = turn(Kind::Compact, waiting)
            && self.drain_compact_batch(cb, keep, Some(share))
        {
            done(Kind::Compact);
        }
        if self.defrag_due(now)
            && let Some(share) = turn(Kind::Defrag, 0)
            && self.drain_defrag_batch(cb, keep, Some(share))
        {
            done(Kind::Defrag);
        }
    }

    /// Builds up to `REBUILD_PER_OP` evicted BLASes an instance named
    /// (`recipes::Evicted::take_wanted`) from their recipes on `cb`.
    /// One whose inputs do not resolve now stays evicted. Whether any
    /// was built (the caller's BLAS barrier follows).
    fn rebuild_wanted(
        &self,
        snap: &mut Arc<AddrTable>,
        cb: vk::CommandBuffer,
        scratch: &mut BuildScratch,
        keep: &RtKeep,
        done: &mut Executed,
        deferred_compact: Option<&mut Vec<(u64, Arc<Owned>, vk::AccelerationStructureKHR)>>,
    ) -> bool {
        const REBUILD_PER_OP: usize = 256;
        let recipes = {
            let mut ev = self.evicted.lock().unwrap_or_else(|e| e.into_inner());
            if !ev.any_wanted() {
                return false;
            }
            ev.take_wanted(REBUILD_PER_OP)
        };
        if recipes.is_empty() {
            return false;
        }
        let builds: Vec<OwnedBuild> = recipes.iter().map(|r| (**r).clone()).collect();
        let built = self.build_blas_batch(
            snap,
            cb,
            scratch,
            keep,
            &builds,
            done,
            true,
            deferred_compact,
        );
        // Those not built (skipped, failed) stay evicted; `rebuilt` of
        // one built already returns false (no longer being built).
        let mut ev = self.evicted.lock().unwrap_or_else(|e| e.into_inner());
        for b in &builds {
            if ev.is_masked(b.dest_va) {
                ev.rebuilt(b.dest_va, false);
            }
        }
        built > 0
    }

    /// A clone or compaction (and a deserialisation of a structure we
    /// hold): the destination names the source's host structure.
    fn copy(&self, cb: vk::CommandBuffer, dest: u64, src: u64, mode: u32) {
        // 0 CLONE, 1 COMPACT, 4 DESERIALIZE: 2 and 3 write console memory
        // we never use.
        if !matches!(mode, 0 | 1 | 4) {
            return;
        }
        let shared = {
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            map.get(&src).map(|e| {
                (
                    e.kind,
                    e.accel.clone(),
                    e.shape,
                    e.updatable,
                    e.desc.load(Ordering::Relaxed),
                    e.recipe_now(),
                )
            })
        };
        let Some((kind, accel, shape, updatable, desc, recipe)) = shared else {
            return;
        };
        let address = accel.address();
        // The copy is built again from the source's recipe, at its own
        // address, if it is evicted.
        let recipe = recipe.map(|r| super::super::recipes::recipe_moved(&r, dest));
        let mut entry = Entry::new(kind, accel.clone(), shape, updatable, desc).with_recipe(recipe);
        // One structure, two addresses: neither is written in place.
        entry.aliased = true;
        self.insert_entry(dest, entry);
        if let Some(e) = self
            .as_map
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .get_mut(&src)
            .filter(|e| Arc::ptr_eq(&e.accel, &accel))
        {
            e.aliased = true;
        }
        if kind == AsKind::Tlas {
            self.refresh_slots(cb, dest, address);
        }
        count(S_COPY, "structure copies");
    }
}

std::thread_local! {
    /// The BLAS jobs recorded since the last [`take_blas_counts`]: new
    /// builds, refits, and the triangles of each.
    pub(super) static BLAS_COUNTS: std::cell::Cell<[u32; 4]> = const { std::cell::Cell::new([0; 4]) };
}

pub(super) fn take_blas_counts() -> [u32; 4] {
    BLAS_COUNTS.with(|c| c.replace([0; 4]))
}

/// A stamp inside a structure build (`VICTORY_VK_CARD_TIME=steps` with a
/// dump: `card_time::rt_stamp`).
#[inline]
pub(super) fn card_stamp(
    dev: &victory_vk::device::Device,
    cb: vk::CommandBuffer,
    what: &'static str,
    n: [u32; 4],
) {
    if victory_vk::list::card_time::on() {
        victory_vk::list::card_time::rt_stamp(&dev.device, cb, what, n);
    }
}

/// The postbuild sizes of `b` (`size` the structure's storage).
pub(super) fn postbuild(b: &OwnedBuild, size: u64, done: &mut Executed) {
    for &(dest, info_type) in &b.postbuild {
        if let Some(v) = postbuild_size(info_type, size) {
            done.postbuild.push((dest, v));
        }
    }
}

/// The prebuild answer (`XboxBvhBuilder::GetRaytracingAccelerationStructurePrebuildInfo`).
pub(in crate::vkrt) fn prebuild(
    inp: &XboxBuildInputs,
    geometries: &[OwnedGeometry],
    out: &mut XboxPrebuildInfo,
) {
    if let Some(m) = manager() {
        m.prebuild(inp, geometries, out);
    }
}

/// Records `op` into `rec` at this place of the title's list (called by
/// `vklist::Side::record_rt_op`): the builds on its command buffer, then
/// the postbuild sizes as value writes after them. `Some(keep)` is what
/// the list must hold until it has run.
pub(crate) fn record(
    b: &'static Backend,
    snap: &mut Arc<AddrTable>,
    rec: &mut Recorder,
    keep: &mut Option<Arc<RtKeep>>,
    op: VkRtOp,
) {
    let Some(m) = manager() else { return };
    let t0 = std::time::Instant::now();
    let keep = keep.get_or_insert_with(|| Arc::new(RtKeep::new(b)));
    // Wave 16A audit: nothing recorded since the previous op.
    if *keep.last_mark.lock().unwrap_or_else(|e| e.into_inner()) == Some(rec.work_mark()) {
        rt10(R_OPS_ADJ, 1);
    }
    let done = rec.external_rt(|cb| m.execute_op(snap, cb, keep, op));
    rt10(R_OPS, 1);
    rt10(R_OPS_NS, t0.elapsed().as_nanos() as u64);
    let Some(done) = done else {
        return;
    };
    for r in done.named {
        rec.note_named_as(r, "rt-build");
    }
    for (address, size) in done.postbuild {
        if address % 8 != 0 {
            continue;
        }
        let Ok(r) = b.resolve(snap, address, Some(8)) else {
            continue;
        };
        rec.write_value_buf(
            victory_vk::list::ValueWrite {
                address,
                gpu: r.address,
                value: size,
                wide: true,
            },
            r.buffer,
            r.offset,
        );
    }
    *keep.last_mark.lock().unwrap_or_else(|e| e.into_inner()) = Some(rec.work_mark());
}
