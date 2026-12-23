//! TLAS builds, one or a batch, in place or new.

use super::*;

impl VkRtManager {
    /// `tlas_inplace_on`: the host TLAS at `dest_va` when a build of
    /// `count` instances can go into it (a TLAS of this address alone,
    /// with room for them).
    fn inplace_tlas(&self, dest_va: u64, count: u32) -> Option<Arc<Owned>> {
        if !tlas_inplace_on() {
            return None;
        }
        let owned = {
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            let e = map.get(&dest_va)?;
            if e.kind != AsKind::Tlas || e.aliased {
                return None;
            }
            e.accel.clone()
        };
        owned.accel()?;
        let need = rt::tlas_sizes(&self.b.dev, count).ok()?.structure;
        (need <= owned.size()).then_some(owned)
    }

    /// The storage of a TLAS build at `dest_va`: the structure there
    /// (`inplace_tlas`) or a new one (with room for more when TLASes are
    /// rebuilt in place, [`tlas_capacity`]).
    fn tlas_storage(&self, dest_va: u64, count: u32) -> Result<TlasStorage, String> {
        if let Some(o) = self.inplace_tlas(dest_va, count) {
            return Ok(TlasStorage::InPlace(o));
        }
        let room = if tlas_inplace_on() {
            tlas_capacity(count)
        } else {
            count
        };
        rt::new_tlas(&self.b.dev, room)
            .map(TlasStorage::Fresh)
            .map_err(|e| e.to_string())
    }

    /// The size the title is told of TLAS build `b` (its postbuild
    /// requests): what `b`'s instances need, not the room a structure
    /// made for in-place rebuilds has (`storage`'s size when the driver
    /// cannot say, and when nothing asks).
    fn tlas_told(&self, b: &OwnedBuild, storage: &Accel) -> u64 {
        if b.postbuild.is_empty() || !tlas_inplace_on() {
            return storage.size;
        }
        rt::tlas_sizes(&self.b.dev, b.num_descs).map_or(storage.size, |s| s.structure)
    }

    /// After a TLAS build into `storage` at `dest_va` over the BLASes
    /// `refs`: the structure (a new one goes into the map, an old one
    /// names `refs` from now on, the BLASes it named before held by this
    /// recording), held by this recording; its address.
    fn tlas_built(
        &self,
        keep: &RtKeep,
        dest_va: u64,
        storage: TlasStorage,
        refs: &Arc<RefSnap>,
    ) -> vk::DeviceAddress {
        let owned = match storage {
            TlasStorage::Fresh(tlas) => {
                let owned = Owned::with_refs(self.b, tlas, Some(refs.clone()));
                self.insert_entry(
                    dest_va,
                    Entry::new(AsKind::Tlas, owned.clone(), 0, false, 0),
                );
                owned
            }
            TlasStorage::InPlace(owned) => {
                rt10(R_TLAS_INPLACE, 1);
                if let Some(old) = owned.swap_refs(refs.clone()) {
                    keep.held_refs
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(old);
                }
                owned
            }
        };
        let address = owned.address();
        keep.held
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(owned);
        address
    }

    pub(super) fn build_tlas(
        &self,
        snap: &mut Arc<AddrTable>,
        cb: vk::CommandBuffer,
        scratch: &mut BuildScratch,
        keep: &RtKeep,
        b: &OwnedBuild,
        done: &mut Executed,
    ) -> bool {
        let count_in = b.num_descs;
        if b.dest_va == 0 || count_in == 0 || b.instance_descs_va == 0 {
            SKIP_WHY[W_TLAS_EMPTY].fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let bytes = u64::from(count_in) * 64;
        let Ok(src) = self.b.resolve(snap, b.instance_descs_va, Some(bytes)) else {
            SKIP_WHY[W_TLAS_RESOLVE].fetch_add(1, Ordering::Relaxed);
            return false;
        };
        // The console BLAS addresses the manager knows, and the host
        // structures they name (held by the list: a later rebuild of a
        // BLAS must not free what this TLAS is built over).
        let Some((table, refs)) = self.remap_for_tlas() else {
            SKIP_WHY[W_TLAS_ERR].fetch_add(1, Ordering::Relaxed);
            return false;
        };
        let dev = &self.b.dev;
        let mut liveness_table: Option<(usize, usize)> = None;
        let sample_liveness = crate::frame::current() % 64 == 0;
        let w16a = w16a_opt();
        let made = (|| -> Result<TlasStorage, String> {
            // Wave 16A: as `build_tlas_batch` (card memory for the table
            // unless sampled for liveness, and for the remapped records).
            let (table_va, table_at) = if w16a && !sample_liveness {
                rt10(R_TABLE_BAR, 1);
                scratch.stage_bar(dev, table.bytes(), 16)
            } else {
                scratch.stage(dev, table.bytes(), 16)
            }
            .map_err(|e| e.to_string())?;
            let dst_va = if w16a {
                scratch
                    .stage_device(dev, bytes, 16)
                    .map_err(|e| e.to_string())?
            } else {
                scratch.stage(dev, bytes, 16).map_err(|e| e.to_string())?.0
            };
            // SAFETY: `table.bytes()` of host-visible coherent memory of
            // the scratch, 16-aligned (`stage`); the card reads it after
            // the submit.
            let words = unsafe {
                std::slice::from_raw_parts_mut(table_at.cast::<u32>(), table.words().len() * 2)
            };
            table.write_to(words);
            if sample_liveness && !table_at.is_null() {
                liveness_table = Some((table_at as usize, table.words().len()));
            }
            let tlas = self.tlas_storage(b.dest_va, count_in)?;
            // Ensure the title's GPU-written instance descriptors are visible
            // to the compute remap shader before `remap_and_build_tlas`,
            // and every earlier reader of an in-place TLAS is done
            // before the build writes it.
            let pre = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::COMPUTE_SHADER
                        | vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR,
                )
                .dst_access_mask(vk::AccessFlags2::SHADER_READ)];
            // SAFETY: `cb` is recording outside a render pass.
            unsafe {
                dev.device.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().memory_barriers(&pre),
                );
            }
            let (stats_va, stats_at) = scratch
                .stage(dev, rt::remap::STATS_BYTES, 16)
                .map_err(|e| e.to_string())?;
            // SAFETY: 16 bytes of host-visible coherent scratch memory.
            unsafe {
                std::ptr::write_bytes(stats_at, 0, rt::remap::STATS_BYTES as usize);
            }
            if !stats_at.is_null() {
                keep.remap_stats
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(stats_at as usize);
            }
            if let Err(e) = rt::remap::remap_and_build_tlas_with_stats(
                dev,
                cb,
                &self.remap,
                scratch,
                tlas.accel(),
                src.address,
                dst_va,
                table_va,
                stats_va,
                table.mask(),
                count_in,
            ) {
                tlas.discard(dev);
                return Err(e.to_string());
            }
            rt::barrier(dev, cb);
            Ok(tlas)
        })();
        let tlas = match made {
            Ok(t) => t,
            Err(e) => {
                tracing::warn!(error = %e, dest = %format_args!("{:#x}", b.dest_va), "vk RT: a TLAS build failed");
                return false;
            }
        };
        let size = self.tlas_told(b, tlas.accel());
        if let Some(lt) = liveness_table {
            keep.liveness_tables
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(lt);
        }
        let address = self.tlas_built(keep, b.dest_va, tlas, &refs);
        self.refresh_slots(cb, b.dest_va, address);
        done.named.push(Range::new(b.instance_descs_va, bytes));
        postbuild(b, size, done);
        count(S_TLAS, "TLAS builds");
        rt10(R_TLAS, 1);
        self.maybe_evict_idle();
        self.maybe_log_memory();
        true
    }

    /// [`Self::build_tlas`] for a run of TLAS builds with distinct
    /// destinations ([`tlas_run`], `VICTORY_VK_RT_TLAS_BATCH`): the
    /// BLAS set cannot change inside the run, so one remap table serves
    /// every build; one pre-barrier orders the title's instance writes
    /// before every remap dispatch; one remap barrier, one build call
    /// over all of them, one build barrier; then the entries and the
    /// descriptor slots in title order behind one slot barrier. A build
    /// that cannot be prepared is skipped alone (as before); a failed
    /// build call skips the run.
    ///
    /// The barriers come from the op's `bars` ([`rt::OpBarriers`]). Wave
    /// 36 (W36-1): no pre-barrier (the op's entry barrier,
    /// `Recorder::external`, already orders the title's instance writes
    /// and every earlier reader of an in-place TLAS, and nothing the op
    /// recorded since writes either: BLAS builds, earlier runs' remaps,
    /// TLAS builds and slot refreshes write only host structures, fresh
    /// scratch blocks and the descriptor heap); and when the op's BLAS
    /// builds wait for their barrier, one barrier
    /// ([`rt::W36_MERGED_BARRIER`]) after the remap dispatches orders
    /// both before the TLAS builds. A run that records no build leaves
    /// the BLAS barrier to the caller.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn build_tlas_batch(
        &self,
        snap: &mut Arc<AddrTable>,
        cb: vk::CommandBuffer,
        scratch: &mut BuildScratch,
        keep: &RtKeep,
        builds: &[OwnedBuild],
        done: &mut Executed,
        bars: &mut rt::OpBarriers,
    ) {
        let skip = |n: usize| {
            for _ in 0..n {
                count(S_SKIPPED, "a structure build was skipped");
            }
        };
        // The builds the instance records of can be found.
        let mut ready: Vec<(&OwnedBuild, vk::DeviceAddress)> = Vec::with_capacity(builds.len());
        for b in builds {
            if b.dest_va == 0 || b.num_descs == 0 || b.instance_descs_va == 0 {
                SKIP_WHY[W_TLAS_EMPTY].fetch_add(1, Ordering::Relaxed);
                skip(1);
                continue;
            }
            let bytes = u64::from(b.num_descs) * 64;
            let Ok(src) = self.b.resolve(snap, b.instance_descs_va, Some(bytes)) else {
                SKIP_WHY[W_TLAS_RESOLVE].fetch_add(1, Ordering::Relaxed);
                skip(1);
                continue;
            };
            ready.push((b, src.address));
        }
        if ready.is_empty() {
            return;
        }
        let Some((table, refs)) = self.remap_for_tlas() else {
            SKIP_WHY[W_TLAS_ERR].fetch_add(ready.len() as u64, Ordering::Relaxed);
            skip(ready.len());
            return;
        };
        let dev = &self.b.dev;
        let sample_liveness = crate::frame::current() % 64 == 0;
        // Wave 16A: the remap table in card memory (the remap pass
        // probes it for every instance), except on the frames whose
        // table the host reads back for liveness (write-combined).
        let w16a = w16a_opt();
        let staged = if w16a && !sample_liveness {
            rt10(R_TABLE_BAR, 1);
            scratch.stage_bar(dev, table.bytes(), 16)
        } else {
            scratch.stage(dev, table.bytes(), 16)
        };
        let (table_va, table_at) = match staged {
            Ok(x) => x,
            Err(e) => {
                tracing::warn!(error = %e, n = ready.len(), "vk RT: a TLAS batch's remap table could not be placed");
                SKIP_WHY[W_TLAS_ERR].fetch_add(ready.len() as u64, Ordering::Relaxed);
                skip(ready.len());
                return;
            }
        };
        // SAFETY: `table.bytes()` of host-visible coherent memory of the
        // scratch, 16-aligned (`stage`); the card reads it after the submit.
        let words = unsafe {
            std::slice::from_raw_parts_mut(table_at.cast::<u32>(), table.words().len() * 2)
        };
        table.write_to(words);
        // Each build's remapped records and its structure.
        struct Pending<'b> {
            b: &'b OwnedBuild,
            src: vk::DeviceAddress,
            dst_va: vk::DeviceAddress,
            tlas: TlasStorage,
        }
        let mut pending: Vec<Pending<'_>> = Vec::with_capacity(ready.len());
        for (b, src) in ready {
            let bytes = u64::from(b.num_descs) * 64;
            let made = (|| -> Result<(vk::DeviceAddress, TlasStorage), String> {
                // Wave 16A: the remapped records only the card touches
                // (the remap pass writes them, the builder reads them).
                let dst_va = if w16a {
                    scratch
                        .stage_device(dev, bytes, 16)
                        .map_err(|e| e.to_string())?
                } else {
                    scratch.stage(dev, bytes, 16).map_err(|e| e.to_string())?.0
                };
                let tlas = self.tlas_storage(b.dest_va, b.num_descs)?;
                let one = rt::TlasFromBuffer {
                    storage: tlas.accel(),
                    instances_va: dst_va,
                    count: b.num_descs,
                };
                if let Err(e) = rt::check_tlas_from_buffer(dev, &one) {
                    tlas.discard(dev);
                    return Err(e.to_string());
                }
                Ok((dst_va, tlas))
            })();
            match made {
                Ok((dst_va, tlas)) => pending.push(Pending {
                    b,
                    src,
                    dst_va,
                    tlas,
                }),
                Err(e) => {
                    tracing::warn!(error = %e, dest = %format_args!("{:#x}", b.dest_va), "vk RT: a TLAS build failed");
                    SKIP_WHY[W_TLAS_ERR].fetch_add(1, Ordering::Relaxed);
                    skip(1);
                }
            }
        }
        if pending.is_empty() {
            return;
        }
        // The title's card-written instance records before every remap
        // dispatch, and every earlier reader of an in-place TLAS before
        // the builds (as `build_tlas`, once for the run;
        // `rt::PRE_REMAP_BARRIER`). Wave 36: the op's entry barrier is
        // that barrier (this function's doc).
        if let Some(b) = bars.before_remaps() {
            b.record(dev, cb);
        }
        let (stats_va, stats_at) = match scratch.stage(dev, rt::remap::STATS_BYTES, 16) {
            Ok((va, ptr)) => {
                // SAFETY: 16 bytes of host-visible coherent scratch memory.
                unsafe {
                    std::ptr::write_bytes(ptr, 0, rt::remap::STATS_BYTES as usize);
                }
                (va, ptr)
            }
            Err(_) => (0, std::ptr::null_mut()),
        };
        let mut i = 0;
        while i < pending.len() {
            let p = &pending[i];
            if let Err(e) = self.remap.record_with_stats(
                dev,
                cb,
                p.src,
                p.dst_va,
                table_va,
                stats_va,
                table.mask(),
                p.b.num_descs,
            ) {
                tracing::warn!(error = %e, dest = %format_args!("{:#x}", p.b.dest_va), "vk RT: a TLAS build failed");
                SKIP_WHY[W_TLAS_ERR].fetch_add(1, Ordering::Relaxed);
                skip(1);
                let p = pending.remove(i);
                p.tlas.discard(dev);
                continue;
            }
            i += 1;
        }
        if pending.is_empty() {
            return;
        }
        // The remap barrier (Wave 36, after BLAS builds: the BLAS
        // barrier and it as one).
        bars.after_remaps().record(dev, cb);
        card_stamp(dev, cb, "blas+remap", take_blas_counts());
        let all: Vec<rt::TlasFromBuffer<'_>> = pending
            .iter()
            .map(|p| rt::TlasFromBuffer {
                storage: p.tlas.accel(),
                instances_va: p.dst_va,
                count: p.b.num_descs,
            })
            .collect();
        let built = rt::build_tlases_from_buffers(dev, cb, scratch, &all);
        drop(all);
        if let Err(e) = built {
            tracing::warn!(error = %e, n = pending.len(), "vk RT: a TLAS batch build failed");
            SKIP_WHY[W_TLAS_ERR].fetch_add(pending.len() as u64, Ordering::Relaxed);
            skip(pending.len());
            for p in pending {
                p.tlas.discard(dev);
            }
            return;
        }
        rt::barrier(dev, cb);
        if victory_vk::list::card_time::on() {
            let instances = pending.iter().map(|p| p.b.num_descs).sum();
            card_stamp(dev, cb, "tlas", [pending.len() as u32, instances, 0, 0]);
        }
        rt10(R_TLAS_BATCHES, 1);
        if sample_liveness && !table_at.is_null() {
            keep.liveness_tables
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((table_at as usize, table.words().len()));
        }
        if !stats_at.is_null() {
            keep.remap_stats
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(stats_at as usize);
        }
        let mut slots: Vec<(u64, vk::DeviceAddress)> = Vec::with_capacity(pending.len());
        for p in pending {
            let size = self.tlas_told(p.b, p.tlas.accel());
            let address = self.tlas_built(keep, p.b.dest_va, p.tlas, &refs);
            slots.push((p.b.dest_va, address));
            done.named.push(Range::new(
                p.b.instance_descs_va,
                u64::from(p.b.num_descs) * 64,
            ));
            postbuild(p.b, size, done);
            count(S_TLAS, "TLAS builds");
            rt10(R_TLAS, 1);
        }
        self.refresh_slots_batch(cb, &slots);
        self.maybe_evict_idle();
        self.maybe_log_memory();
    }
}
