//! BLAS builds: skipped when the same, refitted, in place or new.

use super::*;

impl VkRtManager {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn build_blas_batch(
        &self,
        snap: &mut Arc<AddrTable>,
        cb: vk::CommandBuffer,
        scratch: &mut BuildScratch,
        keep: &RtKeep,
        builds: &[OwnedBuild],
        done: &mut Executed,
        rebuilt: bool,
        deferred_compact: Option<&mut Vec<(u64, Arc<Owned>, vk::AccelerationStructureKHR)>>,
    ) -> usize {
        let refit = refit_on();
        let skip_same = skip_same_on();
        // Wave 16A: this batch's readability checks ask once a region.
        let _memo = super::super::decode::MemoScope::begin(w16a_opt());
        let mut decoder = super::super::decode::Decoder {
            dev: &self.b.dev,
            scratch,
            cache: super::super::decode::cache_on().then_some(&self.decode_cache),
            blocks: Vec::new(),
        };
        let mut ready_builds: Vec<(&OwnedBuild, Vec<Range>)> = Vec::with_capacity(builds.len());
        let mut batch_geoms: Vec<Vec<Geometry>> = Vec::with_capacity(builds.len());
        // Per ready build: its content (`content_key`), when known.
        let mut contents: Vec<Option<u64>> = Vec::with_capacity(builds.len());
        for b in builds {
            if b.flags & TITLE_PERFORM_UPDATE != 0 {
                rt10(R_T_UPDATE, 1);
            }
            if b.flags & TITLE_ALLOW_UPDATE != 0 {
                rt10(R_T_ALLOW, 1);
            }
            if b.dest_va == 0 || b.geometries.is_empty() {
                SKIP_WHY[W_BLAS_EMPTY].fetch_add(1, Ordering::Relaxed);
                count(S_SKIPPED, "a structure build was skipped");
                continue;
            }
            let mut named = Vec::new();
            let mut inactive = 0u64;
            let mut tokens: Vec<Option<u128>> = Vec::with_capacity(b.geometries.len());
            let mut geoms: Vec<Option<Geometry>> = b
                .geometries
                .iter()
                .map(|g| {
                    // Wave 16A audit: the vertex buffer read as it is.
                    let direct_vb = match *g {
                        OwnedGeometry::Triangles {
                            vertex_buffer,
                            vertex_format,
                            ..
                        } if vertex_format != TITLE_QUANT24_VFMT => vertex_buffer,
                        _ => 0,
                    };
                    let (r, token) =
                        resolve_geometry_ext(g, true, Some(&mut decoder), |addr, len| {
                            let res = self.b.resolve(snap, addr, Some(len));
                            if addr == direct_vb {
                                let slot = vb_class_slot(res.as_ref().ok().map(|r| r.class));
                                rt10(R_VB_CLASS + slot, 1);
                                rt10(R_VB_CLASS_B + slot, len);
                            }
                            let r = res.ok()?;
                            named.push(Range::new(addr, len));
                            Some(r.address)
                        });
                    tokens.push(token);
                    if r.is_none() {
                        inactive += 1;
                    }
                    r
                })
                .collect();
            // An inactive geometry (no triangles) keeps its place; it needs a
            // valid address to point at: the first real vertex buffer.
            let Some(spare) = geoms.iter().flatten().map(|g| g.vertices).next() else {
                SKIP_WHY[W_BLAS_INACTIVE].fetch_add(1, Ordering::Relaxed);
                count(S_SKIPPED, "a structure build was skipped");
                continue;
            };
            let geoms: Vec<Geometry> = geoms
                .drain(..)
                .map(|g| g.unwrap_or_else(|| inactive_geometry(spare)))
                .collect();
            if inactive > 0 {
                STATS[S_INACTIVE].fetch_add(inactive, Ordering::Relaxed);
            }
            ready_builds.push((b, named));
            batch_geoms.push(geoms);
            contents.push(content_key(&tokens));
        }
        let super::super::decode::Decoder {
            scratch, blocks, ..
        } = decoder;
        if !blocks.is_empty() {
            keep.decoded
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .extend(blocks);
        }
        if batch_geoms.is_empty() {
            return 0;
        }
        // Per build: its shape, the title's descriptors, its content,
        // whether it is built updatable, the structures it writes in
        // place and refits from (held here, then by the recording), and
        // the structure already holding what it would build (not built).
        struct Plan {
            shape: u64,
            desc: u64,
            content: Option<u64>,
            updatable: bool,
            into: Option<Arc<Owned>>,
            from: Option<Arc<Owned>>,
            same: Option<Arc<Owned>>,
        }
        let plans: Vec<Plan> = {
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            // An address written in place once per batch (the first).
            let mut taken: Vec<u64> = Vec::new();
            // Destinations of the batch's earlier requests: a later one at
            // the same address is always built (the earlier may change it).
            let mut seen: Vec<u64> = Vec::new();
            ready_builds
                .iter()
                .zip(&batch_geoms)
                .zip(&contents)
                .map(|(((b, _), geoms), &content)| {
                    let updatable = refit && b.flags & TITLE_ALLOW_UPDATE != 0;
                    let shape = shape_key(geoms, updatable);
                    let desc = desc_key(b);
                    // A rebuild never writes a structure in the map (one
                    // the title built there since is newer: the rebuild
                    // is dropped at insert).
                    let dest = map
                        .get(&b.dest_va)
                        .filter(|e| e.kind == AsKind::Blas && !rebuilt);
                    let first_here = !seen.contains(&b.dest_va);
                    seen.push(b.dest_va);
                    let mut same = None;
                    if let Some(e) = dest {
                        let same_desc = e.desc.load(Ordering::Relaxed) == desc;
                        if same_desc {
                            rt10(R_SAME_DESC, 1);
                        }
                        if e.shape == shape {
                            rt10(R_SAME_SHAPE, 1);
                        }
                        if same_desc && e.shape == shape && !e.aliased {
                            match content {
                                Some(c)
                                    if skip_same
                                        && first_here
                                        && e.accel.accel().is_some()
                                        && e.content.load(Ordering::Relaxed) == c =>
                                {
                                    same = Some(e.accel.clone());
                                }
                                Some(_) => {}
                                None => rt10(R_SAME_UNKNOWN, 1),
                            }
                        }
                    }
                    if same.is_some() {
                        return Plan {
                            shape,
                            desc,
                            content,
                            updatable,
                            into: None,
                            from: None,
                            same,
                        };
                    }
                    // A refit source: the title's (or the destination
                    // itself), built updatable over the same shape.
                    let from = (updatable && b.flags & TITLE_PERFORM_UPDATE != 0)
                        .then(|| {
                            let src = if b.source_va != 0 {
                                b.source_va
                            } else {
                                b.dest_va
                            };
                            map.get(&src)
                        })
                        .flatten()
                        .filter(|e| e.kind == AsKind::Blas && e.updatable && e.shape == shape)
                        .map(|e| e.accel.clone());
                    // In place: the structure at the destination, of the
                    // same shape, no other address's, once per batch. A
                    // full rebuild too, as the console does: no
                    // create/destroy, no grace queue, and the address and
                    // the TLAS remap table stay. Not while it is copied
                    // (`moves`): a new one then.
                    let into = dest
                        .filter(|e| e.shape == shape && !e.aliased && !taken.contains(&b.dest_va))
                        .map(|e| e.accel.clone())
                        .filter(|o| o.writes.write_in_place(crate::frame::current()));
                    if let Some(owned) = &into {
                        taken.push(b.dest_va);
                        owned.built_again();
                    }
                    Plan {
                        shape,
                        desc,
                        content,
                        updatable,
                        into,
                        from,
                        same: None,
                    }
                })
                .collect()
        };
        // The requests not built: the structure at their address stays,
        // used now, and gives their postbuild sizes.
        let mut held = keep.held.lock().unwrap_or_else(|e| e.into_inner());
        for ((b, _), p) in ready_builds.iter().zip(&plans) {
            let Some(owned) = &p.same else { continue };
            self.touch_entry(b.dest_va, owned, p.desc, p.content.unwrap_or(0), None);
            postbuild(b, owned.size(), done);
            held.push(owned.clone());
            rt10(R_BLAS_SKIP, 1);
        }
        drop(held);
        let jobs: Vec<BlasJob<'_>> = plans
            .iter()
            .zip(&batch_geoms)
            .filter(|(p, _)| p.same.is_none())
            .map(|(p, geoms)| BlasJob {
                geometry: geoms,
                updatable: p.updatable,
                into: p.into.as_deref().and_then(Owned::accel),
                update_from: p.from.as_deref().and_then(Owned::accel),
            })
            .collect();
        if jobs.is_empty() {
            return 0;
        }
        let n_jobs = jobs.len();
        // New structures and full builds in place, for `upkeep`.
        let full = jobs.iter().filter(|j| j.update_from.is_none());
        let (full, triangles) = full.fold((0u64, 0u64), |(n, t), j| {
            let of = |g: &Geometry| u64::from(g.triangles);
            (n + 1, t + j.geometry.iter().map(of).sum::<u64>())
        });
        self.upkeep.lock().unwrap_or_else(|e| e.into_inner()).built(
            crate::frame::current(),
            full,
            triangles,
        );
        if victory_vk::list::card_time::on() {
            BLAS_COUNTS.with(|c| {
                let mut n = c.get();
                for j in &jobs {
                    let refit = usize::from(j.update_from.is_some());
                    n[refit] += 1;
                    n[2 + refit] += j.geometry.iter().map(|g| g.triangles).sum::<u32>();
                }
                c.set(n);
            });
        }
        let opts = rt::JobOpts {
            cache_sizes: sizes_cache_on(),
        };
        let (outs, failed) = rt::build_blas_jobs_each(&self.b.dev, cb, scratch, &jobs, opts);
        drop(jobs);
        let built = outs.iter().flatten().count();
        if let Some(e) = failed {
            let lost = n_jobs - built;
            SKIP_WHY[W_BLAS_ERR].fetch_add(lost as u64, Ordering::Relaxed);
            tracing::warn!(
                error = %e,
                n = n_jobs,
                lost,
                "vk RT: a BLAS batch did not fit and was built in parts; the lost ones are built when an instance names them"
            );
            for _ in 0..lost {
                count(S_SKIPPED, "a structure build was skipped");
            }
        }
        // The title's builds that could not be made, with their shapes.
        let mut lost: Vec<(&OwnedBuild, u64)> = Vec::new();
        let mut held = keep.held.lock().unwrap_or_else(|e| e.into_inner());
        let mut wrote = keep.wrote.lock().unwrap_or_else(|e| e.into_inner());
        let to_build = ready_builds
            .into_iter()
            .zip(plans)
            .filter(|(_, p)| p.same.is_none());
        let mut new_entries: Vec<(u64, Entry)> = Vec::new();
        let mut compact_cands: Vec<(u64, Arc<Owned>, vk::AccelerationStructureKHR)> = Vec::new();
        const COMPACT_MIN_BYTES: u64 = 16 * 1024;
        let do_compact = upkeep::allow_compact(&self.b.dev);
        for (out, ((b, named), p)) in outs.into_iter().zip(to_build) {
            let Some(BlasOut { made, refit }) = out else {
                lost.push((b, p.shape));
                continue;
            };
            let content = p.content.unwrap_or(0);
            let size = match (made, p.into) {
                (Some(accel), _) => {
                    let size = accel.size;
                    let handle = accel.handle;
                    let owned = Owned::new(self.b, accel);
                    owned.writes.note_recorded(crate::frame::current());
                    held.push(owned.clone());
                    wrote.push(owned.clone());
                    if do_compact && !p.updatable && size >= COMPACT_MIN_BYTES {
                        // Its compaction moves it: not the defrag's.
                        owned.writes.take();
                        compact_cands.push((b.dest_va, owned.clone(), handle));
                    }
                    new_entries.push((
                        b.dest_va,
                        Entry::new(AsKind::Blas, owned, p.shape, p.updatable, p.desc)
                            .with_content(content)
                            .with_span(if b.is_rehydrate { 0 } else { b.span })
                            .with_recipe(super::super::recipes::recipe_of(b)),
                    ));
                    rt10(if refit { R_BLAS_REFIT } else { R_BLAS_NEW }, 1);
                    size
                }
                (None, Some(owned)) => {
                    let size = owned.size();
                    self.touch_entry(b.dest_va, &owned, p.desc, content, Some(b));
                    wrote.push(owned.clone());
                    held.push(owned);
                    rt10(if refit { R_BLAS_REFIT } else { R_BLAS_INPLACE }, 1);
                    size
                }
                // In place needs an `into`; never without one.
                (None, None) => continue,
            };
            // The card reads a refit's source: it lives until the list has run.
            if let Some(from) = p.from {
                held.push(from);
            }
            done.named.extend(named);
            postbuild(b, size, done);
            count(S_BLAS, "BLAS builds");
        }
        drop(held);
        drop(wrote);
        if !compact_cands.is_empty() {
            if let Some(out) = deferred_compact
                && rt::barrier_narrow()
            {
                out.extend(compact_cands);
            } else {
                self.flush_compact_queries(cb, scratch, keep, compact_cands);
            }
        }
        self.insert_blas_entries(new_entries, rebuilt);
        // A rebuild that failed stays evicted (`rebuild_wanted`).
        if !rebuilt {
            self.keep_lost(&lost);
        }
        built
    }

    /// Records `vkCmdWriteAccelerationStructuresPropertiesKHR` + query copy
    /// for compacted-size readback. Called at the end of `execute_op` when
    /// `VICTORY_VK_RT_BARRIER_NARROW` is on so the mid-op query reset +
    /// `COPY_QUERY_POOL_RESULTS | WAIT` + `HOST` barrier doesn't sit on the
    /// BLAS → remap → TLAS critical path.
    pub(super) fn flush_compact_queries(
        &self,
        cb: vk::CommandBuffer,
        scratch: &mut BuildScratch,
        keep: &RtKeep,
        compact_cands: Vec<(u64, Arc<Owned>, vk::AccelerationStructureKHR)>,
    ) {
        if compact_cands.is_empty() {
            return;
        }
        let mut cq = keep
            .compact_queries
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut idx = 0;
        while idx < compact_cands.len() {
            let Some(pool) = self.take_compact_pool() else {
                for (_, o, _) in &compact_cands[idx..] {
                    o.writes.release();
                }
                break;
            };
            let end = (idx + pool.cap()).min(compact_cands.len());
            let handles: Vec<vk::AccelerationStructureKHR> =
                compact_cands[idx..end].iter().map(|(_, _, h)| *h).collect();
            match rt::record_compact_size_queries(&self.b.dev, cb, &pool, scratch, &handles) {
                Ok(Some((ptr, n))) if n > 0 => {
                    let items: Vec<Candidate> = compact_cands[idx..idx + n]
                        .iter()
                        .map(|(va, o, _)| Candidate::new(*va, o.clone()))
                        .collect();
                    rt10(R_COMPACT_QUERIED, n as u64);
                    cq.push((pool, ptr, items));
                }
                _ => {
                    for (_, o, _) in &compact_cands[idx..end] {
                        o.writes.release();
                    }
                    self.return_compact_pool(pool);
                }
            }
            idx = end;
        }
    }

    /// The title's BLAS builds that could not be made, by their shapes:
    /// kept as evicted ones are, masked with their recipes, so that an
    /// instance naming one has it built then. A structure of the same
    /// shape the title refits goes on standing at its address: it is a
    /// frame old, and the next refit makes it good.
    fn keep_lost(&self, lost: &[(&OwnedBuild, u64)]) {
        if lost.is_empty() || !super::super::recipes::rebuild_on() {
            return;
        }
        let mut olds = Vec::new();
        {
            let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
            let mut ev = self.evicted.lock().unwrap_or_else(|e| e.into_inner());
            let mut masked = Vec::new();
            for &(b, shape) in lost {
                let stands = map
                    .get(&b.dest_va)
                    .is_some_and(|e| e.kind == AsKind::Blas && e.updatable && e.shape == shape);
                let Some(recipe) = super::super::recipes::recipe_of(b).filter(|_| !stands) else {
                    continue;
                };
                olds.extend(map.remove(&b.dest_va));
                ev.evict(b.dest_va, recipe);
                masked.push(b.dest_va);
            }
            drop(ev);
            if !masked.is_empty() {
                let new_gen = self.blas_gen.fetch_add(1, Ordering::Release) + 1;
                self.remap_cache
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .record_blas_removals(new_gen, masked.into_iter());
            }
        }
        for e in olds {
            self.defer_old(Some(e));
        }
    }
}
