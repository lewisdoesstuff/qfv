//! The analysis' entry point: every traversal loop of a program found, its parts read by the
//! modules beside this one, and the loops that are whole turned into the lifting [`Plan`].

use super::*;

// ---------------------------------------------------------------------------
// Main Analysis Entry Point
// ---------------------------------------------------------------------------

/// Analyzes `parts` and builds a [`Plan`] lifting every fully-verified BVH
/// traversal loop into DXIL `RayQuery`.
pub(in crate::emit::lower) fn analyze(parts: &Parts<'_>) -> Plan {
    let mut plan = Plan::default();
    if !crate::emit::hw_rt() || parts.native.stage != HwStage::Cs || parts.res.bvh.is_empty() {
        return plan;
    }

    let ir = IrIndex::build(parts.p);
    let why = why_enabled();

    // Collect all `image_bvh64_intersect_ray` and `image_bvh_intersect_ray` sites.
    let mut bvh64_sites: Vec<Site> = Vec::new();
    let mut bvh32_sites: Vec<Site> = Vec::new();
    for (b, block) in parts.p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            match inst.name() {
                "image_bvh64_intersect_ray" => bvh64_sites.push((b, i)),
                "image_bvh_intersect_ray" => bvh32_sites.push((b, i)),
                _ => {}
            }
        }
    }

    plan.found[0] = u16::try_from(bvh64_sites.len()).unwrap_or(u16::MAX);

    // Phase 1: Run structural analysis (Steps 1..7) on every `bvh64` site AND
    // every outer `bvh32` loop pair to collect all non-overlapping candidate loops!
    let mut candidates: Vec<LoopCandidate> = Vec::new();
    let mut claimed_blocks: HashSet<usize> = HashSet::new();
    for bvh_site in bvh64_sites {
        match analyze_bvh64_structure(parts, &ir, bvh_site, &claimed_blocks) {
            Ok(cand) => {
                claimed_blocks.extend(cand.loop_blocks.iter().copied());
                candidates.push(cand);
            }
            Err(reason) => {
                plan.skipped("bvh64", &reason);
                if why {
                    let off = parts.p.blocks[bvh_site.0].insts[bvh_site.1].machine.offset;
                    eprintln!(
                        "HWRT-SKIP bvh64 at B{}:{} ({off:#x}): {reason}",
                        bvh_site.0, bvh_site.1
                    );
                }
            }
        }
    }

    // For Template B (`image_bvh_intersect_ray`), first process every outer loop
    // (whose innermost natural loop contains exactly 2 `image_bvh_intersect_ray` sites).
    let mut bvh32_outer_candidates: Vec<(Site, usize, HashSet<usize>)> = Vec::new();
    let mut bvh32_other: Vec<Site> = Vec::new();
    for bvh_site in bvh32_sites {
        if let Some((h, body)) = ir.innermost_loop_containing(bvh_site.0) {
            let cnt = body
                .iter()
                .flat_map(|&b| parts.p.blocks[b].insts.iter())
                .filter(|i| i.name().starts_with("image_bvh"))
                .count();
            if cnt == 2 {
                bvh32_outer_candidates.push((bvh_site, h, body));
                continue;
            }
        }
        bvh32_other.push(bvh_site);
    }
    plan.found[1] = u16::try_from(bvh32_outer_candidates.len()).unwrap_or(u16::MAX);
    for (outer_bvh, outer_header, outer_blocks) in bvh32_outer_candidates {
        match analyze_bvh32_structure(
            parts,
            &ir,
            outer_bvh,
            outer_header,
            outer_blocks,
            &claimed_blocks,
        ) {
            Ok(cand) => {
                claimed_blocks.extend(cand.loop_blocks.iter().copied());
                candidates.push(cand);
            }
            Err(reason) => {
                plan.skipped("bvh32", &reason);
                if why {
                    let off = parts.p.blocks[outer_bvh.0].insts[outer_bvh.1]
                        .machine
                        .offset;
                    eprintln!(
                        "HWRT-SKIP bvh32 at B{}:{} ({off:#x}): {reason}",
                        outer_bvh.0, outer_bvh.1
                    );
                }
            }
        }
    }
    for bvh_site in bvh32_other {
        if !claimed_blocks.contains(&bvh_site.0) {
            plan.found[1] = plan.found[1].saturating_add(1);
            plan.skipped("bvh32", "orphan inner/unpaired bvh32");
            if why {
                let off = parts.p.blocks[bvh_site.0].insts[bvh_site.1].machine.offset;
                eprintln!(
                    "HWRT-SKIP bvh32 at B{}:{} ({off:#x}): orphan inner/unpaired bvh32",
                    bvh_site.0, bvh_site.1
                );
            }
        }
    }

    // `VICTORY_HW_RT_LIFT=0` (`hw_rt_lift`): the loops found stay counted, none
    // is lifted, so every one keeps the software walk, whose node test misses
    // with hardware ray tracing (`intersect::bvh_miss`).
    if !crate::emit::hw_rt_lift() {
        plan.first_skip = Some("VICTORY_HW_RT_LIFT=0: no loop lifted".to_owned());
        return plan;
    }

    // Phase 2: Fixed-point live-out & attribute verification (Steps 8..9) across
    // all active candidates simultaneously!
    // Analyzing sequentially when Q0 feeds into Q1's software loop caused Q1's
    // own dead `kind != 4` merge PHIs to falsely flag scratch VGPRs as live out
    // of Q0. By ignoring OTHER active candidates' non-callback loop blocks
    // (while still seeding their actual lifted inputs!) and dropping any
    // candidate that fails verification until fixed-point, we stay 100% sound
    // AND lift multi-query shaders completely!
    let mut active: Vec<bool> = vec![true; candidates.len()];
    let mut final_results: Vec<Option<FinalizedCandidate>> =
        (0..candidates.len()).map(|_| None).collect();
    let mut skip_reasons: Vec<Option<String>> = vec![None; candidates.len()];

    loop {
        let mut dropped_any = false;
        for idx in 0..candidates.len() {
            if !active[idx] {
                continue;
            }
            // Build `other_skipped`, `other_dead_sites`, and `other_seeds` from all OTHER active candidates.
            let mut other_skipped: HashSet<usize> = HashSet::new();
            let mut other_dead_sites: HashSet<Site> = HashSet::new();
            let mut other_seeds: Vec<(Value, usize)> = Vec::new();
            let mut all_active_blocks: HashSet<usize> = HashSet::new();
            for (j, other) in candidates.iter().enumerate() {
                if active[j] {
                    all_active_blocks.extend(other.loop_blocks.iter().copied());
                }
            }
            for (j, other) in candidates.iter().enumerate() {
                if j == idx || !active[j] {
                    continue;
                }
                let cb_blocks: HashSet<usize> = match &other.tri_info.callback {
                    Some(cb) => match &cb.kind {
                        CallbackKind::Blocks { blocks, .. } => blocks.iter().copied().collect(),
                        CallbackKind::Inline { .. } => HashSet::new(),
                    },
                    None => HashSet::new(),
                };
                for &b in &other.loop_blocks {
                    if !cb_blocks.contains(&b) {
                        other_skipped.insert(b);
                    }
                }
                // Include other active candidates' dead pre-loop `v_writelane_b32` stack-init sites
                // (so Q1's `v_writelane_b32 v_stack, 0, 12/13/14` doesn't falsely mark Q0's stack VGPR live!).
                for &ds in &other.bvh32_preloop_dead {
                    other_dead_sites.insert(ds);
                }
                // Seed every entry input `other` actually reads when lifted!
                let seed_input = |other_seeds: &mut Vec<(Value, usize)>, v: Value| {
                    if ir.def_phi.get(&v).is_some_and(|&(b, _)| b == other.header) {
                        if let Some(ev) = ir.header_phi_entry_val(v, &other.loop_blocks) {
                            other_seeds.push((ev, other.header));
                        } else {
                            for &ep in &other.entry_preds {
                                if let Some(pos) = parts.p.blocks[other.header]
                                    .preds
                                    .iter()
                                    .position(|&x| x == ep)
                                    && let Some(&(_, pi)) = ir.def_phi.get(&v)
                                {
                                    other_seeds.push((
                                        parts.p.blocks[other.header].phis[pi].args[pos],
                                        ep,
                                    ));
                                }
                            }
                        }
                    } else {
                        other_seeds.push((v, other.header));
                    }
                };
                for c in 0..3 {
                    seed_input(&mut other_seeds, other.origin_vals[c]);
                    seed_input(&mut other_seeds, other.dir_vals[c]);
                }
                seed_input(&mut other_seeds, other.tmax_val);
                if let TMin::Value(v) = other.tri_info.tmin {
                    other_seeds.push((v, other.header));
                }
                match other.inst_block_info.mask {
                    InstanceMask::Const(_) => {}
                    InstanceMask::Value(v) | InstanceMask::ValueShr24(v) => {
                        other_seeds.push((v, other.header));
                    }
                }
                if let Some(df) = other.inst_block_info.dyn_ray_flags {
                    other_seeds.push((df, other.header));
                }
                if let TlasKind::Heap {
                    dynamic: Some(v), ..
                } = other.tlas_info.kind
                {
                    other_seeds.push((v, other.header));
                }
                // Also seed all header PHIs explicitly read inside `other`'s callback (user accumulators or invariants)!
                if let Some(cb) = &other.tri_info.callback {
                    let cb_sites_set: HashSet<Site> =
                        callback_sites(parts.p, cb).into_iter().collect();
                    for phi in &parts.p.blocks[other.header].phis {
                        if matches!(phi.reg, Reg::V(_))
                            && other.tri_info.flags_phi != Some(phi.value)
                        {
                            let expanded = expand_forward_in_loop(
                                &ir,
                                phi.value,
                                other.header,
                                &other.loop_blocks,
                            );
                            let explicitly_read_in_cb = expanded.iter().any(|&v| {
                                ir.inst_uses.get(&v).is_some_and(|us| {
                                    us.iter().any(|&u| {
                                        cb_sites_set.contains(&u)
                                            && ir.inst(u).reads.iter().any(|&(reg, rv)| {
                                                rv == v && is_explicit_read(ir.inst(u), reg)
                                            })
                                    })
                                })
                            });
                            if explicitly_read_in_cb {
                                seed_input(&mut other_seeds, phi.value);
                            }
                        }
                    }
                    for &(_, src_v) in &cb.forwarded_in_loop_vals {
                        seed_input(&mut other_seeds, src_v);
                    }
                }
                // Also seed pre-loop initial values for active_mask inactive-lane preservation!
                if other.active_mask.is_some() {
                    for hp in [
                        other.tri_info.hit_tri_phi,
                        other.tri_info.hit_inst_phi,
                        other.tri_info.hit_u_phi,
                        other.tri_info.hit_v_phi,
                        other.tri_info.hit_ff_phi,
                    ]
                    .into_iter()
                    .flatten()
                    {
                        seed_input(&mut other_seeds, hp);
                    }
                }
            }
            let _ = &all_active_blocks;

            match finalize_candidate(
                parts,
                &ir,
                &candidates[idx],
                &other_skipped,
                &other_dead_sites,
                &other_seeds,
            ) {
                Ok(fin) => {
                    final_results[idx] = Some(fin);
                }
                Err(reason) => {
                    active[idx] = false;
                    final_results[idx] = None;
                    skip_reasons[idx] = Some(reason);
                    dropped_any = true;
                }
            }
        }
        if !dropped_any {
            break;
        }
    }

    // Phase 3: Assign TLAS root SRV slots & populate `Plan` for all surviving candidates.
    let mut tlas_slot_map: BTreeMap<(u8, u32), u8> = BTreeMap::new();
    let mut next_tlas_slot = SLOT_TLAS_BASE;
    let mut all_lifted_blocks: HashSet<usize> = HashSet::new();
    let mut surviving_bvh32: Vec<(usize, Option<Site>, Vec<Value>)> = Vec::new();
    let mut surviving_meta: Vec<SurvivingMeta> = Vec::new();

    for (idx, cand) in candidates.into_iter().enumerate() {
        let tag = if cand.is_bvh32 { "bvh32" } else { "bvh64" };
        let Some(mut fin) = final_results[idx].take() else {
            plan.skipped(tag, skip_reasons[idx].as_deref().unwrap_or("skipped"));
            if why {
                let off = parts.p.blocks[cand.bvh_site.0].insts[cand.bvh_site.1]
                    .machine
                    .offset;
                let reason = skip_reasons[idx].as_deref().unwrap_or("skipped");
                eprintln!(
                    "HWRT-SKIP {tag} at B{}:{} ({off:#x}): {reason}",
                    cand.bvh_site.0, cand.bvh_site.1
                );
            }
            continue;
        };

        let tlas = match cand.tlas_info.kind {
            TlasKind::Table(table) => {
                let tlas_slot = if let Some(&slot) = tlas_slot_map.get(&table) {
                    slot
                } else {
                    if next_tlas_slot > SLOT_TLAS_MAX {
                        plan.skipped(tag, "more than 12 TLAS root SRV slots");
                        if why {
                            let off = parts.p.blocks[cand.bvh_site.0].insts[cand.bvh_site.1]
                                .machine
                                .offset;
                            eprintln!(
                                "HWRT-SKIP {tag} at B{}:{} ({off:#x}): exceeded maximum TLAS root SRV slots (12)",
                                cand.bvh_site.0, cand.bvh_site.1
                            );
                        }
                        continue;
                    }
                    let slot = next_tlas_slot;
                    next_tlas_slot += 1;
                    tlas_slot_map.insert(table, slot);
                    slot
                };
                TlasSource::RootTable { tlas_slot }
            }
            TlasKind::Heap { const_off, dynamic } => {
                fin.dead_sites.push((cand.tlas_info.load_site, 0));
                TlasSource::Heap { const_off, dynamic }
            }
        };

        let qidx = plan.query_list.len();
        let kind = usize::from(cand.is_bvh32);
        plan.lifted[kind] = plan.lifted[kind].saturating_add(1);
        all_lifted_blocks.extend(cand.loop_blocks.iter().copied());
        if cand.is_bvh32 {
            surviving_bvh32.push((cand.header, cand.tlas_root_load, cand.bvh32_preloop_regs));
        }

        let query = Query {
            header: cand.header,
            latch: cand.latch,
            exit: cand.exit,
            loop_blocks: cand.loop_blocks,
            entry_preds: cand.entry_preds,
            tlas,
            origin_vals: cand.origin_vals,
            dir_vals: cand.dir_vals,
            tmax_val: cand.tmax_val,
            active_mask: cand.active_mask,
            tmin: cand.tri_info.tmin,
            instance_mask: cand.inst_block_info.mask,
            const_ray_flags: cand.const_ray_flags,
            dyn_ray_flags: cand.inst_block_info.dyn_ray_flags,
            callback: cand.tri_info.callback,
            accumulators: fin.accumulators,
            live_outs: fin.live_outs,
        };

        if why {
            eprintln!(
                "HWRT-LIFT {tag} Q{qidx}: header=B{} latch=B{} exit=B{} tlas={:?} flags={:#x} mask={:?} active={} cb={} live_outs={} attrs={} dead={}",
                query.header,
                query.latch,
                query.exit,
                query.tlas,
                query.const_ray_flags,
                query.instance_mask,
                query.active_mask.is_some(),
                query.callback.is_some(),
                query.live_outs.len(),
                fin.attr_loads.len(),
                fin.dead_sites.len(),
            );
        }

        plan.by_header.insert(query.header, qidx);
        for &b in &query.loop_blocks {
            if b != query.header {
                plan.skipped_blocks.insert(b);
            }
        }
        if let Some(cb) = &query.callback {
            match &cb.kind {
                CallbackKind::Blocks { blocks, .. } => {
                    plan.callback_blocks.extend(blocks.iter().copied());
                }
                CallbackKind::Inline { .. } => {}
            }
        }
        for (site, val) in fin.dead_sites {
            plan.dead_sites.insert(site, val);
        }
        for (site, mut al) in fin.attr_loads {
            al.source = AttrSource::Single(qidx);
            plan.attr_loads.insert(site, al);
        }
        surviving_meta.push(SurvivingMeta {
            tlas_shr8_lo_vals: cand.tlas_info.tlas_shr8_lo_vals,
            tlas_lo_vals: cand.tlas_info.tlas_lo_vals,
            committed_inst_vals: fin.committed_inst_vals,
            committed_tri_vals: fin.committed_tri_vals,
        });
        plan.query_list.push(query);
    }

    // Phase 4: Cross-query merged post-loop committed attribute loads
    // (e.g. Near + Far TLAS queries converging at a shared merge block `B_merge`).
    if plan.query_list.len() >= 2 {
        find_merged_attr_loads(parts, &ir, &surviving_meta, &mut plan, why);
    }

    // Final cross-query pre-loop cleanup for Template B (`s_load_dword [TLAS+48]` -> 1,
    // plus pre-loop `v_writelane_b32` and `v_mbcnt` shared across multiple lifted queries!).
    for (_hdr, root_load, preloop_regs) in surviving_bvh32 {
        if let Some(rl) = root_load {
            plan.dead_sites.insert(rl, 1);
        }
        collect_dead_preloop_bvh32_sites(
            &ir,
            &preloop_regs,
            &all_lifted_blocks,
            &mut plan.dead_sites,
        );
    }

    plan.tlas_bindings = tlas_slot_map
        .into_iter()
        .map(|((table_slot, table_dword), tlas_slot)| (tlas_slot, table_slot, table_dword))
        .collect();
    plan.tlas_bindings.sort_unstable();
    plan
}

pub(super) struct SurvivingMeta {
    pub(super) tlas_shr8_lo_vals: HashSet<Value>,
    pub(super) tlas_lo_vals: HashSet<Value>,
    pub(super) committed_inst_vals: HashSet<Value>,
    pub(super) committed_tri_vals: HashSet<Value>,
}

struct LoopCandidate {
    is_bvh32: bool,
    bvh_site: Site,
    header: usize,
    latch: usize,
    exit: usize,
    loop_blocks: HashSet<usize>,
    entry_preds: Vec<usize>,
    origin_vals: [Value; 3],
    dir_vals: [Value; 3],
    tmax_val: Value,
    tmax_phi: Option<Value>,
    active_mask: Option<Value>,
    tlas_info: TlasInfo,
    inst_block_info: InstanceBlockInfo,
    tri_info: TriHitInfo,
    const_ray_flags: u32,
    tlas_root_load: Option<Site>,
    bvh32_preloop_regs: Vec<Value>,
    bvh32_preloop_dead: Vec<Site>,
}

struct FinalizedCandidate {
    live_outs: Vec<(Value, LiveOutKind, Option<Value>)>,
    accumulators: Vec<Accumulator>,
    attr_loads: Vec<(Site, AttrLoad)>,
    dead_sites: Vec<(Site, u32)>,
    committed_inst_vals: HashSet<Value>,
    committed_tri_vals: HashSet<Value>,
}

/// Steps 1..7: Structurally analyzes a single Template A (`image_bvh64_intersect_ray`)
/// traversal loop without touching live-outs yet.
fn analyze_bvh64_structure(
    parts: &Parts<'_>,
    ir: &IrIndex<'_>,
    bvh_site: Site,
    claimed_blocks: &HashSet<usize>,
) -> Result<LoopCandidate, String> {
    let p = parts.p;
    let st = parts.st;

    // 1. Find innermost natural loop containing `bvh_site.0`.
    let (header, loop_blocks) = ir
        .innermost_loop_containing(bvh_site.0)
        .ok_or_else(|| "not inside a natural loop".to_owned())?;
    if loop_blocks.iter().any(|b| claimed_blocks.contains(b)) {
        return Err("overlaps an already-lifted loop".to_owned());
    }
    // Verify no second `image_bvh*_intersect_ray` inside this same loop.
    let bvh_count = loop_blocks
        .iter()
        .flat_map(|&b| p.blocks[b].insts.iter())
        .filter(|i| i.name().starts_with("image_bvh"))
        .count();
    if bvh_count != 1 {
        return Err(format!("loop contains {bvh_count} image_bvh instructions"));
    }

    // 2. Find loop entry preds and single exit edge `(latch -> exit)` in `st.exits`.
    let entry_preds: Vec<usize> = p.blocks[header]
        .preds
        .iter()
        .copied()
        .filter(|q| !loop_blocks.contains(q) && ir.rpo[*q] != usize::MAX)
        .collect();
    if entry_preds.is_empty() {
        return Err("no reachable entry predecessor outside loop".to_owned());
    }

    let mut exit_edges: Vec<(usize, usize)> = Vec::new();
    for &b in &loop_blocks {
        match st.exits[b] {
            LaneExit::Jump(t) if !loop_blocks.contains(&t) => exit_edges.push((b, t)),
            LaneExit::Branch {
                taken, not_taken, ..
            } => {
                if !loop_blocks.contains(&taken) {
                    exit_edges.push((b, taken));
                }
                if !loop_blocks.contains(&not_taken) {
                    exit_edges.push((b, not_taken));
                }
            }
            LaneExit::End | LaneExit::Indirect => {
                return Err(format!(
                    "block B{b} exits function directly inside BVH loop"
                ));
            }
            _ => {}
        }
    }
    if exit_edges.len() != 1 {
        return Err(format!("expected 1 loop exit edge, found {exit_edges:?}"));
    }
    let (latch, exit) = exit_edges[0];
    // Verify `latch` branches both to `exit` and back inside `loop_blocks`
    // (GFX10 BVH loops branch to a 1-inst `s_and_b32/64 exec` back-edge block
    // that falls through to `header`!).
    let latch_succs = match st.exits[latch] {
        LaneExit::Branch {
            taken, not_taken, ..
        } => [taken, not_taken],
        _ => return Err("latch is not a conditional branch".to_owned()),
    };
    if !latch_succs.iter().any(|s| loop_blocks.contains(s)) {
        return Err("exit latch does not stay in loop".to_owned());
    }

    // 3. Extract `image_bvh64_intersect_ray` operands & results.
    let bvh_inst = ir.inst(bvh_site);
    let Fields::Image { data, addr, .. } = &bvh_inst.fields else {
        return Err("not an image instruction".to_owned());
    };
    let mut addr_regs = Vec::new();
    for a in addr {
        if let Operand::Vector { reg, dwords } = *a {
            addr_regs.extend((0..dwords).map(|k| reg + k));
        }
    }
    if addr_regs.len() != 12 {
        return Err(format!("expected 12 addr VGPRs, got {}", addr_regs.len()));
    }
    let Operand::Vector {
        reg: bvh_dst_reg, ..
    } = *data
    else {
        return Err("bvh result is not vector".to_owned());
    };
    let bvh_addr: Vec<Value> = addr_regs
        .iter()
        .map(|&r| {
            bvh_inst
                .read(Reg::V(r))
                .ok_or_else(|| format!("missing v{r} read"))
        })
        .collect::<Result<_, _>>()?;
    let bvh_res: [Value; 4] = [0, 1, 2, 3]
        .map(|k| {
            bvh_inst
                .write(Reg::V(bvh_dst_reg + k))
                .ok_or("missing bvh dst")
        })
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .map_err(|s| s.to_owned())?
        .try_into()
        .unwrap();

    // Trace `tmax`, `origin`, `dir` back to `header` PHIs (or pre-loop invariants).
    let (tmax_val, tmax_is_phi) = ir
        .trace_ray_input(bvh_addr[2], header, &loop_blocks)
        .ok_or_else(|| "cannot trace tmax to header PHI".to_owned())?;
    let tmax_phi = tmax_is_phi.then_some(tmax_val);
    let mut origin_vals = [Value(0); 3];
    let mut dir_vals = [Value(0); 3];
    for c in 0..3 {
        origin_vals[c] = ir
            .trace_ray_input(bvh_addr[3 + c], header, &loop_blocks)
            .ok_or_else(|| format!("cannot trace origin[{c}] to header PHI"))?
            .0;
        dir_vals[c] = ir
            .trace_ray_input(bvh_addr[6 + c], header, &loop_blocks)
            .ok_or_else(|| format!("cannot trace dir[{c}] to header PHI"))?
            .0;
    }

    // 4. Trace TLAS table descriptor `(table_root_slot, table_dword)` & `(s_tlas_lo, s_tlas_hi)`.
    let tlas_info = trace_tlas_source(parts, ir, bvh_addr[0], header, &loop_blocks)?;

    // 5. Find leaf/instance-fetch block (`global_load_dwordx4` right after `bvh_inst`)
    //    to identify `v_inst48`, `cur_inst`, `cur_tri`.
    let leaf_info = find_leaf_fetch_info(ir, bvh_site, header, &loop_blocks)?;

    // 6. Find instance block (`kind == 6`): extract `instance_mask` & `cull/opacity flags`.
    let inst_block_info = find_instance_block_info(ir, &leaf_info, &loop_blocks)?;

    // 7. Find triangle-hit block (`v_rcp_f32` of `bvh_res[1]`): extract `tmin`,
    //    `accept_first_hit`, committed hit PHIs, and optional non-opaque `Callback`.
    let tri_info = find_triangle_hit_info(
        parts,
        ir,
        header,
        latch,
        &loop_blocks,
        bvh_res,
        tmax_phi,
        &leaf_info,
        &inst_block_info,
    )?;

    // Combine constant ray flags.
    let mut const_ray_flags = inst_block_info.cull_flags;
    if tri_info.callback.is_none() {
        const_ray_flags |= if tri_info.cull_non_opaque {
            ray_flag::CULL_NON_OPAQUE
        } else if tri_info.cull_opaque {
            ray_flag::CULL_OPAQUE
        } else {
            ray_flag::FORCE_OPAQUE
        };
    } else {
        const_ray_flags |= inst_block_info.opacity_flags;
    }
    if tri_info.accept_first_hit {
        const_ray_flags |= ray_flag::ACCEPT_FIRST_HIT_AND_END_SEARCH;
    }

    Ok(LoopCandidate {
        is_bvh32: false,
        bvh_site,
        header,
        latch,
        exit,
        loop_blocks,
        entry_preds,
        origin_vals,
        dir_vals,
        tmax_val,
        tmax_phi,
        active_mask: None,
        tlas_info,
        inst_block_info,
        tri_info,
        const_ray_flags,
        tlas_root_load: None,
        bvh32_preloop_regs: Vec::new(),
        bvh32_preloop_dead: Vec::new(),
    })
}

/// Steps 1..7 for Template B (`image_bvh_intersect_ray`): wave-shared outer TLAS
/// loop (`outer_header`, `outer_blocks`) wrapping a per-lane inner BLAS loop
/// (`inner_header`, `inner_blocks`).
fn analyze_bvh32_structure(
    parts: &Parts<'_>,
    ir: &IrIndex<'_>,
    outer_bvh: Site,
    outer_header: usize,
    outer_blocks: HashSet<usize>,
    claimed_blocks: &HashSet<usize>,
) -> Result<LoopCandidate, String> {
    let p = parts.p;
    let st = parts.st;

    // 1. Verify no overlap with previously claimed loops and find the unique
    //    inner `image_bvh_intersect_ray` loop nested strictly inside `outer_blocks`.
    if outer_blocks.iter().any(|b| claimed_blocks.contains(b)) {
        return Err("overlaps an already-lifted loop".to_owned());
    }
    let mut inner_bvh_opt = None;
    for &b in &outer_blocks {
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            if inst.name() == "image_bvh_intersect_ray" && (b, i) != outer_bvh {
                inner_bvh_opt = Some((b, i));
            }
        }
    }
    let inner_bvh = inner_bvh_opt.ok_or("cannot find inner image_bvh_intersect_ray")?;
    let (_inner_header, inner_blocks) = ir
        .innermost_loop_containing(inner_bvh.0)
        .ok_or("inner image_bvh_intersect_ray not inside a natural loop")?;
    if !inner_blocks.is_subset(&outer_blocks) || inner_blocks.len() >= outer_blocks.len() {
        return Err("inner bvh32 loop is not strictly nested inside outer loop".to_owned());
    }

    // 2. Entry preds and single exit target block (Template B loops may have 1..3
    //    exit latches — box-node exit & post-BLAS pop-stack exits — often via
    //    1-instruction `s_branch label_exit` trampoline blocks, all jumping to
    //    the SAME single `exit` block!).
    let mut outer_blocks = outer_blocks;
    loop {
        let mut to_add = Vec::new();
        for &b in &outer_blocks {
            let succs: Vec<usize> = match st.exits[b] {
                LaneExit::Jump(t) => vec![t],
                LaneExit::Branch {
                    taken, not_taken, ..
                } => vec![taken, not_taken],
                _ => vec![],
            };
            for t in succs {
                if outer_blocks.contains(&t) || claimed_blocks.contains(&t) {
                    continue;
                }
                if let LaneExit::Jump(next) = st.exits[t]
                    && next != t
                    && !outer_blocks.contains(&next)
                    && p.blocks[t].preds.iter().all(|pr| outer_blocks.contains(pr))
                    && p.blocks[t]
                        .insts
                        .iter()
                        .all(|inst| matches!(inst.name(), "s_branch" | "s_nop"))
                {
                    to_add.push(t);
                }
            }
        }
        if to_add.is_empty() {
            break;
        }
        for t in to_add {
            outer_blocks.insert(t);
        }
    }

    let entry_preds: Vec<usize> = p.blocks[outer_header]
        .preds
        .iter()
        .copied()
        .filter(|q| !outer_blocks.contains(q) && ir.rpo[*q] != usize::MAX)
        .collect();
    if entry_preds.is_empty() {
        return Err("no reachable entry predecessor outside outer loop".to_owned());
    }

    let mut exit_edges: Vec<(usize, usize)> = Vec::new();
    for &b in &outer_blocks {
        match st.exits[b] {
            LaneExit::Jump(t) if !outer_blocks.contains(&t) => exit_edges.push((b, t)),
            LaneExit::Branch {
                taken, not_taken, ..
            } => {
                if !outer_blocks.contains(&taken) {
                    exit_edges.push((b, taken));
                }
                if !outer_blocks.contains(&not_taken) {
                    exit_edges.push((b, not_taken));
                }
            }
            LaneExit::End | LaneExit::Indirect => {
                return Err(format!(
                    "block B{b} exits function directly inside bvh32 loop"
                ));
            }
            _ => {}
        }
    }
    if exit_edges.is_empty() {
        return Err("outer bvh32 loop has no exit edge".to_owned());
    }
    let exit = exit_edges[0].1;
    if !exit_edges.iter().all(|&(_, t)| t == exit) {
        return Err(format!(
            "outer bvh32 loop exits to multiple targets: {exit_edges:?}"
        ));
    }
    // Prefer the exit latch with highest RPO (the post-BLAS pop-stack exit latch).
    let latch = exit_edges
        .iter()
        .map(|&(b, _)| b)
        .max_by_key(|&b| ir.rpo[b])
        .unwrap();

    // 3. Extract outer (11 addr VGPRs + 4 rsrc SGPRs) and inner `image_bvh_intersect_ray` operands.
    let outer_inst = ir.inst(outer_bvh);
    let Fields::Image {
        addr: outer_addr_ops,
        rsrc: outer_rsrc,
        ..
    } = &outer_inst.fields
    else {
        return Err("outer bvh32 not an image instruction".to_owned());
    };
    let mut outer_addr_regs = Vec::new();
    for a in outer_addr_ops {
        if let Operand::Vector { reg, dwords } = *a {
            outer_addr_regs.extend((0..dwords).map(|k| reg + k));
        }
    }
    if outer_addr_regs.len() != 11 {
        return Err(format!(
            "expected 11 outer bvh32 addr VGPRs, got {}",
            outer_addr_regs.len()
        ));
    }
    let outer_addr: Vec<Value> = outer_addr_regs
        .iter()
        .map(|&r| {
            outer_inst
                .read(Reg::V(r))
                .ok_or_else(|| format!("missing outer v{r} read"))
        })
        .collect::<Result<_, _>>()?;
    let outer_rsrc_lo =
        read_op_word(outer_inst, outer_rsrc, 0).ok_or("missing outer bvh32 rsrc word 0")?;

    let inner_inst = ir.inst(inner_bvh);
    let Fields::Image {
        data: inner_data,
        addr: inner_addr_ops,
        ..
    } = &inner_inst.fields
    else {
        return Err("inner bvh32 not an image instruction".to_owned());
    };
    let Operand::Vector {
        reg: inner_dst_reg, ..
    } = *inner_data
    else {
        return Err("inner bvh32 result is not vector".to_owned());
    };
    let inner_bvh_res: [Value; 4] = [0, 1, 2, 3]
        .map(|k| {
            inner_inst
                .write(Reg::V(inner_dst_reg + k))
                .ok_or("missing inner bvh32 dst")
        })
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .map_err(|s| s.to_owned())?
        .try_into()
        .unwrap();
    let mut inner_addr_regs = Vec::new();
    for a in inner_addr_ops {
        if let Operand::Vector { reg, dwords } = *a {
            inner_addr_regs.extend((0..dwords).map(|k| reg + k));
        }
    }
    if inner_addr_regs.len() != 11 {
        return Err(format!(
            "expected 11 inner bvh32 addr VGPRs, got {}",
            inner_addr_regs.len()
        ));
    }
    let inner_v_node = inner_inst
        .read(Reg::V(inner_addr_regs[0]))
        .ok_or("missing inner v_node read")?;

    // Trace `tmax`, `origin`, `dir` from outer `image_bvh_intersect_ray`!
    // Layout: `[v_node, v_tmax, orig_x, orig_y, orig_z, dir_x, dir_y, dir_z, inv_dx, inv_dy, inv_dz]`.
    let (tmax_val, tmax_is_phi) = ir
        .trace_ray_input(outer_addr[1], outer_header, &outer_blocks)
        .ok_or("cannot trace outer bvh32 tmax")?;
    let tmax_phi = tmax_is_phi.then_some(tmax_val);
    let mut origin_vals = [Value(0); 3];
    let mut dir_vals = [Value(0); 3];
    for c in 0..3 {
        origin_vals[c] = ir
            .trace_ray_input(outer_addr[2 + c], outer_header, &outer_blocks)
            .ok_or_else(|| format!("cannot trace outer bvh32 origin[{c}]"))?
            .0;
        dir_vals[c] = ir
            .trace_ray_input(outer_addr[5 + c], outer_header, &outer_blocks)
            .ok_or_else(|| format!("cannot trace outer bvh32 dir[{c}]"))?
            .0;
    }

    // Extract scalar `cur_inst` (`s_node` feeding `v_mov_b32 v_node, s_node` -> `outer_addr[0]`)!
    let s_node_raw = ir.strip_mov(outer_addr[0]);
    let s_node_phi = ir
        .trace_to_header_phi(s_node_raw, outer_header, &outer_blocks)
        .ok_or("cannot trace outer bvh32 s_node to outer_header PHI")?;

    // Find per-lane active mask (`v_and_b32 v_tmp, s_active, v_lshlrev_b32(v_mbcnt, 1)`) in `outer_header`!
    let (active_mask, mut bvh32_preloop_regs) =
        find_bvh32_active_mask_and_preloop(ir, st, outer_header, &outer_blocks);

    // 4. Trace TLAS source & pre-loop `s_load_dword s_root, [TLAS + 48]`!
    let (tlas_info, tlas_root_load) = trace_tlas_source_bvh32(
        parts,
        ir,
        outer_rsrc_lo,
        s_node_phi,
        outer_header,
        &outer_blocks,
    )?;

    // Also record pre-loop `v_writelane_b32 v_stack, 0, 12/13/14` stack VGPR (and its chain
    // of `v_writelane_b32` sites feeding only `outer_blocks`) for dead pre-loop cleanup AND
    // cross-query liveness pruning!
    let mut bvh32_preloop_dead: Vec<Site> = Vec::new();
    let mut wl_seen: HashSet<Site> = HashSet::new();
    for phi in &p.blocks[outer_header].phis {
        if matches!(phi.reg, Reg::V(_))
            && let Some(ev) = ir.header_phi_entry_val(phi.value, &outer_blocks)
        {
            bvh32_preloop_regs.push(ev);
            let mut wl_work = vec![ev];
            while let Some(v) = wl_work.pop() {
                if let Some(&s) = ir.def_inst.get(&v)
                    && !outer_blocks.contains(&s.0)
                    && ir.inst(s).name() == "v_writelane_b32"
                    && wl_seen.insert(s)
                {
                    let only_chain = ir.inst_uses.get(&v).is_none_or(|us| {
                        us.iter().all(|&u| {
                            outer_blocks.contains(&u.0)
                                || wl_seen.contains(&u)
                                || ir.inst(u).name() == "v_writelane_b32"
                        })
                    }) && ir
                        .phi_uses
                        .get(&v)
                        .is_none_or(|ps| ps.iter().all(|&(pb, _)| outer_blocks.contains(&pb)));
                    if only_chain {
                        bvh32_preloop_dead.push(s);
                        for &(_, rv) in &ir.inst(s).reads {
                            wl_work.push(rv);
                        }
                    }
                }
            }
        }
    }

    // 5. Collect outer instance `dw0_vals`, scalar `cur_inst_vals`, and inner `cur_tri_vals`!
    let leaf_info = find_leaf_fetch_info_bvh32(
        ir,
        inner_bvh,
        inner_v_node,
        s_node_phi,
        outer_header,
        &outer_blocks,
        &inner_blocks,
    )?;

    // 6. Extract scalar instance mask (in `outer_blocks \ inner_blocks`) & `v_bfi_b32 ..., 60, ...` flags!
    let inst_block_info =
        find_instance_block_info_bvh32(ir, &leaf_info, &outer_blocks, &inner_blocks)?;

    // 7. Find triangle-hit block & optional non-opaque callback inside `inner_blocks`
    //    (tracing PHIs all the way back to `outer_header`!).
    let tri_info = find_triangle_hit_info(
        parts,
        ir,
        outer_header,
        latch,
        &outer_blocks,
        inner_bvh_res,
        tmax_phi,
        &leaf_info,
        &inst_block_info,
    )?;

    // Combine constant ray flags.
    let mut const_ray_flags = inst_block_info.cull_flags;
    if tri_info.callback.is_none() {
        const_ray_flags |= if tri_info.cull_non_opaque {
            ray_flag::CULL_NON_OPAQUE
        } else if tri_info.cull_opaque {
            ray_flag::CULL_OPAQUE
        } else {
            ray_flag::FORCE_OPAQUE
        };
    } else {
        const_ray_flags |= inst_block_info.opacity_flags;
    }
    if tri_info.accept_first_hit {
        const_ray_flags |= ray_flag::ACCEPT_FIRST_HIT_AND_END_SEARCH;
    }

    Ok(LoopCandidate {
        is_bvh32: true,
        bvh_site: outer_bvh,
        header: outer_header,
        latch,
        exit,
        loop_blocks: outer_blocks,
        entry_preds,
        origin_vals,
        dir_vals,
        tmax_val,
        tmax_phi,
        active_mask,
        tlas_info,
        inst_block_info,
        tri_info,
        const_ray_flags,
        tlas_root_load,
        bvh32_preloop_regs,
        bvh32_preloop_dead,
    })
}

/// Steps 8..10: Verifies live-outs, attribute loads, and dead pre-loop setup
/// for `cand`, ignoring `other_skipped` (non-callback blocks of other active
/// candidates) and `other_dead_sites` (their dead pre-loop stack-init chains)
/// while still seeding `other_seeds` (their lifted entry inputs).
fn finalize_candidate(
    parts: &Parts<'_>,
    ir: &IrIndex<'_>,
    cand: &LoopCandidate,
    other_skipped: &HashSet<usize>,
    other_dead_sites: &HashSet<Site>,
    other_seeds: &[(Value, usize)],
) -> Result<FinalizedCandidate, String> {
    let p = parts.p;
    let st = parts.st;

    // 8. Identify EVERY genuinely live-out SSA value defined in `loop_blocks` and
    //    used outside `loop_blocks`, and verify every single one is accounted for!
    let (live_outs, accumulators, committed_inst_vals, committed_tri_vals) = classify_live_outs(
        ir,
        st,
        cand.header,
        cand.latch,
        cand.exit,
        &cand.loop_blocks,
        other_skipped,
        other_dead_sites,
        other_seeds,
        cand.tmax_phi,
        &cand.tri_info,
    )?;

    // 9. Identify ALL `global_load_dword*` attribute loads (both candidate loads
    //    inside `callback` and committed loads outside `loop_blocks`), and verify
    //    there are ZERO unrecognized BVH memory loads (e.g. vertex position fetch
    //    `0x43312210`)!
    let mut attr_loads = Vec::new();
    let mut dead_sites_raw = Vec::new();

    // 9a. Candidate attribute loads inside callback (if any).
    if let Some(cb) = &cand.tri_info.callback {
        let cb_sites = callback_sites(p, cb);
        let cand_inst_set: HashSet<Value> = cb.cand_insts.iter().copied().collect();
        let cand_tri_set: HashSet<Value> = cb.cand_tris.iter().copied().collect();
        find_attr_loads(
            ir,
            st,
            &cb_sites,
            &cand.tlas_info,
            &cand_inst_set,
            &cand_tri_set,
            true,
            &mut attr_loads,
            &mut dead_sites_raw,
        )?;
    }

    // 9b. Committed attribute loads outside `loop_blocks` (ignoring other skipped loops).
    let post_sites: Vec<Site> = (0..p.blocks.len())
        .filter(|b| !cand.loop_blocks.contains(b) && !other_skipped.contains(b))
        .flat_map(|b| (0..p.blocks[b].insts.len()).map(move |i| (b, i)))
        .collect();
    find_attr_loads(
        ir,
        st,
        &post_sites,
        &cand.tlas_info,
        &committed_inst_vals,
        &committed_tri_vals,
        false,
        &mut attr_loads,
        &mut dead_sites_raw,
    )?;

    // 10. Find dead pre-loop setup instructions (TLAS+48 root load, LDS stack init `ds_write_b32` + `v_mbcnt`).
    if !cand.is_bvh32 {
        collect_dead_preloop_sites(
            ir,
            &cand.tlas_info,
            cand.header,
            &cand.loop_blocks,
            &mut dead_sites_raw,
        );
    }

    let dead_sites = dead_sites_raw.into_iter().map(|s| (s, 0u32)).collect();
    Ok(FinalizedCandidate {
        live_outs,
        accumulators,
        attr_loads,
        dead_sites,
        committed_inst_vals,
        committed_tri_vals,
    })
}
