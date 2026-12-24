//! The triangle hit block of a traversal loop: how a hit is committed, the `TMin` it is tested
//! against, and a non-opaque candidate's callback.

use super::*;

// ---------------------------------------------------------------------------
// Step 7: Triangle Hit Block & Optional Non-Opaque Candidate Callback
// ---------------------------------------------------------------------------

pub(super) struct TriHitInfo {
    pub(super) tmin: TMin,
    pub(super) accept_first_hit: bool,
    pub(super) cull_non_opaque: bool,
    pub(super) cull_opaque: bool,
    pub(super) hit_tri_phi: Option<Value>,
    pub(super) hit_inst_phi: Option<Value>,
    pub(super) hit_u_phi: Option<Value>,
    pub(super) hit_v_phi: Option<Value>,
    pub(super) hit_ff_phi: Option<Value>,
    pub(super) callback: Option<Callback>,
    /// `v_flags` header PHI (if any).
    pub(super) flags_phi: Option<Value>,
    /// Blocks in `loop_blocks` where committed hit values or user callback state
    /// can be written (`tri_block`, `search_blk`, `tri_merge_block`, `cb_blocks`).
    /// Any live-out defined strictly outside these blocks is provably BVH-internal
    /// traversal scratch (e.g. wave stack / box sort temporaries reused as
    /// uninitialized register slots by a post-loop array).
    pub(super) hit_and_cb_blocks: HashSet<usize>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn find_triangle_hit_info(
    parts: &Parts<'_>,
    ir: &IrIndex<'_>,
    header: usize,
    _latch: usize,
    loop_blocks: &HashSet<usize>,
    bvh_res: [Value; 4],
    tmax_phi: Option<Value>,
    leaf: &LeafFetchInfo,
    inst_info: &InstanceBlockInfo,
) -> Result<TriHitInfo, String> {
    let p = parts.p;
    let st = parts.st;

    // 7a. Find `v_rcp_f32 v_inv_d, denom` inside `loop_blocks` (expanding `bvh_res[0..4]`
    //     forward through non-header merge PHIs, since the box branch may clobber the same VGPRs!).
    let num_vals = expand_forward_in_loop(ir, bvh_res[0], header, loop_blocks);
    let denom_vals = expand_forward_in_loop(ir, bvh_res[1], header, loop_blocks);
    let u_num_vals = expand_forward_in_loop(ir, bvh_res[2], header, loop_blocks);
    let v_num_vals = expand_forward_in_loop(ir, bvh_res[3], header, loop_blocks);
    let rcp_site = denom_vals
        .iter()
        .find_map(|dv| {
            ir.inst_uses.get(dv).and_then(|uses| {
                uses.iter()
                    .copied()
                    .find(|&s| loop_blocks.contains(&s.0) && ir.inst(s).name() == "v_rcp_f32")
            })
        })
        .ok_or("cannot find v_rcp_f32 of bvh denom in triangle block")?;
    let tri_block = rcp_site.0;
    let rcp_inst = ir.inst(rcp_site);
    let inv_d = primary_write(rcp_inst).ok_or("missing rcp dst")?;

    // Find `v_t = v_mul[_legacy]_f32(inv_d, bvh_res[0])` in `tri_block`.
    let mut v_t = None;
    let mut flags_vals_roots: Vec<Value> = Vec::new();
    let mut flags_phi = None;
    for (ii, inst) in p.blocks[tri_block].insts.iter().enumerate() {
        let name = inst.name();
        if matches!(name, "v_mul_legacy_f32" | "v_mul_f32")
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 2
        {
            let a = read_op(inst, &v.src[0]);
            let b = read_op(inst, &v.src[1]);
            if (a == Some(inv_d) && b.is_some_and(|x| num_vals.contains(&x)))
                || (b == Some(inv_d) && a.is_some_and(|x| num_vals.contains(&x)))
            {
                v_t = primary_write(inst);
            }
        }
        // Also find `v_bfe_i32 ..., v_flags, 2, 2` to identify `v_flags` and `flags_phi`!
        if name == "v_bfe_i32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 3
            && const_u32(&v.src[1]) == Some(2)
            && const_u32(&v.src[2]) == Some(2)
            && let Some(fv) = read_op(inst, &v.src[0])
        {
            flags_vals_roots.push(fv);
            flags_phi = ir.trace_to_header_phi(fv, header, loop_blocks);
            if let Some(fp) = flags_phi {
                flags_vals_roots.push(fp);
            }
            let _ = ii;
        }
    }
    let v_t = v_t.ok_or("cannot find t = inv_d * num in triangle block")?;
    flags_vals_roots.push(inst_info.flags_bfi_val);

    // 7b. Extract `tmin` and `tmax_in_tri` from comparisons against `v_t` in `tri_block`.
    let is_tmax_val = |tv: Value| {
        tmax_phi.is_some() && ir.trace_to_header_phi(tv, header, loop_blocks) == tmax_phi
    };
    let mut tmin = None;
    let mut tmax_in_tri = None;
    for inst in &p.blocks[tri_block].insts {
        let name = inst.name();
        if !name.starts_with("v_cmp_") || !name.ends_with("_f32") {
            continue;
        }
        let Fields::Valu(v) = &inst.fields else {
            continue;
        };
        if v.src.len() < 2 {
            continue;
        }
        let s0 = read_op(inst, &v.src[0]);
        let s1 = read_op(inst, &v.src[1]);
        match name {
            // `0 > t` (miss if negative) -> tmin = 0.0; OR `tmax > t` -> record tmax_in_tri!
            "v_cmp_gt_f32" if s1 == Some(v_t) => {
                if const_u32(&v.src[0]) == Some(0) {
                    tmin = Some(TMin::Zero);
                } else if let Some(tv) = s0
                    && is_tmax_val(tv)
                {
                    tmax_in_tri = Some(tv);
                }
            }
            // `0 <= t` (hit if non-negative) -> tmin = 0.0
            "v_cmp_le_f32" if const_u32(&v.src[0]) == Some(0) && s1 == Some(v_t) => {
                tmin = Some(TMin::Zero);
            }
            // `t < tmax` (hit if closer) OR `t < tmin` (miss if below tmin)
            "v_cmp_lt_f32" if s0 == Some(v_t) => {
                if let Some(tv) = s1 {
                    if is_tmax_val(tv) {
                        tmax_in_tri = Some(tv);
                    } else if !ir
                        .def_block
                        .get(&tv)
                        .is_some_and(|b| loop_blocks.contains(b))
                    {
                        tmin = Some(TMin::Value(tv));
                    }
                } else if const_u32(&v.src[1]) == Some(0) {
                    tmin = Some(TMin::Zero);
                }
            }
            // `t >= tmin` (hit if >= tmin) or `t >= tmax` (miss if >= tmax)
            "v_cmp_ge_f32" if s0 == Some(v_t) => {
                if let Some(tv) = s1 {
                    if is_tmax_val(tv) {
                        tmax_in_tri = Some(tv);
                    } else if !ir
                        .def_block
                        .get(&tv)
                        .is_some_and(|b| loop_blocks.contains(b))
                    {
                        tmin = Some(TMin::Value(tv));
                    }
                }
            }
            _ => {}
        }
    }
    let tmin = tmin.ok_or("cannot determine TMin in triangle block")?;

    // 7c. Check if there is a non-opaque check `v_cmpx_ne_u32 exec, 1, v_opaque`
    //     in `tri_block` or its immediate accepted-hit successor `tri_accept_block`!
    //     First find `tri_accept_block` (if `tri_block` branches on `s_cbranch_execz`
    //     for `t in [tmin, tmax] && !culled`).
    let tri_accept_block = match st.exits[tri_block] {
        LaneExit::Branch {
            taken, not_taken, ..
        } => {
            // Look for which successor computes `v_and_or_b32 ..., 1, ...` or `v_cmp_lt_f32 0, inv_d`
            // (and is NOT the box-node block `v_and_b32 ..., 14, ...`).
            let is_accept = |b: usize| {
                loop_blocks.contains(&b)
                    && p.blocks[b].insts.iter().any(|inst| {
                        inst.name() == "v_cmpx_ne_u32"
                            || (inst.name() == "v_cmp_lt_f32"
                                && matches!(&inst.fields, Fields::Valu(v) if v.src.len() >= 2 && read_op(inst, &v.src[1]) == Some(inv_d)))
                            || (matches!(inst.name(), "v_mul_f32" | "v_mul_legacy_f32")
                                && matches!(&inst.fields, Fields::Valu(v) if v.src.len() >= 2
                                    && (read_op(inst, &v.src[0]) == Some(inv_d)
                                        || read_op(inst, &v.src[1]) == Some(inv_d))))
                            || (inst.name() == "v_mov_b32"
                                && matches!(&inst.fields, Fields::Valu(v) if v.src.len() == 1 && read_op(inst, &v.src[0]) == Some(v_t)))
                    })
            };
            if is_accept(not_taken) {
                Some(not_taken)
            } else if is_accept(taken) {
                Some(taken)
            } else {
                None
            }
        }
        _ => None,
    };

    // Look for `v_cmpx_ne_u32 exec..., 1, v_opaque` in `tri_accept_block` (or `tri_block`).
    let search_blk = tri_accept_block.unwrap_or(tri_block);
    let nonop_idx = p.blocks[search_blk].insts.iter().position(|inst| {
        inst.name() == "v_cmpx_ne_u32"
            && matches!(&inst.fields, Fields::Valu(v) if v.src.len() >= 2 && const_u32(&v.src[0]) == Some(1))
    });

    // Helper: identify `cand_u`, `cand_v`, `cand_ff` computed in `search_blk` (before `nonop_idx` or whole block).
    let scan_end = nonop_idx.unwrap_or(p.blocks[search_blk].insts.len());
    let mut cand_u = None;
    let mut cand_v = None;
    let mut cand_ff = None;
    let mut opaque_sets_state_zero = false;
    for inst in &p.blocks[search_blk].insts[..scan_end] {
        let name = inst.name();
        if matches!(name, "v_mul_legacy_f32" | "v_mul_f32")
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 2
        {
            let a = read_op(inst, &v.src[0]);
            let b = read_op(inst, &v.src[1]);
            if (a == Some(inv_d) && b.is_some_and(|x| u_num_vals.contains(&x)))
                || (b == Some(inv_d) && a.is_some_and(|x| u_num_vals.contains(&x)))
            {
                cand_u = primary_write(inst);
            } else if (a == Some(inv_d) && b.is_some_and(|x| v_num_vals.contains(&x)))
                || (b == Some(inv_d) && a.is_some_and(|x| v_num_vals.contains(&x)))
            {
                cand_v = primary_write(inst);
            }
        }
        if name == "v_xor_b32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 2
        {
            // Check if one input is `v_cndmask_b32(..., 0xff, 0xfe, ...)`!
            let is_fe_ff = |op: &Operand| {
                read_op(inst, op)
                    .and_then(|val| ir.def_inst.get(&val).copied())
                    .is_some_and(|s| {
                        let di = ir.inst(s);
                        di.name() == "v_cndmask_b32"
                            && matches!(&di.fields, Fields::Valu(dv) if dv.src.len() >= 2
                                && (const_u32(&dv.src[0]) == Some(0xff)
                                    || const_u32(&dv.src[1]) == Some(0xff)))
                    })
            };
            if is_fe_ff(&v.src[0]) || is_fe_ff(&v.src[1]) {
                cand_ff = primary_write(inst);
            }
        }
        // Check for `v_cndmask_b32 v_state, 0, 3, miss` OR `v_cndmask_b32 v_state, 3, 0, hit`
        // (in opaque-only `tri_block`) feeding the latch state check!
        if name == "v_cndmask_b32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 2
            && ((const_u32(&v.src[0]) == Some(0) && const_u32(&v.src[1]) == Some(3))
                || (const_u32(&v.src[0]) == Some(3) && const_u32(&v.src[1]) == Some(0)))
            && let Some(w) = primary_write(inst)
            && feeds_latch_state_check(ir, w, loop_blocks)
        {
            opaque_sets_state_zero = true;
        }
    }
    if let Some(ni) = nonop_idx
        && ni > 0
    {
        // Check last few instructions before `v_cmpx_ne_u32` for `v_mov_b32 v_state, 0`
        // where `v_state` is later compared against 3 (`v_cmp[x]_ne_u32 ..., 3, v_state`)!
        for inst in &p.blocks[search_blk].insts[ni.saturating_sub(4)..ni] {
            if inst.name() == "v_mov_b32"
                && let Fields::Valu(v) = &inst.fields
                && v.src.len() == 1
                && const_u32(&v.src[0]) == Some(0)
                && let Some(w) = primary_write(inst)
                && feeds_latch_state_check(ir, w, loop_blocks)
            {
                opaque_sets_state_zero = true;
            }
        }
    }

    // 7d. If NO non-opaque callback (`nonop_idx.is_none()`):
    //     Detect `RAY_FLAG_CULL_NON_OPAQUE` / `CULL_OPAQUE` (when `tri_block` is
    //     pre-filtered by `v_and_or_b32(..., tri_dw12, 1, ...) == 1` as in
    //     `CS_ComputeClosestDepth`), and trace which header PHIs are updated!
    if nonop_idx.is_none() {
        let mut cull_non_opaque = false;
        let mut cull_opaque = false;
        let check_blks: Vec<usize> = std::iter::once(tri_block)
            .chain(
                p.blocks[tri_block]
                    .preds
                    .iter()
                    .copied()
                    .filter(|pr| loop_blocks.contains(pr)),
            )
            .collect();
        for cb in check_blks {
            for inst in &p.blocks[cb].insts {
                if inst.name() == "v_and_or_b32"
                    && let Fields::Valu(v) = &inst.fields
                    && v.src.len() >= 3
                    && const_u32(&v.src[1]) == Some(1)
                    && read_op(inst, &v.src[0]).is_some_and(|x| leaf.tri_dw12_vals.contains(&x))
                    && let Some(op_v) = primary_write(inst)
                    && let Some(uses) = ir.inst_uses.get(&op_v)
                {
                    for &u in uses {
                        if u.0 != cb {
                            continue;
                        }
                        let ui = ir.inst(u);
                        if let Fields::Valu(uv) = &ui.fields
                            && uv.src.len() >= 2
                            && (const_u32(&uv.src[0]) == Some(1)
                                || const_u32(&uv.src[1]) == Some(1))
                        {
                            if matches!(ui.name(), "v_cmp_eq_u32" | "v_cmpx_eq_u32") {
                                cull_non_opaque = true;
                            } else if matches!(ui.name(), "v_cmp_ne_u32" | "v_cmpx_ne_u32") {
                                cull_opaque = true;
                            }
                        }
                    }
                }
            }
        }

        let mut hit_tri_phi = None;
        let mut hit_inst_phi = None;
        let mut hit_u_phi = None;
        let mut hit_v_phi = None;
        let mut hit_ff_phi = None;

        for inst in &p.blocks[search_blk].insts {
            let Some(w) = primary_write(inst) else {
                continue;
            };
            let target_phi = find_updated_header_phi(ir, w, header, loop_blocks);
            let Some(phi_v) = target_phi else { continue };
            if tmax_phi == Some(phi_v) {
                continue;
            }
            // Check what value `inst` assigns to `phi_v` on hit!
            let assigned = match (inst.name(), &inst.fields) {
                ("v_mov_b32", Fields::Valu(v)) if v.src.len() == 1 => read_op(inst, &v.src[0]),
                ("v_cndmask_b32", Fields::Valu(v)) if v.src.len() >= 2 => {
                    let s0 = read_op(inst, &v.src[0]);
                    let s1 = read_op(inst, &v.src[1]);
                    if s0.and_then(|x| ir.trace_to_header_phi(x, header, loop_blocks))
                        == Some(phi_v)
                    {
                        s1
                    } else {
                        s0
                    }
                }
                _ => Some(w),
            };
            let Some(a) = assigned else { continue };
            if leaf.cur_tri_vals.contains(&a) || leaf.cur_tri_vals.contains(&ir.strip_mov(a)) {
                hit_tri_phi = Some(phi_v);
            } else if leaf.cur_inst_vals.contains(&a)
                || leaf.cur_inst_vals.contains(&ir.strip_mov(a))
            {
                hit_inst_phi = Some(phi_v);
            } else if cand_u.is_some_and(|u| a == u || w == u) {
                hit_u_phi = Some(phi_v);
            } else if cand_v.is_some_and(|vv| a == vv || w == vv) {
                hit_v_phi = Some(phi_v);
            } else if cand_ff.is_some_and(|ff| a == ff || w == ff) {
                hit_ff_phi = Some(phi_v);
            }
        }

        let mut hit_and_cb_blocks = HashSet::from([tri_block, search_blk]);
        if let Some(ab) = tri_accept_block {
            hit_and_cb_blocks.insert(ab);
        }
        return Ok(TriHitInfo {
            tmin,
            accept_first_hit: opaque_sets_state_zero,
            cull_non_opaque,
            cull_opaque,
            hit_tri_phi,
            hit_inst_phi,
            hit_u_phi,
            hit_v_phi,
            hit_ff_phi,
            callback: None,
            flags_phi,
            hit_and_cb_blocks,
        });
    }

    // 7e. Non-opaque callback exists at `(search_blk, ni)`!
    let ni = nonop_idx.unwrap();
    let (cb_kind, tri_merge_block, cb_inst_sites) =
        extract_callback_region(p, st, ir, search_blk, ni, loop_blocks)?;

    // Determine committed hit PHIs updated at `tri_merge_block` (right after `s_mov_b32/64 exec, saved`!).
    let mut hit_tri_phi = None;
    let mut hit_inst_phi = None;
    let mut hit_u_phi = None;
    let mut hit_v_phi = None;
    let mut hit_ff_phi = None;

    // Look at `v_mov_b32` writes in `tri_merge_block` (after the inline callback end, or whole block).
    let merge_start = match &cb_kind {
        CallbackKind::Blocks { .. } => 0,
        CallbackKind::Inline { end, .. } => *end,
    };

    // Also inspect the `v_cndmask_b32` instructions at the tail of the callback
    // (selecting between `old_committed` and `cand_*` based on commit mask!)!
    let mut commit_decision = None;
    let mut abort_on_commit = false;

    // Gather all values defined in `cb_inst_sites` that select `v_t` vs `tmax_old`!
    let tmax_old = tmax_in_tri.or(tmax_phi).unwrap_or(v_t);
    let mut committed_tri_old = None;
    let mut committed_inst_old = None;
    let mut committed_u_old = None;
    let mut committed_v_old = None;
    let mut committed_ff_old = None;
    let (mut committed_u_hp, mut committed_v_hp, mut committed_ff_hp) = (None, None, None);

    // Identify `v_cndmask_b32` at the end of callback that feeds `tmax_phi`!
    for &site in cb_inst_sites.iter().rev() {
        let inst = ir.inst(site);
        if inst.name() != "v_cndmask_b32" {
            continue;
        }
        let Fields::Valu(v) = &inst.fields else {
            continue;
        };
        if v.src.len() < 3 {
            continue;
        }
        let Some(w) = primary_write(inst) else {
            continue;
        };
        let s0 = read_op(inst, &v.src[0]);
        let s1 = read_op(inst, &v.src[1]);
        let Some(mask_val) = read_op(inst, &v.src[2]) else {
            continue;
        };

        // Check if this `cndmask` selects `v_t` vs `tmax_old`!
        let s0_is_t = s0 == Some(v_t);
        let s1_is_t = s1 == Some(v_t);
        let s0_is_old = s0.is_some_and(|x| x == tmax_old || is_tmax_val(x));
        let s1_is_old = s1.is_some_and(|x| x == tmax_old || is_tmax_val(x));
        if (s1_is_t && s0_is_old) || (s0_is_t && s1_is_old) {
            let invert = s0_is_t;
            commit_decision = Some(CommitDecision::Mask { mask_val, invert });
            break;
        }
        let _ = w;
    }

    // If no `cndmask` selected `v_t`, check if `v_t` flows unconditionally to `tmax_phi` (Always) or never (Never).
    let commit_decision = match commit_decision {
        Some(d) => d,
        None => {
            // Check if any instruction in `tri_merge_block[merge_start..]` copies `v_t` to `tmax_phi`.
            let direct_t = p.blocks[tri_merge_block].insts[merge_start..]
                .iter()
                .any(|inst| {
                    inst.name() == "v_mov_b32"
                        && matches!(&inst.fields, Fields::Valu(v) if v.src.len() == 1 && read_op(inst, &v.src[0]) == Some(v_t))
                });
            if direct_t {
                CommitDecision::Always
            } else {
                CommitDecision::Never
            }
        }
    };

    // Check `cndmask` instructions using the same `commit_decision` mask to identify
    // `hit_tri_phi`, `hit_inst_phi`, `hit_u_phi`, `hit_v_phi`, `hit_ff_phi`, AND `abort_on_commit`!
    if let CommitDecision::Mask { mask_val, invert } = commit_decision {
        for &site in &cb_inst_sites {
            let inst = ir.inst(site);
            if inst.name() != "v_cndmask_b32" {
                continue;
            }
            let Fields::Valu(v) = &inst.fields else {
                continue;
            };
            if v.src.len() < 3 || read_op(inst, &v.src[2]) != Some(mask_val) {
                continue;
            }
            let Some(w) = primary_write(inst) else {
                continue;
            };
            let (old_op, new_op) = if !invert {
                (&v.src[0], &v.src[1])
            } else {
                (&v.src[1], &v.src[0])
            };
            // Check `v_cndmask_b32 v_state, 3, 0, mask` (abort on commit!).
            if const_u32(old_op) == Some(3) && const_u32(new_op) == Some(0) {
                abort_on_commit = true;
                continue;
            }
            let Some(old_v) = read_op(inst, old_op) else {
                continue;
            };
            let Some(new_v) = read_op(inst, new_op) else {
                continue;
            };
            let Some(phi_v) = ir.trace_to_header_phi(old_v, header, loop_blocks) else {
                continue;
            };
            if tmax_phi == Some(phi_v) {
                continue;
            }
            let new_stripped = ir.strip_mov(new_v);
            if leaf.cur_tri_vals.contains(&new_v) || leaf.cur_tri_vals.contains(&new_stripped) {
                hit_tri_phi = Some(phi_v);
                committed_tri_old = Some(old_v);
            } else if leaf.cur_inst_vals.contains(&new_v)
                || leaf.cur_inst_vals.contains(&new_stripped)
            {
                hit_inst_phi = Some(phi_v);
                committed_inst_old = Some(old_v);
            } else if cand_u.is_some_and(|u| new_v == u || new_stripped == u) {
                hit_u_phi = Some(phi_v);
                committed_u_old = Some(old_v);
                committed_u_hp = Some(phi_v);
            } else if cand_v.is_some_and(|vv| new_v == vv || new_stripped == vv) {
                hit_v_phi = Some(phi_v);
                committed_v_old = Some(old_v);
                committed_v_hp = Some(phi_v);
            } else if cand_ff.is_some_and(|ff| new_v == ff || new_stripped == ff) {
                hit_ff_phi = Some(phi_v);
                committed_ff_old = Some(old_v);
                committed_ff_hp = Some(phi_v);
            }
            let _ = w;
        }
    }

    // Also scan `tri_merge_block[merge_start..]` for any `v_mov_b32` updating `hit_*_phi`
    // directly (for `CommitDecision::Always` or opaque-bypass merges!).
    for inst in &p.blocks[tri_merge_block].insts[merge_start..] {
        if inst.name() != "v_mov_b32" {
            continue;
        }
        let Fields::Valu(v) = &inst.fields else {
            continue;
        };
        if v.src.len() != 1 {
            continue;
        }
        let Some(w) = primary_write(inst) else {
            continue;
        };
        let Some(phi_v) = find_updated_header_phi(ir, w, header, loop_blocks) else {
            continue;
        };
        if tmax_phi == Some(phi_v) {
            continue;
        }
        let Some(src_v) = read_op(inst, &v.src[0]) else {
            continue;
        };
        // If `src_v` is a PHI at `tri_merge_block` (merging opaque vs callback), check opaque arm!
        let check_val = |x: Value| {
            let xs = ir.strip_mov(x);
            if leaf.cur_tri_vals.contains(&x) || leaf.cur_tri_vals.contains(&xs) {
                return Some(0u8);
            }
            if leaf.cur_inst_vals.contains(&x) || leaf.cur_inst_vals.contains(&xs) {
                return Some(1u8);
            }
            if cand_u.is_some_and(|u| xs == u) {
                return Some(2u8);
            }
            if cand_v.is_some_and(|vv| xs == vv) {
                return Some(3u8);
            }
            if cand_ff.is_some_and(|ff| xs == ff) {
                return Some(4u8);
            }
            None
        };
        let mut kind = check_val(src_v);
        if kind.is_none()
            && let Some(&(pb, pi)) = ir.def_phi.get(&src_v)
            && pb == tri_merge_block
        {
            for &arg in &p.blocks[pb].phis[pi].args {
                if let Some(k) = check_val(arg) {
                    kind = Some(k);
                    break;
                }
            }
        }
        match kind {
            Some(0) => {
                hit_tri_phi.get_or_insert(phi_v);
            }
            Some(1) => {
                hit_inst_phi.get_or_insert(phi_v);
            }
            Some(2) => {
                hit_u_phi.get_or_insert(phi_v);
            }
            Some(3) => {
                hit_v_phi.get_or_insert(phi_v);
            }
            Some(4) => {
                hit_ff_phi.get_or_insert(phi_v);
            }
            _ => {}
        }
    }

    // Collect `prebound_lanes` and `prebound_mask_phis`: every `Atom::Lane(v)` and
    // `Atom::Phi(id)` referenced by `st.guards`, `st.exits`, `st.phi_masks`,
    // `st.masks` of reads inside the callback, or `commit_decision` whose defining
    // site is in `loop_blocks \ callback`!
    let cb_block_set: HashSet<usize> = match &cb_kind {
        CallbackKind::Blocks { blocks, .. } => blocks.iter().copied().collect(),
        CallbackKind::Inline { block, .. } => HashSet::from([*block]),
    };
    let cb_site_set: HashSet<Site> = cb_inst_sites.iter().copied().collect();
    let mut prebound_lanes = Vec::new();
    let mut prebound_mask_phis = Vec::new();
    let mut seen_lanes = HashSet::new();
    let mut seen_phis = HashSet::new();
    let mut collect_bool_atoms = |b: Bool| {
        for atom in st.bools.support(b) {
            match atom {
                Atom::Lane(lv) => {
                    if seen_lanes.insert(lv)
                        && let Some(&site) = ir.def_inst.get(&lv)
                        && loop_blocks.contains(&site.0)
                        && !cb_site_set.contains(&site)
                    {
                        let val = eval_pre_callback_lane_bit(
                            ir,
                            site,
                            inv_d,
                            v_t,
                            tmax_phi,
                            header,
                            loop_blocks,
                        );
                        prebound_lanes.push((lv, val));
                    }
                }
                Atom::Phi(id) => {
                    if seen_phis.insert(id)
                        && let Some(&(pb, _)) = ir.def_phi.get(&id)
                        && loop_blocks.contains(&pb)
                        && (!cb_block_set.contains(&pb)
                            || matches!(cb_kind, CallbackKind::Inline { .. }))
                    {
                        prebound_mask_phis.push(id);
                    }
                }
                _ => {}
            }
        }
    };
    // 1. Guards, exits, and phi_masks of callback blocks/instructions.
    match &cb_kind {
        CallbackKind::Blocks { blocks, .. } => {
            for &b in blocks {
                for i in 0..p.blocks[b].insts.len() {
                    if let Some(g) = st.guards[b][i] {
                        collect_bool_atoms(g);
                    }
                }
                if let LaneExit::Branch { when, .. } = st.exits[b] {
                    collect_bool_atoms(when);
                }
                for phi in &p.blocks[b].phis {
                    if let Some(masks) = st.phi_masks.get(&phi.value) {
                        for &m in masks {
                            collect_bool_atoms(m);
                        }
                    }
                }
            }
        }
        CallbackKind::Inline { block, start, end } => {
            for i in *start..*end {
                if let Some(g) = st.guards[*block][i] {
                    collect_bool_atoms(g);
                }
            }
        }
    }
    // 2. Lane masks read by ANY instruction inside the callback (`v_cndmask`, `s_and`, etc.)
    //    (in `structure.rs`, `v_cmp` inside callback intersects with `exec`, which carries
    //    pre-callback `Atom::Lane` and `Atom::Phi` atoms!).
    for &site in &cb_inst_sites {
        let inst = ir.inst(site);
        for &(_, rv) in &inst.reads {
            if let Some(&b) = st.masks.get(&rv) {
                collect_bool_atoms(b);
            }
            if let Some(&lo) = st.highs.get(&rv)
                && let Some(&b) = st.masks.get(&lo)
            {
                collect_bool_atoms(b);
            }
        }
    }
    // 3. `commit_decision` mask itself!
    if let CommitDecision::Mask { mask_val, .. } = commit_decision
        && let Some(&b) = st.masks.get(&mask_val)
    {
        collect_bool_atoms(b);
    }

    // Collect implicit old-dst VGPR reads on guarded instructions inside the callback
    // whose definitions lie in `loop_blocks \ cb_inst_sites` (e.g. `v_mov_b32 v50, v28`
    // right before `v_cmpx_ne_u32 exec, 1, v51` in `CS_ScreenProbes`!).
    let mut dead_old_dsts = Vec::new();
    let mut seen_old = HashSet::new();
    for &site in &cb_inst_sites {
        let inst = ir.inst(site);
        for &(reg, rv) in &inst.reads {
            if matches!(reg, Reg::S(_)) || reg == Reg::Scc || is_explicit_read(inst, reg) {
                continue;
            }
            if !seen_old.insert(rv) {
                continue;
            }
            let in_skipped_loop = ir
                .def_inst
                .get(&rv)
                .is_some_and(|s| loop_blocks.contains(&s.0) && !cb_site_set.contains(s))
                || ir.def_phi.get(&rv).is_some_and(|&(pb, _)| {
                    loop_blocks.contains(&pb)
                        && (!cb_block_set.contains(&pb)
                            || matches!(cb_kind, CallbackKind::Inline { .. }))
                });
            if in_skipped_loop {
                dead_old_dsts.push(rv);
            }
        }
    }

    let mut cand_flags_set: HashSet<Value> = HashSet::new();
    for root in flags_vals_roots {
        cand_flags_set.extend(expand_forward_in_loop(ir, root, header, loop_blocks));
    }

    // Collect read-only in-loop PHIs/copies (e.g. Template B `inner_header` PHIs)
    // explicitly read inside the callback so they resolve to their outer `header`
    // PHI or pre-loop value when `cb_body` is lowered!
    // Exclude values already explicitly bound as candidate/committed/flags inputs
    // so we never falsely seed dead pre-loop scratch values into other queries!
    let mut already_bound: HashSet<Value> = HashSet::new();
    already_bound.insert(v_t);
    already_bound.insert(inv_d);
    already_bound.insert(tmax_old);
    for v in [
        cand_u,
        cand_v,
        cand_ff,
        committed_tri_old,
        committed_inst_old,
        committed_u_old,
        committed_v_old,
        committed_ff_old,
        tmax_phi,
        hit_tri_phi,
        hit_inst_phi,
        hit_u_phi,
        hit_v_phi,
        hit_ff_phi,
        flags_phi,
    ]
    .into_iter()
    .flatten()
    {
        already_bound.insert(v);
    }
    already_bound.extend(leaf.cur_tri_vals.iter().copied());
    already_bound.extend(leaf.cur_inst_vals.iter().copied());
    already_bound.extend(cand_flags_set.iter().copied());

    let mut forwarded_in_loop_vals = Vec::new();
    let mut seen_fwd = HashSet::new();
    for &site in &cb_inst_sites {
        let inst = ir.inst(site);
        for &(reg, rv) in &inst.reads {
            if matches!(reg, Reg::S(c) if c == EXEC || c == EXEC + 1)
                || reg == Reg::Scc
                || !is_explicit_read(inst, reg)
                || st.masks.contains_key(&rv)
                || st.highs.contains_key(&rv)
                || already_bound.contains(&rv)
            {
                continue;
            }
            if !seen_fwd.insert(rv) {
                continue;
            }
            // Only forward non-header PHIs in `loop_blocks \ cb_blocks` (Template B `inner_header` PHIs).
            let is_inner_phi = ir.def_phi.get(&rv).is_some_and(|&(pb, _)| {
                loop_blocks.contains(&pb)
                    && pb != header
                    && (!cb_block_set.contains(&pb)
                        || matches!(cb_kind, CallbackKind::Inline { .. }))
            });
            if !is_inner_phi {
                continue;
            }
            if let Some((src_v, _)) = ir.trace_ray_input(rv, header, loop_blocks)
                && src_v != rv
                && !already_bound.contains(&src_v)
            {
                forwarded_in_loop_vals.push((rv, src_v));
            }
        }
    }

    let cand_flags: Vec<Value> = cand_flags_set.into_iter().collect();
    let callback = Callback {
        kind: cb_kind,
        cand_t: v_t,
        cand_inv_d: Some(inv_d),
        cand_u,
        cand_v,
        cand_ff,
        cand_tris: leaf.cur_tri_vals.iter().copied().collect(),
        cand_insts: leaf.cur_inst_vals.iter().copied().collect(),
        cand_flags,
        committed_t_old: tmax_old,
        committed_tri_old,
        committed_inst_old,
        committed_u_old,
        committed_v_old,
        committed_ff_old,
        committed_u_hp,
        committed_v_hp,
        committed_ff_hp,
        commit_decision,
        abort_on_commit,
        prebound_lanes,
        prebound_mask_phis,
        dead_old_dsts,
        forwarded_in_loop_vals,
    };

    let mut hit_and_cb_blocks = HashSet::from([tri_block, search_blk, tri_merge_block]);
    if let Some(ab) = tri_accept_block {
        hit_and_cb_blocks.insert(ab);
    }
    hit_and_cb_blocks.extend(cb_block_set.iter().copied());

    Ok(TriHitInfo {
        tmin,
        accept_first_hit: opaque_sets_state_zero,
        cull_non_opaque: false,
        cull_opaque: false,
        hit_tri_phi,
        hit_inst_phi,
        hit_u_phi,
        hit_v_phi,
        hit_ff_phi,
        callback: Some(callback),
        flags_phi,
        hit_and_cb_blocks,
    })
}

/// Evaluates the known truth value of a pre-callback comparison in the
/// triangle-hit setup block when execution enters a non-opaque candidate callback.
fn eval_pre_callback_lane_bit(
    ir: &IrIndex<'_>,
    site: Site,
    inv_d: Value,
    v_t: Value,
    tmax_phi: Option<Value>,
    header: usize,
    loop_blocks: &HashSet<usize>,
) -> PreboundLane {
    let inst = ir.inst(site);
    let name = inst.name();
    let Fields::Valu(v) = &inst.fields else {
        return PreboundLane::Const(true);
    };
    let s0 = v.src.first().and_then(|o| read_op(inst, o));
    let s1 = v.src.get(1).and_then(|o| read_op(inst, o));
    let c0 = v.src.first().and_then(const_u32);
    let c1 = v.src.get(1).and_then(const_u32);
    let is_tmax_val =
        |x: Value| tmax_phi.is_some() && ir.trace_to_header_phi(x, header, loop_blocks) == tmax_phi;
    match name {
        // Front-face comparison `0 < inv_d` computed before non-opaque branch!
        "v_cmp_lt_f32" if c0 == Some(0) && s1 == Some(inv_d) => PreboundLane::CandFrontFace,
        // `v_cmpx_eq_u32 exec, 3, v_state`, `v_cmpx_gt_u32 exec, 4, v_kind`,
        // `v_cmpx_ne_u32 exec, 1, v_opaque`, `v_cmp_ne_u32 0, cur_tri/cur_inst` -> TRUE!
        "v_cmpx_eq_u32" | "v_cmpx_gt_u32" | "v_cmpx_ne_u32" | "v_cmp_ne_u32" => {
            PreboundLane::Const(true)
        }
        // `-1 < cull_prod` (not culled) -> TRUE!
        "v_cmp_lt_i32" if c0 == Some(u32::MAX) => PreboundLane::Const(true),
        // `cull_prod >= 0` (not culled) -> TRUE!
        "v_cmp_ge_i32" if c1 == Some(0) => PreboundLane::Const(true),
        // `0 > cull_prod` (culled) -> FALSE!
        "v_cmp_gt_i32" => PreboundLane::Const(false),
        // `0 > t` -> FALSE; `tmax > t` -> TRUE!
        "v_cmp_gt_f32" => {
            if c0 == Some(0) && s1 == Some(v_t) {
                PreboundLane::Const(false)
            } else {
                PreboundLane::Const(true)
            }
        }
        // `0 <= t` -> TRUE; `tmax <= t` -> FALSE!
        "v_cmp_le_f32" => {
            if c0 == Some(0) && s1 == Some(v_t) {
                PreboundLane::Const(true)
            } else {
                PreboundLane::Const(false)
            }
        }
        // `t < tmin` -> FALSE; `t < tmax` -> TRUE!
        "v_cmp_lt_f32" => {
            if s0 == Some(v_t) && s1.is_some_and(is_tmax_val) {
                PreboundLane::Const(true)
            } else {
                PreboundLane::Const(false)
            }
        }
        // `t >= tmax` -> FALSE; `t >= tmin` -> TRUE!
        "v_cmp_ge_f32" => {
            if s0 == Some(v_t) && s1.is_some_and(is_tmax_val) {
                PreboundLane::Const(false)
            } else if c1 == Some(0) || s0 == Some(v_t) {
                PreboundLane::Const(true)
            } else {
                PreboundLane::Const(false)
            }
        }
        // Default: active lane guard -> true.
        _ => PreboundLane::Const(true),
    }
}

/// Checks whether `v_state_val` flows into the loop latch's `v_cmp[x]_ne_u32 ..., 3, v_state`.
fn feeds_latch_state_check(ir: &IrIndex<'_>, start: Value, loop_blocks: &HashSet<usize>) -> bool {
    let mut seen = HashSet::new();
    let mut work = vec![start];
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        if let Some(uses) = ir.inst_uses.get(&v) {
            for &u in uses {
                if !loop_blocks.contains(&u.0) {
                    continue;
                }
                let ui = ir.inst(u);
                if matches!(ui.name(), "v_cmpx_ne_u32" | "v_cmp_ne_u32")
                    && matches!(&ui.fields, Fields::Valu(val) if val.src.len() >= 2 && const_u32(&val.src[0]) == Some(3))
                {
                    return true;
                }
                if matches!(ui.name(), "v_mov_b32" | "v_cndmask_b32")
                    && let Some(w) = primary_write(ui)
                {
                    work.push(w);
                }
            }
        }
        if let Some(puses) = ir.phi_uses.get(&v) {
            for &(pb, pi) in puses {
                if loop_blocks.contains(&pb) {
                    work.push(ir.p.blocks[pb].phis[pi].value);
                }
            }
        }
    }
    false
}

/// Follows a written value forward inside `loop_blocks` through PHIs and moves
/// to see which `header` PHI it updates on the back-edge.
pub(super) fn find_updated_header_phi(
    ir: &IrIndex<'_>,
    start: Value,
    header: usize,
    loop_blocks: &HashSet<usize>,
) -> Option<Value> {
    let mut seen = HashSet::new();
    let mut work = vec![start];
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        if let Some(puses) = ir.phi_uses.get(&v) {
            for &(pb, pi) in puses {
                if pb == header {
                    return Some(ir.p.blocks[pb].phis[pi].value);
                }
                if loop_blocks.contains(&pb) {
                    work.push(ir.p.blocks[pb].phis[pi].value);
                }
            }
        }
        if let Some(uses) = ir.inst_uses.get(&v) {
            for &u in uses {
                if !loop_blocks.contains(&u.0) {
                    continue;
                }
                let ui = ir.inst(u);
                if matches!(ui.name(), "v_mov_b32" | "v_cndmask_b32")
                    && let Some(w) = primary_write(ui)
                {
                    work.push(w);
                }
            }
        }
    }
    None
}

/// Extracts the non-opaque candidate callback region starting after
/// `v_cmpx_ne_u32 exec..., 1, v_opaque` at `(search_blk, ni)`.
fn extract_callback_region(
    p: &Program,
    st: &crate::structure::Structured,
    ir: &IrIndex<'_>,
    search_blk: usize,
    ni: usize,
    loop_blocks: &HashSet<usize>,
) -> Result<(CallbackKind, usize, Vec<Site>), String> {
    let blk = &p.blocks[search_blk];
    // Case 1: Branched callback (`ni + 1` is the block's `s_cbranch_execz` terminator).
    if ni + 2 == blk.insts.len() && blk.insts[ni + 1].name() == "s_cbranch_execz" {
        let LaneExit::Branch {
            taken, not_taken, ..
        } = st.exits[search_blk]
        else {
            return Err("non-opaque branch exit is not LaneExit::Branch".to_owned());
        };
        // In `s_cbranch_execz label_merge`, `taken` is `tri_commit_merge` (when
        // opaque/execz -> skip callback), and `not_taken` is `callback_entry`!
        // Note: `structure.rs` reverses `taken`/`not_taken` if needed, so check
        // `p.blocks[search_blk].exit` directly!
        let crate::ir::Exit::Branch {
            taken: raw_taken,
            not_taken: raw_not_taken,
        } = blk.exit
        else {
            return Err("raw exit of non-opaque block is not Branch".to_owned());
        };
        let _ = (taken, not_taken);
        let merge_block = raw_taken;
        let cb_entry = raw_not_taken;
        if !loop_blocks.contains(&cb_entry) || !loop_blocks.contains(&merge_block) {
            return Err("callback entry or merge outside loop".to_owned());
        }
        // BFS from `cb_entry` stopping at `merge_block`.
        let mut cb_set = HashSet::new();
        let mut work = vec![cb_entry];
        while let Some(b) = work.pop() {
            if b == merge_block || !cb_set.insert(b) {
                continue;
            }
            if !loop_blocks.contains(&b) {
                return Err(format!("callback block B{b} escapes loop"));
            }
            match st.exits[b] {
                LaneExit::Jump(t) => work.push(t),
                LaneExit::Branch {
                    taken: t,
                    not_taken: f,
                    ..
                } => {
                    work.push(t);
                    work.push(f);
                }
                _ => return Err(format!("callback block B{b} has unsupported exit")),
            }
        }
        let mut blocks: Vec<usize> = cb_set.into_iter().collect();
        blocks.sort_by_key(|&b| ir.rpo[b]);
        let mut sites = Vec::new();
        for &b in &blocks {
            for i in 0..p.blocks[b].insts.len() {
                sites.push((b, i));
            }
        }
        return Ok((
            CallbackKind::Blocks {
                blocks,
                merge_block,
            },
            merge_block,
            sites,
        ));
    }

    // Case 1b: `without_execz_skips` (wave64->wave32 lowering) removed
    // `s_cbranch_execz` after `v_cmpx_ne_u32`, turning `Branch` into `Jump(cb_entry)`.
    // Trace forward from `cb_entry` until the block that restores `EXEC` from the
    // SGPR saved before `v_cmpx_ne_u32` (e.g. `s_mov_b64 s[56:57], exec`).
    if ni + 1 == blk.insts.len()
        && let crate::ir::Exit::Jump(cb_entry) = blk.exit
        && loop_blocks.contains(&cb_entry)
    {
        let saved_reg = blk.insts[..ni].iter().rev().find_map(|ins| {
            if matches!(
                ins.name(),
                "s_mov_b32" | "s_mov_b64" | "s_and_saveexec_b32" | "s_and_saveexec_b64"
            ) && ins.reads.iter().any(|&(r, _)| r == Reg::S(EXEC))
            {
                ins.writes.iter().find_map(|&(r, _)| match r {
                    Reg::S(sr) if sr != EXEC && sr != EXEC + 1 => Some(sr),
                    _ => None,
                })
            } else {
                None
            }
        });
        if let Some(saved_sr) = saved_reg {
            let is_restore_block = |b: usize| -> bool {
                p.blocks[b].insts.iter().any(|ins| {
                    matches!(ins.name(), "s_mov_b32" | "s_mov_b64")
                        && ins.writes.iter().any(|&(r, _)| r == Reg::S(EXEC))
                        && ins.reads.iter().any(|&(r, _)| r == Reg::S(saved_sr))
                })
            };
            let mut merge_found: Option<usize> = None;
            let mut cb_set = HashSet::new();
            let mut work = vec![cb_entry];
            let mut ok = true;
            while let Some(b) = work.pop() {
                if !loop_blocks.contains(&b) {
                    ok = false;
                    break;
                }
                if is_restore_block(b) {
                    match merge_found {
                        None => merge_found = Some(b),
                        Some(prev) if prev == b => {}
                        Some(_) => {
                            ok = false;
                            break;
                        }
                    }
                    continue;
                }
                if !cb_set.insert(b) {
                    continue;
                }
                match st.exits[b] {
                    LaneExit::Jump(t) => work.push(t),
                    LaneExit::Branch {
                        taken: t,
                        not_taken: f,
                        ..
                    } => {
                        work.push(t);
                        work.push(f);
                    }
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok
                && let Some(merge_block) = merge_found
                && !cb_set.is_empty()
            {
                let mut blocks: Vec<usize> = cb_set.into_iter().collect();
                blocks.sort_by_key(|&b| ir.rpo[b]);
                let mut sites = Vec::new();
                for &b in &blocks {
                    for i in 0..p.blocks[b].insts.len() {
                        sites.push((b, i));
                    }
                }
                return Ok((
                    CallbackKind::Blocks {
                        blocks,
                        merge_block,
                    },
                    merge_block,
                    sites,
                ));
            }
        }
    }

    // Case 2: Inline predicated callback inside `search_blk` up to the matching
    // `s_mov_b32/b64 exec, saved`!
    let end = (ni + 1..blk.insts.len())
        .find(|&i| {
            let inst = &blk.insts[i];
            matches!(inst.name(), "s_mov_b32" | "s_mov_b64")
                && inst.writes.iter().any(|&(r, _)| r == Reg::S(EXEC))
        })
        .ok_or("cannot find exec restore ending inline non-opaque callback")?;
    let sites: Vec<Site> = (ni + 1..end).map(|i| (search_blk, i)).collect();
    Ok((
        CallbackKind::Inline {
            block: search_blk,
            start: ni + 1,
            end,
        },
        search_blk,
        sites,
    ))
}

pub(super) fn callback_sites(p: &Program, cb: &Callback) -> Vec<Site> {
    match &cb.kind {
        CallbackKind::Blocks { blocks, .. } => blocks
            .iter()
            .flat_map(|&b| (0..p.blocks[b].insts.len()).map(move |i| (b, i)))
            .collect(),
        CallbackKind::Inline { block, start, end } => (*start..*end).map(|i| (*block, i)).collect(),
    }
}
