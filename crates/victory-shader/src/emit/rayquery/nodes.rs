//! The node fetches of a traversal loop: the leaf's dwords, and the instance block that reads the
//! instance mask and the ray's cull and opacity flags.

use super::*;

// ---------------------------------------------------------------------------
// Step 5: Leaf / Instance Fetch Block
// ---------------------------------------------------------------------------

pub(super) struct LeafFetchInfo {
    /// `inst_dwords[0]` plus any forward PHIs/copies inside `loop_blocks` (not crossing `header`).
    pub(super) dw0_vals: HashSet<Value>,
    /// `cur_inst` VGPR/SGPR plus forward PHIs/copies inside `loop_blocks`.
    pub(super) cur_inst_vals: HashSet<Value>,
    /// `cur_tri` VGPR written when `kind != 6` plus forward PHIs/copies inside `loop_blocks`.
    pub(super) cur_tri_vals: HashSet<Value>,
    /// Triangle dword 12 (`tri_dw12`, loaded via `global_load_dword [tri+48]`), if separate from `dw0_vals`.
    pub(super) tri_dw12_vals: HashSet<Value>,
}

/// Expands `root` forward through `v_mov_b32`, `s_mov_b32`, and PHIs inside `loop_blocks`
/// (stopping before `header` PHIs so we don't wrap around the back-edge).
pub(super) fn expand_forward_in_loop(
    ir: &IrIndex<'_>,
    root: Value,
    header: usize,
    loop_blocks: &HashSet<usize>,
) -> HashSet<Value> {
    let mut set = HashSet::from([root]);
    let mut work = vec![root];
    while let Some(v) = work.pop() {
        if let Some(uses) = ir.inst_uses.get(&v) {
            for &u in uses {
                if !loop_blocks.contains(&u.0) {
                    continue;
                }
                let ui = ir.inst(u);
                let is_mov = match (ui.name(), &ui.fields) {
                    ("v_mov_b32", Fields::Valu(val)) if val.src.len() == 1 => {
                        read_op(ui, &val.src[0]) == Some(v)
                    }
                    ("s_mov_b32", Fields::Sop { src, .. }) if src.len() == 1 => {
                        read_op(ui, &src[0]) == Some(v)
                    }
                    _ => false,
                };
                if is_mov
                    && let Some(w) = primary_write(ui)
                    && set.insert(w)
                {
                    work.push(w);
                }
            }
        }
        if let Some(puses) = ir.phi_uses.get(&v) {
            for &(pb, pi) in puses {
                if pb != header && loop_blocks.contains(&pb) {
                    let pv = ir.p.blocks[pb].phis[pi].value;
                    if set.insert(pv) {
                        work.push(pv);
                    }
                }
            }
        }
    }
    set
}

pub(super) fn find_leaf_fetch_info_bvh32(
    ir: &IrIndex<'_>,
    inner_bvh: Site,
    inner_v_node: Value,
    s_node_phi: Value,
    outer_header: usize,
    outer_blocks: &HashSet<usize>,
    inner_blocks: &HashSet<usize>,
) -> Result<LeafFetchInfo, String> {
    // 1. Collect outer instance `s_load_dwordx4` dword 0 values in `outer_blocks \ inner_blocks`
    //    (skipping the transform-matrix loads at offsets 0x40/0x50/0x60!).
    let mut dw0_vals = HashSet::new();
    for &b in outer_blocks {
        if inner_blocks.contains(&b) {
            continue;
        }
        for inst in &ir.p.blocks[b].insts {
            if inst.name() == "s_load_dwordx4"
                && let Fields::Smem {
                    data: Some(Operand::Scalar { code, .. }),
                    soffset,
                    offset,
                    ..
                } = &inst.fields
                && *offset == 0
                && const_u32(soffset) == Some(0)
                && let Some(d0) = inst.write(Reg::S(*code))
            {
                dw0_vals.extend(expand_forward_in_loop(ir, d0, outer_header, outer_blocks));
            }
        }
    }
    if dw0_vals.is_empty() {
        return Err("no outer s_load_dwordx4 instance fetch in bvh32 loop".to_owned());
    }

    // 2. Collect `cur_inst_vals` from scalar `s_node_phi`!
    let cur_inst_vals = expand_forward_in_loop(ir, s_node_phi, outer_header, outer_blocks);

    // 3. Inside `inner_blocks` (dominated by `inner_bvh.0`), find the `global_load_dword`
    //    fetching `[tri_node + 48]` and its companion `v_mov_b32 v_cur_tri, inner_v_node`!
    let mut cur_tri_val = None;
    let mut tri_dw12_val = None;
    for &b in inner_blocks {
        if !ir.dominates(inner_bvh.0, b) {
            continue;
        }
        let blk = &ir.p.blocks[b];
        let mut blk_has_tri_load = false;
        for inst in &blk.insts {
            if inst.name() == "global_load_dword"
                && let Fields::Flat {
                    addr: Some(addr_op),
                    ..
                } = &inst.fields
                && let Some(alo) = read_op_word(inst, addr_op, 0)
            {
                let (_, off) = strip_const_byte_offset(ir, alo, 0);
                if off == 48 {
                    blk_has_tri_load = true;
                    tri_dw12_val = primary_write(inst);
                }
            }
        }
        if blk_has_tri_load {
            for inst in &blk.insts {
                if inst.name() == "v_mov_b32"
                    && let Fields::Valu(v) = &inst.fields
                    && v.src.len() == 1
                    && read_op(inst, &v.src[0]) == Some(inner_v_node)
                {
                    cur_tri_val = primary_write(inst);
                    break;
                }
            }
            if cur_tri_val.is_some() {
                break;
            }
        }
    }
    let cur_tri_val =
        cur_tri_val.ok_or("cannot find inner bvh32 cur_tri copy beside [tri+48] load")?;
    let cur_tri_vals = expand_forward_in_loop(ir, cur_tri_val, outer_header, outer_blocks);
    let tri_dw12_vals = tri_dw12_val
        .map(|v| expand_forward_in_loop(ir, v, outer_header, outer_blocks))
        .unwrap_or_default();

    Ok(LeafFetchInfo {
        dw0_vals,
        cur_inst_vals,
        cur_tri_vals,
        tri_dw12_vals,
    })
}

pub(super) fn find_leaf_fetch_info(
    ir: &IrIndex<'_>,
    bvh_site: Site,
    header: usize,
    loop_blocks: &HashSet<usize>,
) -> Result<LeafFetchInfo, String> {
    // Inside `loop_blocks`, dominated by `bvh_site.0`, find the single
    // `global_load_dwordx4` that loads 4 dwords at `node_addr | 48`.
    let mut found = None;
    for &b in loop_blocks {
        if !ir.dominates(bvh_site.0, b) {
            continue;
        }
        let block = &ir.p.blocks[b];
        for (i, inst) in block.insts.iter().enumerate() {
            if inst.name() == "global_load_dwordx4" {
                if found.is_some() {
                    return Err("multiple global_load_dwordx4 inside BVH loop".to_owned());
                }
                found = Some((b, i));
            }
        }
    }
    let load_site = found.ok_or("no global_load_dwordx4 leaf/instance fetch in BVH loop")?;
    let load_inst = ir.inst(load_site);
    let Fields::Flat {
        dst: Some(Operand::Vector { reg, .. }),
        ..
    } = load_inst.fields
    else {
        return Err("leaf global_load_dwordx4 has non-vector dst".to_owned());
    };
    let inst_dwords: [Value; 4] = [0, 1, 2, 3]
        .map(|k| {
            load_inst
                .write(Reg::V(reg + k))
                .ok_or("missing dwordx4 dst")
        })
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .map_err(|s| s.to_owned())?
        .try_into()
        .unwrap();

    // In the same block as `load_site`, find `v_cmp_eq_u32 is_inst, 6, v_kind`
    // and the two `v_cndmask_b32` writing `cur_inst` (when true) and `cur_tri` (when false)!
    let blk = &ir.p.blocks[load_site.0];
    let mut is_inst_mask = None;
    let mut cur_node_val = None;
    for inst in &blk.insts {
        if inst.name() == "v_lshrrev_b32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 2
            && const_u32(&v.src[0]) == Some(3)
        {
            cur_node_val = read_op(inst, &v.src[1]);
        }
        if inst.name() == "v_cmp_eq_u32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 2
            && (const_u32(&v.src[0]) == Some(6) || const_u32(&v.src[1]) == Some(6))
        {
            is_inst_mask = primary_write(inst);
        }
    }
    let is_inst_mask =
        is_inst_mask.ok_or("cannot find v_cmp_eq_u32(..., 6, kind) in leaf fetch block")?;
    let cur_node_val = cur_node_val.ok_or("cannot find cur_node in leaf fetch block")?;

    let mut cur_inst_val = None;
    let mut cur_tri_val = None;
    for inst in &blk.insts {
        if inst.name() == "v_cndmask_b32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 3
            && read_op(inst, &v.src[2]) == Some(is_inst_mask)
        {
            let s0 = read_op(inst, &v.src[0]);
            let s1 = read_op(inst, &v.src[1]);
            if s1 == Some(cur_node_val) {
                cur_inst_val = primary_write(inst);
            } else if s0 == Some(cur_node_val) {
                cur_tri_val = primary_write(inst);
            }
        }
    }
    let cur_inst_val = cur_inst_val.ok_or("cannot find cur_inst cndmask in leaf fetch block")?;
    let cur_tri_val = cur_tri_val.ok_or("cannot find cur_tri cndmask in leaf fetch block")?;
    let dw0_vals = expand_forward_in_loop(ir, inst_dwords[0], header, loop_blocks);
    let cur_inst_vals = expand_forward_in_loop(ir, cur_inst_val, header, loop_blocks);
    let cur_tri_vals = expand_forward_in_loop(ir, cur_tri_val, header, loop_blocks);

    Ok(LeafFetchInfo {
        tri_dw12_vals: dw0_vals.clone(),
        dw0_vals,
        cur_inst_vals,
        cur_tri_vals,
    })
}

// ---------------------------------------------------------------------------
// Step 6: Instance Block (`kind == 6`): Mask & Cull/Opacity Flags
// ---------------------------------------------------------------------------

pub(super) struct InstanceBlockInfo {
    pub(super) mask: InstanceMask,
    /// `RAY_FLAG_CULL_BACK_FACING_TRIANGLES` / `CULL_FRONT` / `NONE`.
    pub(super) cull_flags: u32,
    /// `RAY_FLAG_FORCE_OPAQUE` / `FORCE_NON_OPAQUE` / `NONE`.
    pub(super) opacity_flags: u32,
    /// Optional dynamic `RAY_FLAG_*` register passed directly to `TraceRayInline`.
    pub(super) dyn_ray_flags: Option<Value>,
    /// The `v_flags` value updated by `v_bfi_b32 ..., 60, ...` (or its final `v_bfi_b32 ..., 0xffffff80, ...`).
    pub(super) flags_bfi_val: Value,
}

pub(super) fn find_instance_block_info(
    ir: &IrIndex<'_>,
    leaf: &LeafFetchInfo,
    loop_blocks: &HashSet<usize>,
) -> Result<InstanceBlockInfo, String> {
    // 6a. Extract instance mask from uses of `leaf.inst_dwords[0]` (offset 48:
    //     bits[23:0]=InstanceID, bits[31:24]=InstanceMask) inside `loop_blocks`.
    //     NOTE: in the triangle block `inst_dwords[0]` is ALSO used as tri_dw12
    //     (`v_lshrrev_b32 ..., 7, inst_dw0` and `v_and_or_b32 ..., inst_dw0, 1, ...`),
    //     so filter specifically for mask tests on bits 24..31!
    let mut mask = None;
    'mask_search: for &dw0 in &leaf.dw0_vals {
        let Some(uses) = ir.inst_uses.get(&dw0) else {
            continue;
        };
        for &u in uses {
            if !loop_blocks.contains(&u.0) {
                continue;
            }
            let inst = ir.inst(u);
            let Fields::Valu(v) = &inst.fields else {
                continue;
            };
            match inst.name() {
                "v_lshrrev_b32" if v.src.len() >= 2 => {
                    if let Some(shift) = const_u32(&v.src[0])
                        && (24..=31).contains(&shift)
                        && read_op(inst, &v.src[1]) == Some(dw0)
                    {
                        mask = Some(InstanceMask::Const(1u8 << (shift - 24)));
                        break 'mask_search;
                    }
                }
                "v_and_b32" if v.src.len() >= 2 => {
                    let other = if read_op(inst, &v.src[0]) == Some(dw0) {
                        &v.src[1]
                    } else if read_op(inst, &v.src[1]) == Some(dw0) {
                        &v.src[0]
                    } else {
                        continue;
                    };
                    let imm_opt = const_u32(other)
                        .or_else(|| read_op(inst, other).and_then(|x| ir.const_val(x)));
                    if let Some(imm) = imm_opt {
                        if imm != 0 && (imm & 0x00ff_ffff) == 0 {
                            mask = Some(InstanceMask::Const((imm >> 24) as u8));
                            break 'mask_search;
                        }
                    } else if let Some(sv) = read_op(inst, other) {
                        // Dynamic mask: check if `sv = raw_mask << 24`!
                        if let Some(&shl_site) = ir.def_inst.get(&sv) {
                            let shl_inst = ir.inst(shl_site);
                            let shifted = match (shl_inst.name(), &shl_inst.fields) {
                                ("s_lshl_b32", Fields::Sop { src, .. })
                                    if src.len() >= 2 && const_u32(&src[1]) == Some(24) =>
                                {
                                    read_op(shl_inst, &src[0])
                                }
                                ("v_lshlrev_b32", Fields::Valu(sv2))
                                    if sv2.src.len() >= 2 && const_u32(&sv2.src[0]) == Some(24) =>
                                {
                                    read_op(shl_inst, &sv2.src[1])
                                }
                                _ => None,
                            };
                            if let Some(raw) = shifted
                                && !ir
                                    .def_block
                                    .get(&raw)
                                    .is_some_and(|b| loop_blocks.contains(b))
                            {
                                mask = Some(InstanceMask::Value(raw));
                                break 'mask_search;
                            }
                        }
                        if !ir
                            .def_block
                            .get(&sv)
                            .is_some_and(|b| loop_blocks.contains(b))
                        {
                            mask = Some(InstanceMask::ValueShr24(sv));
                            break 'mask_search;
                        }
                    }
                }
                "v_cmp_lt_u32" if v.src.len() >= 2 => {
                    // `K < dw0` where `K + 1 == 1 << N` (24 <= N <= 31), e.g. `0x00ffffff` -> 0xFF, `0x3fffffff` -> 0xC0!
                    if let Some(k) = const_u32(&v.src[0])
                        && read_op(inst, &v.src[1]) == Some(dw0)
                        && k >= 0x00ff_ffff
                        && k.wrapping_add(1).is_power_of_two()
                    {
                        let m = ((!k) >> 24) as u8;
                        if m != 0 {
                            mask = Some(InstanceMask::Const(m));
                            break 'mask_search;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let mask = mask.ok_or("cannot determine instance mask in kind==6 block")?;
    let (cull_flags, opacity_flags, dyn_ray_flags, flags_bfi_val) =
        extract_cull_opacity_from_bfi60(ir, loop_blocks)?;

    Ok(InstanceBlockInfo {
        mask,
        cull_flags,
        opacity_flags,
        dyn_ray_flags,
        flags_bfi_val,
    })
}

/// Template B (`bvh32`) scalar instance mask extraction (in `outer_blocks \ inner_blocks`)
/// plus shared `v_bfi_b32(..., 60, ...)` cull & opacity extraction.
pub(super) fn find_instance_block_info_bvh32(
    ir: &IrIndex<'_>,
    leaf: &LeafFetchInfo,
    outer_blocks: &HashSet<usize>,
    inner_blocks: &HashSet<usize>,
) -> Result<InstanceBlockInfo, String> {
    let mut mask = None;
    'mask_search: for &dw0 in &leaf.dw0_vals {
        let Some(uses) = ir.inst_uses.get(&dw0) else {
            continue;
        };
        for &u in uses {
            if !outer_blocks.contains(&u.0) || inner_blocks.contains(&u.0) {
                continue;
            }
            let inst = ir.inst(u);
            let Fields::Sop { src, .. } = &inst.fields else {
                continue;
            };
            match inst.name() {
                "s_and_b32" if src.len() >= 2 => {
                    let other = if read_op(inst, &src[0]) == Some(dw0) {
                        &src[1]
                    } else if read_op(inst, &src[1]) == Some(dw0) {
                        &src[0]
                    } else {
                        continue;
                    };
                    let imm_opt = const_u32(other)
                        .or_else(|| read_op(inst, other).and_then(|x| ir.const_val(x)));
                    if let Some(imm) = imm_opt {
                        if imm != 0 && (imm & 0x00ff_ffff) == 0 {
                            mask = Some(InstanceMask::Const((imm >> 24) as u8));
                            break 'mask_search;
                        }
                    } else if let Some(sv) = read_op(inst, other) {
                        if let Some(&shl_site) = ir.def_inst.get(&sv) {
                            let shl_inst = ir.inst(shl_site);
                            if shl_inst.name() == "s_lshl_b32"
                                && let Fields::Sop { src: ss, .. } = &shl_inst.fields
                                && ss.len() >= 2
                                && const_u32(&ss[1]) == Some(24)
                                && let Some(raw) = read_op(shl_inst, &ss[0])
                                && !ir
                                    .def_block
                                    .get(&raw)
                                    .is_some_and(|b| outer_blocks.contains(b))
                            {
                                mask = Some(InstanceMask::Value(raw));
                                break 'mask_search;
                            }
                        }
                        if !ir
                            .def_block
                            .get(&sv)
                            .is_some_and(|b| outer_blocks.contains(b))
                        {
                            mask = Some(InstanceMask::ValueShr24(sv));
                            break 'mask_search;
                        }
                    }
                }
                // `s_cmp_lt_i32 dw0, 0` / `s_cmp_ge_i32 dw0, 0` / `s_cmp_gt_i32 0, dw0` -> bit 31 (`0x80`)!
                "s_cmp_lt_i32" | "s_cmp_ge_i32"
                    if src.len() >= 2
                        && read_op(inst, &src[0]) == Some(dw0)
                        && const_u32(&src[1]) == Some(0) =>
                {
                    mask = Some(InstanceMask::Const(0x80));
                    break 'mask_search;
                }
                "s_cmp_gt_i32" | "s_cmp_le_i32"
                    if src.len() >= 2
                        && const_u32(&src[0]) == Some(0)
                        && read_op(inst, &src[1]) == Some(dw0) =>
                {
                    mask = Some(InstanceMask::Const(0x80));
                    break 'mask_search;
                }
                // `s_lshr_b32 dst, dw0, shift` where `shift in 24..=31` (e.g. `s_lshr_b32 s0, s0, 30; s_and_b32 s0, 1, s0`)!
                "s_lshr_b32"
                    if src.len() >= 2
                        && read_op(inst, &src[0]) == Some(dw0)
                        && const_u32(&src[1]).is_some_and(|s| (24..=31).contains(&s)) =>
                {
                    let shift = const_u32(&src[1]).unwrap();
                    let mut m = 1u32 << (shift - 24);
                    // Check if shifted value is masked by a multi-bit constant (e.g. `s_and_b32 ..., k`)!
                    if let Some(w) = primary_write(inst)
                        && let Some(wuses) = ir.inst_uses.get(&w)
                    {
                        for &wu in wuses {
                            let wui = ir.inst(wu);
                            if wui.name() == "s_and_b32"
                                && let Fields::Sop { src: ws, .. } = &wui.fields
                                && ws.len() >= 2
                                && let Some(k) = const_u32(&ws[0]).or_else(|| const_u32(&ws[1]))
                            {
                                m = (k << (shift - 24)) & 0xff;
                                break;
                            }
                        }
                    }
                    if m != 0 {
                        mask = Some(InstanceMask::Const(m as u8));
                        break 'mask_search;
                    }
                }
                "s_bfe_u32" if src.len() >= 2 && read_op(inst, &src[0]) == Some(dw0) => {
                    if let Some(imm) = const_u32(&src[1]) {
                        let off = imm & 0x1f;
                        let width = (imm >> 16) & 0x7f;
                        if off >= 24 && (1..=8).contains(&width) {
                            let m = (((1u32 << width) - 1) << (off - 24)) & 0xff;
                            if m != 0 {
                                mask = Some(InstanceMask::Const(m as u8));
                                break 'mask_search;
                            }
                        }
                    }
                }
                "s_bitcmp1_b32" if src.len() >= 2 && read_op(inst, &src[0]) == Some(dw0) => {
                    if let Some(bit) = const_u32(&src[1])
                        && (24..=31).contains(&bit)
                    {
                        mask = Some(InstanceMask::Const(1u8 << (bit - 24)));
                        break 'mask_search;
                    }
                }
                "s_cmp_lt_u32" if src.len() >= 2 && read_op(inst, &src[1]) == Some(dw0) => {
                    let k_opt = const_u32(&src[0])
                        .or_else(|| read_op(inst, &src[0]).and_then(|x| ir.const_val(x)));
                    if let Some(k) = k_opt
                        && k >= 0x00ff_ffff
                        && k.wrapping_add(1).is_power_of_two()
                    {
                        let m = ((!k) >> 24) as u8;
                        if m != 0 {
                            mask = Some(InstanceMask::Const(m));
                            break 'mask_search;
                        }
                    }
                }
                "s_cmp_gt_u32" if src.len() >= 2 && read_op(inst, &src[0]) == Some(dw0) => {
                    let k_opt = const_u32(&src[1])
                        .or_else(|| read_op(inst, &src[1]).and_then(|x| ir.const_val(x)));
                    if let Some(k) = k_opt
                        && k >= 0x00ff_ffff
                        && k.wrapping_add(1).is_power_of_two()
                    {
                        let m = ((!k) >> 24) as u8;
                        if m != 0 {
                            mask = Some(InstanceMask::Const(m));
                            break 'mask_search;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let mask = mask.ok_or("cannot determine scalar instance mask in bvh32 outer loop")?;
    let (cull_flags, opacity_flags, dyn_ray_flags, flags_bfi_val) =
        extract_cull_opacity_from_bfi60(ir, outer_blocks)?;

    Ok(InstanceBlockInfo {
        mask,
        cull_flags,
        opacity_flags,
        dyn_ray_flags,
        flags_bfi_val,
    })
}

/// Shared Step 6b: extracts cull & opacity flags (plus optional dynamic `RayFlags`)
/// from `v_bfi_b32 ..., 60, ...`.
fn extract_cull_opacity_from_bfi60(
    ir: &IrIndex<'_>,
    loop_blocks: &HashSet<usize>,
) -> Result<(u32, u32, Option<Value>, Value), String> {
    let mut bfi_site = None;
    for &b in loop_blocks {
        for (i, inst) in ir.p.blocks[b].insts.iter().enumerate() {
            if inst.name() == "v_bfi_b32"
                && let Fields::Valu(v) = &inst.fields
                && v.src.len() >= 3
                && const_u32(&v.src[0]) == Some(60)
            {
                bfi_site = Some((b, i));
                break;
            }
        }
    }
    let bfi_site = bfi_site.ok_or("cannot find v_bfi_b32(..., 60, ...) in instance block")?;
    let bfi_inst = ir.inst(bfi_site);
    let Fields::Valu(bfi_v) = &bfi_inst.fields else {
        unreachable!()
    };
    let flags_bfi_val = primary_write(bfi_inst).ok_or("missing bfi dst")?;
    let shl2_val = read_op(bfi_inst, &bfi_v.src[1]).ok_or("missing bfi src1")?;
    let shl2_site = *ir.def_inst.get(&shl2_val).ok_or("no def for bfi src1")?;
    let shl2_inst = ir.inst(shl2_site);
    if shl2_inst.name() != "v_lshlrev_b32" {
        return Err(format!(
            "expected v_lshlrev_b32 feeding bfi 60, got {}",
            shl2_inst.name()
        ));
    }
    let Fields::Valu(shl2_v) = &shl2_inst.fields else {
        unreachable!()
    };
    let packed_val = read_op(shl2_inst, &shl2_v.src[1]).ok_or("missing shl2 src1")?;
    let packed_site = *ir
        .def_inst
        .get(&packed_val)
        .ok_or("no def for packed flags")?;
    let packed_inst = ir.inst(packed_site);

    // `packed_inst` is `v_and_or_b32 dst, cull_val, 3, opacity_op`
    // OR `v_or_b32 dst, opacity_op, v_and_b32(3, cull_val)`.
    let (cull_val, opacity_op) = match (packed_inst.name(), &packed_inst.fields) {
        ("v_and_or_b32", Fields::Valu(v))
            if v.src.len() >= 3 && const_u32(&v.src[1]) == Some(3) =>
        {
            (
                read_op(packed_inst, &v.src[0]).ok_or("missing and_or src0")?,
                v.src[2],
            )
        }
        ("v_or_b32", Fields::Valu(v)) if v.src.len() >= 2 => {
            // Find which arm is `v_and_b32(..., 3, cull_val)`.
            let mut found = None;
            for (a, b) in [(0, 1), (1, 0)] {
                if let Some(av) = read_op(packed_inst, &v.src[a])
                    && let Some(&and_site) = ir.def_inst.get(&av)
                    && ir.inst(and_site).name() == "v_and_b32"
                    && let Fields::Valu(av2) = &ir.inst(and_site).fields
                    && av2.src.len() >= 2
                {
                    if const_u32(&av2.src[0]) == Some(3)
                        && let Some(cv) = read_op(ir.inst(and_site), &av2.src[1])
                    {
                        found = Some((cv, v.src[b]));
                    } else if const_u32(&av2.src[1]) == Some(3)
                        && let Some(cv) = read_op(ir.inst(and_site), &av2.src[0])
                    {
                        found = Some((cv, v.src[b]));
                    }
                }
            }
            found.ok_or("cannot parse v_or_b32 opacity/cull pattern")?
        }
        _ => {
            return Err(format!(
                "unexpected packed flags op: {}",
                packed_inst.name()
            ));
        }
    };

    let mut dyn_ray_flags = None;
    let opacity_flags = if let Some(c) = const_u32(&opacity_op) {
        match c {
            0 => ray_flag::NONE,
            4 => ray_flag::FORCE_OPAQUE,
            8 => ray_flag::FORCE_NON_OPAQUE,
            other => return Err(format!("unknown constant opacity bits {other}")),
        }
    } else {
        // Check if `opacity_op` comes from `v_cndmask_b32(inst_op, v_and_b32(12, v_lshlrev_b32(2, dyn_flags)), _)`
        // (dynamic `RayFlags` passed to `TraceRayInline`, e.g. `CS_RTShadowTrace32HQ`!).
        if let Some(ov) = read_op(packed_inst, &opacity_op)
            && let Some(&cm_site) = ir.def_inst.get(&ov)
            && ir.inst(cm_site).name() == "v_cndmask_b32"
            && let Fields::Valu(cm_v) = &ir.inst(cm_site).fields
            && cm_v.src.len() >= 2
        {
            for op in [&cm_v.src[0], &cm_v.src[1]] {
                if let Some(av) = read_op(ir.inst(cm_site), op)
                    && let Some(&asite) = ir.def_inst.get(&av)
                    && ir.inst(asite).name() == "v_and_b32"
                    && let Fields::Valu(av2) = &ir.inst(asite).fields
                    && av2.src.len() >= 2
                {
                    let inner = if const_u32(&av2.src[0]) == Some(12) {
                        read_op(ir.inst(asite), &av2.src[1])
                    } else if const_u32(&av2.src[1]) == Some(12) {
                        read_op(ir.inst(asite), &av2.src[0])
                    } else {
                        None
                    };
                    if let Some(shv) = inner
                        && let Some(&ssite) = ir.def_inst.get(&shv)
                        && ir.inst(ssite).name() == "v_lshlrev_b32"
                        && let Fields::Valu(sv2) = &ir.inst(ssite).fields
                        && sv2.src.len() >= 2
                        && const_u32(&sv2.src[0]) == Some(2)
                        && let Some(df) = read_op(ir.inst(ssite), &sv2.src[1])
                        && !ir
                            .def_block
                            .get(&df)
                            .is_some_and(|b| loop_blocks.contains(b))
                    {
                        dyn_ray_flags = Some(df);
                    }
                }
            }
        }
        // Register from `v_and_b32`/`s_and_b32 ..., 12, byte3(inst_dw1)` -> respect instance/geom flags!
        ray_flag::NONE
    };

    // `cull_val` comes from `v_mul_i32_i24 dst, K, inst_cull` (or dynamic cull when `dyn_ray_flags` is set).
    let cull_site = *ir.def_inst.get(&cull_val).ok_or("no def for cull_val")?;
    let cull_inst = ir.inst(cull_site);
    if cull_inst.name() != "v_mul_i32_i24" {
        return Err(format!(
            "expected v_mul_i32_i24 for cull, got {}",
            cull_inst.name()
        ));
    }
    let Fields::Valu(cv) = &cull_inst.fields else {
        unreachable!()
    };
    let cull_flags = if let Some(k) = const_u32(&cv.src[0]).or_else(|| const_u32(&cv.src[1])) {
        match k as i32 {
            0 => ray_flag::NONE,
            1 => ray_flag::CULL_BACK_FACING_TRIANGLES,
            -1 => ray_flag::CULL_FRONT_FACING_TRIANGLES,
            other => return Err(format!("unexpected cull multiplier {other}")),
        }
    } else if dyn_ray_flags.is_some() {
        // Dynamic cull bits are already carried in `dyn_ray_flags` passed to `TraceRayInline`!
        ray_flag::NONE
    } else {
        // Check for dynamic cull dir `v_max_i32(-1, v_bfe_i32(dyn_flags, 4, 2))`
        // (e.g. `CS_RTDistantLODLightShadow`)!
        let mut dyn_cull_flags = None;
        for op in [&cv.src[0], &cv.src[1]] {
            if let Some(mv) = read_op(cull_inst, op)
                && let Some(&msite) = ir.def_inst.get(&mv)
                && ir.inst(msite).name() == "v_max_i32"
                && let Fields::Valu(mv2) = &ir.inst(msite).fields
                && mv2.src.len() >= 2
            {
                let inner = if const_u32(&mv2.src[0]) == Some(u32::MAX) {
                    read_op(ir.inst(msite), &mv2.src[1])
                } else if const_u32(&mv2.src[1]) == Some(u32::MAX) {
                    read_op(ir.inst(msite), &mv2.src[0])
                } else {
                    None
                };
                if let Some(bv) = inner
                    && let Some(&bsite) = ir.def_inst.get(&bv)
                    && ir.inst(bsite).name() == "v_bfe_i32"
                    && let Fields::Valu(bv2) = &ir.inst(bsite).fields
                    && bv2.src.len() >= 3
                    && const_u32(&bv2.src[1]) == Some(4)
                    && const_u32(&bv2.src[2]) == Some(2)
                    && let Some(df) = read_op(ir.inst(bsite), &bv2.src[0])
                    && !ir
                        .def_block
                        .get(&df)
                        .is_some_and(|b| loop_blocks.contains(b))
                {
                    dyn_cull_flags = Some(df);
                }
            }
        }
        if let Some(df) = dyn_cull_flags {
            dyn_ray_flags = Some(df);
            ray_flag::NONE
        } else {
            return Err("dynamic cull multiplier not yet supported".to_owned());
        }
    };

    Ok((cull_flags, opacity_flags, dyn_ray_flags, flags_bfi_val))
}
