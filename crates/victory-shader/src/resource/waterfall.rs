//! Waterfall loops: a per-lane descriptor used one distinct value at a time, recognised by the
//! compares and lane masks of the console compiler's loop.

use super::*;

impl Tracer<'_> {
    /// Prove a waterfall at the descriptor access: a single-block loop, or
    /// two loops one in the other ([`Tracer::waterfall_values`]). In each
    /// iteration the access serves exactly the matching lanes, and the
    /// back edge keeps exactly the other lanes active. Otherwise, why not.
    ///
    // shortcut: only the accesses are proven. Any other per-lane work in the
    // loop is taken to run once for each lane, as the access does; a body
    // whose effect adds up over the passes a lane waits through (a counter
    // before the mask is narrowed) would differ. Compilers put nothing but
    // the reads, the compares and the access in these loops.
    pub(super) fn waterfall(
        &self,
        b: usize,
        accesses: &[usize],
        reads: &[Value],
    ) -> Result<Waterfall, &'static str> {
        // (the per-lane conditions first; the values where those cannot
        // tell: nested loops, and loops inside other code)
        // `VICTORY_WATERFALL_VALUES=0`: the per-lane conditions only, as before 2026-11-24
        static VALUES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let values = *VALUES
            .get_or_init(|| std::env::var_os("VICTORY_WATERFALL_VALUES").is_none_or(|v| v != "0"));
        self.waterfall_masks(b, accesses, reads).or_else(|why| {
            if !values {
                return Err(why);
            }
            self.waterfall_values(b, accesses, reads).map_err(|_| why)
        })
    }

    /// [`Tracer::waterfall`] from the per-lane conditions of [`Structured`].
    fn waterfall_masks(
        &self,
        b: usize,
        accesses: &[usize],
        reads: &[Value],
    ) -> Result<Waterfall, &'static str> {
        const LOOP: &str = "a descriptor read from the first lane outside a waterfall loop";
        const SPLIT: &str = "a waterfall loop nested in another or split over blocks";
        const SELECT: &str = "a waterfall loop whose compares do not select the access's lanes";
        const RETRY: &str = "a waterfall loop whose retry does not keep the lanes still waiting";
        let access = accesses[0];
        let block = &self.p.blocks[b];
        let lanes = self.lanes.ok_or(LOOP)?;
        let exit = block.insts.last().ok_or(LOOP)?;
        if !matches!(block.exit, Exit::Branch { taken, not_taken } if taken == b && not_taken != b)
            || exit.name() != "s_cbranch_execnz"
        {
            return Err(LOOP);
        }
        let mask = |low: Option<Value>, high: Option<Value>| {
            let high = if self.p.wave64 { Some(high?) } else { None };
            lanes.mask_bits(low?, high)
        };
        let exec = |inst: &Inst| mask(inst.read(Reg::S(EXEC)), inst.read(Reg::S(EXEC + 1)));
        // The reads belong to this loop's own block: a loop around this one
        // (one per operand, as LLVM nests them for a per-lane image and
        // sampler) is [`Tracer::waterfall_values`]'.
        if reads
            .iter()
            .any(|v| self.defs[v.0 as usize].is_none_or(|at| at.0 != b))
        {
            return Err(SPLIT);
        }
        let selected = exec(&block.insts[access]).ok_or(SELECT)?;
        if accesses
            .iter()
            .any(|&i| exec(&block.insts[i]) != Some(selected))
        {
            return Err(SELECT);
        }
        let retry = exec(exit).ok_or(RETRY)?;
        let first = self.defs[reads[0].0 as usize].ok_or(LOOP)?;
        let remaining = exec(self.inst(first)).ok_or(SELECT)?;
        if reads.iter().any(|v| {
            self.defs[v.0 as usize]
                .is_none_or(|at| at.1 >= access || exec(self.inst(at)) != Some(remaining))
        }) {
            return Err(SELECT);
        }
        let reach = (lanes.reach[b], true);
        let meet = |conditions: &[(Bool, bool)]| self.meet(lanes, conditions);
        let mut out = Waterfall::default();
        let mut required = vec![(remaining, true)];
        for (i, inst) in block.insts[..access].iter().enumerate() {
            let Fields::Valu(f) = &inst.fields else {
                continue;
            };
            let Some(ty) = inst
                .name()
                .strip_prefix("v_cmp_eq_")
                .or(inst.name().strip_prefix("v_cmpx_eq_"))
            else {
                continue;
            };
            let dwords = match ty {
                "u32" | "i32" => 1,
                "u64" | "i64" => 2,
                _ => continue,
            };
            if f.abs != 0 || f.neg != 0 || f.sdwa.is_some() || f.dpp.is_some() {
                continue;
            }
            // The first lane's dwords on one side, the lane's own on the
            // other.
            let pair = |first: &Operand, own: &Operand| -> Option<Vec<Value>> {
                let (&Operand::Scalar { code, .. }, &Operand::Vector { reg, .. }) = (first, own)
                else {
                    return None;
                };
                (0..dwords)
                    .map(|k| {
                        let Term::Value(x) = self.origin(inst.read(Reg::S(code + k))?) else {
                            return None;
                        };
                        let lane = inst.read(Reg::V(reg + k))?;
                        let (_, read) = self.defs[x.0 as usize]?;
                        let same = reads.contains(&x)
                            && read < i
                            && self.lane_term(Term::Value(self.first_lane_source(x)?))
                                == self.lane_term(Term::Value(lane));
                        same.then_some(x)
                    })
                    .collect()
            };
            let (Some(a), Some(c)) = (f.src.first(), f.src.get(1)) else {
                continue;
            };
            if let Some(xs) = pair(a, c).or_else(|| pair(c, a)) {
                let code = if inst.name().starts_with("v_cmpx_") {
                    EXEC
                } else if let Some(Operand::Scalar { code, .. }) = f.dst {
                    code
                } else {
                    continue;
                };
                let Some(matched) = mask(inst.write(Reg::S(code)), inst.write(Reg::S(code + 1)))
                else {
                    continue;
                };
                if meet(&[reach, (selected, true), (matched, false)]) {
                    continue;
                }
                required.push((matched, true));
                out.compares.push((b, i));
                for x in xs {
                    if !out.reads.contains(&x) {
                        out.reads.push(x);
                    }
                }
            }
        }
        if reads.iter().any(|v| !out.reads.contains(v))
            || meet(&[reach, (selected, true), (remaining, false)])
        {
            return Err(SELECT);
        }
        // The access must take every match.
        required.extend([reach, (selected, false)]);
        if meet(&required) {
            return Err(SELECT);
        }
        // The retry must keep exactly the lanes that were eligible but did
        // not perform the access.
        if meet(&[reach, (retry, true), (remaining, false)])
            || meet(&[reach, (retry, true), (selected, true)])
            || meet(&[reach, (remaining, true), (selected, false), (retry, false)])
        {
            return Err(RETRY);
        }
        Ok(out)
    }

    /// Prove the console compiler's waterfall at the descriptor access in
    /// `b` from its values, wave32: one loop, or two loops one in the other
    /// for an access with two per-lane descriptors (an image and its
    /// sampler).
    ///
    /// ```text
    /// pre: s_mov sZ, exec                       (the outer loop's lanes)
    /// o:   v_readfirstlane sA, vA               (outer reads)
    ///      v_cmpx_eq exec, sA, vA               (EXEC: the lanes holding sA)
    ///      s_mov sX, exec; s_mov sY, exec
    /// b:   v_readfirstlane sB, vB               (inner reads)
    ///      v_cmpx_eq exec, sB, vB
    ///      ... the access (loads at sA, sB) ...
    ///      s_andn2_wrexec sY, sY                (drop the lanes served)
    ///      s_cbranch_execnz b
    /// e:   s_mov exec, sX                       (the lanes that held sA)
    ///      s_andn2_wrexec sZ, sZ                (drop them)
    ///      s_cbranch_execnz o
    /// ```
    ///
    /// One loop is `b` alone, its `s_mov sY, exec` before it. [`Tracer::
    /// waterfall`] proves a loop from the per-lane conditions of
    /// [`Structured`]; there a saved copy of EXEC at the header of a loop
    /// that is not the program's outermost code is a join of its own,
    /// unrelated to EXEC's, and nested loops never are. Here each copy is
    /// proven to take the same values as EXEC on every edge into its
    /// loop's header (a copy of EXEC before the loop, the same
    /// `s_andn2_wrexec` on the back edge), so it is EXEC at the header in
    /// every pass; EXEC is written nowhere else in the loops' blocks. Each
    /// pass then serves exactly the remaining lanes that hold the first
    /// one's dwords, and the loops end once every lane has been served:
    /// proven, they serve every lane at once with its own descriptors.
    /// Otherwise, why not.
    ///
    // shortcut: as for [`Tracer::waterfall`], only the access is proven; the
    // outer block and the latch may hold nothing but the reads, the
    // compares, scalar loads and moves, and other per-lane work in `b` is
    // taken to run once per lane.
    fn waterfall_values(
        &self,
        b: usize,
        accesses: &[usize],
        reads: &[Value],
    ) -> Result<Waterfall, &'static str> {
        const SPLIT: &str = "a waterfall loop nested in another or split over blocks";
        const SELECT: &str = "a waterfall loop whose compares do not select the access's lanes";
        const RETRY: &str = "a waterfall loop whose retry does not keep the lanes still waiting";
        if self.p.wave64 {
            return Err(SPLIT);
        }
        let blocks = &self.p.blocks;
        let at = |v: &Value| self.defs[v.0 as usize].ok_or(SPLIT);
        let (inner, outer): (Vec<Value>, Vec<Value>) = reads
            .iter()
            .partition(|v| self.defs[v.0 as usize].is_some_and(|s| s.0 == b));
        let bb = &blocks[b];
        // b loops to itself and is entered from one other block.
        if inner.is_empty()
            || !matches!(bb.exit, Exit::Branch { taken, not_taken } if taken == b && not_taken != b)
            || bb
                .insts
                .last()
                .is_none_or(|i| i.name() != "s_cbranch_execnz")
            || bb.preds.len() != 2
            || !bb.preds.contains(&b)
        {
            return Err(SPLIT);
        }
        let p_b = *bb.preds.iter().find(|&&p| p != b).ok_or(SPLIT)?;
        let exec = Reg::S(EXEC);
        let writes_exec = |i: &Inst| i.write(exec).is_some();
        // A value's phi at `block` and its incoming value from `pred`.
        let incoming = |block: usize, v: Value, pred: usize| -> Option<Value> {
            let blk = &blocks[block];
            let phi = blk.phis.iter().find(|p| p.value == v)?;
            let k = blk.preds.iter().position(|&p| p == pred)?;
            phi.args.get(k).copied()
        };
        // `s_mov_b32 sK, exec` writing `v`: the EXEC value it copied.
        let copy_of_exec = |v: Value| -> Option<Value> {
            let i = self.def(v)?;
            (i.name() == "s_mov_b32" && i.writes.len() == 1).then_some(())?;
            i.read(exec)
        };
        // EXEC as instructions `..end` of a block leave it.
        let exec_before = |blk: &crate::ir::Block, end: usize, entry: Value| {
            blk.insts[..end]
                .iter()
                .rev()
                .find_map(|i| i.write(exec))
                .unwrap_or(entry)
        };
        // EXEC's join at a loop header.
        let exec_phi = |blk: usize| {
            blocks[blk]
                .phis
                .iter()
                .find(|p| p.reg == exec)
                .map(|p| p.value)
        };
        let first_write = |blk: &crate::ir::Block| blk.insts.iter().position(writes_exec);

        // The compares of `reads` in `blk` (each `v_cmpx_eq` of a read's
        // first-lane dwords and the lane's own), by index, before `limit`.
        let compares = |blk: usize, reads: &[Value], limit: usize| -> Vec<(usize, Vec<Value>)> {
            let mut found = Vec::new();
            for (i, inst) in blocks[blk].insts[..limit].iter().enumerate() {
                let Fields::Valu(f) = &inst.fields else {
                    continue;
                };
                let Some(ty) = inst.name().strip_prefix("v_cmpx_eq_") else {
                    continue;
                };
                let dwords = match ty {
                    "u32" | "i32" => 1,
                    "u64" | "i64" => 2,
                    _ => continue,
                };
                if f.abs != 0 || f.neg != 0 || f.sdwa.is_some() || f.dpp.is_some() {
                    continue;
                }
                let pair = |first: &Operand, own: &Operand| -> Option<Vec<Value>> {
                    let (&Operand::Scalar { code, .. }, &Operand::Vector { reg, .. }) =
                        (first, own)
                    else {
                        return None;
                    };
                    (0..dwords)
                        .map(|k| {
                            let Term::Value(x) = self.origin(inst.read(Reg::S(code + k))?) else {
                                return None;
                            };
                            let lane = inst.read(Reg::V(reg + k))?;
                            let (_, read) = self.defs[x.0 as usize]?;
                            let same = reads.contains(&x)
                                && read < i
                                && self.lane_term(Term::Value(self.first_lane_source(x)?))
                                    == self.lane_term(Term::Value(lane));
                            same.then_some(x)
                        })
                        .collect()
                };
                let (Some(a), Some(c)) = (f.src.first(), f.src.get(1)) else {
                    continue;
                };
                if let Some(xs) = pair(a, c).or_else(|| pair(c, a)) {
                    found.push((i, xs));
                }
            }
            found
        };

        // b: the inner reads, their compares, the accesses, then the
        // `s_andn2_wrexec` that drops the lanes served.
        let first_access = *accesses.iter().min().ok_or(SELECT)?;
        let inner_cmp = compares(b, &inner, first_access);
        let drop_at = bb.insts.iter().rposition(writes_exec).ok_or(RETRY)?;
        let drop = &bb.insts[drop_at];
        if inner_cmp.is_empty()
            || drop.name() != "s_andn2_wrexec_b32"
            || accesses.iter().any(|&i| i > drop_at)
            || bb
                .insts
                .iter()
                .enumerate()
                .any(|(i, x)| writes_exec(x) && i != drop_at && !inner_cmp.iter().any(|c| c.0 == i))
            || inner
                .iter()
                .any(|v| at(v).map_or(true, |s| Some(s.1) > first_write(bb)))
            || inner
                .iter()
                .any(|v| !inner_cmp.iter().any(|c| c.1.contains(v)))
        {
            return Err(SELECT);
        }
        // EXEC at b's header: what enters from p_b, then what the drop
        // makes; the drop's own register (`sY`) joins there from a copy of
        // the same EXEC and from the drop itself.
        let b_exec = exec_phi(b).ok_or(RETRY)?;
        let entered = incoming(b, b_exec, p_b).ok_or(RETRY)?;
        let selected = exec_before(bb, drop_at, b_exec);
        let (y_reg, saved) = *drop.writes.iter().find(|w| w.0 != exec).ok_or(RETRY)?;
        let y_in = drop.read(y_reg).ok_or(RETRY)?;
        if incoming(b, b_exec, b) != drop.write(exec)
            || incoming(b, y_in, b) != Some(saved)
            || incoming(b, y_in, p_b).and_then(copy_of_exec) != Some(entered)
            || drop.read(exec) != Some(selected)
        {
            return Err(RETRY);
        }
        let mut found = vec![(b, inner_cmp)];

        if !outer.is_empty() {
            let o = p_b;
            if outer.iter().any(|v| at(v).map(|s| s.0) != Ok(o)) {
                return Err(SPLIT);
            }
            // The shape: pre runs into o, o into b, b's loop leaves to e,
            // e loops back to o.
            let Exit::Branch { not_taken: e, .. } = bb.exit else {
                return Err(SPLIT);
            };
            let (ob, eb) = (&blocks[o], &blocks[e]);
            if !matches!(ob.exit, Exit::Jump(x) if x == b)
                || !matches!(eb.exit, Exit::Branch { taken, not_taken } if taken == o && not_taken != o)
                || eb
                    .insts
                    .last()
                    .is_none_or(|i| i.name() != "s_cbranch_execnz")
                || ob.preds.len() != 2
                || !ob.preds.contains(&e)
            {
                return Err(SPLIT);
            }
            let pre = *ob.preds.iter().find(|&&p| p != e).ok_or(SPLIT)?;
            let scalar_only = |i: &Inst| {
                let n = i.name();
                n.starts_with("s_")
                    && ![
                        "load", "store", "atomic", "barrier", "sendmsg", "dcache", "memtime",
                    ]
                    .iter()
                    .any(|k| n.contains(k))
            };
            // (the outer descriptor's own load may sit in o, before the
            // inner loop)
            let lane_free = |i: &Inst| {
                scalar_only(i)
                    || i.name().starts_with("s_load_")
                    || i.name() == "v_readfirstlane_b32"
                    || i.name().starts_with("v_cmpx_eq_")
            };
            if !ob.insts.iter().all(lane_free) || !eb.insts.iter().all(scalar_only) {
                return Err(SPLIT);
            }
            // o: the outer reads, then their compares, its only EXEC writes;
            // what they leave EXEC is what enters b.
            let outer_cmp = compares(o, &outer, ob.insts.len());
            if outer_cmp.is_empty()
                || ob
                    .insts
                    .iter()
                    .enumerate()
                    .any(|(i, x)| writes_exec(x) && !outer_cmp.iter().any(|c| c.0 == i))
                || outer
                    .iter()
                    .any(|v| at(v).map_or(true, |s| Some(s.1) > first_write(ob)))
                || outer
                    .iter()
                    .any(|v| !outer_cmp.iter().any(|c| c.1.contains(v)))
                || ob.insts.iter().rev().find_map(|i| i.write(exec)) != Some(entered)
            {
                return Err(SELECT);
            }
            // e: EXEC back to the lanes o selected (`sX`, a copy of what o
            // left EXEC), then the outer drop, whose register (`sZ`) holds
            // EXEC at o's header in every pass as `sY` does at b's.
            let restore = eb.insts.iter().position(writes_exec).ok_or(RETRY)?;
            let outer_drop_at = eb.insts.iter().rposition(writes_exec).ok_or(RETRY)?;
            let (restored, outer_drop) = (&eb.insts[restore], &eb.insts[outer_drop_at]);
            if restored.name() != "s_mov_b32"
                || outer_drop.name() != "s_andn2_wrexec_b32"
                || eb.insts.iter().filter(|i| writes_exec(i)).count() != 2
                || restore >= outer_drop_at
            {
                return Err(RETRY);
            }
            let x_in = restored.reads.iter().find(|r| r.0 != exec).ok_or(RETRY)?.1;
            let o_exec = exec_phi(o).ok_or(RETRY)?;
            let (z_reg, z_saved) = *outer_drop
                .writes
                .iter()
                .find(|w| w.0 != exec)
                .ok_or(RETRY)?;
            let z_in = outer_drop.read(z_reg).ok_or(RETRY)?;
            let pre_exec = incoming(o, o_exec, pre).ok_or(RETRY)?;
            if at(&x_in).map(|s| s.0) != Ok(o)
                || copy_of_exec(x_in) != Some(entered)
                || incoming(o, o_exec, e) != outer_drop.write(exec)
                || outer_drop.read(exec) != restored.write(exec)
                || incoming(o, z_in, e) != Some(z_saved)
                || incoming(o, z_in, pre).and_then(copy_of_exec) != Some(pre_exec)
            {
                return Err(RETRY);
            }
            found.insert(0, (o, outer_cmp));
        }

        let mut out = Waterfall::default();
        for (blk, cmps) in found {
            for (i, xs) in cmps {
                out.compares.push((blk, i));
                for x in xs {
                    if !out.reads.contains(&x) {
                        out.reads.push(x);
                    }
                }
            }
        }
        Ok(out)
    }
}
